"""Retrieve policy evidence with Chroma and evaluate grounded answers."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import re

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import pandas as pd

import mock_llm
from src import llm_client
from src.prompts import POLICY_SYSTEM, UNGROUNDED_SYSTEM, policy_context
from src.report import section, table

FALLBACK = "I don't have enough information to answer that."
POLICIES = Path("data/policies")


def chunk_text(text, size=400, overlap=60):
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than chunk size.")
    return [text[start:start + size] for start in range(0, len(text) - overlap, size - overlap)]


@lru_cache(maxsize=1)
def embedding_function():
    return SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


class PolicyIndex:
    def __init__(self, size=400, overlap=60):
        self.documents = {path.name: path.read_text(encoding="utf-8")
                          for path in sorted(POLICIES.glob("*.txt"))}
        self.counts = Counter()
        chunks = []
        metadata = []
        ids = []
        for name, document in self.documents.items():
            for number, chunk in enumerate(chunk_text(document, size, overlap)):
                ids.append(f"{name}:{number}")
                chunks.append(chunk)
                metadata.append({"source": name, "chunk": number})
                self.counts[name] += 1
        client = chromadb.Client()
        self.collection = client.get_or_create_collection(
            f"policy_{size}_{overlap}", embedding_function=embedding_function(),
            configuration={"hnsw": {"space": "cosine"}},
        )
        self.collection.upsert(ids=ids, documents=chunks, metadatas=metadata)

    def retrieve(self, query, k=3):
        hit = self.collection.query(query_texts=[query], n_results=k)
        return [{"source": meta["source"], "similarity": 1 - distance, "text": text}
                for meta, distance, text in zip(hit["metadatas"][0], hit["distances"][0], hit["documents"][0])]

    def keyword_source(self, question):
        def words(value):
            return set(re.findall(r"[a-z]+", value.lower())) - mock_llm.STOP

        terms = words(question)
        return max(self.documents, key=lambda name: len(terms & words(self.documents[name])))


@lru_cache(maxsize=1)
def policy_index():
    return PolicyIndex()


def retrieve(query, k=3):
    return policy_index().retrieve(query, k)


def grounded_answer(question, hits, threshold):
    if not hits or hits[0]["similarity"] < threshold:
        return FALLBACK, []
    user = f"CONTEXT:\n{policy_context(hits)}\nQUESTION:\n{question}"
    reply = llm_client.call_llm([{"role": "system", "content": POLICY_SYSTEM},
                                 {"role": "user", "content": user}])
    return reply, [hit["source"] for hit in hits]


@lru_cache(maxsize=1)
def calibration():
    questions = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
    retrieved = [retrieve(question) for question in questions.question]
    answerable, unanswerable = [], []
    for row, hits in zip(questions.itertuples(index=False), retrieved):
        group = answerable if row.expected_file else unanswerable
        group.append(hits[0]["similarity"])
    threshold = (min(answerable) + max(unanswerable)) / 2
    return questions, retrieved, answerable, unanswerable, threshold


def answer(question):
    return grounded_answer(question, retrieve(question), calibration()[-1])


def contains_fact(text, fact):
    return " ".join(fact.lower().split()) in " ".join(text.lower().split())


def evaluate_retrieval():
    questions, retrieved, known, unknown, threshold = calibration()
    lex_hits = first_hits = three_hits = grounded_hits = rejected = coverage = 0
    rows = []
    llm_client.reset()
    for question, hits in zip(questions.itertuples(index=False), retrieved):
        sources = [hit["source"] for hit in hits]
        calls_before = mock_llm._state["calls"]
        reply, _ = grounded_answer(question.question, hits, threshold)
        if not question.expected_file:
            assert calls_before == mock_llm._state["calls"]
            rejected += reply == FALLBACK
        else:
            lex_hits += policy_index().keyword_source(question.question) == question.expected_file
            first_hits += sources[0] == question.expected_file
            three_hits += question.expected_file in sources
            grounded_hits += contains_fact(reply, question.expected_fact)
            coverage += any(contains_fact(hit["text"], question.expected_fact) for hit in hits)
        rows.append({"question": question.question, "expected_file": question.expected_file,
                     "top1_source": sources[0], "top1_similarity": hits[0]["similarity"],
                     "hit_at_3": question.expected_file in sources, "grounded_answer": reply})

    llm_client.reset()
    for row in rows:
        row["ungrounded_answer"] = llm_client.call_llm([
            {"role": "system", "content": UNGROUNDED_SYSTEM},
            {"role": "user", "content": row["question"]},
        ])
    inventions = set(row["ungrounded_answer"] for row in rows)
    assert inventions == {
        "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."
    }
    assert (sum(policy_index().counts.values()), first_hits, three_hits, coverage, grounded_hits, rejected) == (
        13, 12, 12, 12, 12, 4,
    )
    pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)

    llm_client.reset()
    small = PolicyIndex(size=200, overlap=30)
    small_coverage = small_correct = 0
    for question in questions.loc[questions.expected_file.ne("")].itertuples(index=False):
        hits = small.retrieve(question.question)
        small_coverage += any(contains_fact(hit["text"], question.expected_fact) for hit in hits)
        reply, _ = grounded_answer(question.question, hits, threshold)
        small_correct += contains_fact(reply, question.expected_fact)
    assert sum(small.counts.values()) == 25

    nearest = max((row for row in rows if not row["expected_file"]), key=lambda row: row["top1_similarity"])
    return section(
        "Policy retrieval and grounded answers",
        "Chroma runs in memory with cosine distance and sentence-transformers all-MiniLM-L6-v2 embeddings. "
        "Similarity is one minus distance.",
        table([{"Policy file": name, "Chunks": count} for name, count in policy_index().counts.items()]),
        f"The expected file ranked first for {first_hits}/12 and appeared in the top three for {three_hits}/12. "
        f"The exact-word baseline got {lex_hits}/12. The answerable range was {min(known):.3f} to "
        f"{max(known):.3f} (mean {sum(known)/len(known):.3f}). The unanswerable range was "
        f"{min(unknown):.3f} to {max(unknown):.3f}. The midpoint threshold was {threshold:.3f} "
        f"with a range gap of {min(known) - max(unknown):.3f}.",
        "Embeddings can connect paraphrases such as top-up and recharge. Word overlap can miss these "
        "matches and reward incidental shared terms.",
        f"The closest unanswered question was '{nearest['question']}' at {nearest['top1_similarity']:.3f}. "
        f"Its language was closest to {nearest['top1_source']}, which discusses a related policy topic.",
        f"Grounding returned {grounded_hits}/12 expected facts and rejected {rejected}/4 unsupported "
        "questions before a model call. The ungrounded prompt returned the same invented response each time. "
        f"\"{next(iter(inventions))}\"",
        table([{"Question": row["question"], "Top source": row["top1_source"],
                "Similarity": row["top1_similarity"], "Grounded answer": row["grounded_answer"]} for row in rows]),
        table([{"Size/overlap": "400/60", "Chunks": sum(policy_index().counts.values()),
                "Top-3 facts": coverage, "Grounded facts": grounded_hits},
               {"Size/overlap": "200/30", "Chunks": sum(small.counts.values()),
                "Top-3 facts": small_coverage, "Grounded facts": small_correct}]),
        "A smaller window can split the condition of a policy rule from the action it governs. "
        "That reduces the evidence available to retrieval and leaves some returned fragments incomplete.",
    )

