"""Classify tickets and validate structured extraction with correction retries."""
from collections import Counter
import json
from pathlib import Path
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from src import llm_client
from src.prompts import LABELS, WEAK_CLASSIFIER, ZERO_SHOT_CLASSIFIER, as_messages, classifier

RAW = Path("data/raw")
OUTPUT = Path("outputs")


class TicketRecord(BaseModel):
    subscriber_id: str | None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def parse_with_retry(messages, parser, check=None, retry_context=""):
    """Capture parser failures and send up to two correction turns."""
    history = list(messages)
    first_reply = first_error = None
    reply = None

    def request(turns):
        nonlocal reply
        reply = llm_client.call_llm(turns)
        return reply

    chain = RunnableLambda(request) | parser
    for attempt in range(1, 4):
        try:
            record = chain.invoke(history)
            if check is not None:
                check(record)
            return record, attempt, first_reply, first_error
        except (OutputParserException, ValueError) as error:
            if attempt == 1:
                first_reply, first_error = reply, error
            history.extend([
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"VALIDATION ERROR: {error}{retry_context}"},
            ])
    return None, 3, first_reply, first_error


def classify_tickets(tickets):
    readable = tickets.loc[~tickets.text.str.strip().isin(["...", ""])].copy()
    examples = pd.read_csv(RAW / "few_shot_examples.csv")
    example_text = "\n".join(f"Ticket: {text}\nLabel: {label}"
                             for text, label in examples.itertuples(index=False, name=None))
    results = []
    for name, instructions in (
        ("weak", WEAK_CLASSIFIER),
        ("zero_shot", ZERO_SHOT_CLASSIFIER),
        ("few_shot", f"{ZERO_SHOT_CLASSIFIER}\n\n{example_text}"),
    ):
        llm_client.reset()
        chain = classifier(instructions)
        labels = [chain.invoke({"ticket": ticket}) for ticket in readable.text]
        readable[name] = labels
        results.append({"Prompt": name, "Valid": readable[name].isin(LABELS).sum(),
                        "Correct": readable[name].eq(readable.true_category).sum(),
                        "Accuracy": readable[name].eq(readable.true_category).mean(),
                        "Recovered 429s": llm_client.recovered_rate_limits})
    assert [(row["Valid"], row["Correct"], row["Recovered 429s"]) for row in results] == [
        (0, 0, 18), (146, 123, 18), (146, 142, 18),
    ]
    columns = ["ticket_id", "true_category", "zero_shot", "few_shot"]
    readable[columns].to_csv(OUTPUT / "ticket_classification.csv", index=False)
    errors = readable.loc[readable.few_shot.ne(readable.true_category), [*columns, "text"]]
    return results, errors


def validation_examples():
    base = {"subscriber_id": None, "category": "billing", "urgency": "3", "wants_refund": False}
    results = []
    for name, override in (("String urgency", {}), ("Urgency out of range", {"urgency": 9}),
                           ("Unknown category", {"category": "refund"})):
        try:
            record = TicketRecord.model_validate(base | override)
            result = f"{record.urgency} ({type(record.urgency).__name__})"
        except ValidationError as error:
            result = ", ".join(f"{item['loc'][0]} ({item['type']})" for item in error.errors())
        results.append({"Input": name, "Result": result})
    return results


def extract_tickets(tickets):
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Read the subscriber's ticket and extract the fields.\n{format}"),
        ("human", "{ticket}"),
    ]).partial(format=parser.get_format_instructions())
    llm_client.reset()
    counts = Counter()
    failures = Counter()
    records = []
    for row in tickets.itertuples(index=False):
        messages = as_messages(prompt.invoke({"ticket": row.text}))
        record, attempts, bad_reply, error = parse_with_retry(messages, parser)
        if error is not None:
            try:
                json.loads(bad_reply)
            except json.JSONDecodeError:
                failures["Invalid JSON"] += 1
                failures["Unreadable ticket" if row.text.strip() in ("", "...") else "Wrapped in prose"] += 1
            else:
                failures["Schema validation"] += 1
                try:
                    TicketRecord.model_validate_json(bad_reply)
                except ValidationError as validation:
                    failures.update(f"Invalid {item['loc'][0]}" for item in validation.errors())

        status = "valid" if record is not None else "manual_review"
        counts[f"Valid after {attempts} attempt(s)" if record else "Manual review"] += 1
        if record is not None:
            counts["Wants refund"] += record.wants_refund
            counts["Null subscriber ID"] += record.subscriber_id is None
        records.append({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                        "record": json.loads(record.model_dump_json()) if record else None})

    counts["Recovered 429s"] = llm_client.recovered_rate_limits
    failures["First-attempt failures"] = failures["Invalid JSON"] + failures["Schema validation"]
    assert counts == {"Valid after 1 attempt(s)": 118, "Valid after 2 attempt(s)": 28,
                      "Manual review": 4, "Wants refund": 31, "Null subscriber ID": 75, "Recovered 429s": 23}
    assert failures == {"First-attempt failures": 32, "Invalid JSON": 16, "Wrapped in prose": 12,
                        "Unreadable ticket": 4, "Schema validation": 16, "Invalid urgency": 6,
                        "Invalid category": 10}
    with (OUTPUT / "ticket_extractions.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return counts, failures

