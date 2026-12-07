"""Prompt definitions and the common LangChain adapter."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.llm_client import call_llm

LABELS = ("billing", "signal", "plan_change", "cancellation")
WEAK_CLASSIFIER = "TICKET CLASSIFIER. Classify the ticket."
ZERO_SHOT_CLASSIFIER = (
    "TICKET CLASSIFIER. You are a support triage specialist. Classify the subscriber's ticket "
    "using exactly one of these labels: billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)
POLICY_SYSTEM = (
    "POLICY ASSISTANT. Answer using only the context below. If the context is insufficient, "
    "say exactly: I don't have enough information to answer that."
)
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."
BRIEF_SYSTEM = (
    "RETENTION BRIEF. Reply with one JSON object only. Use only the policy context for the "
    "recommendation. Echo subscriber_id and risk_band and include recommended_action and policy_source."
)


def as_messages(prompt_value):
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": roles[message.type], "content": message.content}
            for message in prompt_value.to_messages()]


def prompt_to_text(prompt_value):
    return call_llm(as_messages(prompt_value))


def classifier(system):
    prompt = ChatPromptTemplate.from_messages([("system", "{instructions}"), ("human", "{ticket}")])
    return prompt.partial(instructions=system) | prompt_to_text | StrOutputParser()


def policy_context(chunks):
    return "\n\n".join(f"[{item['source']}]\n{item['text']}" for item in chunks)

