"""Run and report the four support copilot experiments and the retention briefs."""
import pandas as pd

from src import copilot, llm_client
from src.policy_rag import evaluate_retrieval
from src.report import section, table
from src.ticket_extractor import classify_tickets, extract_tickets, validation_examples


def counts_table(counts):
    return table([{"Outcome": outcome, "Count": count} for outcome, count in counts.items()])


def run():
    tickets = pd.read_csv("data/raw/tickets.csv", keep_default_na=False)
    client = llm_client.demonstrations()
    classification, errors = classify_tickets(tickets)
    examples = validation_examples()
    counts, failures = extract_tickets(tickets)
    retrieval = evaluate_retrieval()
    retention = copilot.run()
    return "\n\n".join([
        section("Chat client", table(client),
                "Mock transport is the default. Set LLM_MODE=live and supply OPENROUTER_API_KEY "
                "in the environment to use OpenRouter through requests. Keep credentials out of Git."),
        section("Ticket classification", table(classification), table(errors),
                "All four errors contain two intents. A production prompt could establish which intent wins "
                "when a ticket combines two issues. A triage queue could route unresolved cases to an agent.",
                "Intermediate reasoning can be worth the token cost for complex multi-step diagnoses. "
                "This task needs only one label from a small, closed set."),
        section("Validated extraction", table(examples), counts_table(counts), counts_table(failures),
                "In production an agent would review the raw text for a manual_review ticket and seek clarification "
                "if the message lacked an actionable description."),
        retrieval, retention,
    ])


if __name__ == "__main__":
    print(run())

