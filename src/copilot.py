"""Build policy-validated retention briefs for the ranked subscriber list."""
from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
from typing import Literal

import joblib
from langchain_core.output_parsers import PydanticOutputParser
import pandas as pd
from pydantic import BaseModel

from src import llm_client
from src.features import CUTOFF, WINDOW_START, build_features
from src.policy_rag import retrieve
from src.prompts import BRIEF_SYSTEM, policy_context
from src.report import section, table
from src.ticket_extractor import parse_with_retry

OUTPUT = Path("outputs")
SOURCE = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


@lru_cache(maxsize=1)
def load_artifacts():
    priority = pd.read_csv(OUTPUT / "retention_priority.csv").set_index("subscriber_id")
    segments = pd.read_csv(OUTPUT / "segments.csv").set_index("subscriber_id")
    model = joblib.load(OUTPUT / "churn_model.joblib")
    return priority, segments, model


def policy_action(band, tenure, failures):
    if band != "High":
        return "No retention offer applies; keep monitoring the account."
    if failures >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    return "Offer a free add-on pack for 2 months."


def subscriber_data(subscriber_id):
    with closing(sqlite3.connect("data/tataplay.db")) as database:
        subscriber = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?", database, params=(subscriber_id,),
        )
        recharges = pd.read_sql_query("""
            SELECT * FROM recharges WHERE subscriber_id = ? ORDER BY recharge_date, recharge_id
        """, database, params=(subscriber_id,))
        tenure, failures = database.execute("""
            SELECT s.tenure_months, COUNT(r.recharge_id)
            FROM subscribers AS s
            LEFT JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
                AND r.status = 'failed' AND DATE(r.recharge_date) BETWEEN ? AND ?
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
        """, (WINDOW_START.date().isoformat(), CUTOFF.date().isoformat(), subscriber_id)).fetchone()
    frame = build_features(subscriber, recharges)
    assert frame.n_failed_6m.iat[0] == failures
    return int(tenure), int(failures), frame


def build_brief(subscriber_id):
    priority, segments, model = load_artifacts()
    probability = float(priority.loc[subscriber_id, "churn_probability"])
    tenure, failures, features = subscriber_data(subscriber_id)
    rescored = model.predict_proba(features)[:, 1].item()
    assert round(probability, 4) == round(rescored, 4)
    band = "High" if probability >= 0.40 else "Medium" if probability >= 0.20 else "Low"
    segment = segments.loc[subscriber_id, "segment_name"]
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": failures, "segment": segment}
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failures} failed recharges"
    chunks = retrieve(query)
    fact_lines = "\n".join(f"{name}: {value}" for name, value in facts.items())
    messages = [{"role": "system", "content": BRIEF_SYSTEM},
                {"role": "user", "content": f"FACTS:\n{fact_lines}\n\nPOLICY CONTEXT:\n{policy_context(chunks)}"}]

    def check(brief):
        if brief.subscriber_id != subscriber_id or brief.risk_band != band:
            raise ValueError("Subscriber ID or risk band differs from the supplied facts.")
        if (brief.policy_source != SOURCE
                or not (Path("data/policies") / brief.policy_source).is_file()
                or brief.policy_source not in {chunk["source"] for chunk in chunks}):
            raise ValueError("The citation must be the retrieved retention policy file.")
        if brief.recommended_action != policy_action(band, tenure, failures):
            raise ValueError("The recommendation differs from the applicable policy rule.")

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    # The mock reads only the latest user message when generating a brief.
    brief, attempts, _, error = parse_with_retry(
        messages, parser, check, retry_context="\n\n" + messages[-1]["content"],
    )
    if brief is None:
        raise ValueError(f"Unable to validate retention brief for {subscriber_id}: {error}")
    return {"facts": facts | {"churn_probability": probability, "rescored_probability": rescored},
            "brief": brief.model_dump(), "attempts": attempts}


def run():
    load_artifacts.cache_clear()
    llm_client.reset()
    priority, _, _ = load_artifacts()
    records = [build_brief(subscriber_id) for subscriber_id in priority.index]
    assert len(records) == 15
    with (OUTPUT / "retention_briefs.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    bands = Counter(record["brief"]["risk_band"] for record in records)
    actions = Counter(record["brief"]["recommended_action"] for record in records)
    return section(
        "Retention briefs", f"All {len(records)} briefs passed schema, source and rule checks. "
        "Every SQLite re-score agreed with its saved probability to four decimals.",
        table([{"Risk band": band, "Count": bands[band]} for band in ("High", "Medium", "Low")]),
        table([{"Action": action, "Count": count} for action, count in actions.items()]),
        table([{"Condition in priority order": condition, "Action": action} for condition, action in (
            ("High with at least 3 failures", policy_action("High", 12, 3)),
            ("Remaining High with tenure at least 12 months", policy_action("High", 12, 0)),
            ("Remaining High", policy_action("High", 0, 0)),
            ("Medium or Low", policy_action("Medium", 0, 0)),
        )]),
    )

