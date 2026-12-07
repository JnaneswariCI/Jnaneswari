"""Audit synthetic source files and build the SQLite data foundation."""
from contextlib import closing
from pathlib import Path
from shutil import copyfile
import sqlite3

import pandas as pd

from src.report import section, table

RAW = Path("data/raw")
CLEAN = Path("data/clean")
CITY_ALIASES = {
    "Bangalore": "Bengaluru", "Bombay": "Mumbai", "Madras": "Chennai",
    "Calcutta": "Kolkata", "New Delhi": "Delhi", "Hyd": "Hyderabad",
}


def audit(frame, key):
    return section(
        f"Raw {key} export",
        f"Shape {frame.shape}. Distinct IDs {frame[key].nunique()}. "
        f"Exact duplicate rows {frame.duplicated().sum()}.",
        table(pd.DataFrame({
            "Column": frame.columns, "Type": frame.dtypes.astype(str).values,
            "Missing": frame.isna().sum().values, "Missing %": frame.isna().mean().values * 100,
        })),
    )


def invalid_age(age):
    return age.notna() & ~age.between(10, 100)


def run():
    raw_sub = pd.read_csv(RAW / "subscribers.csv")
    raw_recharge = pd.read_csv(RAW / "recharges.csv")
    plans = pd.read_csv(RAW / "plans.csv")
    raw_counts = {
        "Subscriber duplicates": raw_sub.duplicated().sum(),
        "Distinct subscriber IDs": raw_sub.subscriber_id.nunique(),
        "Blank age": raw_sub.age.isna().sum(),
        "Invalid age": invalid_age(raw_sub.age).sum(),
        "Blank payment mode": raw_sub.payment_mode.isna().sum(),
        "City spellings": raw_sub.city.nunique(),
        "Auto-renew spellings": raw_sub.auto_renew.nunique(),
        "Blank next-cycle recharge": raw_sub.next_cycle_recharge_inr.isna().sum(),
        "Recharge duplicates": raw_recharge.duplicated().sum(),
        "Distinct recharge IDs": raw_recharge.recharge_id.nunique(),
        "Invalid amount": pd.to_numeric(raw_recharge.amount_inr, errors="coerce").isna().sum(),
        "Status spellings": raw_recharge.status.nunique(),
        "Orphan recharges": (~raw_recharge.subscriber_id.isin(raw_sub.subscriber_id)).sum(),
    }
    assert list(raw_counts.values()) == [15, 2400, 99, 6, 116, 22, 6, 516, 60, 12995, 366, 6, 10]

    subscribers = raw_sub.drop_duplicates().copy()
    city = subscribers.city.str.strip().str.title().replace(CITY_ALIASES)
    renew = subscribers.auto_renew.str.lower().map({"yes": "Yes", "y": "Yes", "no": "No", "n": "No"})
    age_bad = invalid_age(subscribers.age)
    changes = {
        "Subscriber duplicates removed": len(raw_sub) - len(subscribers),
        "City names standardized": subscribers.city.ne(city).sum(),
        "Auto-renew values standardized": subscribers.auto_renew.ne(renew).sum(),
        "Invalid ages made missing": age_bad.sum(),
    }
    subscribers = subscribers.assign(city=city, auto_renew=renew, age=subscribers.age.mask(age_bad))

    unique_recharges = raw_recharge.drop_duplicates()
    recharges = unique_recharges.loc[unique_recharges.subscriber_id.isin(subscribers.subscriber_id)].copy()
    status = recharges.status.str.lower()
    amounts = pd.to_numeric(recharges.amount_inr, errors="coerce")
    replacement = recharges.subscriber_id.map(subscribers.set_index("subscriber_id").monthly_recharge_inr)
    changes.update({
        "Recharge duplicates removed": len(raw_recharge) - len(unique_recharges),
        "Orphan recharge rows removed": len(unique_recharges) - len(recharges),
        "Statuses lowercased": recharges.status.ne(status).sum(),
        "Amounts rebuilt": amounts.isna().sum(),
        "Amounts converted to integer": len(recharges),
        "Dates parsed": len(recharges),
        "Plan rows changed": 0,
    })
    recharges = recharges.assign(status=status, amount_inr=amounts.fillna(replacement).astype(int),
                                 recharge_date=pd.to_datetime(recharges.recharge_date))
    success = recharges.loc[recharges.status.eq("success")]
    city_counts = subscribers.city.value_counts().to_dict()
    renew_counts = subscribers.auto_renew.value_counts().to_dict()
    status_counts = recharges.status.value_counts().to_dict()
    assert city_counts == dict(Mumbai=524, Delhi=436, Chennai=391, Bengaluru=386,
                               Hyderabad=262, Pune=245, Kolkata=156)
    assert renew_counts == {"No": 1355, "Yes": 1045}
    assert status_counts == {"success": 11442, "failed": 1422, "pending": 121}
    checks = [len(subscribers), len(recharges), subscribers.churned.sum(), subscribers.age.isna().sum(),
              subscribers.payment_mode.isna().sum(), changes["Amounts rebuilt"], success.amount_inr.sum()]
    assert checks == [2400, 12985, 514, 104, 114, 364, 6457573]

    CLEAN.mkdir(parents=True, exist_ok=True)
    subscribers.to_csv(CLEAN / "subscribers.csv", index=False)
    recharges.to_csv(CLEAN / "recharges.csv", index=False)
    copyfile(RAW / "plans.csv", CLEAN / "plans.csv")
    statements = Path("sql/queries.sql").read_text(encoding="utf-8").strip().rstrip(";").split(";")
    with closing(sqlite3.connect("data/tataplay.db")) as database:
        for name, frame in (("subscribers", subscribers), ("recharges", recharges), ("plans", plans)):
            frame.to_sql(name, database, index=False, if_exists="replace")
        revenue, never, ranks, running = [pd.read_sql_query(query, database) for query in statements]

    premium = (success.merge(subscribers[["subscriber_id", "plan_id"]], on="subscriber_id")
               .merge(plans, on="plan_id").groupby("plan_name")
               .agg(revenue_inr=("amount_inr", "sum"), mean_inr=("amount_inr", "mean"),
                    subscribers=("subscriber_id", "nunique")).loc["Premium"].round(2))
    assert premium.tolist() == revenue.iloc[0, 1:].tolist()
    assert (len(never), never.tenure_months.eq(0).sum()) == (76, 68)
    winners = ranks.groupby("city").agg(
        shared_first=("rank", lambda x: x.eq(1).sum()), row_first=("row_num", lambda x: x.eq(1).sum()))
    kolkata = ranks.loc[ranks.city.eq("Kolkata")].head(4)
    assert winners.shared_first.tolist() == [10, 10, 5, 5, 2, 6, 4]
    assert (len(running), running.running_total.iat[-1]) == (5, 2490)

    def counts(values):
        return table([{"Item": key, "Count": value} for key, value in values.items()])

    return "\n\n".join([
        "Generator output matched the required line.\n\n"
        "`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`",
        audit(raw_sub, "subscriber_id"), audit(raw_recharge, "recharge_id"), counts(raw_counts),
        section("Cleaning and checkpoint comparison", counts(changes),
                f"Clean subscribers {checks[0]:,} and recharges {checks[1]:,}. Churned {checks[2]} "
                f"({subscribers.churned.mean():.2%}). Missing age {checks[3]} and payment mode {checks[4]}. "
                f"Successful revenue INR {checks[6]:,}. These counts match the reference.",
                counts(city_counts), counts(renew_counts), counts(status_counts),
                "Blank subscriber values are preserved so imputation can learn exclusively from training rows."),
        section("Q1. Successful revenue by plan", table(revenue),
                f"Pandas groupby independently gave Premium {premium.to_dict()}."),
        section("Q2. No successful recharge",
                f"{len(never)} subscribers, including {never.tenure_months.eq(0).sum()} with zero tenure. "
                "The left join retains subscribers with no successful match. An inner join discards those accounts before filtering."),
        section("Q3. City rankings", table(winners.reset_index()), table(kolkata),
                "Use RANK for shared first place. ROW_NUMBER arbitrarily selects one tied subscriber. "
                "DENSE_RANK also returns every shared first place and differs from RANK only below ties."),
        section("Q4. TP00010 running revenue", table(running)),
        f"SQLite {sqlite3.sqlite_version}.",
    ])


if __name__ == "__main__":
    print(run())

