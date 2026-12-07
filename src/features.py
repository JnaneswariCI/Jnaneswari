"""Feature definitions shared by model training and SQLite inference."""
import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")
NUMERIC = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]


def build_features(subscribers, recharges):
    dates = pd.to_datetime(recharges.recharge_date)
    window = recharges.loc[dates.between(WINDOW_START, CUTOFF)].assign(recharge_date=dates)
    ids = subscribers.subscriber_id
    success = window.loc[window.status.eq("success")].groupby("subscriber_id").recharge_date
    failures = window.loc[window.status.eq("failed")].groupby("subscriber_id").size()
    last_success = success.max().reindex(ids)
    return subscribers.replace({None: np.nan}).assign(
        n_success_6m=ids.map(success.size()).fillna(0).astype(int),
        n_failed_6m=ids.map(failures).fillna(0).astype(int),
        recency_days=(CUTOFF - last_success).dt.days.to_numpy(),
    )

