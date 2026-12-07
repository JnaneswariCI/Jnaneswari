"""Build the churn modelling table and make the stratified splits."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import build_features


def split_data():
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")
    frame = build_features(subscribers, recharges)
    development, test = train_test_split(frame, test_size=0.2, stratify=frame.churned, random_state=42)
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development.churned, random_state=42,
    )
    return frame, train, validation, test

