"""Shared dataset loading utilities for baseline experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn import datasets
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


BASELINE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASELINE_DIR.parents[2] / "dataset"

DATASET_CONFIGS = {
    "iris": {"n_clusters": 3, "alpha": 0.15},
    "wine": {"n_clusters": 3, "alpha": 0.2},
    "breast_cancer": {"n_clusters": 2, "alpha": 0.5},
    "lung_cancer": {"n_clusters": 2, "alpha": 0.7},
    "heart": {"n_clusters": 2, "alpha": 0.9},
    "cancer_patient": {"n_clusters": 3, "alpha": 0.8},
}


def _scale(X):
    return MinMaxScaler().fit_transform(X)


def _encode_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    for col in encoded.columns:
        if encoded[col].dtype == "object":
            encoded[col] = LabelEncoder().fit_transform(encoded[col])
    return encoded


def load_all_datasets() -> dict[str, tuple]:
    """Load and scale the datasets used by the baseline experiments."""
    all_data = {}

    data = datasets.load_iris()
    all_data["iris"] = (_scale(data.data), data.target)

    data = datasets.load_wine()
    all_data["wine"] = (_scale(data.data), data.target)

    data = datasets.load_breast_cancer()
    all_data["breast_cancer"] = (_scale(data.data), data.target)

    lung_path = DATASET_DIR / "survey lung cancer.csv"
    if lung_path.exists():
        df = _encode_object_columns(pd.read_csv(lung_path))
        X = df.drop(columns=["LUNG_CANCER"]).values
        y = df["LUNG_CANCER"].values
        all_data["lung_cancer"] = (_scale(X), y)
    else:
        print(f"[WARN] Lung cancer dataset not found at {lung_path}")

    heart_path = DATASET_DIR / "heart.csv"
    if heart_path.exists():
        df = pd.read_csv(heart_path)
        X = df.drop(columns=["target"]).values
        y = df["target"].values
        all_data["heart"] = (_scale(X), y)
    else:
        print(f"[WARN] Heart dataset not found at {heart_path}")

    patient_path = DATASET_DIR / "cancer patient data sets.xlsx"
    if patient_path.exists():
        try:
            df = pd.read_excel(patient_path, engine="openpyxl")
        except ImportError as exc:
            print(f"[WARN] Cancer patient dataset skipped: {exc}")
            return all_data

        df["Patient Id"] = df["Patient Id"].astype(str).str.lstrip("P")
        X = df.drop(columns=["Level"]).values
        y = df["Level"].values
        all_data["cancer_patient"] = (_scale(X), y)
    else:
        print(f"[WARN] Cancer patient dataset not found at {patient_path}")

    return all_data
