from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_csv(path: str | Path, *, sep: str = ",", encoding: str | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset introuvable: {p}")
    return pd.read_csv(p, sep=sep, encoding=encoding)


def load_wdbc(path: str | Path) -> pd.DataFrame:
    """
    Breast Cancer Wisconsin (Diagnostic) dataset (wdbc.data).
    Format: 32 colonnes sans header: id, diagnosis, 30 features.
    diagnosis: M (malignant) / B (benign)
    """
    columns = [
        "id",
        "diagnosis",
        "radius_mean",
        "texture_mean",
        "perimeter_mean",
        "area_mean",
        "smoothness_mean",
        "compactness_mean",
        "concavity_mean",
        "concave_points_mean",
        "symmetry_mean",
        "fractal_dimension_mean",
        "radius_se",
        "texture_se",
        "perimeter_se",
        "area_se",
        "smoothness_se",
        "compactness_se",
        "concavity_se",
        "concave_points_se",
        "symmetry_se",
        "fractal_dimension_se",
        "radius_worst",
        "texture_worst",
        "perimeter_worst",
        "area_worst",
        "smoothness_worst",
        "compactness_worst",
        "concavity_worst",
        "concave_points_worst",
        "symmetry_worst",
        "fractal_dimension_worst",
    ]
    df = load_csv(path, sep=",")
    # If file has no header (expected), first column is numeric id not string "id"
    if df.shape[1] == 32 and list(df.columns) != columns:
        df = pd.read_csv(Path(path), header=None, names=columns)
    df["diagnosis"] = df["diagnosis"].astype("category")
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates()
    return df

