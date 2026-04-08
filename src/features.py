from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class FeatureSpec:
    target: str
    numeric_features: list[str]
    categorical_features: list[str]


def infer_feature_types(df: pd.DataFrame, target: str) -> FeatureSpec:
    if target not in df.columns:
        raise ValueError(f"Colonne target '{target}' absente. Colonnes: {list(df.columns)}")

    X = df.drop(columns=[target])
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return FeatureSpec(target=target, numeric_features=numeric, categorical_features=categorical)


def build_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, spec.numeric_features),
            ("cat", categorical_pipe, spec.categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

