from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class TaskSpec:
    kind: str  # "classification" or "regression"
    positive_label: int | str | None = None  # optional, for AUC


def guess_task_kind(y: pd.Series) -> TaskSpec:
    # Heuristique simple: faible cardinalité => classification, sinon régression
    nunique = y.nunique(dropna=True)
    if pd.api.types.is_numeric_dtype(y) and nunique > 15:
        return TaskSpec(kind="regression")
    return TaskSpec(kind="classification")


def evaluate_predictions(
    *,
    task: TaskSpec,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    if task.kind == "classification":
        out: dict[str, float] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        }
        # AUC seulement si binaire et proba disponible
        if y_proba is not None and len(np.unique(y_true)) == 2:
            out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        return out

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_feature_names(preprocessor: BaseEstimator) -> list[str]:
    # ColumnTransformer + OneHotEncoder supportent généralement get_feature_names_out()
    if hasattr(preprocessor, "get_feature_names_out"):
        return [str(x) for x in preprocessor.get_feature_names_out()]
    return []

