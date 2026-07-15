"""Evaluation helpers for trained intrusion detection models."""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test, class_names: List[str]) -> Dict[str, object]:
    """Run predictions and compute scalar and per-class metrics."""
    start_time = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start_time

    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)

    labels = list(range(len(class_names)))

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "prediction_time": float(prediction_time),
    }

    if y_proba is not None and len(class_names) == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba[:, 1]))
        except ValueError:
            metrics["roc_auc"] = np.nan
    else:
        metrics["roc_auc"] = np.nan

    confusion = confusion_matrix(y_test, y_pred, labels=labels)

    attack_rows = []
    for class_name in class_names:
        class_metrics = report_dict.get(class_name, {})
        attack_rows.append(
            {
                "Attack": class_name,
                "Precision": float(class_metrics.get("precision", 0.0)),
                "Recall": float(class_metrics.get("recall", 0.0)),
                "F1": float(class_metrics.get("f1-score", 0.0)),
                "Support": int(class_metrics.get("support", 0)),
            }
        )

    attack_df = pd.DataFrame(attack_rows)

    return {
        "metrics": metrics,
        "classification_report": report_dict,
        "confusion_matrix": confusion,
        "y_pred": y_pred,
        "attack_metrics_df": attack_df,
    }


def metrics_to_dataframe(dataset_name: str, metrics: Dict[str, float]) -> pd.DataFrame:
    """Convert scalar metrics to single-row dataframe."""
    row = {"Dataset": dataset_name}
    row.update(metrics)
    return pd.DataFrame([row])
