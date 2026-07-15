"""Visualization utilities for dataset- and model-level analysis."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


plt.style.use("ggplot")


def _save_figure(out_path: Path) -> None:
    """Save current matplotlib figure with publication-friendly settings."""
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_class_distribution(y_series: pd.Series, dataset_name: str, out_path: Path) -> None:
    """Plot class distribution for the current dataset."""
    counts = y_series.astype(str).value_counts()
    plt.figure(figsize=(12, 6))
    counts.plot(kind="bar", color="#1f77b4")
    plt.title(f"Class Distribution - {dataset_name}")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    _save_figure(out_path)


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    dataset_name: str,
    out_path: Path,
    top_n: int = 20,
) -> None:
    """Plot top-N feature importances from XGBoost model."""
    if len(feature_names) == 0 or len(importances) == 0:
        return

    importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": importances,
        }
    ).sort_values("Importance", ascending=False)

    importance_df = importance_df.head(top_n)

    plt.figure(figsize=(12, 8))
    plt.barh(importance_df["Feature"][::-1],
             importance_df["Importance"][::-1], color="#2ca02c")
    plt.title(f"Top {top_n} Feature Importances - {dataset_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    _save_figure(out_path)


def plot_confusion_matrix(
    confusion: np.ndarray,
    class_names: List[str],
    dataset_name: str,
    out_path: Path,
) -> None:
    """Plot confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion, display_labels=class_names)
    display.plot(ax=ax, xticks_rotation=45, cmap="Blues",
                 values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix - {dataset_name}")
    _save_figure(out_path)


def plot_attack_metric(
    attack_df: pd.DataFrame,
    metric_col: str,
    dataset_name: str,
    out_path: Path,
) -> None:
    """Plot attack-wise metric bars."""
    if attack_df.empty or metric_col not in attack_df.columns:
        return

    metric_df = attack_df.sort_values(metric_col, ascending=False)

    plt.figure(figsize=(12, 6))
    plt.bar(metric_df["Attack"], metric_df[metric_col], color="#ff7f0e")
    plt.title(f"{metric_col} by Attack - {dataset_name}")
    plt.xlabel("Attack")
    plt.ylabel(metric_col)
    plt.xticks(rotation=45, ha="right")
    _save_figure(out_path)


def plot_dataset_metric_comparison(
    comparison_df: pd.DataFrame,
    metric_col: str,
    title: str,
    out_path: Path,
) -> None:
    """Plot a single metric comparison across datasets."""
    if comparison_df.empty:
        return

    comparison_df = comparison_df.loc[:, ~
                                      comparison_df.columns.duplicated()].copy()
    if metric_col not in comparison_df.columns or "Dataset" not in comparison_df.columns:
        return

    plot_df = comparison_df[["Dataset", metric_col]].copy()
    plot_df["Dataset"] = plot_df["Dataset"].astype(str)
    plot_df[metric_col] = pd.to_numeric(
        plot_df[metric_col], errors="coerce").fillna(0.0)

    plt.figure(figsize=(10, 6))
    plt.bar(plot_df["Dataset"], plot_df[metric_col], color="#9467bd")
    plt.title(title)
    plt.xlabel("Dataset")
    plt.ylabel(metric_col)
    _save_figure(out_path)


def plot_overall_performance(comparison_df: pd.DataFrame, out_path: Path) -> None:
    """Plot grouped bars for overall scalar metrics across datasets."""
    required_columns = ["Accuracy", "Precision", "Recall", "F1"]
    if comparison_df.empty:
        return

    comparison_df = comparison_df.loc[:, ~
                                      comparison_df.columns.duplicated()].copy()
    if any(col not in comparison_df.columns for col in required_columns) or "Dataset" not in comparison_df.columns:
        return

    x_positions = np.arange(len(comparison_df))
    width = 0.2

    plt.figure(figsize=(12, 6))
    for idx, metric in enumerate(required_columns):
        plt.bar(
            x_positions + idx * width,
            pd.to_numeric(comparison_df[metric], errors="coerce").fillna(0.0),
            width,
            label=metric,
        )

    plt.xticks(x_positions + width * 1.5, comparison_df["Dataset"].astype(str))
    plt.ylabel("Score")
    plt.title("Overall Performance Comparison")
    plt.ylim(0, 1.05)
    plt.legend()
    _save_figure(out_path)


def plot_attack_metric_by_dataset(
    comparison_df: pd.DataFrame,
    metric_col: str,
    out_path: Path,
    title: str,
    top_n_attacks: int = 25,
) -> None:
    """Plot attack-level metric across datasets using grouped bars."""
    required_cols = {"Dataset", "Attack", metric_col}
    if comparison_df.empty or not required_cols.issubset(set(comparison_df.columns)):
        return

    plot_df = comparison_df.copy()
    plot_df["Attack"] = plot_df["Attack"].astype(str)
    ranked_attacks = (
        plot_df.groupby("Attack", as_index=False)[metric_col]
        .mean()
        .sort_values(metric_col, ascending=False)
        .head(top_n_attacks)["Attack"]
        .tolist()
    )
    plot_df = plot_df[plot_df["Attack"].isin(ranked_attacks)]

    pivot_df = plot_df.pivot_table(
        index="Attack",
        columns="Dataset",
        values=metric_col,
        aggfunc="mean",
    ).fillna(0.0)

    pivot_df = pivot_df.loc[ranked_attacks]

    ax = pivot_df.plot(kind="bar", figsize=(16, 8), width=0.85)
    ax.set_title(title)
    ax.set_xlabel("Attack Types")
    ax.set_ylabel(metric_col)
    ax.tick_params(axis="x", rotation=60)
    plt.legend(title="Dataset")
    _save_figure(out_path)


def plot_named_value_bars(
    labels: List[str],
    values: List[float],
    title: str,
    ylabel: str,
    out_path: Path,
    color: str = "#1f77b4",
) -> None:
    """Plot a named bar chart for metric comparisons."""
    if not labels or not values or len(labels) != len(values):
        return

    plt.figure(figsize=(12, 6))
    plt.bar(labels, values, color=color)
    plt.title(title)
    plt.xlabel("Category")
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    _save_figure(out_path)
