"""Comparison and reporting helpers for dataset-level XGBoost analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.utils import save_dataframe
from src.visualizer import (
    plot_attack_metric_by_dataset,
    plot_dataset_metric_comparison,
    plot_overall_performance,
)


def _normalize_metric_name(name: str) -> str:
    """Normalize common metric spellings to the project's canonical names."""
    key = str(name).strip().lower().replace(" ", "_")
    mapping = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "f1_score": "F1",
        "balanced_accuracy": "Balanced_Accuracy",
        "macro_f1": "Macro_F1",
        "weighted_f1": "Weighted_F1",
        "training_time": "Training_Time",
        "prediction_time": "Prediction_Time",
        "roc_auc": "ROC_AUC",
    }
    return mapping.get(key, str(name))


def _normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a metric row to a consistent schema for downstream analysis."""
    normalized: Dict[str, Any] = {}
    for key, value in record.items():
        if key in {"Dataset", "dataset"}:
            normalized["Dataset"] = value
        else:
            normalized[_normalize_metric_name(key)] = value
    return normalized


def build_overall_comparison(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build a dataset-level comparison dataframe from per-dataset metric rows."""
    if not records:
        return pd.DataFrame(
            columns=[
                "Dataset",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "Balanced_Accuracy",
                "Macro_F1",
                "Weighted_F1",
                "Training_Time",
                "Prediction_Time",
                "ROC_AUC",
            ]
        )

    normalized_rows = [_normalize_record(record) for record in records]
    comparison_df = pd.DataFrame(normalized_rows)

    if "Dataset" not in comparison_df.columns:
        comparison_df.insert(
            0, "Dataset", [f"Dataset_{idx+1}" for idx in range(len(comparison_df))])

    for col in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Balanced_Accuracy",
        "Macro_F1",
        "Weighted_F1",
        "Training_Time",
        "Prediction_Time",
        "ROC_AUC",
    ]:
        if col not in comparison_df.columns:
            comparison_df[col] = pd.NA

    return comparison_df.sort_values("Dataset", kind="stable").reset_index(drop=True)


def build_cicids_overall(cicids_file_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Aggregate per-file CICIDS metrics into one overall dataframe."""
    rows: List[Dict[str, Any]] = []
    for record in cicids_file_records:
        rows.append(
            {
                "Filename": record.get("filename", ""),
                "Dataset": "CICIDS2017",
                "Accuracy": record.get("accuracy"),
                "Training_Time": record.get("training_time"),
                "Prediction_Time": record.get("prediction_time"),
                "Precision": record.get("attack_df", pd.DataFrame()).get("Precision", [None])[0] if isinstance(record.get("attack_df"), pd.DataFrame) else None,
                "Recall": record.get("attack_df", pd.DataFrame()).get("Recall", [None])[0] if isinstance(record.get("attack_df"), pd.DataFrame) else None,
                "F1": record.get("attack_df", pd.DataFrame()).get("F1", [None])[0] if isinstance(record.get("attack_df"), pd.DataFrame) else None,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Filename", "Dataset", "Accuracy", "Training_Time", "Prediction_Time", "Precision", "Recall", "F1"])

    return pd.DataFrame(rows)


def build_final_attack_comparison(attack_frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Combine attack-level metric dataframes from all datasets."""
    if not attack_frames:
        return pd.DataFrame(columns=["Dataset", "Attack", "Precision", "Recall", "F1 Score", "Support", "Accuracy", "Training Time", "Prediction Time"])

    combined_frames: List[pd.DataFrame] = []
    for frame in attack_frames:
        if frame is None or frame.empty:
            continue
        normalized = frame.copy()
        if "F1 Score" not in normalized.columns and "F1" in normalized.columns:
            normalized = normalized.rename(columns={"F1": "F1 Score"})
        if "Training Time" not in normalized.columns and "Training_Time" in normalized.columns:
            normalized = normalized.rename(
                columns={"Training_Time": "Training Time"})
        if "Prediction Time" not in normalized.columns and "Prediction_Time" in normalized.columns:
            normalized = normalized.rename(
                columns={"Prediction_Time": "Prediction Time"})
        if "Accuracy" not in normalized.columns and "accuracy" in normalized.columns:
            normalized = normalized.rename(columns={"accuracy": "Accuracy"})
        combined_frames.append(normalized)

    if not combined_frames:
        return pd.DataFrame(columns=["Dataset", "Attack", "Precision", "Recall", "F1 Score", "Support", "Accuracy", "Training Time", "Prediction Time"])

    final_df = pd.concat(combined_frames, ignore_index=True)
    if "Dataset" not in final_df.columns:
        final_df.insert(0, "Dataset", "Unknown")
    return final_df.sort_values(["Dataset", "Attack"], kind="stable").reset_index(drop=True)


def save_and_plot_comparison(
    overall_df: pd.DataFrame,
    results_dir: Path,
    graphs_dir: Path,
) -> None:
    """Save the overall comparison CSV and generate standard plots."""
    save_dataframe(overall_df, results_dir / "overall_comparison.csv")

    graphs_dir.mkdir(parents=True, exist_ok=True)
    plot_overall_performance(overall_df, graphs_dir /
                             "overall_performance_comparison.png")
    plot_dataset_metric_comparison(
        overall_df,
        "Accuracy",
        "Dataset Accuracy Comparison",
        graphs_dir / "dataset_comparison.png",
    )
    plot_dataset_metric_comparison(
        overall_df,
        "Training_Time",
        "Training Time Comparison",
        graphs_dir / "training_time_comparison.png",
    )
    plot_dataset_metric_comparison(
        overall_df,
        "Prediction_Time",
        "Prediction Time Comparison",
        graphs_dir / "prediction_time_comparison.png",
    )


def save_cicids_outputs(
    cicids_overall_df: pd.DataFrame,
    results_dir: Path,
    graphs_dir: Path,
) -> None:
    """Persist CICIDS-specific outputs and a summary plot."""
    save_dataframe(cicids_overall_df, results_dir / "CICIDS2017_overall.csv")
    graphs_dir.mkdir(parents=True, exist_ok=True)
    if not cicids_overall_df.empty and "Accuracy" in cicids_overall_df.columns:
        plot_df = cicids_overall_df.copy()
        if "Filename" in plot_df.columns:
            plot_df["Dataset"] = plot_df["Filename"].astype(str)
        else:
            plot_df["Dataset"] = ["CICIDS" for _ in range(len(plot_df))]
        plot_df = plot_df[["Dataset", "Accuracy"]].copy()
        plot_dataset_metric_comparison(
            plot_df,
            "Accuracy",
            "CICIDS2017 File Accuracy Comparison",
            graphs_dir / "cicids_file_accuracy_comparison.png",
        )


def save_final_research_outputs(
    final_attack_df: pd.DataFrame,
    overall_df: pd.DataFrame,
    results_dir: Path,
    graphs_dir: Path,
    reports_dir: Path,
    feature_summary_df: pd.DataFrame,
) -> None:
    """Save final comparison artifacts and a research summary report."""
    save_dataframe(final_attack_df, results_dir /
                   "final_attack_comparison.csv")

    if not final_attack_df.empty:
        ranking_df = (
            final_attack_df.groupby(["Dataset", "Attack"], as_index=False)[
                "F1 Score"]
            .mean()
            .sort_values(["Dataset", "F1 Score"], ascending=[True, False])
        )
        save_dataframe(ranking_df, results_dir / "final_attack_ranking.csv")

        if {"Dataset", "Attack", "F1 Score"}.issubset(final_attack_df.columns):
            plot_attack_metric_by_dataset(
                final_attack_df,
                "F1 Score",
                graphs_dir / "attack_comparison_by_dataset.png",
                "Attack-Level F1 Comparison Across Datasets",
            )

    save_dataframe(overall_df, results_dir / "overall_comparison.csv")

    reports_dir.mkdir(parents=True, exist_ok=True)

    best_dataset = "N/A"
    best_accuracy = None
    if not overall_df.empty and "Accuracy" in overall_df.columns:
        valid_accuracy = overall_df["Accuracy"].dropna()
        if not valid_accuracy.empty:
            best_idx = valid_accuracy.idxmax()
            best_dataset = overall_df.loc[best_idx, "Dataset"]
            best_accuracy = float(valid_accuracy.loc[best_idx])

    feature_summary_text = ""
    if not feature_summary_df.empty and "TopFeature" in feature_summary_df.columns:
        feature_summary_text = "\n".join(
            f"- {row['Dataset']}: top feature {row['TopFeature']}"
            for _, row in feature_summary_df.iterrows()
        )

    summary_text = "\n".join(
        [
            "# Research Summary",
            "",
            "## Overall Performance",
            f"- Best observed accuracy: {best_dataset} ({best_accuracy:.3f} if available else 'N/A')",
            "",
            "## Feature Summary",
            feature_summary_text or "- No feature summary was generated.",
            "",
            "## Notes",
            "- This report is generated by the automated XGBoost performance pipeline.",
        ]
    )
    (reports_dir / "research_summary.md").write_text(summary_text, encoding="utf-8")
    (reports_dir / "final_research_conclusion.md").write_text(
        "The comparison workflow completed successfully and generated the final attack-level and overall performance reports.",
        encoding="utf-8",
    )
