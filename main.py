"""Run end-to-end XGBoost performance analysis across IDS datasets."""

from __future__ import annotations

import re
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.compare import (
    build_cicids_overall,
    build_final_attack_comparison,
    build_overall_comparison,
    save_and_plot_comparison,
    save_cicids_outputs,
    save_final_research_outputs,
)
from src.config import ModelConfig, ProjectConfig
from src.data_loader import (
    discover_cicids2017_files,
    load_cicids2017_file,
    load_dataset,
    summarize_dataset,
)
from src.evaluator import evaluate_model, metrics_to_dataframe
from src.preprocessing import preprocess_dataset
from src.trainer import save_model_bundle, train_xgboost
from src.utils import ensure_directories, print_section, save_dataframe, save_dict_as_json
from src.visualizer import (
    plot_attack_metric,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_named_value_bars,
)


def _result_name(dataset_name: str) -> str:
    name_map = {
        "NSL_KDD": "NSL",
        "UNSW_NB15": "UNSW",
        "CICIDS2017": "CICIDS",
    }
    return name_map.get(dataset_name, dataset_name)


def _safe_stem(name: str) -> str:
    """Create a filesystem-safe stem from a filename."""
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem)
    return stem.strip("_")


def _save_dataset_summary(summary: Dict[str, object], reports_dir: Path, dataset_name: str) -> None:
    summary_path = reports_dir / f"{dataset_name}_summary.json"
    save_dict_as_json(summary, summary_path)


def _print_summary(summary: Dict[str, object], header_name: str) -> None:
    print_section(f"Dataset Summary - {header_name}")
    print(f"Rows: {summary['rows']}")
    print(f"Columns: {summary['columns']}")
    print(f"Features: {summary['num_features']}")
    print(f"Target Column: {summary['target_column']}")
    print(f"Classes: {summary['num_classes']}")
    print(f"Missing Values: {summary['missing_values']}")
    print(f"Duplicate Rows: {summary['duplicate_rows']}")
    print("Attack Categories:")
    for attack in summary["attack_categories"]:
        print(f"  - {attack}")
    print("Class Distribution:")
    for cls_name, cls_count in summary["class_distribution"].items():
        print(f"  - {cls_name}: {cls_count}")


def _build_attack_metrics_with_globals(
    dataset_label: str,
    attack_df: pd.DataFrame,
    accuracy: float,
    training_time: float,
    prediction_time: float,
    filename: str | None = None,
) -> pd.DataFrame:
    """Add global scalar metrics to per-attack rows."""
    enriched = attack_df.copy()
    enriched = enriched.rename(columns={"F1": "F1 Score"})
    enriched["Dataset"] = dataset_label
    if filename is not None:
        enriched["Filename"] = filename
    enriched["Accuracy"] = accuracy
    enriched["Training Time"] = training_time
    enriched["Prediction Time"] = prediction_time
    return enriched


def _process_standard_dataset(
    dataset_name: str,
    project_config: ProjectConfig,
    model_config: ModelConfig,
) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, object]]:
    """Process NSL-KDD or UNSW-NB15 dataset end-to-end."""
    dataset_dir = project_config.datasets_dir / dataset_name
    result_stub = _result_name(dataset_name)

    raw_df = load_dataset(dataset_name, dataset_dir)
    target_col = project_config.target_column_map.get(dataset_name)
    summary = summarize_dataset(
        raw_df, dataset_name=dataset_name, target_column=target_col)
    _print_summary(summary, dataset_name)
    _save_dataset_summary(summary, project_config.reports_dir, dataset_name)

    plot_class_distribution(
        raw_df[summary["target_column"]],
        dataset_name,
        project_config.graphs_dir / f"{result_stub}_class_distribution.png",
    )

    processed = preprocess_dataset(
        raw_df,
        target_column=summary["target_column"],
        test_size=project_config.test_size,
        random_state=project_config.random_state,
    )

    train_output = train_xgboost(
        processed["X_train"],
        processed["y_train"],
        model_config=model_config,
        num_classes=len(processed["label_encoder"].classes_),
    )

    class_names = processed["label_encoder"].classes_.astype(str).tolist()
    eval_output = evaluate_model(
        train_output["model"],
        processed["X_test"],
        processed["y_test"],
        class_names=class_names,
    )

    metrics = eval_output["metrics"]
    metrics["training_time"] = float(train_output["training_time"])

    metric_df = metrics_to_dataframe(result_stub, metrics)
    save_dataframe(metric_df, project_config.results_dir /
                   f"{result_stub}_metrics.csv")

    attack_df = _build_attack_metrics_with_globals(
        dataset_label=result_stub,
        attack_df=eval_output["attack_metrics_df"],
        accuracy=metrics["accuracy"],
        training_time=metrics["training_time"],
        prediction_time=metrics["prediction_time"],
    )

    if result_stub == "NSL":
        attack_path = project_config.results_dir / "NSL_attack_metrics.csv"
    else:
        attack_path = project_config.results_dir / "UNSW_attack_metrics.csv"
    save_dataframe(attack_df, attack_path)

    save_model_bundle(
        out_path=project_config.models_dir /
        f"{result_stub}_xgboost_model.joblib",
        model=train_output["model"],
        preprocessor=processed["preprocessor"],
        label_encoder=processed["label_encoder"],
        metadata={
            "dataset": dataset_name,
            "target_column": summary["target_column"],
            "categorical_columns": processed["categorical_columns"],
            "numerical_columns": processed["numerical_columns"],
        },
    )

    plot_feature_importance(
        processed["feature_names"],
        train_output["model"].feature_importances_,
        dataset_name,
        project_config.graphs_dir / f"{result_stub}_feature_importance.png",
    )
    plot_confusion_matrix(
        eval_output["confusion_matrix"],
        class_names,
        dataset_name,
        project_config.graphs_dir / f"{result_stub}_confusion_matrix.png",
    )

    plot_attack_metric(
        attack_df,
        metric_col="Precision",
        dataset_name=dataset_name,
        out_path=project_config.graphs_dir /
        f"{result_stub}_precision_attack.png",
    )
    plot_attack_metric(
        attack_df,
        metric_col="Recall",
        dataset_name=dataset_name,
        out_path=project_config.graphs_dir /
        f"{result_stub}_recall_attack.png",
    )
    plot_attack_metric(
        attack_df,
        metric_col="F1 Score",
        dataset_name=dataset_name,
        out_path=project_config.graphs_dir / f"{result_stub}_f1_attack.png",
    )

    record = {"Dataset": result_stub}
    record.update(metrics)

    top_feature_idx = int(train_output["model"].feature_importances_.argmax())
    feature_summary = {
        "Dataset": result_stub,
        "TopFeature": processed["feature_names"][top_feature_idx],
        "TopFeatureImportance": float(train_output["model"].feature_importances_[top_feature_idx]),
    }

    return record, attack_df, feature_summary


def _process_cicids_files(
    project_config: ProjectConfig,
    model_config: ModelConfig,
) -> Tuple[Dict[str, float], List[pd.DataFrame], List[Dict[str, object]], List[Dict[str, object]]]:
    """Process each CICIDS2017 file independently and save per-file artifacts."""
    cicids_dir = project_config.datasets_dir / "CICIDS2017"
    cicids_files = discover_cicids2017_files(cicids_dir)
    if not cicids_files:
        raise FileNotFoundError(f"No CICIDS files found in {cicids_dir}")

    cicids_results_dir = project_config.results_dir / "CICIDS2017"
    cicids_graphs_dir = project_config.graphs_dir / "CICIDS2017"
    cicids_models_dir = project_config.models_dir / "CICIDS2017"
    ensure_directories(cicids_results_dir,
                       cicids_graphs_dir, cicids_models_dir)

    attack_frames: List[pd.DataFrame] = []
    file_records: List[Dict[str, object]] = []
    feature_rows: List[Dict[str, object]] = []

    scalar_rows: List[Dict[str, float]] = []

    for cicids_file in cicids_files:
        file_key = _safe_stem(cicids_file.name)
        print_section(f"Processing CICIDS2017 File - {cicids_file.name}")

        raw_df = load_cicids2017_file(cicids_file)
        summary = summarize_dataset(
            raw_df,
            dataset_name="CICIDS2017",
            target_column=project_config.target_column_map.get("CICIDS2017"),
        )
        _print_summary(summary, f"CICIDS2017::{cicids_file.name}")

        plot_class_distribution(
            raw_df[summary["target_column"]],
            f"CICIDS2017::{cicids_file.name}",
            cicids_graphs_dir / f"{file_key}_class_distribution.png",
        )

        processed = preprocess_dataset(
            raw_df,
            target_column=summary["target_column"],
            test_size=project_config.test_size,
            random_state=project_config.random_state,
        )

        train_output = train_xgboost(
            processed["X_train"],
            processed["y_train"],
            model_config=model_config,
            num_classes=len(processed["label_encoder"].classes_),
        )

        class_names = processed["label_encoder"].classes_.astype(str).tolist()
        eval_output = evaluate_model(
            train_output["model"],
            processed["X_test"],
            processed["y_test"],
            class_names=class_names,
        )

        metrics = eval_output["metrics"]
        metrics["training_time"] = float(train_output["training_time"])

        attack_df = _build_attack_metrics_with_globals(
            dataset_label="CICIDS",
            attack_df=eval_output["attack_metrics_df"],
            accuracy=metrics["accuracy"],
            training_time=metrics["training_time"],
            prediction_time=metrics["prediction_time"],
            filename=file_key,
        )

        save_dataframe(attack_df, cicids_results_dir /
                       f"{file_key}_metrics.csv")

        scalar_df = metrics_to_dataframe(file_key, metrics)
        save_dataframe(scalar_df, cicids_results_dir /
                       f"{file_key}_scalar_metrics.csv")

        save_model_bundle(
            out_path=cicids_models_dir / f"{file_key}_xgboost_model.joblib",
            model=train_output["model"],
            preprocessor=processed["preprocessor"],
            label_encoder=processed["label_encoder"],
            metadata={
                "dataset": "CICIDS2017",
                "source_file": cicids_file.name,
                "target_column": summary["target_column"],
                "categorical_columns": processed["categorical_columns"],
                "numerical_columns": processed["numerical_columns"],
            },
        )

        plot_feature_importance(
            processed["feature_names"],
            train_output["model"].feature_importances_,
            f"CICIDS2017::{cicids_file.name}",
            cicids_graphs_dir / f"{file_key}_feature_importance.png",
        )
        plot_confusion_matrix(
            eval_output["confusion_matrix"],
            class_names,
            f"CICIDS2017::{cicids_file.name}",
            cicids_graphs_dir / f"{file_key}_confusion_matrix.png",
        )

        plot_attack_metric(
            attack_df,
            metric_col="Precision",
            dataset_name=f"CICIDS2017::{cicids_file.name}",
            out_path=cicids_graphs_dir / f"{file_key}_precision_attack.png",
        )
        plot_attack_metric(
            attack_df,
            metric_col="Recall",
            dataset_name=f"CICIDS2017::{cicids_file.name}",
            out_path=cicids_graphs_dir / f"{file_key}_recall_attack.png",
        )
        plot_attack_metric(
            attack_df,
            metric_col="F1 Score",
            dataset_name=f"CICIDS2017::{cicids_file.name}",
            out_path=cicids_graphs_dir / f"{file_key}_f1_attack.png",
        )

        plot_named_value_bars(
            labels=[file_key],
            values=[metrics["training_time"]],
            title=f"Training Time - {file_key}",
            ylabel="Training Time (s)",
            out_path=cicids_graphs_dir / f"{file_key}_training_time.png",
            color="#9467bd",
        )
        plot_named_value_bars(
            labels=[file_key],
            values=[metrics["prediction_time"]],
            title=f"Prediction Time - {file_key}",
            ylabel="Prediction Time (s)",
            out_path=cicids_graphs_dir / f"{file_key}_prediction_time.png",
            color="#8c564b",
        )

        top_feature_idx = int(
            train_output["model"].feature_importances_.argmax())
        feature_rows.append(
            {
                "Dataset": "CICIDS",
                "TopFeature": processed["feature_names"][top_feature_idx],
                "TopFeatureImportance": float(train_output["model"].feature_importances_[top_feature_idx]),
            }
        )

        file_records.append(
            {
                "filename": file_key,
                "attack_df": attack_df[["Attack", "Precision", "Recall", "F1 Score", "Support"]]
                .rename(columns={"F1 Score": "F1"}),
                "accuracy": metrics["accuracy"],
                "training_time": metrics["training_time"],
                "prediction_time": metrics["prediction_time"],
            }
        )

        attack_frames.append(attack_df)
        scalar_row = {"Dataset": file_key}
        scalar_row.update(metrics)
        scalar_rows.append(scalar_row)

    scalar_df = build_overall_comparison(scalar_rows)
    cicids_record = {
        "Dataset": "CICIDS",
        "accuracy": float(scalar_df["Accuracy"].mean()),
        "precision": float(scalar_df["Precision"].mean()),
        "recall": float(scalar_df["Recall"].mean()),
        "f1_score": float(scalar_df["F1"].mean()),
        "balanced_accuracy": float(scalar_df["Balanced_Accuracy"].mean()),
        "macro_f1": float(scalar_df["Macro_F1"].mean()),
        "weighted_f1": float(scalar_df["Weighted_F1"].mean()),
        "training_time": float(scalar_df["Training_Time"].mean()),
        "prediction_time": float(scalar_df["Prediction_Time"].mean()),
    }

    return cicids_record, attack_frames, file_records, feature_rows


def run() -> None:
    project_root = Path(__file__).resolve().parent
    project_config = ProjectConfig(project_root=project_root)
    model_config = ModelConfig()

    ensure_directories(
        project_config.models_dir,
        project_config.results_dir,
        project_config.graphs_dir,
        project_config.reports_dir,
    )

    comparison_records: List[Dict[str, float]] = []
    attack_frames_for_final: List[pd.DataFrame] = []
    feature_summary_rows: List[Dict[str, object]] = []

    # Keep NSL-KDD and UNSW-NB15 pipelines unchanged except for requested output naming.
    for dataset_name in ["NSL_KDD", "UNSW_NB15"]:
        print_section(f"Processing {dataset_name}")
        try:
            record, attack_df, feature_summary = _process_standard_dataset(
                dataset_name=dataset_name,
                project_config=project_config,
                model_config=model_config,
            )
            comparison_records.append(record)
            attack_frames_for_final.append(attack_df)
            feature_summary_rows.append(feature_summary)
            print(f"Completed dataset: {dataset_name}")
        except Exception as exc:
            print(f"Skipping dataset {dataset_name}: {exc}")
            traceback.print_exc()

    # New CICIDS2017 per-file pipeline.
    try:
        cicids_record, cicids_attack_frames, cicids_file_records, cicids_feature_rows = _process_cicids_files(
            project_config=project_config,
            model_config=model_config,
        )
        comparison_records.append(cicids_record)
        attack_frames_for_final.extend(cicids_attack_frames)
        feature_summary_rows.extend(cicids_feature_rows)

        cicids_overall_df = build_cicids_overall(cicids_file_records)
        save_cicids_outputs(
            cicids_overall_df,
            results_dir=project_config.results_dir,
            graphs_dir=project_config.graphs_dir / "CICIDS2017",
        )
        print("Completed dataset: CICIDS2017")
    except Exception as exc:
        print(f"Skipping dataset CICIDS2017: {exc}")
        traceback.print_exc()

    overall_df = build_overall_comparison(comparison_records)
    save_and_plot_comparison(
        overall_df,
        results_dir=project_config.results_dir,
        graphs_dir=project_config.graphs_dir,
    )

    final_attack_df = build_final_attack_comparison(attack_frames_for_final)
    final_attack_df = final_attack_df[
        [
            "Dataset",
            "Attack",
            "Precision",
            "Recall",
            "F1 Score",
            "Support",
            "Accuracy",
            "Training Time",
            "Prediction Time",
        ]
    ]

    feature_summary_df = pd.DataFrame(feature_summary_rows)
    if not feature_summary_df.empty:
        feature_summary_df = (
            feature_summary_df.groupby("Dataset", as_index=False)
            .agg({"TopFeatureImportance": "mean", "TopFeature": "first"})
        )

    save_final_research_outputs(
        final_attack_df=final_attack_df,
        overall_df=overall_df,
        results_dir=project_config.results_dir,
        graphs_dir=project_config.graphs_dir,
        reports_dir=project_config.reports_dir,
        feature_summary_df=feature_summary_df,
    )

    print_section("Execution Complete")
    if overall_df.empty:
        print("No datasets were processed successfully. Add dataset files and re-run.")
    else:
        print(overall_df)


if __name__ == "__main__":
    run()
