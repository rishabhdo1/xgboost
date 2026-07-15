"""Dataset loading and summary utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import COMMON_TARGET_CANDIDATES


NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]


def _safe_read_csv(file_path: Path, header: Optional[int] = "infer") -> pd.DataFrame:
    """Read CSV/TXT robustly with fallback separators."""
    try:
        return pd.read_csv(file_path, header=header, low_memory=False)
    except Exception:
        try:
            return pd.read_csv(
                file_path,
                header=header,
                sep=",",
                low_memory=False,
                encoding="latin1",
                on_bad_lines="skip",
            )
        except Exception:
            return pd.read_csv(
                file_path,
                header=header,
                sep="\\s+",
                low_memory=False,
                encoding="latin1",
                on_bad_lines="skip",
            )


def _read_and_concat(files: List[Path], header: Optional[int] = "infer") -> pd.DataFrame:
    """Read multiple files and concatenate into one dataframe."""
    frames = [_safe_read_csv(file_path, header=header) for file_path in files]
    return pd.concat(frames, ignore_index=True)


def _find_target_column(df: pd.DataFrame, preferred: Optional[str] = None) -> str:
    """Infer target column by preferred value or common names."""
    if preferred and preferred in df.columns:
        return preferred
    for candidate in COMMON_TARGET_CANDIDATES:
        if candidate in df.columns:
            return candidate
    return df.columns[-1]


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to avoid schema drift from spaces/casing artifacts."""
    normalized = df.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]
    return normalized


def _normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim string values across object columns."""
    normalized = df.copy()
    object_columns = normalized.select_dtypes(
        include=["object"]).columns.tolist()
    for column in object_columns:
        normalized[column] = normalized[column].astype(str).str.strip()
    return normalized


def _apply_unsw_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Apply UNSW-NB15 schema rules with canonical attack category target."""
    working_df = _normalize_column_names(df)

    lowered_map = {column.lower(): column for column in working_df.columns}
    if "attack_cat" not in working_df.columns:
        for key in ["attack_cat", "attack category", "attackcategory", "attack"]:
            if key in lowered_map:
                working_df = working_df.rename(
                    columns={lowered_map[key]: "attack_cat"})
                break

    if "label" not in working_df.columns:
        if "binary_label" in lowered_map:
            working_df = working_df.rename(
                columns={lowered_map["binary_label"]: "label"})

    if "attack_cat" in working_df.columns:
        working_df["attack_cat"] = (
            working_df["attack_cat"].astype(str).str.strip().replace(
                {"": "Normal", "nan": "Normal"})
        )

        if "label" in working_df.columns:
            # Prevent binary-label leakage when multi-class attack categories are used as target.
            working_df = working_df.drop(columns=["label"])

    return _normalize_text_columns(working_df)


def _apply_cicids_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Apply CICIDS2017 schema normalization."""
    working_df = _normalize_column_names(df)

    # CICIDS often includes infinite values in numeric flow features.
    numeric_columns = working_df.select_dtypes(
        include=[np.number]).columns.tolist()
    if numeric_columns:
        numeric_df = working_df[numeric_columns]
        working_df[numeric_columns] = numeric_df.mask(
            np.isinf(numeric_df), np.nan)

    if "Label" not in working_df.columns:
        lowered_map = {column.lower(): column for column in working_df.columns}
        for key in ["label", "class", "target"]:
            if key in lowered_map:
                working_df = working_df.rename(
                    columns={lowered_map[key]: "Label"})
                break

    return _normalize_text_columns(working_df)


def load_nsl_kdd(dataset_dir: Path) -> pd.DataFrame:
    """Load NSL-KDD dataset from one or more files."""
    files = sorted(dataset_dir.glob("*"))
    if not files:
        raise FileNotFoundError(f"No files found in {dataset_dir}")

    train_files = [path for path in files if "kddtrain" in path.name.lower()]
    test_files = [path for path in files if "kddtest" in path.name.lower()]
    candidate_files = train_files + test_files

    if not candidate_files:
        candidate_files = [
            path
            for path in files
            if path.suffix.lower() in {".csv", ".txt", ".data", ".arff", "."}
            or "kdd" in path.name.lower()
        ]

    if not candidate_files:
        candidate_files = [path for path in files if path.is_file()]

    df = _read_and_concat(candidate_files, header=None)

    if df.shape[1] == len(NSL_KDD_COLUMNS):
        df.columns = NSL_KDD_COLUMNS
    elif df.shape[1] == len(NSL_KDD_COLUMNS) - 1:
        df.columns = NSL_KDD_COLUMNS[:-1]

    target = _find_target_column(df, preferred="label")
    df[target] = df[target].astype(str).str.replace(
        ".", "", regex=False).str.strip()
    return _normalize_text_columns(_normalize_column_names(df))


def load_unsw_nb15(dataset_dir: Path) -> pd.DataFrame:
    """Load UNSW-NB15 dataset from CSV files."""
    files = sorted(dataset_dir.glob("*.csv"))
    if not files:
        files = sorted(
            [path for path in dataset_dir.glob("*") if path.is_file()])
    if not files:
        raise FileNotFoundError(f"No files found in {dataset_dir}")

    df = _read_and_concat(files, header="infer")
    return _apply_unsw_schema(df)


def load_cicids2017(dataset_dir: Path) -> pd.DataFrame:
    """Load CICIDS2017 dataset from CSV files."""
    files = discover_cicids2017_files(dataset_dir)
    if not files:
        raise FileNotFoundError(f"No files found in {dataset_dir}")

    df = _read_and_concat(files, header="infer")
    return _apply_cicids_schema(df)


def discover_cicids2017_files(dataset_dir: Path) -> List[Path]:
    """Discover CICIDS2017 CSV files in a dataset directory."""
    files = sorted(dataset_dir.glob("*.csv"))
    if files:
        return files

    return sorted(
        [
            path
            for path in dataset_dir.glob("*")
            if path.is_file() and path.suffix.lower() in {".csv", ".txt"}
        ]
    )


def load_cicids2017_file(file_path: Path) -> pd.DataFrame:
    """Load and normalize a single CICIDS2017 file."""
    df = _safe_read_csv(file_path, header="infer")
    return _apply_cicids_schema(df)


def load_dataset(dataset_name: str, dataset_dir: Path) -> pd.DataFrame:
    """Route dataset loading based on configured dataset name."""
    loader_map = {
        "NSL_KDD": load_nsl_kdd,
        "UNSW_NB15": load_unsw_nb15,
        "CICIDS2017": load_cicids2017,
    }
    if dataset_name not in loader_map:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return loader_map[dataset_name](dataset_dir)


def summarize_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    target_column: Optional[str] = None,
) -> Dict[str, object]:
    """Generate dataset summary information for reporting and logging."""
    target = _find_target_column(df, preferred=target_column)
    class_counts = df[target].value_counts(dropna=False)

    summary = {
        "dataset_name": dataset_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "num_features": int(df.shape[1] - 1),
        "feature_names": [column for column in df.columns if column != target],
        "target_column": target,
        "num_classes": int(df[target].nunique(dropna=False)),
        "attack_categories": class_counts.index.astype(str).tolist(),
        "class_distribution": class_counts.to_dict(),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "categorical_features": df.select_dtypes(include=["object", "category"]).columns.tolist(),
        "numerical_features": df.select_dtypes(exclude=["object", "category"]).columns.tolist(),
    }
    return summary
