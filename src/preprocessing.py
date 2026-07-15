"""Data preprocessing utilities for tabular intrusion detection datasets."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


def _build_one_hot_encoder() -> OneHotEncoder:
    """Build a compatible one-hot encoder across sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def preprocess_dataset(
    df: pd.DataFrame,
    target_column: str,
    test_size: float,
    random_state: int,
) -> Dict[str, object]:
    """Clean and encode a dataset, then split into train and test sets."""
    working_df = df.copy()

    duplicates_before = int(working_df.duplicated().sum())
    if duplicates_before > 0:
        working_df = working_df.drop_duplicates().reset_index(drop=True)

    if target_column not in working_df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in dataframe")

    feature_df = working_df.drop(columns=[target_column])
    target_series = working_df[target_column].astype(str).str.strip()

    categorical_columns: List[str] = (
        feature_df.select_dtypes(
            include=["object", "category"]).columns.tolist()
    )
    numerical_columns: List[str] = (
        feature_df.select_dtypes(
            exclude=["object", "category"]).columns.tolist()
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _build_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(target_series)

    stratify_values = y_encoded if len(np.unique(y_encoded)) > 1 else None

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        feature_df,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out().tolist()

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "categorical_columns": categorical_columns,
        "numerical_columns": numerical_columns,
        "duplicates_removed": duplicates_before,
    }
