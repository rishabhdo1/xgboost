"""Model training and model persistence utilities."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import joblib
from xgboost import XGBClassifier

from .config import ModelConfig


def train_xgboost(
    X_train,
    y_train,
    model_config: ModelConfig,
    num_classes: int,
) -> Dict[str, object]:
    """Train XGBoost classifier and capture training duration."""
    if num_classes <= 2:
        objective = "binary:logistic"
    else:
        objective = "multi:softprob"

    model = XGBClassifier(
        n_estimators=model_config.n_estimators,
        learning_rate=model_config.learning_rate,
        max_depth=model_config.max_depth,
        subsample=model_config.subsample,
        colsample_bytree=model_config.colsample_bytree,
        random_state=model_config.random_state,
        objective=objective,
        eval_metric=model_config.eval_metric,
        n_jobs=model_config.n_jobs,
    )

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start_time

    return {
        "model": model,
        "training_time": train_time,
    }


def save_model_bundle(
    out_path: Path,
    model: XGBClassifier,
    preprocessor,
    label_encoder,
    metadata: Dict[str, object],
) -> None:
    """Save model and preprocessing bundle for reproducible inference."""
    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "metadata": metadata,
    }
    joblib.dump(bundle, out_path)
