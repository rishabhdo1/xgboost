"""Project configuration for XGBoost performance analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class ModelConfig:
    """Hyperparameters for the XGBoost model."""

    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42
    objective: str = "multi:softprob"
    eval_metric: str = "mlogloss"
    n_jobs: int = -1


@dataclass
class ProjectConfig:
    """Global configuration for project paths and execution settings."""

    project_root: Path
    datasets_to_run: List[str] = field(
        default_factory=lambda: ["NSL_KDD", "UNSW_NB15", "CICIDS2017"]
    )
    target_column_map: Dict[str, str] = field(
        default_factory=lambda: {
            "NSL_KDD": "label",
            "UNSW_NB15": "attack_cat",
            "CICIDS2017": "Label",
        }
    )
    test_size: float = 0.2
    random_state: int = 42

    @property
    def datasets_dir(self) -> Path:
        return self.project_root / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def results_dir(self) -> Path:
        return self.project_root / "results"

    @property
    def graphs_dir(self) -> Path:
        return self.project_root / "graphs"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"


COMMON_TARGET_CANDIDATES = [
    "label",
    "Label",
    "class",
    "Class",
    "attack_cat",
    "attack",
    "target",
    "Target",
]
