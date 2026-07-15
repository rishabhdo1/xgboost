"""Utility helpers for file IO, reporting, and reproducibility."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


def ensure_directories(*paths: Path) -> None:
    """Create directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def to_serializable(value: Any) -> Any:
    """Convert values to JSON serializable format."""
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (np.ndarray, list, tuple)):
        return list(value)
    return value


def save_dict_as_json(data: Dict[str, Any], out_path: Path) -> None:
    """Save dictionary to a JSON file."""
    safe_data = {k: to_serializable(v) for k, v in data.items()}
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(safe_data, file, indent=2)


def save_dataframe(df: pd.DataFrame, out_path: Path) -> None:
    """Save dataframe as CSV without index."""
    df.to_csv(out_path, index=False)


def print_section(title: str) -> None:
    """Print a console section heading."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
