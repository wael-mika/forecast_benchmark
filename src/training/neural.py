"""Two small classes shared by the neural-network code in advanced_neural.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class StationNormalizer:
    """Per-gauge mean and SD of ln(1 + Q) over the training split, and their inverse."""

    station_ids: list[str]
    station_to_index: dict[str, int]
    mean_by_station: np.ndarray
    std_by_station: np.ndarray

    def inverse_transform(self, values: np.ndarray, station_indices: np.ndarray) -> np.ndarray:
        means = self.mean_by_station[station_indices][:, None]
        stds = self.std_by_station[station_indices][:, None]
        restored = np.expm1((values * stds) + means)
        return np.clip(restored, a_min=0.0, a_max=None)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "unique_id": self.station_ids,
                "station_index": list(range(len(self.station_ids))),
                "log1p_mean": self.mean_by_station,
                "log1p_std": self.std_by_station,
            }
        )


@dataclass
class TrainedNeuralExperiment:
    """What train_advanced_neural_experiment returns: the model, its predictions and its scores."""

    model: Any
    model_name: str
    feature_frame: pd.DataFrame
    artifact_dir: Path
    training_summary: dict[str, Any]
    prediction_df: pd.DataFrame
    overall_metrics_df: pd.DataFrame
    per_station_metrics_df: pd.DataFrame
    loss_history_df: pd.DataFrame
    epoch_metrics_df: pd.DataFrame
