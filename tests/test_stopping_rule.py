"""Tests for the station-mean validation-loss stopping rule and the min_epochs floor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

torch = pytest.importorskip("torch")

from src.training.advanced_neural import _station_mean_loss, train_advanced_neural_experiment


def _build_two_station_frame(rows_per_station: int = 160) -> pd.DataFrame:
    """Two-station direct frame (h1-h3) whose stations differ ~100x in scale."""
    rng = np.random.default_rng(0)
    frames = []
    for station, scale in [("small_creek", 1.0), ("big_river", 100.0)]:
        t = np.arange(rows_per_station, dtype=float)
        base = scale * (1.0 + 0.4 * np.sin(2.0 * np.pi * t / 30.0)) + rng.normal(0.0, 0.02 * scale, rows_per_station)
        base = np.clip(base, 0.05 * scale, None)
        origins = pd.date_range("2020-01-01", periods=rows_per_station, freq="D")
        n_train = int(rows_per_station * 0.7)
        n_val = int(rows_per_station * 0.15)
        split = np.array(
            ["train"] * n_train + ["validation"] * n_val + ["test"] * (rows_per_station - n_train - n_val)
        )
        frame = {
            "unique_id": station,
            "ds": origins,
            "forecast_origin_ds": origins,
            "split": split,
            "current_y": base,
        }
        for k in range(1, 5):
            frame[f"lag_{k}"] = np.roll(base, k)
        for h in range(1, 4):
            frame[f"target_h{h}"] = np.roll(base, -h)
            frame[f"target_h{h}_ds"] = origins + pd.Timedelta(days=h)
        frames.append(pd.DataFrame(frame).iloc[4:-3])
    return pd.concat(frames, ignore_index=True)


def _config(artifact_dir: Path, **overrides) -> dict:
    config = {
        "model_name": "ann",
        "artifact_dir": str(artifact_dir),
        "device": "cpu",
        "seed": 42,
        "max_epochs": 6,
        "early_stopping_patience": 2,
        "warmup_epochs": 3,
        "batch_size": 64,
        "eval_batch_size": 128,
        "hidden_dim": 16,
        "num_blocks": 1,
        "loss_name": "trajectory",
        "trajectory_point_loss": "mse",
        "loss_horizon_weights": [1.0, 1.2, 1.45],
        "loss_diff_weight": 0.45,
        "loss_curvature_weight": 0.12,
        "checkpoint_interval": 0,
    }
    config.update(overrides)
    return config


def test_station_mean_loss_weights_stations_equally() -> None:
    loss = torch.nn.MSELoss()
    predictions = np.zeros((4, 3), dtype=np.float32)
    targets = np.array([[1, 1, 1], [3, 3, 3], [3, 3, 3], [3, 3, 3]], dtype=np.float32)
    stations = np.array([0, 1, 1, 1])
    # station 0: MSE 1; station 1: MSE 9 -> station mean 5 (sample mean would be 7)
    assert _station_mean_loss(loss, predictions, targets, stations, device="cpu") == pytest.approx(5.0)


def test_min_epochs_floor_and_station_loss_selection(tmp_path: Path) -> None:
    frame = _build_two_station_frame()
    run = train_advanced_neural_experiment(
        frame,
        _config(tmp_path / "run", early_stopping_metric="val_loss_station_mean", min_epochs=4),
    )
    summary = run.training_summary
    history = pd.read_csv(tmp_path / "run" / "stopping_history.csv")

    assert summary["early_stopping_metric"] == "val_loss_station_mean"
    assert summary["min_epochs"] == 4
    assert summary["best_epoch"] >= 4
    assert "git_commit" in summary and "git_dirty" in summary
    assert not history.loc[history["epoch"] < 4, "improved"].any()
    selectable = history[history["selectable"]]
    expected_best = int(selectable.loc[selectable["val_loss_station_mean"].idxmin(), "epoch"])
    assert summary["best_epoch"] == expected_best
    # Patience counts from the floor: the run cannot stop before min_epochs + patience - 1.
    assert history["epoch"].max() >= 4 + 2 - 1
    json.dumps(summary)


def test_min_epochs_above_max_epochs_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_epochs"):
        train_advanced_neural_experiment(
            _build_two_station_frame(),
            _config(tmp_path / "run", early_stopping_metric="val_loss_station_mean", min_epochs=10),
        )


def test_unknown_stopping_metric_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="early_stopping_metric"):
        train_advanced_neural_experiment(_build_two_station_frame(), _config(tmp_path / "run", early_stopping_metric="mae"))
