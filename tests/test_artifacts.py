from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.advanced_neural import _compute_epoch_metric_bundle
from src.training.train import prepare_inference_frame


def test_prepare_inference_frame_rebuilds_station_id_feature() -> None:
    feature_df = pd.DataFrame(
        {
            "unique_id": ["station_a", "station_b"],
            "target": [1.0, 2.0],
        }
    )

    model_frame = prepare_inference_frame(feature_df, ["target", "station_id_feature"])

    assert "station_id_feature" in model_frame.columns
    assert str(model_frame["station_id_feature"].dtype) == "category"
    assert model_frame["station_id_feature"].astype(str).tolist() == ["station_a", "station_b"]


def test_compute_epoch_metric_bundle_includes_mase_and_rmsse() -> None:
    y_true = np.array([10.0, 20.0, 30.0], dtype=float)
    y_pred = np.array([12.0, 17.0, 33.0], dtype=float)

    metrics = _compute_epoch_metric_bundle(
        y_true,
        y_pred,
        mase_denominator=np.array([2.0, 2.0, 2.0], dtype=float),
        rmsse_denominator=np.array([4.0, 4.0, 4.0], dtype=float),
    )

    assert metrics["mase"] == pytest.approx((1.0 + 1.5 + 1.5) / 3.0)
    assert metrics["rmsse"] == pytest.approx(np.sqrt((1.0 + 2.25 + 2.25) / 3.0))


