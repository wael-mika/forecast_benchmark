"""Test-period forecasts in one long format.

Every loader returns one row per gauge, issue day and lead time with the columns
unique_id, forecast_origin_ds, horizon, y_true (observed Q at the target day), y_pred (forecast)
and current_y (Q on the issue day, i.e. the persistence forecast), all in m3/s.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from paper import common as C

COLUMNS = ["unique_id", "forecast_origin_ds", "horizon", "y_true", "y_pred", "current_y"]

# Experiments of Figure 4 (their training code follows in a later release; see README).
# Path below common.EXPERIMENTS; {gauge} marks one model per gauge (the 15 main gauges).
EXPERIMENTS = {
    "ann_netlog": "ann_netlog/s{seed}/predictions.parquet",                   # network gauges on log scale
    "ann_finetuned": "ann_finetuned/{gauge}_s{seed}/test_predictions.parquet",  # shared ANN fine-tuned per gauge
    "ann_per_gauge": "ann_per_gauge/{gauge}_s{seed}/predictions.parquet",
    "lstm_per_gauge": "lstm_per_gauge/{gauge}_s{seed}/predictions.parquet",
    "ann_scaled_shared": "ann_scaled_shared/s{seed}/predictions.parquet",     # scaled inputs, simpler loss
    "lstm_scaled_shared": "lstm_scaled_shared/s{seed}/predictions.parquet",
    "ann_scaled_per_gauge": "ann_scaled_per_gauge/{gauge}_s{seed}/predictions.parquet",
    "lstm_scaled_per_gauge": "lstm_scaled_per_gauge/{gauge}_s{seed}/predictions.parquet",
}


@lru_cache(maxsize=1)
def issue_day_flow() -> pd.DataFrame:
    """Q on the issue day, from the Stage 2 feature frame (identical in the three frames)."""
    f = pd.read_parquet(C.FRAMES[2], columns=["unique_id", "forecast_origin_ds", "current_y"])
    return f.astype({"unique_id": str}).assign(forecast_origin_ds=pd.to_datetime(f.forecast_origin_ds))


def read_test(path: Path, gauges: list[str] | None = None) -> pd.DataFrame:
    """Test rows of a predictions file, with current_y added when the file lacks it."""
    p = pd.read_parquet(path)
    if "split" in p:
        p = p[p.split == "test"]
    p = p.astype({"unique_id": str}).assign(forecast_origin_ds=pd.to_datetime(p.forecast_origin_ds))
    if gauges is not None:
        p = p[p.unique_id.isin(gauges)]
    if "current_y" not in p:
        p = p.merge(issue_day_flow(), on=["unique_id", "forecast_origin_ds"], how="left", validate="many_to_one")
    p = p.dropna(subset=["y_true"])[COLUMNS].astype({"y_true": float, "y_pred": float, "current_y": float})
    assert p.current_y.notna().all(), path
    return p.reset_index(drop=True)


def published(model: str, stage: int, seed: int) -> pd.DataFrame:
    return read_test(C.run_dir(model, stage, seed) / "predictions.parquet")


def reference(name: str, seed: int | None = None) -> pd.DataFrame:
    """persistence, ridge_ar (Stage 1), ridge_arx (Stage 2) or xgbq (Stage 2, per seed); see references.py."""
    if name == "persistence":
        return reference("ridge_arx").assign(y_pred=lambda d: d.current_y)
    folder = f"xgbq/s{seed}" if name == "xgbq" else name
    return read_test(C.REFERENCES / folder / "test_predictions.parquet")


def experiment(name: str, seed: int) -> pd.DataFrame:
    pattern = EXPERIMENTS[name]
    if "{gauge}" not in pattern:
        return read_test(C.EXPERIMENTS / pattern.format(seed=seed), C.main_gauges())
    parts = [read_test(C.EXPERIMENTS / pattern.format(gauge=g, seed=seed), [g]) for g in C.main_gauges()]
    return pd.concat(parts, ignore_index=True)


def all_forecasts(stages=(1, 2, 3), experiments: bool = True) -> pd.DataFrame:
    """Every forecast used in the paper, with columns arm (model@stage), seed and COLUMNS.
    Reference models without seeds (persistence, ridge) have seed 0."""
    parts = []
    for stage in stages:
        for m in C.MODELS:
            parts += [published(m, stage, s).assign(arm=f"{m}@{stage}", seed=s) for s in C.SEEDS]
    parts += [reference("persistence").assign(arm="persistence", seed=0),
              reference("ridge_ar").assign(arm="ridge_ar@1", seed=0),
              reference("ridge_arx").assign(arm="ridge_arx@2", seed=0)]
    parts += [reference("xgbq", s).assign(arm="xgbq@2", seed=s) for s in C.SEEDS]
    if experiments:
        parts += [experiment(e, s).assign(arm=e, seed=s) for e in EXPERIMENTS for s in C.SEEDS]
    p = pd.concat(parts, ignore_index=True)
    return p.astype({"arm": "category", "unique_id": "category"})
