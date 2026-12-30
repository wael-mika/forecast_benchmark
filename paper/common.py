"""Paths, gauges, models and labels shared by the paper scripts."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
RUNS = REPO / "runs"
REFERENCES = Path(os.environ.get("FB_REFERENCES", RUNS / "references"))    # written by references.py
EXPERIMENTS = Path(os.environ.get("FB_EXPERIMENTS", RUNS / "experiments"))  # see README, "Experiments"
RESULTS = REPO / "paper" / "results"
OUTPUT = REPO / "paper" / "output"

DISCHARGE = DATA / "processed" / "discharge_daily.parquet"
SPLITS = DATA / "processed" / "features" / "split_boundaries.csv"
BASINS = DATA / "raw" / "Data_slovakia" / "stationbasins.geojson"
NATURAL_EARTH = DATA / "natural_earth"
FRAMES = {stage: DATA / "processed" / "features" / f"{name}_w14_h3.parquet"
          for stage, name in ((1, "context"), (2, "weather"), (3, "hydro"))}
STAGE_KEY = {1: "context", 2: "weather", 3: "hydro_weather"}  # run folder names

SEEDS = (42, 43, 44)
LEADS = (1, 2, 3)

# Order of Tables 3 and 4: Stage 2 error reduction one day ahead, best first; xLSTM last.
MODELS = ["xgboost_scaled", "lstm", "nhits", "ann", "patchtst", "bilstm", "tft", "mamba", "xlstm"]
MODELS_8 = MODELS[:-1]  # "the eight models that learned": xLSTM did not learn under the common settings
LABEL = {"xgboost_scaled": "XGBoost", "lstm": "LSTM", "nhits": "N-HiTS", "ann": "ANN", "patchtst": "PatchTST",
         "bilstm": "BiLSTM", "tft": "TFT", "mamba": "Mamba", "xlstm": "xLSTM", "persistence": "Persistence",
         "ridge_ar": "Linear, discharge only", "ridge_arx": "Linear, discharge and weather", "xgbq": "XGB-Q"}

# Five gauges whose records end in 2008 or earlier: shown in Table 1 and Figure 2, left out of the main evaluation.
EARLY_GAUGES = ["6144490", "6144400", "6142600", "6142500", "6142650"]
POPRAD = "6158100"  # constant Stage 3 soil inputs: left out of every Stage 3 comparison


def run_dir(model: str, stage: int, seed: int) -> Path:
    """Folder of a published run (configs/paper/<suite>/<model>_<stage>_w14.json)."""
    if seed == 42:
        suite = "final_w14_vl_x10k" if model == "xgboost_scaled" else "final_w14_vl"
    else:
        suite = f"final_w14_vl_s{seed}"
    return RUNS / suite / f"{model}_{STAGE_KEY[stage]}_w14"


def gauges() -> pd.DataFrame:
    """The 20 gauges of Table 1 (results/gauges.csv, written by gauges.py), indexed by GRDC number."""
    return pd.read_csv(RESULTS / "gauges.csv", dtype={"grdc_id": str}).set_index("grdc_id")


def main_gauges() -> list[str]:
    """The 15 gauges of the main evaluation, in the order of Table 1."""
    return [g for g in gauges().index if g not in EARLY_GAUGES]


def fmt_range(values: pd.Series, digits: int = 1) -> str:
    """Seed mean [min, max], as reported in the paper."""
    r = [round(float(v), digits) + 0.0 for v in (values.mean(), values.min(), values.max())]  # +0.0 drops -0.0
    return f"{r[0]:.{digits}f} [{r[1]:.{digits}f}, {r[2]:.{digits}f}]"
