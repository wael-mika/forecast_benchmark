"""Train, predict and score one model from one config file.

Reads the config (YAML or JSON), loads its feature frame, trains the model,
predicts every split, scores the predictions per gauge and lead time, and
writes everything to the config's ``artifact_dir``.

Two model families are supported:
- ``xgboost_scaled``: one XGBoost booster per lead time (src/training/train.py);
- ``ann``, ``lstm``, ``bilstm``, ``nhits``, ``patchtst``, ``tft``, ``xlstm``,
  ``mamba``: the neural networks (src/training/advanced_neural.py).

Usage
-----
    python scripts/run_experiment.py configs/paper/final_w14_vl/ann_weather_w14.json

The configs in configs/paper/ are the resolved configs of the 81 published runs.
Their ``artifact_dir`` points into runs/, so a rerun writes next to (or over)
existing runs of the same name.

Outputs (in artifact_dir)
-------------------------
    model files, predictions.parquet, metrics_by_station.csv, metrics_summary.csv,
    training_summary.json (with the git commit) and evaluation_manifest.json.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.pipeline import (
    build_direct_prediction_frame,
    evaluate_direct_prediction_frame,
    save_evaluation_outputs,
)
from src.training.advanced_neural import train_advanced_neural_experiment
from src.training.train import predict_direct_xgboost, train_direct_xgboost_experiment
from src.utils.config import load_yaml_config
from src.utils.logging import get_logger


NEURAL_MODELS = {"ann", "lstm", "bilstm", "nhits", "patchtst", "tft", "xlstm", "mamba"}


def _resolve_config_path(argv: list[str]) -> Path:
    """The config path given on the command line, relative to the repository."""
    if len(argv) < 2:
        raise SystemExit("usage: python scripts/run_experiment.py <config.yaml|config.json>")
    return (PROJECT_ROOT / argv[1]).resolve()


def main(argv: list[str] | None = None) -> None:
    """Run one experiment end to end using the selected config file."""
    active_argv = argv or sys.argv
    logger = get_logger("run_experiment")
    config_path = _resolve_config_path(active_argv)
    config = load_yaml_config(config_path)

    model_name = str(config.get("model_name", "")).lower()

    feature_frame_path = PROJECT_ROOT / config["feature_frame_path"]
    if not feature_frame_path.exists():
        raise FileNotFoundError(
            f"Feature frame not found at {feature_frame_path}. Run scripts/prepare_features.py first."
        )

    feature_df = pd.read_parquet(feature_frame_path)

    # Reject any frame carrying known-future weather columns (leakage guard).
    leaky_columns = [c for c in feature_df.columns if re.search(r"_future_h\d+", c)]
    if leaky_columns:
        raise ValueError(
            f"Feature frame {feature_frame_path} contains forbidden future columns: {leaky_columns}"
        )

    training_config = {**config, "artifact_dir": str(PROJECT_ROOT / config["artifact_dir"])}
    # xgboost_scaled shares the direct-XGBoost path; its config sets
    # target_transform: log1p_station_z and predictions are mapped back to
    # physical units via the fitted per-station normalizer before evaluation.
    if model_name == "xgboost_scaled" and "horizons" in config:
        experiment = train_direct_xgboost_experiment(feature_df, training_config)
        enable_categorical = "station_id_feature" in experiment.feature_columns
        prediction_columns_df = predict_direct_xgboost(
            experiment.boosters,
            experiment.feature_frame,
            feature_columns=experiment.feature_columns,
            enable_categorical=enable_categorical,
            normalizer=experiment.normalizer,
        )
        prediction_df = build_direct_prediction_frame(
            experiment.feature_frame,
            prediction_columns_df,
            split_column=config.get("split_column", "split"),
        )
        overall_metrics_df, per_station_metrics_df = evaluate_direct_prediction_frame(
            prediction_df,
            split_column=config.get("split_column", "split"),
            group_column="unique_id",
        )
        artifact_dir = experiment.artifact_dir
    elif model_name in NEURAL_MODELS and str(config.get("model_variant", "")).lower() == "advanced":
        experiment = train_advanced_neural_experiment(feature_df, training_config)
        prediction_df = experiment.prediction_df
        overall_metrics_df = experiment.overall_metrics_df
        per_station_metrics_df = experiment.per_station_metrics_df
        artifact_dir = experiment.artifact_dir
    else:
        raise ValueError(f"Unsupported model_name in {config_path}: {config.get('model_name')!r}")

    save_evaluation_outputs(
        prediction_df,
        overall_metrics_df,
        per_station_metrics_df,
        artifact_dir=artifact_dir,
    )

    logger.info("Saved model, checkpoints, predictions, and metrics under %s", artifact_dir)
    if not overall_metrics_df.empty:
        logger.info("Validation/test summary:\n%s", overall_metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
