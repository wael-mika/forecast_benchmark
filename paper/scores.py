"""Scores per run, gauge and lead time -> results/scores_per_gauge.csv.

arm: <model>@<stage> for the published runs and the reference models, or the experiment name
(predictions.EXPERIMENTS); seed 0 for the reference models without seeds. Run: python -m paper.scores
"""
from __future__ import annotations

import pandas as pd

from paper import common as C
from paper import metrics, predictions

FILE = C.RESULTS / "scores_per_gauge.csv"


def main() -> pd.DataFrame:
    s = metrics.per_gauge(predictions.all_forecasts(), ["arm", "seed"])
    s = s.astype({"arm": str, "unique_id": str}).sort_values(["arm", "seed", "unique_id", "horizon"])
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    s.to_csv(FILE, index=False)  # full precision: some differences between runs are tiny
    return s


def load() -> pd.DataFrame:
    return pd.read_csv(FILE, dtype={"unique_id": str})


if __name__ == "__main__":
    print(main().groupby("arm").size().to_string())
