"""Checks of the paper scores and the block bootstrap on small synthetic forecasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paper import bootstrap, metrics


def _forecasts(days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    q = 10 + np.cumsum(rng.normal(0, 1, days + 3)).clip(-9)
    rows = []
    for h in (1, 2, 3):
        obs, cur = q[h:days + h], q[:days]
        rows.append(pd.DataFrame({"unique_id": "g1", "forecast_origin_ds": pd.date_range("2020-01-01", periods=days),
                                  "horizon": h, "y_true": obs, "current_y": cur,
                                  "y_pred": cur + 0.5 * (obs - cur)}))  # halves the persistence error
    return pd.concat(rows, ignore_index=True)


def test_error_reduction_of_half_the_persistence_error_is_50_percent():
    s = metrics.per_gauge(_forecasts(), [])
    assert np.allclose(s.er, 50.0)
    assert np.allclose(s.er_rising, 50.0) and np.allclose(s.er_recession, 50.0)
    assert np.allclose(s.large_rises, 0.5)


def test_persistence_scores_zero():
    p = _forecasts().assign(y_pred=lambda d: d.current_y)
    s = metrics.per_gauge(p, [])
    assert np.allclose(s.er, 0.0) and np.allclose(s.large_rises, 0.0)


def test_nse_matches_definition():
    p = _forecasts()
    s = metrics.per_gauge(p, []).set_index("horizon")
    x = p[p.horizon == 2]
    nse = 1 - ((x.y_pred - x.y_true) ** 2).sum() / ((x.y_true - x.y_true.mean()) ** 2).sum()
    assert s.loc[2, "nse"] == pytest.approx(nse)


def test_block_sums_equal_direct_sums():
    x = np.arange(100, dtype=float)
    starts = np.array([[0, 50, 70], [10, 10, 0]])
    direct = [sum(x[s:s + bootstrap.BLOCK].sum() for s in row) for row in starts]
    assert np.allclose(bootstrap._block_sums(x, starts), direct)


def test_bootstrap_point_equals_full_sample_score():
    p = _forecasts().assign(arm="model", seed=42)
    b = bootstrap.Bootstrap(p, ["g1"])
    assert np.allclose(b.point("model", ["g1"]), 50.0)
    assert b.replicates("model", ["g1"]).shape == (3, bootstrap.B)
