"""Scores of Section 3.4, per gauge and lead time, and their summaries over gauges and seeds.

Error reduction (ER, Eq. 3): 100 (1 - RMSE / RMSE of persistence), persistence = Q on the issue day.
Rising limb / recession: ER on the days with Q(t+h) > Q(t) / Q(t+h) < Q(t).
NSE: 1 - SSE / sum (Q - mean Q)^2 over the test days of the gauge.
Large rises forecast (Eq. 4): the 5% largest rises Q(t+h) - Q(t) of the gauge (positive ones only);
median of (forecast - Q(t)) / (Q(t+h) - Q(t)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def er(sse, sse_persistence):
    return 100 * (1 - np.sqrt(sse / sse_persistence))


def _large_rises(g: pd.DataFrame) -> float:
    top = g.nlargest(int(np.ceil(0.05 * len(g))), "rise")
    top = top[top.rise > 0]
    return float(((top.y_pred - top.current_y) / top.rise).median())


def per_gauge(p: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per keys, gauge and lead time."""
    p = p.assign(se=(p.y_pred - p.y_true) ** 2, se_p=(p.current_y - p.y_true) ** 2, rise=p.y_true - p.current_y)
    by = keys + ["unique_id", "horizon"]
    g = p.groupby(by, observed=True)
    s = g.agg(n=("y_true", "size"), sse=("se", "sum"), sse_p=("se_p", "sum"),
              sum_q=("y_true", "sum"), sum_q2=("y_true", lambda q: (q * q).sum()))
    out = pd.DataFrame({"n": s.n, "er": er(s.sse, s.sse_p), "nse": 1 - s.sse / (s.sum_q2 - s.sum_q ** 2 / s.n)})
    for name, days in (("er_rising", p.rise > 0), ("er_recession", p.rise < 0)):
        z = p[days].groupby(by, observed=True)[["se", "se_p"]].sum()
        out[name] = er(z.se, z.se_p)
    out["large_rises"] = g[["rise", "y_pred", "current_y"]].apply(_large_rises)
    return out.reset_index()


def summary(scores: pd.DataFrame, gauges: list[str], keys: list[str]) -> pd.DataFrame:
    """Per keys and lead time over a set of gauges: medians of the gauge scores, mean NSE, gauges improved."""
    g = scores[scores.unique_id.isin(gauges)].groupby(keys + ["horizon"], observed=True)
    out = g[["er", "er_rising", "er_recession", "large_rises"]].median()
    out["nse"] = g.nse.mean()
    out["improved"] = g.er.apply(lambda x: int((x > 0).sum()))
    out["n_gauges"] = g.size()
    return out.reset_index()


def level(scores: pd.DataFrame, arm: str, gauges: list[str], lead: int) -> float:
    """Seed mean of the median ER over the gauges: the value plotted in Figure 4."""
    x = scores[(scores.arm == arm) & scores.unique_id.isin(gauges) & (scores.horizon == lead)]
    return float(x.groupby("seed").er.median().mean())
