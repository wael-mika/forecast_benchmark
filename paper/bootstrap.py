"""Paired moving-block bootstrap of differences in median error reduction (Section 3.4, Figure 4).

Each replicate draws, per gauge, blocks of 30 consecutive issue days with replacement until the test period is
covered, and one training seed (shared by all models, so seeds are paired by number). The same blocks are used for
every model and lead time. A difference is the change in the median ER over the gauges; its 95% interval is
the 2.5th to 97.5th percentile over 1,000 replicates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paper import common as C

B, BLOCK, RNG_SEED = 1000, 30, 20261201


class Bootstrap:
    """Squared-error sums per run (arm|seed), gauge, lead and replicate."""

    def __init__(self, p: pd.DataFrame, gauges: list[str]):
        rng = np.random.default_rng(RNG_SEED)
        self.gauges = list(gauges)
        self.runs = sorted(set(p.arm.astype(str) + "|" + p.seed.astype(str)))
        index = {r: i for i, r in enumerate(self.runs)}
        shape = (len(self.gauges), len(C.LEADS))
        self.sse = np.zeros((len(self.runs),) + shape + (B,))       # model errors, resampled
        self.sse_p = np.zeros(shape + (B,))                          # persistence errors, resampled
        self.sse0 = np.zeros((len(self.runs),) + shape)              # full test period
        self.sse_p0 = np.zeros(shape)
        p = p.assign(run=(p.arm.astype(str) + "|" + p.seed.astype(str)).map(index))
        for gi, g in enumerate(self.gauges):
            pg = p[p.unique_id == g]
            days = np.sort(pg[pg.horizon == 1].forecast_origin_ds.unique())
            starts = rng.integers(0, len(days) - BLOCK + 1, size=(B, int(np.ceil(len(days) / BLOCK))))
            for li, lead in enumerate(C.LEADS):
                x = pg[pg.horizon == lead]
                fc = x.pivot(index="forecast_origin_ds", columns="run", values="y_pred").reindex(days)
                fc = fc.reindex(columns=range(len(self.runs)))
                obs = x.groupby("forecast_origin_ds")[["y_true", "current_y"]].first().reindex(days)
                ok = obs.y_true.notna().to_numpy()
                y = obs.y_true.to_numpy()
                e = np.where(ok[:, None], (fc.to_numpy() - y[:, None]) ** 2, 0.0)
                assert np.isfinite(e).all(), f"a run has no forecast on some test day of {g}, lead {lead}"
                ep = np.where(ok, (obs.current_y.to_numpy() - y) ** 2, 0.0)
                self.sse[:, gi, li] = _block_sums(e, starts).T
                self.sse_p[gi, li] = _block_sums(ep, starts)
                self.sse0[:, gi, li] = e.sum(0)
                self.sse_p0[gi, li] = ep.sum()
        self.seed_pick = rng.choice(C.SEEDS, size=B)
        self.index = index

    def _er(self, sse, sse_p, mask):
        return np.median(100 * (1 - np.sqrt(sse[mask] / sse_p[mask])), axis=0)

    def point(self, arm: str, gauges: list[str]) -> np.ndarray:
        """Seed mean of the median ER over the gauges, per lead time."""
        m = np.isin(self.gauges, gauges)
        seeds = self._seeds(arm)
        return np.mean([self._er(self.sse0[self.index[f"{arm}|{s}"]], self.sse_p0, m) for s in seeds], axis=0)

    def replicates(self, arm: str, gauges: list[str]) -> np.ndarray:
        """Median ER over the gauges per lead time and replicate, with the replicate's seed."""
        m = np.isin(self.gauges, gauges)
        seeds = self._seeds(arm)
        sse = np.empty(self.sse_p.shape)
        for s in seeds:
            pick = (self.seed_pick == s) if len(seeds) > 1 else slice(None)
            sse[..., pick] = self.sse[self.index[f"{arm}|{s}"]][..., pick]
        return self._er(sse, self.sse_p, m)

    def _seeds(self, arm: str) -> list[int]:
        return [int(r.split("|")[1]) for r in self.runs if r.split("|")[0] == arm]


def _block_sums(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sum of x over the drawn blocks, per replicate (x: days or days x runs)."""
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    per_block = c[BLOCK:] - c[:-BLOCK]
    return per_block[starts].sum(axis=1)


def interval(d: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
