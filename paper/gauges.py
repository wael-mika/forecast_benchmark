"""Gauge properties of Table 1 -> results/gauges.csv.

Mean Q, flashiness and BFI use the training period of each gauge (split_boundaries.csv); the peak month and
the regime use the whole daily record. Needs the GRDC discharge (data/processed/discharge_daily.parquet) and the
GRDC catchment file (stationbasins.geojson). Run: python -m paper.gauges
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from paper import common as C

# River and station names with Slovak diacritics (the GRDC names are ASCII).
NAMES = {"6144490": ("Udava", "Udavské"), "6144150": ("Bodva", "Turňa nad Bodvou"), "6142601": ("Ipeľ", "Holiša"),
         "6144400": ("Topľa", "Hanušovce"), "6144350": ("Torysa", "Košické Oľšany"), "6142640": ("Turiec", "Martin"),
         "6144100": ("Slaná", "Lenartovce"), "6142520": ("Nitra", "Nitrianska Streda"),
         "6142600": ("Ipeľ", "Ipeľský Sokolec"), "6158100": ("Poprad", "Chmeľnica"),
         "6142551": ("Kysuca", "Kysucké Nové Mesto"), "6142680": ("Váh", "Liptovský Mikuláš"),
         "6142500": ("Nitra", "Bánov (Bánovská Kesa)"), "6142650": ("Hron", "Banská Bystrica"),
         "6144300": ("Hornád", "Ždaňa"), "6142660": ("Hron", "Brehy"), "6142150": ("Morava", "Moravský Ján"),
         "6144200": ("Bodrog", "Streda nad Bodrogom"), "6142620": ("Váh", "Šaľa"), "6142200": ("Danube", "Bratislava")}
# Major basin by GRDC river name.
BASIN = {"MORAVA": "Morava", "DANUBE RIVER": "Danube", "NITRA": "Nitra", "VAH": "Váh", "KYSUCA": "Váh",
         "TURIEC": "Váh", "HRON": "Hron", "IPEL'": "Ipeľ", "BODROG": "Tisza", "TOPLA": "Tisza", "UDAVA": "Tisza",
         "HERNAD": "Tisza", "TORYSA": "Tisza", "SLANA": "Tisza", "BODVAJ": "Tisza", "POPRAD": "Vistula"}
# Regulated: a reservoir of more than 50 million m3 upstream (compiled by the authors; Table 1 footnote).
REGULATED = {"6144300", "6142150", "6144200", "6142620", "6142200"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def regime(peak_month: int) -> str:
    """Month of the highest mean flow: May-June snowmelt-dominated, February-April mixed."""
    return "snowmelt-dominated" if peak_month in (5, 6) else "mixed" if peak_month in (2, 3, 4) else "rain-dominated"


def flashiness(q: pd.Series) -> float:
    """Richards-Baker index: sum |Q(t) - Q(t-1)| / sum Q(t), over days with both values."""
    d = q.diff().abs()
    ok = d.notna()
    return float(d[ok].sum() / q[ok].sum())


def lyne_hollick(q: np.ndarray, alpha: float = 0.925, passes: int = 3, pad: int = 30) -> np.ndarray:
    """Baseflow: Lyne-Hollick filter forward, backward, forward, with 30-day reflection at both ends
    (Ladson et al., 2013); the quickflow is kept within [0, Q]."""
    x = np.concatenate([q[pad:0:-1], q, q[-2:-pad - 2:-1]])
    b = x.copy()
    for k in range(passes):
        src = b if k % 2 == 0 else b[::-1]
        quick = np.zeros_like(src)
        for t in range(1, len(src)):
            quick[t] = alpha * quick[t - 1] + (1 + alpha) / 2 * (src[t] - src[t - 1])
            quick[t] = min(max(quick[t], 0.0), src[t])
        out = src - quick
        b = out if k % 2 == 0 else out[::-1]
    return b[pad:pad + len(q)]


def bfi(q: pd.Series) -> float:
    """Baseflow index over the gap-free stretches of at least 60 days."""
    s = q.dropna()
    stretch = (s.index.to_series().diff() != pd.Timedelta(days=1)).cumsum()
    base = total = 0.0
    for _, g in s.groupby(stretch.values):
        if len(g) >= 60:
            base += lyne_hollick(g.to_numpy(float)).sum()
            total += g.sum()
    return base / total


def years(start: str, end: str) -> str:
    a, b = start[:4], end[:4]
    return a if a == b else f"{a}–{b}"


def main() -> pd.DataFrame:
    geo = json.loads(C.BASINS.read_text())
    attr = {str(int(f["attributes"]["grdc_no"])): f["attributes"] for f in geo["features"]}
    splits = pd.read_csv(C.SPLITS, dtype={"unique_id": str})
    q = pd.read_parquet(C.DISCHARGE)
    q = q.astype({"unique_id": str}).assign(ds=pd.to_datetime(q.ds))
    rows = []
    for s in splits.itertuples():
        a = attr[s.unique_id]
        record = q[q.unique_id == s.unique_id].set_index("ds").y.sort_index()
        train = record.loc[s.train_start_ds:s.train_end_ds]
        monthly = record.dropna().groupby(record.dropna().index.month).mean()
        rows.append({"grdc_id": s.unique_id, "river": NAMES[s.unique_id][0], "station": NAMES[s.unique_id][1],
                     "basin": BASIN[a["river"]], "area_km2": a["area"], "lat": a["lat_pp"], "lon": a["long_pp"],
                     "mean_q": train.mean(), "peak_month": MONTHS[int(monthly.idxmax()) - 1],
                     "regime": regime(int(monthly.idxmax())), "flashiness": flashiness(train), "bfi": bfi(train),
                     "regulated": s.unique_id in REGULATED, "main": s.unique_id not in C.EARLY_GAUGES,
                     "test_years": years(s.test_start_ds, s.test_end_ds)})
    t = pd.DataFrame(rows).sort_values("mean_q").reset_index(drop=True)
    t.insert(0, "no", np.arange(1, len(t) + 1))
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    t.to_csv(C.RESULTS / "gauges.csv", index=False)
    return t


if __name__ == "__main__":
    print(main().round(2).to_string())
