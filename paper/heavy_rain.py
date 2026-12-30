"""Response to heavy rain and the gain from weather inputs, Figure 5d -> results/heavy_rain.csv.

Heavy rain: the wettest 10% of the days with more than 1 mm of ERA5 precipitation at the gauge, in the training
years. Day k: share of these days d with Q(d + k) > Q(d + k - 1) (k = 2 in Figure 5d). Gain: per gauge, median
over the eight models of the seed-mean ER at Stage 2 minus Stage 1. 15 main gauges. Run: python -m paper.heavy_rain
"""
from __future__ import annotations

import pandas as pd

from paper import common as C
from paper import scores


def main() -> pd.DataFrame:
    f = pd.read_parquet(C.FRAMES[2], columns=["unique_id", "ds", "y", "split", "era5_precipitation_sum_lag_0"])
    f = f.astype({"unique_id": str}).assign(ds=pd.to_datetime(f.ds))
    s = scores.load()
    s = s[s.arm.isin([f"{m}@{st}" for m in C.MODELS_8 for st in (1, 2)])]
    s = s.assign(model=s.arm.str.split("@").str[0], stage=s.arm.str.split("@").str[1].astype(int))
    per_model = s.groupby(["model", "stage", "unique_id", "horizon"]).er.mean().unstack("stage")
    gain = (per_model[2] - per_model[1]).groupby(["unique_id", "horizon"]).median().unstack("horizon")
    g = C.gauges()
    rows = []
    for gauge in C.main_gauges():
        d = f[f.unique_id == gauge].set_index("ds").sort_index().asfreq("D")
        rising = d.y.diff() > 0
        p = d.era5_precipitation_sum_lag_0[d.split == "train"]
        wet = p[p > 1]
        heavy = wet[wet >= wet.quantile(0.9)].index
        r = {"unique_id": gauge, "no": int(g.loc[gauge, "no"]), "area_km2": float(g.loc[gauge, "area_km2"]),
             "heavy_rain_days": len(heavy)}
        for k in range(4):
            r[f"rising_day{k}_pct"] = 100 * float(rising.reindex(heavy + pd.Timedelta(days=k)).mean())
        r |= {"gain_h1": float(gain.loc[gauge, 1]), "gain_h3": float(gain.loc[gauge, 3])}
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(C.RESULTS / "heavy_rain.csv", index=False)
    return t


if __name__ == "__main__":
    print(main().round(1).to_string())
