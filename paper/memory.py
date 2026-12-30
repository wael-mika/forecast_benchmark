"""Memory of the inputs, Figure 5a-c -> results/memory_acf.csv, memory_ccf.csv, memory_change.csv.

Per gauge, training period only. Anomaly = value minus a day-of-year climatology (mean plus three annual
harmonics, least squares on the training period); log Q = ln(Q + 0.01 m3/s), as one gauge has zero-flow days.
(a) autocorrelation of the anomaly, lags 0-90 days; (b) correlation of the anomaly on day t with the log Q
anomaly on day t + k, k = -60..60; (c) SD of the 3-day change of the anomaly / SD of the anomaly.
Run: python -m paper.memory
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from paper import common as C

VARIABLES = {"P": "era5_precipitation_sum", "T2m": "era5_temperature_2m_mean", "logQ": "logQ",
             "SM1": "era5l_soil_moisture_0_to_7cm_mean", "SM2": "era5l_soil_moisture_7_to_28cm_mean",
             "SM3": "era5l_soil_moisture_28_to_100cm_mean", "SM4": "era5l_soil_moisture_100_to_255cm_mean"}
CCF_VARIABLES = ["P", "SM1", "SM2", "SM3", "SM4"]
MAX_LAG, CCF_LAG = 90, 60
# The processed ERA5-Land file has no data for the Poprad (downloaded later); read them from the raw download.
POPRAD_ERA5_LAND = C.DATA / "raw" / "reanalysis_open_meteo_hydro" / "era5_land" / f"{C.POPRAD}.json"


def load() -> pd.DataFrame:
    parts = [pd.read_parquet(C.DISCHARGE), pd.read_parquet(C.DATA / "processed" / "reanalysis_daily.parquet"),
             pd.read_parquet(C.DATA / "processed" / "reanalysis_hydro_daily.parquet")]
    parts = [d.astype({"unique_id": str}).assign(ds=pd.to_datetime(d.ds)) for d in parts]
    df = parts[0]
    for d in parts[1:]:
        df = df.merge(d, on=["unique_id", "ds"], how="outer")
    df["logQ"] = np.log(df.y + 0.01)
    raw = json.loads(POPRAD_ERA5_LAND.read_text())["daily"]
    raw = pd.DataFrame(raw).assign(ds=lambda d: pd.to_datetime(d.time)).set_index("ds")
    poprad = df.unique_id == C.POPRAD
    for col in df.columns[df.columns.str.startswith("era5l_")]:
        assert df.loc[poprad, col].isna().all()
        df.loc[poprad, col] = df.loc[poprad, "ds"].map(raw[col.removeprefix("era5l_")]).to_numpy()
    return df


def harmonics(day_of_year: np.ndarray) -> np.ndarray:
    cols = [np.ones_like(day_of_year, dtype=float)]
    for period in (365.25, 182.625, 121.75):
        cols += [np.sin(2 * np.pi * day_of_year / period), np.cos(2 * np.pi * day_of_year / period)]
    return np.column_stack(cols)


def anomaly(s: pd.Series, train: pd.Series) -> pd.Series:
    ok = train.notna()
    beta, *_ = np.linalg.lstsq(harmonics(train.index.dayofyear.to_numpy()[ok]), train[ok].to_numpy(), rcond=None)
    return s - harmonics(s.index.dayofyear.to_numpy()) @ beta


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Pairwise-complete autocorrelation around the overall mean and variance."""
    m, v = np.nanmean(x), np.nanvar(x)
    out = np.empty(max_lag + 1)
    for k in range(max_lag + 1):
        a, b = x[:len(x) - k] - m, x[k:] - m
        ok = ~np.isnan(a) & ~np.isnan(b)
        out[k] = np.mean(a[ok] * b[ok]) / v
    return out


def lagged_correlation(v: np.ndarray, q: np.ndarray, k: int) -> float:
    """Pearson correlation of v(t) with q(t + k)."""
    a, b = (v[:len(v) - k], q[k:]) if k >= 0 else (v[-k:], q[:len(q) + k])
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 30 else np.nan


def main() -> None:
    df = load()
    splits = pd.read_csv(C.SPLITS, dtype={"unique_id": str}).set_index("unique_id")
    acf, ccf, change = [], [], []
    for gauge, r in splits.iterrows():
        d = df[df.unique_id == gauge].set_index("ds").sort_index()
        d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"))
        train = d.loc[r.train_start_ds:r.train_end_ds]
        an = pd.DataFrame({v: anomaly(d[col], train[col]) for v, col in VARIABLES.items()}).loc[train.index]
        for v in VARIABLES:
            x = an[v].to_numpy()
            a = autocorrelation(x, MAX_LAG)
            acf += [{"unique_id": gauge, "variable": v, "lag": k, "acf": a[k]} for k in range(MAX_LAG + 1)]
            change.append({"unique_id": gauge, "variable": v,
                           "sd_change_3d_over_sd": np.nanstd(x[3:] - x[:-3]) / np.nanstd(x)})
            if v in CCF_VARIABLES:
                q = an.logQ.to_numpy()
                ccf += [{"unique_id": gauge, "variable": v, "lag": k, "ccf": lagged_correlation(x, q, k)}
                        for k in range(-CCF_LAG, CCF_LAG + 1)]
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    for name, rows in (("acf", acf), ("ccf", ccf), ("change", change)):
        pd.DataFrame(rows).to_csv(C.RESULTS / f"memory_{name}.csv", index=False)


if __name__ == "__main__":
    main()
