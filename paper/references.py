"""Reference models of Table 4 and Figure 4 -> runs/references/<name>/test_predictions.parquet.

ridge_ar  (Stage 1) and ridge_arx (Stage 2): one ridge regression per gauge and lead time.
    Inputs: ln(1 + Q) at the gauge on the issue day and the 13 days before, ln(1 + Q) of the network gauges
    (issue day and day before) and, for ridge_arx, the seven ERA5 variables of Stage 2 on the issue day and the
    13 days before. Inputs are standardised with the training mean and SD (missing values -> 0, the mean).
    Target: ln(1 + Q(t+h)) - ln(1 + Q(t)). Alpha from 10^-2 ... 10^4 by the validation MSE.
xgbq (Stage 2, seeds 42-44): XGBoost with the discharge inputs scaled as for the networks and trained on the
    correction to persistence. Discharge inputs (own and network) as z = (ln(1 + Q) - m) / s with each gauge's
    training mean m and SD s of ln(1 + Q); window statistics and day-to-day changes recomputed from z;
    target z(Q(t+h)) - z(Q(t)). Booster settings as the published XGBoost (configs/paper), one booster per lead.
Run: python -m paper.references ridge | xgbq
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from paper import common as C

ALPHAS = 10.0 ** np.arange(-2, 4.5, 0.5)
OWN = ["current_y"] + [f"lag_{k}" for k in range(1, 14)]  # Q on the issue day and the 13 days before
WEATHER = ["era5_precipitation_sum", "era5_rain_sum", "era5_snowfall_sum", "era5_precipitation_hours",
           "era5_temperature_2m_mean", "era5_temperature_2m_max", "era5_temperature_2m_min"]
XGB_PARAMS = {"objective": "reg:squarederror", "eval_metric": ["rmse", "mae"], "tree_method": "hist",
              "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 1.5, "subsample": 0.9,
              "colsample_bytree": 0.8, "reg_lambda": 1.5, "reg_alpha": 0.0, "verbosity": 0}


def _frame() -> pd.DataFrame:
    f = pd.read_parquet(C.FRAMES[2])
    return f.astype({"unique_id": str}).assign(forecast_origin_ds=pd.to_datetime(f.forecast_origin_ds))


def _save(p: pd.DataFrame, name: str) -> None:
    d = C.REFERENCES / name
    d.mkdir(parents=True, exist_ok=True)
    p.to_parquet(d / "test_predictions.parquet")


def _fit_ridge(Z: np.ndarray, y: np.ndarray, train: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ridge on the training rows; alpha with the lowest validation MSE. Returns (coefficients, intercept, alpha)."""
    intercept = y[train].mean()
    A = Z[train]
    AtA, Aty = A.T @ A, A.T @ (y[train] - intercept)
    fits = [(np.linalg.solve(AtA + a * np.eye(A.shape[1]), Aty), a) for a in ALPHAS]
    mse = [np.mean((Z[valid] @ b + intercept - y[valid]) ** 2) for b, _ in fits]
    b, a = fits[int(np.argmin(mse))]
    return b, intercept, a


def ridge() -> None:
    f = _frame()
    network = sorted(c for c in f.columns if re.match(r"flow_context_\d+_lag_[01]$", c))
    weather = [f"{v}_lag_{k}" for v in WEATHER for k in range(14)]
    inputs = {"ridge_ar": OWN + network, "ridge_arx": OWN + network + weather}
    for name, cols in inputs.items():
        preds, alphas = [], []
        for gauge, g in f.groupby("unique_id"):
            X = g[cols].to_numpy(dtype=float, copy=True)
            flow = [i for i, c in enumerate(cols) if c in OWN or c in network]
            X[:, flow] = np.log1p(np.clip(X[:, flow], 0, None))
            train, valid, test = ((g.split == s).to_numpy() for s in ("train", "validation", "test"))
            mu, sd = np.nanmean(X[train], 0), np.nanstd(X[train], 0)
            sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
            mu[~np.isfinite(mu)] = 0.0
            Z = np.nan_to_num((X - mu) / sd, nan=0.0)
            log_q = np.log1p(g.current_y.to_numpy(dtype=float))
            for h in C.LEADS:
                y = np.log1p(g[f"target_h{h}"].to_numpy(dtype=float)) - log_q
                ok = np.isfinite(y)
                b, intercept, a = _fit_ridge(Z, y, train & ok, valid & ok)
                alphas.append({"unique_id": gauge, "horizon": h, "alpha": a})
                preds.append(pd.DataFrame({
                    "unique_id": gauge, "forecast_origin_ds": g.forecast_origin_ds[test].to_numpy(), "horizon": h,
                    "y_true": g[f"target_h{h}"].to_numpy(dtype=float)[test],
                    "y_pred": np.clip(np.expm1(log_q[test] + Z[test] @ b + intercept), 0, None),
                    "current_y": g.current_y.to_numpy(dtype=float)[test]}))
        _save(pd.concat(preds, ignore_index=True).dropna(subset=["y_true"]), name)
        pd.DataFrame(alphas).to_csv(C.REFERENCES / name / "alpha.csv", index=False)


def _scaled_inputs(f: pd.DataFrame, scale: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Inputs of the published XGBoost with all discharge columns in scaled ln(1 + Q); targets y_h1..y_h3."""
    from src.training.train import infer_feature_columns

    cols = infer_feature_columns(f)
    m, s = f.unique_id.map(scale.log1p_mean).to_numpy(), f.unique_id.map(scale.log1p_std).to_numpy()

    def z(x, mean, sd):
        return (np.log1p(np.clip(x.to_numpy(dtype=float), 0, None)) - mean) / sd

    lags = [f"lag_{k}" for k in range(1, 15)]
    out = {c: z(f[c], m, s) for c in ["current_y"] + lags}
    window = np.column_stack([out[c] for c in lags])
    with np.errstate(all="ignore"):
        out |= {"lag_mean": np.nanmean(window, 1), "lag_std": np.nanstd(window, 1),
                "lag_min": np.nanmin(window, 1), "lag_max": np.nanmax(window, 1)}
    out |= {f"delta_{k}": out[f"lag_{k}"] - out[f"lag_{k + 1}"] for k in range(1, 14)}
    for c in cols:
        net = re.match(r"flow_context_(\d+)_lag_\d+$", c)
        if net:
            out[c] = z(f[c], scale.loc[net.group(1), "log1p_mean"], scale.loc[net.group(1), "log1p_std"])
        elif c not in out:
            assert c.startswith(("era5_", "future_")), c  # weather and calendar inputs stay as they are
            out[c] = f[c].to_numpy()
    for h in C.LEADS:
        out[f"y_h{h}"] = z(f[f"target_h{h}"], m, s) - out["current_y"]
    X = pd.DataFrame(out, index=f.index)
    X["station_id_feature"] = f.unique_id.astype("category")
    return X, cols + ["station_id_feature"]


def xgbq(seed: int) -> None:
    from src.training.train import _fit_direct_target_normalizer, _require_xgboost, infer_direct_target_columns

    xgb = _require_xgboost()  # the benchmark's import, which allows the OpenMP runtime that PyTorch also loads

    f = _frame()
    scale = _fit_direct_target_normalizer(f, target_columns=infer_direct_target_columns(f), split_column="split")
    scale = scale.to_frame().astype({"unique_id": str}).set_index("unique_id")
    X, cols = _scaled_inputs(f, scale)
    train, valid, test = (f.split == s for s in ("train", "validation", "test"))
    preds, rounds = [], {}
    for h in C.LEADS:
        def matrix(rows):
            ok = rows & X[f"y_h{h}"].notna()
            return xgb.DMatrix(X.loc[ok, cols], label=X.loc[ok, f"y_h{h}"], enable_categorical=True)

        dtrain = matrix(train)
        booster = xgb.train(XGB_PARAMS | {"seed": seed}, dtrain, num_boost_round=10_000,
                            evals=[(dtrain, "train"), (matrix(valid), "validation")], verbose_eval=False,
                            callbacks=[xgb.callback.EarlyStopping(rounds=100, metric_name="rmse",
                                                                  data_name="validation", save_best=True)])
        rounds[f"h{h}"] = int(booster.best_iteration)
        correction = booster.predict(xgb.DMatrix(X.loc[test, cols], enable_categorical=True))
        g = f.loc[test, "unique_id"]
        z_forecast = X.loc[test, "current_y"].to_numpy() + correction
        q = np.expm1(z_forecast * g.map(scale.log1p_std).to_numpy() + g.map(scale.log1p_mean).to_numpy())
        preds.append(pd.DataFrame({"unique_id": g.to_numpy(), "horizon": h,
                                   "forecast_origin_ds": f.loc[test, "forecast_origin_ds"].to_numpy(),
                                   "y_true": f.loc[test, f"target_h{h}"].to_numpy(), "y_pred": np.clip(q, 0, None),
                                   "current_y": f.loc[test, "current_y"].to_numpy()}))
    _save(pd.concat(preds, ignore_index=True), f"xgbq/s{seed}")
    (C.REFERENCES / f"xgbq/s{seed}/best_iteration.json").write_text(json.dumps(rounds, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(C.REPO))  # for src.training
    if sys.argv[1:] == ["ridge"]:
        ridge()
    elif sys.argv[1:] == ["xgbq"]:
        for seed in C.SEEDS:
            xgbq(seed)
    else:
        sys.exit(__doc__)
