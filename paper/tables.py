"""Tables 1, 3 and 4 -> paper/output/tables/Table_<n>.csv (Table 2 lists the inputs and is text only).

Table 1 and Table 4 need only paper/results/; Table 3 reads the published runs (model.pt needs PyTorch).
Run: python -m paper.tables [1 3 4]
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from paper import common as C
from paper import metrics, scores

OUT = C.OUTPUT / "tables"


def _save(t: pd.DataFrame, n: int) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"Table_{n}.csv", index=False)
    return t


def table1() -> pd.DataFrame:
    g = C.gauges()
    t = pd.DataFrame({
        "No.": [f"{n}*" if not main else str(n) for n, main in zip(g.no, g.main)],
        "River – station": g.river + " – " + g.station, "Basin": g.basin,
        "Area (km²)": g.area_km2.map("{:,.0f}".format), "Mean Q (m³ s⁻¹)": g.mean_q.map("{:,.1f}".format),
        "Peak month": g.peak_month, "Regime": g.regime.map({"mixed": "Mixed", "snowmelt-dominated": "Snowmelt"}),
        "Flashiness (–)": g.flashiness.map("{:.2f}".format), "BFI (–)": g.bfi.map("{:.2f}".format),
        "Reg.": g.regulated.map({True: "Yes", False: "No"}), "Test period": g.test_years})
    return _save(t, 1)


# Family and main mechanism of each model (class docstrings in src/models/advanced_neural.py).
FAMILY = {"xgboost_scaled": ("Gradient-boosted trees", "Boosted regression trees, one per lead"),
          "lstm": ("Recurrent network", "Conv, LSTM, attention pooling"),
          "nhits": ("Feed-forward network", "Multi-scale pooled MLP blocks"),
          "ann": ("Feed-forward network", "Residual MLP on lag features"),
          "patchtst": ("Transformer", "Channel-independent patch transformer"),
          "bilstm": ("Recurrent network", "Conv, BiLSTM, attention pooling"),
          "tft": ("Transformer", "Variable selection, LSTM, attention"),
          "mamba": ("State-space model", "Selective state-space (S6) blocks"),
          "xlstm": ("Recurrent network", "Three mLSTM blocks (matrix memory)")}


def _trees(run) -> int:
    """Trees of the three boosters (one per lead time) of an XGBoost run."""
    models = [json.loads((run / f"h{h}" / "model.json").read_text()) for h in C.LEADS]
    return sum(len(m["learner"]["gradient_booster"]["model"]["trees"]) for m in models)


def _parameters(run) -> int:
    """Trainable parameters of a network: all tensors of the saved model except batch-norm statistics."""
    import torch

    state = torch.load(run / "model.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    return int(sum(v.numel() for k, v in state.items() if not re.search(r"running_|num_batches_tracked", k)))


def table3() -> pd.DataFrame:
    rows = []
    for m in C.MODELS:  # sizes of the Stage 2 runs (discharge and weather inputs)
        runs = [C.run_dir(m, 2, s) for s in C.SEEDS]
        if m == "xgboost_scaled":
            size = f"{np.mean([_trees(r) for r in runs]):,.0f} trees in total"
        else:
            n = {_parameters(r) for r in runs}
            assert len(n) == 1, (m, n)  # the seeds share one architecture
            size = f"{n.pop():,}"
        rows.append({"Model": C.LABEL[m], "Family": FAMILY[m][0], "Main mechanism": FAMILY[m][1],
                     "Trainable parameters": size})
    return _save(pd.DataFrame(rows), 3)


TABLE4_ROWS = [("One model for all gauges", [f"{m}@2" for m in C.MODELS] + ["xgbq@2"]),
               ("One linear regression per gauge", ["ridge_ar@1", "ridge_arx@2"]),
               ("No model", ["persistence"])]
# (column, score, lead, decimals); every value is the mean over the three seeds.
TABLE4_COLUMNS = [("Error reduction (%) d1", "er", 1, 1), ("Error reduction (%) d2", "er", 2, 1),
                  ("Error reduction (%) d3", "er", 3, 1), ("Rising limb (%) d1", "er_rising", 1, 1),
                  ("Rising limb (%) d3", "er_rising", 3, 1), ("Recession (%) d1", "er_recession", 1, 1),
                  ("Recession (%) d3", "er_recession", 3, 1), ("Gauges improved d1", "improved", 1, 0),
                  ("Gauges improved d3", "improved", 3, 0), ("NSE d1", "nse", 1, 2), ("NSE d2", "nse", 2, 2),
                  ("NSE d3", "nse", 3, 2), ("Large rises forecast (%) d1", "large_rises_pct", 1, 0),
                  ("Large rises forecast (%) d3", "large_rises_pct", 3, 0)]


def table4() -> pd.DataFrame:
    s = metrics.summary(scores.load(), C.main_gauges(), ["arm", "seed"])
    mean = s.assign(large_rises_pct=100 * s.large_rises).groupby(["arm", "horizon"]).mean(numeric_only=True)
    rows = []
    for group, arms in TABLE4_ROWS:
        for arm in arms:
            r = {"Group": group, "Model": C.LABEL[arm.split("@")[0]]}
            for col, score, lead, digits in TABLE4_COLUMNS:
                v = round(float(mean.loc[(arm, lead), score]), digits) + 0.0  # + 0.0: no "-0.0"
                text = f"{v:.{digits}f}".replace("-", "−")
                r[col] = "–" if arm == "persistence" and score == "improved" else text
            rows.append(r)
    return _save(pd.DataFrame(rows), 4)


TABLES = {1: table1, 3: table3, 4: table4}

if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or TABLES:
        print(f"Table {n}\n", TABLES[n]().to_string(index=False))
