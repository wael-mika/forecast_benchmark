"""Changes shown in Figure 4 -> results/effects.csv.

For each change and lead time (1 and 3 days): the median ER over the 15 main gauges before and after the change
(seed mean), the change with its 95% bootstrap interval (bootstrap.py) and the number of gauges that improved
(seed-mean ER after > before). For added inputs, the change is the median over the eight models that learned.
Run: python -m paper.effects (after paper.scores)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from paper import common as C
from paper import predictions, scores
from paper.bootstrap import Bootstrap, interval
from paper.metrics import level

FILE = C.RESULTS / "effects.csv"

# Pairwise changes: (row label, kind, after, before).
PAIRS = [("XGBoost: scaled inputs, new target (XGB-Q)", "representation", "xgbq@2", "xgboost_scaled@2"),
         ("ANN: network gauges on log scale", "representation", "ann_netlog", "ann@2"),
         ("ANN: one model per gauge", "protocol", "ann_per_gauge", "ann@2"),
         ("LSTM: one model per gauge", "protocol", "lstm_per_gauge", "lstm@2"),
         ("ANN: shared model fine-tuned", "protocol", "ann_finetuned", "ann@2"),
         ("ANN: one model per gauge, scaled inputs and simpler loss", "protocol",
          "ann_scaled_per_gauge", "ann_scaled_shared"),
         ("LSTM: one model per gauge, scaled inputs and simpler loss", "protocol",
          "lstm_scaled_per_gauge", "lstm_scaled_shared")]


def improved(s: pd.DataFrame, after: str, before: str, gauges: list[str], lead: int) -> tuple[int, int]:
    """Gauges whose seed-mean ER is higher after the change, and the number of gauges compared."""
    x = s[s.unique_id.isin(gauges) & (s.horizon == lead)]
    d = x[x.arm == after].groupby("unique_id").er.mean() - x[x.arm == before].groupby("unique_id").er.mean()
    return int((d > 0).sum()), int(d.notna().sum())


def pairwise(s, boot, label, kind, after, before, gauges, lead) -> dict:
    i = lead - 1
    change = boot.point(after, gauges)[i] - boot.point(before, gauges)[i]
    reps = boot.replicates(after, gauges)[i] - boot.replicates(before, gauges)[i]
    k, n = improved(s, after, before, gauges, lead)
    return row(label, kind, lead, level(s, before, gauges, lead), level(s, after, gauges, lead), change,
               interval(reps), f"{k} of {n}")


def added_inputs(s, boot, label, kind, stage, gauges, lead) -> dict:
    """Stage -> stage + 1 for the eight models: median of their levels and median of their changes."""
    i = lead - 1
    before, after = ([f"{m}@{st}" for m in C.MODELS_8] for st in (stage, stage + 1))
    change = np.median([boot.point(a, gauges)[i] - boot.point(b, gauges)[i] for a, b in zip(after, before)])
    reps = np.median([boot.replicates(a, gauges)[i] - boot.replicates(b, gauges)[i] for a, b in zip(after, before)],
                     axis=0)
    k = [improved(s, a, b, gauges, lead)[0] for a, b in zip(after, before)]
    return row(label, kind, lead, np.median([level(s, b, gauges, lead) for b in before]),
               np.median([level(s, a, gauges, lead) for a in after]), change, interval(reps),
               f"{min(k)}–{max(k)} of {len(gauges)}")


def row(label, kind, lead, before, after, change=np.nan, ci=(np.nan, np.nan), gauges=""):
    return {"row": label, "kind": kind, "lead": lead, "before": before, "after": after, "change": change,
            "ci_low": ci[0], "ci_high": ci[1], "tested": bool(np.isfinite(ci[0])), "gauges_improved": gauges}


def main() -> pd.DataFrame:
    s = scores.load()
    g15 = C.main_gauges()
    g14 = [g for g in g15 if g != C.POPRAD]  # Stage 3 comparisons
    p = predictions.all_forecasts()
    boot = Bootstrap(p[p.unique_id.isin(g15)], g15)
    rows = []
    for lead in (1, 3):
        rows.append(added_inputs(s, boot, "Weather inputs added", "forcing", 1, g15, lead))
        lv = [level(s, f"{m}@2", g15, lead) for m in C.MODELS_8]  # not tested: the models are picked from the data
        rows.append(row("Weakest → best model", "architecture", lead, min(lv), max(lv), max(lv) - min(lv)))
        rows += [pairwise(s, boot, *pair, g15, lead) for pair in PAIRS]
        rows.append(added_inputs(s, boot, "Soil state added", "soil", 2, g14, lead))
        rows.append(row("Linear regression (per gauge)", "reference", lead, np.nan, level(s, "ridge_arx@2", g15, lead)))
    t = pd.DataFrame(rows)
    t["clear"] = t.tested & (t.ci_low > 0)  # interval above zero
    t.to_csv(FILE, index=False)
    return t


def load() -> pd.DataFrame:
    return pd.read_csv(FILE, keep_default_na=False, na_values=[""])


if __name__ == "__main__":
    print(main().round(2).to_string())
