"""Run every step in order: python -m paper (needs the GRDC data and the trained runs; see README)."""
from __future__ import annotations

import sys

from paper import common as C

sys.path.insert(0, str(C.REPO))  # for src.training (references)

from paper import effects, figures, gauges, heavy_rain, memory, references, scores, tables  # noqa: E402

STEPS = [("gauges", gauges.main), ("ridge regressions", references.ridge)]
STEPS += [(f"XGB-Q, seed {s}", lambda s=s: references.xgbq(s)) for s in C.SEEDS]
STEPS += [("scores", scores.main), ("effects", effects.main), ("memory", memory.main), ("heavy rain", heavy_rain.main)]
STEPS += [(f"Table {n}", f) for n, f in tables.TABLES.items()]
STEPS += [(f"Figure {n}", f) for n, f in figures.FIGURES.items()]

if __name__ == "__main__":
    for name, step in STEPS:
        print(name, flush=True)
        step()
