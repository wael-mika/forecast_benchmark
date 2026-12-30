# Tables and figures of the paper

Run every step from the repository root with `python -m paper.<script>`, or all of them in order with
`python -m paper`. Each script starts with a short description of what it computes and which files it reads
and writes.

## Steps

| Step | Script | Needs | Writes |
|---|---|---|---|
| 1 | `gauges` | GRDC discharge and catchments | `results/gauges.csv` (Table 1) |
| 2 | `references ridge`, `references xgbq` | feature frames | `runs/references/` (linear regressions, XGB-Q) |
| 3 | `scores` | published runs, references, experiments | `results/scores_per_gauge.csv` |
| 4 | `effects` | as step 3 | `results/effects.csv` (Figure 4, with bootstrap intervals) |
| 5 | `memory`, `heavy_rain` | GRDC discharge, reanalysis | `results/memory_*.csv`, `results/heavy_rain.csv` (Figure 5) |
| 6 | `tables` | `results/`; Table 3 also the published runs | `output/tables/Table_{1,3,4}.csv` |
| 7 | `figures` | `results/`; Figure 1 and 3 more, see below | `output/figures/Figure_{1..5}.pdf, .png` |

`results/` is included in the repository, so steps 6 and 7 run without the GRDC data, except for:

- Figure 1: the GRDC catchments (`data/raw/Data_slovakia/stationbasins.geojson`, delivered with the GRDC data)
  and Natural Earth 5.1.2 (`ne_10m_admin_0_countries`, `ne_10m_rivers_lake_centerlines`,
  `ne_10m_rivers_europe`, GeoJSON) in `data/natural_earth/`;
- Figure 3: the GRDC discharge, the Stage 2 feature frame and the published runs;
- Table 3: the published runs (it counts trees and network parameters).

Table 2 lists the inputs of each stage and is not computed.

## Modules

- `common.py`: paths, gauge sets, models, labels.
- `predictions.py`: loads the test forecasts of the published runs, the references and the experiments.
- `metrics.py`: the scores of Section 3.4 (error reduction, rising limb, recession, NSE, large rises).
- `bootstrap.py`: the paired moving-block bootstrap of Section 3.4.
- `style.py`, `maps.py`: figure style; map projection (EPSG:3035) for Figure 1.

## Conventions

- 15 main gauges: the 20 gauges without the five whose records end in 2008 or earlier
  (`common.EARLY_GAUGES`). Stage 3 comparisons also leave out the Poprad, whose soil inputs are constant.
- Scores are computed per gauge; a model's score is the median over the gauges, then the mean over the three
  seeds (42, 43, 44). The reference models without seeds (persistence, linear regressions) have seed 0.
- In `scores_per_gauge.csv`, `arm` is `<model>@<stage>` for the published runs and the references, or the
  name of an experiment.

## Experiments of Figure 4

Six rows of Figure 4 compare the published models with variants trained for the revision: the ANN with the
network gauges on a log scale, one ANN and one LSTM per gauge, the shared ANN fine-tuned per gauge, and the
shared and per-gauge ANN and LSTM with scaled inputs and a simpler loss. Their scores are in `results/`, and
`predictions.EXPERIMENTS` lists where `scores` and `effects` expect their forecasts. The code that trains them
will follow in the next release.
