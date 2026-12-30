# forecast_benchmark

Code for the paper

> Almikaeel, W., Červeňanská, M., Šulek, P., Šoltész, A. *What limits data-driven discharge forecasts?
> Input data, model design and catchment response in Slovakia.* Submitted to the Journal of Hydrology:
> Regional Studies.

The benchmark forecasts daily discharge one to three days ahead at 20 Slovak gauges with nine models
(XGBoost, LSTM, N-HiTS, ANN, PatchTST, BiLSTM, TFT, Mamba, xLSTM) and three input stages: discharge only,
plus weather (ERA5), plus land surface (ERA5-Land). All models share one set of feature frames, splits and
training settings.

## Contents

| Path | What it holds |
|---|---|
| `scripts/prepare_data.py` | GRDC daily files -> `data/processed/discharge_daily.parquet` |
| `scripts/download_*.py`, `scripts/assemble_hydro_parquet.py` | Download of the ERA5 and ERA5-Land inputs (already included) |
| `scripts/prepare_features.py` | Feature frames of the three input stages and the train / validation / test split |
| `scripts/run_experiment.py` | Trains, predicts and scores one model from one config |
| `scripts/run_train.py` | Trains a suite (models x stages) from the base configs in `configs/` |
| `configs/paper/` | The resolved configs of the 81 published runs (9 models x 3 stages x seeds 42, 43, 44) |
| `src/data/` | Open-Meteo download |
| `src/models/`, `src/training/` | The eight networks; training of XGBoost and of the networks |
| `src/evaluation/` | Scores per gauge and lead time |
| `paper/` | Tables and figures of the paper, see [paper/README.md](paper/README.md) |
| `docs/` | [Data and feature frames](docs/data.md); [models and training settings](docs/models.md) |
| `tests/` | Unit tests (`python -m pytest`); the data tests run only when the data are present |

The training, data and evaluation code is the code that trained the published runs (commit `1bc928d`,
recorded in every run's `training_summary.json`), with unused models, plots and options removed and the
comments corrected. Apart from docstrings, every kept function in `src/` is unchanged, except that the two
functions that build and train the networks no longer list the removed models; the launchers
`run_experiment.py` and `run_train.py` lost their branches for the removed models and plots.

## Data

- **Discharge** comes from the Global Runoff Data Centre (GRDC) and may not be redistributed. Request the daily
  series of the 21 gauges in `data/processed/reanalysis_station_metadata.csv` (one is dropped, leaving 20)
  from <https://grdc.bafg.de>, put the files and `stationbasins.geojson` in `data/raw/Data_slovakia/` and run
  `python scripts/prepare_data.py`.
- **Weather and soil inputs** (ERA5, ERA5-Land, from the Open-Meteo archive) are included in
  `data/processed/reanalysis_daily.parquet` and `reanalysis_hydro_daily.parquet`. The scripts that downloaded
  them are included too; see [docs/data.md](docs/data.md), also for the known data issues.
- Nothing derived from the daily discharge is included apart from scores and summary statistics.

## Reproducing the paper

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt torch==2.10.0
.venv/bin/python scripts/prepare_data.py                       # needs the GRDC files
.venv/bin/python scripts/prepare_features.py
.venv/bin/python scripts/run_experiment.py configs/paper/final_w14_vl/ann_weather_w14.json   # one run
```

Each run writes to the `artifact_dir` of its config under `runs/`. The networks were trained on an Apple
M-series GPU (PyTorch MPS), which is not bit-for-bit repeatable, so a retrained network is not expected to
equal the published one exactly. The published runs were not retrained for this release. The steps after training are in
[paper/README.md](paper/README.md) (`python -m paper` runs them all).

### Checked for this release

- `prepare_data.py` and `prepare_features.py` rebuild the discharge parquet and all feature frames byte for
  byte from the raw files.
- Reloading the 81 saved models and predicting the test split again gives the saved forecasts exactly;
  rescoring them gives the saved per-gauge metrics.
- From the saved forecasts, `python -m paper` reproduces every cell of Tables 1, 3 and 4 and the values of
  Figures 2–5.

## Licence and citation

Code under the MIT licence ([LICENSE](LICENSE)). Please cite the paper and the archived release
([CITATION.cff](CITATION.cff)).
