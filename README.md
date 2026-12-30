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
| `src/` | Feature handling, models, training and evaluation |
| `scripts/prepare_data.py` | GRDC daily files -> `data/processed/discharge_daily.parquet` |
| `scripts/prepare_features.py` | Feature frames of the three stages and the train / validation / test split |
| `scripts/run_experiment.py` | Trains and evaluates one configuration |
| `scripts/run_train.py` | Runs a suite of configurations |
| `configs/paper/` | The configurations of the 81 runs in the paper (9 models x 3 stages x seeds 42, 43, 44) |
| `paper/` | Tables and figures of the paper, see [paper/README.md](paper/README.md) |
| `tests/` | Unit tests (`python -m pytest`) |
| `data/processed/` | ERA5 and ERA5-Land inputs at the gauges, split boundaries |

The other files in `configs/`, `docs/` and `scripts/` belong to the benchmark as first built (more models,
a 30-day window, diagnostic plots); the paper does not use them.

## Data

- **Discharge** comes from the Global Runoff Data Centre (GRDC) and may not be redistributed. Request the daily
  series of the 20 gauges in `data/processed/reanalysis_station_metadata.csv` from <https://grdc.bafg.de>,
  put the files in `data/raw/Data_slovakia/` and run `python scripts/prepare_data.py`.
- **Weather and soil inputs** (ERA5, ERA5-Land, from the Open-Meteo archive) are included in
  `data/processed/reanalysis_daily.parquet` and `reanalysis_hydro_daily.parquet`; `scripts/download_*.py`
  rebuild them.
- Nothing derived from the daily discharge is included apart from scores and summary statistics.

## Reproducing the paper

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt torch==2.10.0
.venv/bin/python scripts/prepare_data.py                       # needs the GRDC files
.venv/bin/python scripts/prepare_features.py
.venv/bin/python scripts/run_experiment.py configs/paper/final_w14_vl/ann_weather_w14.json   # one run
```

Each run writes to the `artifact_dir` of its configuration under `runs/`. The networks were trained on an Apple
M-series GPU (PyTorch MPS); results on other hardware can differ slightly. The steps after training are in
[paper/README.md](paper/README.md).

## Licence and citation

Code under the MIT licence ([LICENSE](LICENSE)). Please cite the paper and the archived release
([CITATION.cff](CITATION.cff)).
