# Data and feature frames

## Sources

| Input | Source | In the repository |
|---|---|---|
| Daily discharge, 21 gauges (gauge 6144500, a three-year record, is dropped: 20 remain) | Global Runoff Data Centre (GRDC) | no (may not be redistributed) |
| Gauge coordinates (`lat_pp`, `long_pp`) and catchments | GRDC `stationbasins.geojson`, delivered with the discharge | no |
| Daily ERA5 weather: precipitation, rain, snowfall, precipitation hours, 2 m temperature (mean, max, min) | Open-Meteo archive, model `era5_seamless` | `data/processed/reanalysis_daily.parquet` |
| Daily ERA5 shortwave radiation, 10 m wind speed, FAO reference evapotranspiration | Open-Meteo archive, `era5_seamless` | `data/processed/reanalysis_hydro_daily.parquet` |
| Daily ERA5-Land soil temperature and soil moisture, four layers (0–7, 7–28, 28–100, 100–255 cm) | Open-Meteo archive, `era5_land` | `data/processed/reanalysis_hydro_daily.parquet` |

The weather values are taken at the gauge coordinates, in local time (Europe/Bratislava), from 1984 on.

## Steps

Run from the repository root. Steps 2 and 3 are needed only to download the weather again; their
outputs are in the repository.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `scripts/prepare_data.py` | GRDC files `data/raw/**/*_Q_Day*.txt` | `data/processed/discharge_daily.parquet`: one row per gauge and day, gap-free calendar, GRDC −999 → missing |
| 2 | `scripts/download_reanalysis_data.py` | discharge parquet, `stationbasins.geojson` | `data/raw/reanalysis_open_meteo/`, `reanalysis_daily.parquet`, `reanalysis_station_metadata.csv` |
| 3a | `scripts/download_hydro_enrichment.py` | as step 2 | `data/raw/reanalysis_open_meteo_hydro/era5_seamless/` (radiation, wind, evapotranspiration) |
| 3b | `scripts/download_hydro_era5l_daily.py` | the files of 3a (for the coordinates) | `data/raw/reanalysis_open_meteo_hydro/era5_land/` (soil) |
| 3c | `scripts/assemble_hydro_parquet.py` | the files of 3a and 3b | `reanalysis_hydro_daily.parquet` |
| 4 | `scripts/prepare_features.py` | the three parquets | `data/processed/features/{context,weather,hydro}_w{14,30}_h3.parquet`, `split_boundaries.csv` |

`download_hydro_enrichment.py` also requests ERA5-Land soil variables itself (daily soil temperature and
hourly soil moisture and snow); the files used are those of step 3b. Settings of steps 1 and 2 are in
`configs/data.yaml` and `configs/reanalysis.yaml`.

## Feature frames

One row per gauge and issue day *t* (the last day with an observation); targets are the daily discharge on
days *t* + 1, *t* + 2 and *t* + 3. The paper uses the 14-day frames (`*_w14_h3.parquet`); the 30-day frames are
built too but not used.

| Stage | Frame | Inputs |
|---|---|---|
| 1 | `context` | discharge on days *t* … *t* − 14; window statistics and changes; discharge on days *t* and *t* − 1 at 17 network gauges |
| 2 | `weather` | Stage 1 + the seven ERA5 weather variables, days *t* … *t* − 14, and their 3-, 7- and 14-day sums or means over days *t* − *w* … *t* − 1 |
| 3 | `hydro` | Stage 2 + radiation, wind, evapotranspiration and the eight ERA5-Land soil variables, lagged and aggregated in the same way |

All frames have the same rows (issue days from 1984-01-01 with complete discharge lags and targets) and the
same split: per gauge, the first 70 % of its issue days for training, the next 15 % for validation and the last
15 % for testing (`split_boundaries.csv`). No input is taken from after the issue day; `prepare_features.py`
and the training code refuse frames with such columns.

## Known issues

1. **Poprad (6158100), Stage 3:** its eight ERA5-Land columns are empty in `reanalysis_hydro_daily.parquet`,
   because that file was assembled before the Poprad's ERA5-Land file was downloaded. The frames fill them with
   the training mean, so its soil inputs are constant, and the paper leaves the Poprad out of every comparison
   that involves Stage 3. Running step 3c again today fills them in and gives different Stage 3 frames than the
   published runs used.
2. **Records ending in 2008:** Topľa – Hanušovce (6144400) and Hron – Banská Bystrica (6142650) end on
   2008-10-31; as network gauges they are missing in the later validation and test periods of the other gauges.
3. **Records ending in 2023:** Bodva – Turňa nad Bodvou (6144150), Torysa – Košické Oľšany (6144350),
   Hornád – Ždaňa (6144300) and Bodrog – Streda nad Bodrogom (6144200) end on 2023-12-31.
4. **Split on the issue day:** because the split is keyed on the issue day, up to three training targets per
   gauge fall after the first validation issue day (and likewise between validation and test).

## Checked for this release

From the raw files on disk, steps 1 and 4 rebuild `discharge_daily.parquet` and all six feature frames
byte for byte, and the cached downloads rebuild `reanalysis_daily.parquet` and its station metadata exactly.
`reanalysis_hydro_daily.parquet` rebuilds exactly except for the Poprad's soil columns (issue 1).
