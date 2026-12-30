# Models and training

Every value below is read from the configs of the 81 published runs (`configs/paper/`); the code that uses
it is named in the last column. 9 models × 3 input stages × seeds 42, 43, 44. All 81 runs were trained
with this code (`git_commit` 1bc928d in their `training_summary.json`; the release removed unused code
and rewrote docstrings, see the README).

## Neural networks (`ann`, `lstm`, `bilstm`, `nhits`, `patchtst`, `tft`, `xlstm`, `mamba`)

Shared settings:

| Setting | Value | Code |
|---|---|---|
| Scale | ln(1 + Q) per gauge, as a z-score with the gauge's training mean and SD | `prepare_advanced_neural_window_bundle` |
| Output | correction to persistence on that scale for leads 1–3 (`baseline_strategy: persistence`), mapped back to m³/s and clipped at 0 | same; `StationNormalizer.inverse_transform` |
| History sequence | 15 days (*t* − 14 … *t*): discharge, plus every weather channel present for ≥ 75 % of the days (`min_sequence_coverage: 0.75`) | same |
| Static inputs | all other numeric columns (window statistics, rolling sums, network gauges), standardised on the training split; missing → 0 | same |
| Gauge identity | learned embedding, 16 dimensions | the model classes |
| Target-day inputs | calendar features of days *t* + 1 … *t* + 3 | `_build_future_calendar_features` |
| Loss | `trajectory`: MSE of the three leads + 0.45 × MSE of their first differences + 0.12 × MSE of the second difference; lead weights 1.0, 1.2, 1.45 (scaled to mean 1) | `_create_loss_function` |
| Optimiser | AdamW, learning rate 0.001, weight decay 0.0001 | `train_advanced_neural_experiment` |
| Schedule | linear warm-up over the first 10 epochs, then cosine annealing towards 1e-5 (`T_max` = 150 epochs) | same |
| Batches | 512 (training, shuffled), 1024 (evaluation); gradient norm clipped at 1.0; dropout 0.1 | same |
| Stopping | keep the epoch with the lowest validation loss averaged per gauge, then over gauges (`val_loss_station_mean`); no epoch before 11 (`min_epochs`); stop after 25 epochs without improvement; at most 150 | same |
| Device | Apple GPU (PyTorch MPS) | `training_summary.json` |

The 72 network runs stopped after 36–63 epochs; the kept epochs are 11–38.

Per model (`model_name` in the config; classes in `src/models/advanced_neural.py`):

| Model | Class | Settings | Trainable parameters (Stage 2) |
|---|---|---|---|
| `lstm` | `ResidualAdvancedLSTMForecaster` | model_dim 96, hidden_size 128, 2 layers, kernel 5, head 256 | 1,263,924 |
| `nhits` | `ResidualAdvancedNHiTSForecaster` | hidden_dims [512, 384, 256], pool_kernels [1, 2, 4, 8], condition_dim 256 | 6,226,025 |
| `ann` | `ResidualAdvancedANNForecaster` | hidden_dim 640, 4 blocks | 6,716,483 |
| `patchtst` | `ResidualAdvancedPatchTSTForecaster` | model_dim 96, 2 layers, 4 heads, patch 4, stride 2, ff × 4, head 192 | 630,678 |
| `bilstm` | `ResidualAdvancedLSTMForecaster`, bidirectional | as `lstm` | 1,741,364 |
| `tft` | `ResidualAdvancedTemporalFusionTransformerForecaster` | hidden_size 96, 2 LSTM layers, 4 heads, head 192 | 1,075,501 |
| `mamba` | `ResidualAdvancedMambaForecaster` | model_dim 96, 3 blocks, state_dim 48, kernel 5, head 192 | 693,340 |
| `xlstm` | `ResidualAdvancedXLSTMForecaster` | model_dim 96, 3 blocks, kernel 4, head 192 | 1,165,612 |

## XGBoost (`xgboost_scaled`)

| Setting | Value | Code |
|---|---|---|
| Boosters | one per lead (1, 2, 3 days) | `train_direct_xgboost_experiment` |
| Target | ln(1 + Q(*t* + *h*)) as a z-score per gauge (same scale as the networks), mapped back to m³/s | `_fit_direct_target_normalizer` |
| Inputs | every column of the frame except identifiers and targets, in their original units, plus the gauge ID as a categorical feature | `infer_feature_columns`, `_prepare_model_frame` |
| Parameters | `reg:squarederror`, `hist`, learning rate 0.03, max_depth 6, min_child_weight 1.5, subsample 0.9, colsample_bytree 0.8, lambda 1.5, alpha 0 | config |
| Stopping | at most 10,000 rounds; stop after 100 rounds without a lower validation RMSE (on the scaled target) | `xgb.callback.EarlyStopping` in `train_direct_xgboost_experiment` |
| Device | CPU | |

## Outputs of a run

`scripts/run_experiment.py <config>` writes to the config's `artifact_dir`: the model (`model.pt`, or
`h1/ h2/ h3/model.json`), `predictions.parquet` (every split, lead and issue day), `metrics_by_station.csv`,
`metrics_summary.csv`, `training_summary.json` and `config_snapshot.json`; the networks also write
`loss_history.csv`, `stopping_history.csv` and `epoch_metrics.csv`.

## Reproducibility

- Reloading the 81 saved models with this code and predicting the test split again reproduces the saved
  forecasts exactly, and rescoring them with `src/evaluation` reproduces each run's `metrics_by_station.csv`.
- Training a network again on the Apple GPU does not repeat bit for bit: a restarted Mamba run with the same
  seed diverged after a few epochs. The published runs were not retrained for this release.
