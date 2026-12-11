# BoundCorr

**BoundCorr: Bounded Correction of a Frozen Single-Period Linear Backbone for Multivariate Time Series Forecasting**

PyTorch implementation, configurations, logs and result files for BoundCorr (manuscript in preparation).

<p align="center">
  <img src="figures/fig1_method.png" alt="BoundCorr architecture" width="900">
</p>

## Overview

BoundCorr (bounded correction) adds a small, bounded correction to a trained and frozen SparseTSF-style single-period linear backbone, called **Single**:

- **Single.** A residual 1D convolution, folding of the lookback by one period (24, or 4 on ETTm1/ETTm2), and one shared linear map from lookback segments to forecast segments, applied channel-independently in the RevIN-normalized space. Single is trained first with the MSE loss and then frozen.
- **Low-rank fallback.** A period-free, channel-independent linear map `W_f = A B` of rank 8.
- **Bounded mixture.** The two forecasts are combined as `y = y_Single + alpha * (y_fallback - y_Single)`, where `alpha = tanh(alpha_raw)` is one global scalar shared by all windows and channels. `alpha_raw` starts at 0, so training starts exactly from the frozen Single.
- **Loss and checkpoint selection.** The correction is trained with `MSE + lambda * MAE`, `lambda = 1.0`. Selection uses the validation split only: epoch 0 (the frozen Single) and every later epoch whose validation MAE is not worse than that of the frozen Single are eligible, and the eligible epoch with the lowest validation MSE is selected. If no later epoch is selected, BoundCorr stays identical to Single.

On seven benchmarks with lookback 720 and horizons {96, 192, 336, 720}, averaged over seeds 2026, 2027 and 2028, BoundCorr reduces the average test MSE of the matched Single by 1.29% and the average test MAE by 1.40%. The validation-based selection does not guarantee that the test error is no worse than that of Single (for example, ETTh1 at horizon 96). The added correction uses 6,529 to 11,521 trainable parameters, independent of the number of channels.

## Repository layout

```
.
├── boundcorr/
│   ├── layers.py         # RevIN, SingleFoldExpert (Single), FallbackExpert (low-rank fallback)
│   ├── models.py         # SingleModel, BoundCorr, ModelConfig, build_model
│   ├── data.py           # dataset loaders and chronological splits
│   └── training.py       # training loop, validation-based checkpoint selection, evaluation
├── configs/
│   ├── datasets.json     # dataset sources (pinned revisions), SHA-256, channels, splits, period, batch size
│   └── training.json     # fixed training and selection settings, ablations, hyperparameter grid
├── train.py              # train Single / BoundCorr runs, the formal grid, ablations and the HP search
├── evaluate.py           # evaluate saved checkpoints on the test split
├── prepare_data.py       # download and checksum-verify the benchmark CSVs
├── summarize.py          # recompute the CSV tables in results/ and the per-epoch logs in logs/
├── plot_results.py       # redraw the relative-change plot from results/seed_level_results.csv
├── results/              # per-run JSON files and CSV result tables (see "Results and logs")
├── logs/                 # per-epoch CSV logs of all released runs
├── figures/              # method, relative-change, selected-alpha and validation figures, with captions
├── analysis/             # forecast/spectrum, effective-map and learned-parameter figures
└── tests/                # CPU unit tests for shapes, freezing, initialization and the bounded mixture
```

## Installation

Tested with Python 3.13 and PyTorch 2.15 (CPU) for unit tests and checkpoint evaluation; the released runs were trained on one NVIDIA RTX 3090. Training and evaluation use CUDA when it is available and otherwise run on CPU.

```bash
git clone https://github.com/Veecky29/BoundCorr.git
cd BoundCorr
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Data

The raw datasets are not redistributed in this repository. Download them from their original sources with:

```bash
python prepare_data.py
```

This fetches the seven CSV files into `data/` and verifies each SHA-256 against `configs/datasets.json`:

| Dataset | Channels | Train / validation / test steps | Source |
|---|---:|---|---|
| ETTh1, ETTh2 | 7 | 8,640 / 2,880 / 2,880 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) @ `1d16c8f` |
| ETTm1, ETTm2 | 7 | 34,560 / 11,520 / 11,520 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) @ `1d16c8f` |
| Electricity | 321 | 18,412 / 2,632 / 5,260 | [THUML Time-Series-Library data](https://huggingface.co/datasets/thuml/Time-Series-Library) @ `2b66e59` |
| Traffic | 862 | 12,280 / 1,756 / 3,508 | [THUML Time-Series-Library data](https://huggingface.co/datasets/thuml/Time-Series-Library) @ `2b66e59` |
| Exchange | 8 | 5,311 / 760 / 1,517 | [THUML Time-Series-Library data](https://huggingface.co/datasets/thuml/Time-Series-Library) @ `2b66e59` |

If you already have the CSVs, put them in one folder (subfolders are allowed) and run:

```bash
python prepare_data.py --source-dir /path/to/csv-files
```

The data remain under the terms of their original providers.

**Protocol.** The ETT datasets use fixed borders of 12, 4 and 4 months; Electricity, Traffic and Exchange use a chronological 0.7/0.1/0.2 split. StandardScaler is fitted on the training block only. Validation and test windows keep the preceding 720 observations as context, and every forecast target stays inside its own split. Forecasts are evaluated after inverse RevIN on the dataset-standardized scale, averaged over every test window, channel and step. The last incomplete batch is kept for training, validation and test (`drop_last = False`).

## Training settings

All settings are recorded in `configs/training.json`.

| Setting | Value |
|---|---|
| Lookback / horizons | L = 720; H ∈ {96, 192, 336, 720} |
| Task | multivariate-to-multivariate (features = M) |
| Seeds | 2026, 2027, 2028 |
| Optimizer | Adam, learning rate 1e-3 |
| Single loss | MSE |
| BoundCorr loss | MSE + λ · MAE, λ = 1.0 |
| Epochs / early stopping | max 30, patience 10 |
| Batch size | 64 (ETTh1, ETTh2, ETTm1, ETTm2); 32 (Electricity, Traffic, Exchange) |
| drop_last | False |
| Period length of Single | 24 (ETTh1, ETTh2, Electricity, Traffic, Exchange); 4 (ETTm1, ETTm2) |
| Single residual convolution | enabled; kernel 25 (period 24) or 5 (period 4); no bias |
| Fallback rank | 8 |
| Coefficient | α = tanh(α_raw), α_raw initialized at 0 |
| RevIN | instance normalization along time, affine = False |
| Checkpoint selection (Single) | lowest validation MSE |
| Checkpoint selection (BoundCorr) | eligible if validation MAE ≤ epoch-0 validation MAE + 1e-6; lowest validation MSE among eligible epochs, including epoch 0 |

## Reproducing the experiments

```bash
# formal matched grid: train Single, then BoundCorr from the matching Single checkpoint
python train.py --grid main

# restrict to some datasets, horizons or seeds
python train.py --model both --datasets etth1 --horizons 96 --seeds 2026

# single-seed ablations on Traffic and ETTh1, H=96, seed 2026
python train.py --grid ablation

# validation-only hyperparameter search (rank x lambda x learning rate) on Exchange, Traffic and ETTh1
python train.py --grid hp
```

Results are written to `outputs/<group>/` and checkpoints to `checkpoints/<group>/`. Runs whose result JSON already exists are skipped unless `--overwrite` is given. BoundCorr loads the Single checkpoint of the same dataset, horizon and seed from `checkpoints/single/` (or from `--single-ckpt-dir`). On CPU, retraining ETTh2, H = 96, seed 2026 reproduced the released Single and BoundCorr test metrics exactly; GPU runs can differ slightly.

## Checkpoints

Checkpoints are not committed to this repository. `evaluate.py` evaluates saved Single or BoundCorr checkpoints on the test split and checks the result against the metrics stored in each checkpoint:

```bash
python evaluate.py --checkpoints checkpoints/bounded --datasets etth1 --horizons 96
```

Released Single checkpoints store the Single weights under the `single.` prefix; `evaluate.py` and `BoundCorr.load_frozen_single` read this format.

## Results

Matched comparison of Single and BoundCorr, L = 720. Entries are test MSE and MAE, mean ± sample SD over seeds 2026, 2027 and 2028. Relative changes are computed from the three-seed means; negative values mean lower error with BoundCorr. Values are taken from `results/main_results.csv`.

| Dataset | H | Single MSE | Single MAE | BoundCorr MSE | BoundCorr MAE | MSE change | MAE change |
|---|---:|---:|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.361 ± 0.001 | 0.388 ± 0.000 | 0.365 ± 0.001 | 0.390 ± 0.000 | +1.11% | +0.42% |
| ETTh1 | 192 | 0.401 ± 0.001 | 0.416 ± 0.009 | 0.404 ± 0.003 | 0.413 ± 0.001 | +0.71% | -0.92% |
| ETTh1 | 336 | 0.431 ± 0.001 | 0.427 ± 0.000 | 0.431 ± 0.001 | 0.427 ± 0.000 | 0.00% | 0.00% |
| ETTh1 | 720 | 0.426 ± 0.000 | 0.446 ± 0.000 | 0.426 ± 0.000 | 0.446 ± 0.000 | 0.00% | 0.00% |
| ETTh2 | 96 | 0.285 ± 0.000 | 0.342 ± 0.000 | 0.270 ± 0.002 | 0.331 ± 0.001 | -5.03% | -3.03% |
| ETTh2 | 192 | 0.340 ± 0.002 | 0.378 ± 0.000 | 0.333 ± 0.002 | 0.372 ± 0.001 | -2.04% | -1.48% |
| ETTh2 | 336 | 0.359 ± 0.001 | 0.397 ± 0.001 | 0.358 ± 0.002 | 0.395 ± 0.001 | -0.29% | -0.51% |
| ETTh2 | 720 | 0.381 ± 0.001 | 0.423 ± 0.001 | 0.379 ± 0.000 | 0.421 ± 0.000 | -0.59% | -0.61% |
| ETTm1 | 96 | 0.314 ± 0.002 | 0.356 ± 0.002 | 0.303 ± 0.001 | 0.346 ± 0.001 | -3.51% | -2.73% |
| ETTm1 | 192 | 0.341 ± 0.001 | 0.371 ± 0.001 | 0.334 ± 0.001 | 0.364 ± 0.000 | -2.00% | -1.77% |
| ETTm1 | 336 | 0.369 ± 0.001 | 0.387 ± 0.001 | 0.366 ± 0.004 | 0.384 ± 0.004 | -0.88% | -0.87% |
| ETTm1 | 720 | 0.416 ± 0.002 | 0.413 ± 0.002 | 0.416 ± 0.002 | 0.413 ± 0.002 | 0.00% | 0.00% |
| ETTm2 | 96 | 0.165 ± 0.001 | 0.255 ± 0.000 | 0.160 ± 0.000 | 0.249 ± 0.001 | -2.63% | -2.13% |
| ETTm2 | 192 | 0.217 ± 0.001 | 0.291 ± 0.001 | 0.215 ± 0.000 | 0.288 ± 0.001 | -0.87% | -0.85% |
| ETTm2 | 336 | 0.269 ± 0.000 | 0.326 ± 0.001 | 0.267 ± 0.000 | 0.324 ± 0.000 | -0.74% | -0.72% |
| ETTm2 | 720 | 0.352 ± 0.001 | 0.378 ± 0.000 | 0.352 ± 0.001 | 0.378 ± 0.000 | 0.00% | 0.00% |
| Electricity | 96 | 0.139 ± 0.000 | 0.234 ± 0.000 | 0.134 ± 0.000 | 0.228 ± 0.000 | -3.23% | -2.22% |
| Electricity | 192 | 0.151 ± 0.000 | 0.245 ± 0.000 | 0.149 ± 0.000 | 0.242 ± 0.000 | -1.60% | -1.29% |
| Electricity | 336 | 0.167 ± 0.000 | 0.261 ± 0.001 | 0.164 ± 0.000 | 0.258 ± 0.000 | -1.31% | -1.38% |
| Electricity | 720 | 0.205 ± 0.000 | 0.294 ± 0.001 | 0.205 ± 0.000 | 0.294 ± 0.001 | 0.00% | 0.00% |
| Traffic | 96 | 0.389 ± 0.000 | 0.267 ± 0.000 | 0.387 ± 0.000 | 0.264 ± 0.000 | -0.41% | -1.21% |
| Traffic | 192 | 0.399 ± 0.000 | 0.270 ± 0.000 | 0.398 ± 0.001 | 0.268 ± 0.001 | -0.32% | -0.65% |
| Traffic | 336 | 0.411 ± 0.000 | 0.276 ± 0.001 | 0.411 ± 0.000 | 0.273 ± 0.000 | -0.11% | -1.07% |
| Traffic | 720 | 0.448 ± 0.000 | 0.296 ± 0.000 | 0.448 ± 0.000 | 0.293 ± 0.000 | +0.07% | -0.91% |
| Exchange | 96 | 0.101 ± 0.001 | 0.228 ± 0.001 | 0.084 ± 0.001 | 0.203 ± 0.001 | -17.31% | -10.98% |
| Exchange | 192 | 0.195 ± 0.001 | 0.317 ± 0.001 | 0.175 ± 0.001 | 0.298 ± 0.001 | -10.27% | -6.19% |
| Exchange | 336 | 0.345 ± 0.001 | 0.426 ± 0.002 | 0.319 ± 0.007 | 0.408 ± 0.003 | -7.47% | -4.42% |
| Exchange | 720 | 1.089 ± 0.011 | 0.796 ± 0.004 | 1.089 ± 0.011 | 0.796 ± 0.004 | 0.00% | 0.00% |

Dataset-level summary: the four horizon-specific three-seed means are averaged per dataset, and relative changes are ratios of these averages (`results/dataset_averages.csv`).

| Dataset | Single MSE | BoundCorr MSE | MSE change | Single MAE | BoundCorr MAE | MAE change |
|---|---:|---:|---:|---:|---:|---:|
| ETTh1 | 0.405 | 0.406 | +0.42% | 0.419 | 0.419 | -0.13% |
| ETTh2 | 0.341 | 0.335 | -1.80% | 0.385 | 0.380 | -1.34% |
| ETTm1 | 0.360 | 0.355 | -1.47% | 0.382 | 0.377 | -1.29% |
| ETTm2 | 0.251 | 0.249 | -0.82% | 0.312 | 0.310 | -0.82% |
| Electricity | 0.165 | 0.163 | -1.37% | 0.258 | 0.255 | -1.16% |
| Traffic | 0.412 | 0.411 | -0.18% | 0.277 | 0.274 | -0.96% |
| Exchange | 0.433 | 0.417 | -3.66% | 0.442 | 0.426 | -3.59% |
| All | 0.338 | 0.334 | -1.29% | 0.354 | 0.349 | -1.40% |

Published baseline results at input length 720 for ETTh1, ETTh2, ETTm1, ETTm2, Electricity and Traffic are in `results/timebase_l720_baselines.csv`. They are copied from Table 10 of TimeBase (Huang et al., ICML 2025), where the input length of all models is set to 720. Exchange is not included in that file, because the Exchange results in TimeBase Table 10 are not comparable with the Exchange protocol used here.

## Results and logs

| File | Content |
|---|---|
| `results/runs/single/`, `results/runs/bounded/` | per-run JSON files (metrics and epoch history) of the 84 Single and 84 BoundCorr runs |
| `results/runs/ablation_*/` | per-run JSON files of the three ablations (Traffic and ETTh1, H = 96, seed 2026) |
| `results/runs/hp_*/` | per-run JSON files of the hyperparameter search (Exchange, Traffic and ETTh1, H = 96, seed 2026) |
| `results/runs.csv` | test metrics, selected epoch, selected α and trainable parameters of every matched run |
| `results/seed_level_results.csv` | seed-level test MSE/MAE of Single and BoundCorr with the selected α |
| `results/main_results.csv` | three-seed mean ± SD, relative change and two-sided Welch t-test per dataset and horizon |
| `results/robustness.csv` | BoundCorr seed-level test MSE/MAE with three-seed mean and SD |
| `results/dataset_averages.csv` | dataset-level averages over the four horizons |
| `results/ablation_summary.csv` | ablation results with relative change versus the matched Single |
| `results/hp_search.csv` | hyperparameter configurations ranked by the average relative validation-MSE change versus epoch 0 |
| `results/timebase_l720_baselines.csv` | published baseline results from TimeBase Table 10 (input length 720) |
| `logs/<group>/<run>.csv` | per-epoch training loss, validation MSE/MAE and α |

Some configurations of the hyperparameter search are identical to runs of the main grid or the ablations and were not retrained; `hp_search.csv` records the source run of each entry in its `*_source` columns. The Welch tests use three seeds, have low power and are descriptive. Recompute the tables and run the tests with:

```bash
python summarize.py
python plot_results.py
python -m unittest discover -s tests -v
```

## Acknowledgements

We thank the maintainers of [ETDataset](https://github.com/zhouhaoyi/ETDataset), [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [SparseTSF](https://github.com/lss-1138/SparseTSF).
