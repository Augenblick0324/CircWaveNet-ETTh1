# CircWaveNet: A Cycle-Aligned Dual-Branch Convolutional Network for Long-Term Time Series Forecasting

Official PyTorch implementation for multivariate electricity transformer oil temperature forecasting on **ETTh1** ($I=96\text{h} \to O \in \{96\text{h}, 336\text{h}\}$), covering all three parts of the study:

1. **Question 1**: 2-Layer Encoder–Decoder **LSTM** (`src/models/lstm.py`, `422,023` params)
2. **Question 2**: Pre-LN Encoder–Decoder **Transformer** (`src/models/transformer.py`, `467,207` params)
3. **Question 3**: Lightweight pure-1D convolutional network **CircWaveNet** (`src/models/circwavenet.py`, `44,087` / `67,747` params) and its controlled variants (`CircWaveNet-CI`, `CircWaveNet-Direct`, `CircWaveNet-RevIN`, `CircWaveNet-Anchor`, `CircWaveNet-Base`), together with the zero-parameter seasonal naive baseline **Repeat last 24h** (`src/models/naive.py`).

**Author**: Zhao Shen (Student ID: `20264227077`, E-mail: `16638194569@163.com`)

---

## Overview

Long-term multivariate forecasting of electricity transformers faces both seasonal level shifts and heterogeneous periodic patterns across variables. On ETTh1 under a strict **6:2:2** chronological split (`14,400` unique hourly records; train-only Z-score standardization), encoder–decoder LSTM and Transformer baselines underperform simple 24-hour repetition on the cold-season test split, with average oil temperature (OT) overestimation of `+4.81°C` to `+8.15°C`.

**CircWaveNet** addresses both challenges without self-attention overhead using three modules:
- **CARN (Cycle-Aligned Recency Normalization)**: Computes four complete 24-hour daily means over the 96-hour lookback window and weights them exponentially by recency using 7 trainable channel-wise decay parameters (initialized at $\theta_c = 0.2$, $\approx 57.3\%$ on the most recent day), combined with a local scale ($\epsilon = 0.1$) for reversible normalization that tracks level shifts while reducing diurnal phase bias.
- **Channel-Independent Dual-Branch 1D Convolutional Backbone**: Applies MA-25 decomposition to separate the normalized input into slow envelopes and daily residuals, modeling them with 3-layer WaveNet-style gated causal dilated convolutions ($d \in \{1, 2, 4\}$) + temporal linear projection and circular 1D convolutions ($k \in \{3, 5\}$) along the folded 24-hour phase axis + cross-day projection, respectively.
- **ATLC (Asymmetric Thermal-Lag Coupling)**: A thermal-inertia-inspired unidirectional module that applies 4 learnable causal exponential kernels (48h max lag) over bounded linear and centered quadratic features of the 6 historical and forecast load channels to generate gated lagged residual corrections solely for the OT channel.

### CircWaveNet Architecture

![CircWaveNet Architecture](results/figures/fig2_architecture.png)

### Encoder–Decoder Baselines (Q1 & Q2)

![Baseline Architectures](results/figures/fig2a_baselines_architecture.png)

---

## Experimental Results on ETTh1 (5 Seeds: `42–46`, `mean ± std`, `ddof=1`)

All models are trained independently from scratch for `O = 96h` and `O = 336h` to jointly forecast all 7 variables (`HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`). All 90 formal GPU runs (20 baselines + 10 full CircWaveNet + 40 ablations + 20 normalization controls) have been recompute-verified (`max diff < 1e-5`).

### 1. Main 5-Seed Benchmark Comparison

| Horizon | Model | 7-Var MSE (Std.) | 7-Var MAE (Std.) | OT MSE (Std.) | OT MAE (°C) | OT Bias (°C) | Params | Train Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **96h** | LSTM | `0.8216 ± 0.0513` | `0.6995 ± 0.0327` | `0.6474 ± 0.1577` | `6.86 ± 0.86` | `+6.86 ± 0.86` | 422,023 | `12.1 ± 1.0`* |
| **96h** | Transformer | `0.6735 ± 0.0949` | `0.6102 ± 0.0735` | `0.3619 ± 0.1651` | `4.85 ± 1.39` | `+4.81 ± 1.44` | 467,207 | `17.5 ± 0.9`* |
| **96h** | *Repeat last 24h* | `0.5122` | `0.4333` | `0.0715` | `1.93` | `+0.14` | 0 | `0.0` |
| **96h** | CircWaveNet-CI | `0.3725 ± 0.0015` | `0.3940 ± 0.0026` | **`0.0559 ± 0.0005`** | **`1.66 ± 0.01`** | `+0.16 ± 0.12` | 43,233 | `22.0 ± 4.3`† |
| **96h** | **CircWaveNet** | **`0.3710 ± 0.0020`** | **`0.3939 ± 0.0019`** | `0.0568 ± 0.0006` | **`1.66 ± 0.01`** | `+0.30 ± 0.03` | **44,087** | `25.1 ± 4.8`† |
| **336h** | LSTM | `1.0535 ± 0.0715` | `0.8004 ± 0.0303` | `0.6650 ± 0.1038` | `6.82 ± 0.54` | `+6.79 ± 0.54` | 422,023 | `60.7 ± 10.8`* |
| **336h** | Transformer | `0.9002 ± 0.1269` | `0.7186 ± 0.0573` | `0.9212 ± 0.2079` | `8.17 ± 1.06` | `+8.15 ± 1.07` | 467,207 | `108.3 ± 25.3`* |
| **336h** | *Repeat last 24h* | `0.6499` | `0.5008` | `0.1108` | `2.42` | `+0.45` | 0 | `0.0` |
| **336h** | CircWaveNet-CI | `0.4546 ± 0.0038` | `0.4398 ± 0.0012` | **`0.0924 ± 0.0017`** | **`2.19 ± 0.02`** | `+0.56 ± 0.07` | 66,893 | `18.6 ± 1.2`† |
| **336h** | **CircWaveNet** | **`0.4541 ± 0.0056`** | **`0.4396 ± 0.0022`** | `0.0928 ± 0.0014` | **`2.19 ± 0.02`** | `+0.61 ± 0.06` | **67,747** | `19.7 ± 1.1`† |

*\* Baselines trained on NVIDIA GeForce RTX 5060 Laptop GPU (PyTorch 2.11.0); † CircWaveNet & variants trained on NVIDIA GeForce RTX 3090 (PyTorch 2.10.0).*

![Standardized OT Forecast Comparison](results/figures/fig3_ot_forecast_standardized.png)

### 2. Five-Seed Ablation Study

| Horizon | Variant | 7-Var MSE (Std.) | $\Delta$ MSE | 7-Var MAE (Std.) | OT MAE (°C) | OT Bias (°C) | Params |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **96h** | **CircWaveNet (Full)** | **`0.3710 ± 0.0020`** | — | `0.3939 ± 0.0019` | `1.66 ± 0.01` | `+0.30 ± 0.03` | 44,087 |
| 96h | CircWaveNet-Base (w/o CARN) | `0.3813 ± 0.0039` | `+0.0102` | `0.4034 ± 0.0049` | `2.03 ± 0.23` | `+1.37 ± 0.49` | 44,080 |
| 96h | CircWaveNet-Direct (w/o Phase & Split) | `0.3817 ± 0.0021` | `+0.0107` | `0.4012 ± 0.0030` | `1.66 ± 0.02` | `+0.39 ± 0.14` | 35,422 |
| 96h | CircWaveNet-CI (w/o ATLC) | `0.3725 ± 0.0015` | `+0.0015` | `0.3940 ± 0.0026` | `1.66 ± 0.01` | `+0.16 ± 0.12` | 43,233 |
| 96h | w/o SlopeLoss (pure MSE) | `0.3711 ± 0.0018` | `+0.0000` | `0.3937 ± 0.0017` | `1.66 ± 0.01` | `+0.31 ± 0.04` | 44,087 |
| **336h** | **CircWaveNet (Full)** | **`0.4541 ± 0.0056`** | — | **`0.4396 ± 0.0022`** | `2.19 ± 0.02` | `+0.61 ± 0.06` | 67,747 |
| 336h | CircWaveNet-Base (w/o CARN) | `0.4818 ± 0.0053` | `+0.0277` | `0.4716 ± 0.0052` | `3.55 ± 0.31` | `+2.98 ± 0.81` | 67,740 |
| 336h | CircWaveNet-Direct (w/o Phase & Split) | `0.4759 ± 0.0058` | `+0.0218` | `0.4468 ± 0.0030` | `2.18 ± 0.01` | `+0.55 ± 0.05` | 58,702 |
| 336h | CircWaveNet-CI (w/o ATLC) | `0.4546 ± 0.0038` | `+0.0005` | `0.4398 ± 0.0012` | `2.19 ± 0.02` | `+0.56 ± 0.07` | 66,893 |
| 336h | w/o SlopeLoss (pure MSE) | `0.4541 ± 0.0056` | `+0.0000` | `0.4396 ± 0.0022` | `2.19 ± 0.02` | `+0.61 ± 0.06` | 67,747 |

- **CARN** cuts 97–336h OT MAE by **39.5%** (`3.924°C -> 2.373°C`) relative to no instance normalization.
- **Dual-branch decomposition** primarily benefits the two strongly 24h-periodic load channels (`HUFL`: `-8.0%`, `MUFL`: `-8.4%` MSE at 336h).

### 3. Normalization Front-End Controlled Study

| Horizon | Normalization Variant | 7-Var MSE (Std.) | $\Delta$ MSE | 7-Var MAE (Std.) | OT MSE (Std.) | OT MAE (°C) | OT Bias (°C) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **96h** | **CircWaveNet (CARN)** | **`0.3710 ± 0.0020`** | — | **`0.3939 ± 0.0019`** | **`0.0568 ± 0.0006`** | **`1.66 ± 0.01`** | `+0.30 ± 0.03` |
| 96h | CircWaveNet-RevIN (non-affine uniform) | `0.3738 ± 0.0019` | `+0.0028` | `0.3947 ± 0.0013` | `0.0569 ± 0.0004` | `1.66 ± 0.01` | `+0.29 ± 0.05` |
| 96h | CircWaveNet-Anchor (last-point) | `0.3794 ± 0.0028` | `+0.0084` | `0.3989 ± 0.0027` | `0.0608 ± 0.0022` | `1.73 ± 0.02` | `+0.22 ± 0.35` |
| 96h | CircWaveNet-Base (none) | `0.3813 ± 0.0039` | `+0.0102` | `0.4034 ± 0.0049` | `0.0864 ± 0.0166` | `2.03 ± 0.23` | `+1.37 ± 0.49` |
| **336h** | **CircWaveNet (CARN)** | `0.4541 ± 0.0056` | — | **`0.4396 ± 0.0022`** | **`0.0928 ± 0.0014`** | **`2.19 ± 0.02`** | `+0.61 ± 0.06` |
| 336h | CircWaveNet-RevIN (non-affine uniform) | `0.4565 ± 0.0017` | `+0.0024` | `0.4417 ± 0.0021` | `0.0935 ± 0.0029` | `2.19 ± 0.03` | `+0.62 ± 0.09` |
| 336h | CircWaveNet-Anchor (last-point) | **`0.4538 ± 0.0040`** | `-0.0003` | `0.4432 ± 0.0026` | `0.1063 ± 0.0039` | `2.34 ± 0.04` | `+0.60 ± 0.19` |
| 336h | CircWaveNet-Base (none) | `0.4818 ± 0.0053` | `+0.0277` | `0.4716 ± 0.0052` | `0.2248 ± 0.0322` | `3.55 ± 0.31` | `+2.98 ± 0.81` |

*Paired seed comparisons: CARN outperforms uniform non-affine RevIN on **5/5** seeds at 96h and **3/5** seeds at 336h.*

---

## Repository Structure

```text
CircWaveNet-ETTh1/
├── data/                      # ETTh1 chronological 6:2:2 CSV splits (14,400 unique hourly points)
├── src/
│   ├── data.py                # Leak-free data loader & sliding-window generator
│   ├── trainer.py             # Shared GPU training, evaluation & metrics logging loop
│   └── models/
│       ├── lstm.py            # Q1: 2-layer Encoder-Decoder LSTM
│       ├── transformer.py     # Q2: Pre-LN Encoder-Decoder Transformer
│       ├── naive.py           # Zero-parameter Repeat last 24h seasonal baseline
│       └── circwavenet.py     # Q3: CircWaveNet & ablation/normalization variants
├── scripts/
│   ├── run_experiments.py     # Unified CLI runner for baselines, CircWaveNet, ablations & norm study
│   └── verify_results.py      # Print verified 5-seed summary tables from results/tables/ (no retraining)
├── results/
│   ├── tables/                # Verified 5-seed CSV/JSON summary tables across all 90 GPU runs
│   └── figures/               # Final report vector PDFs, 300-dpi PNGs & terminal output screenshots
├── LICENSE                    # MIT License
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Print verified 5-seed summary tables (matches Appendix B screenshots; does not retrain)
python scripts/verify_results.py --section main
python scripts/verify_results.py --section ablation

# 2. Reproduce Q1 & Q2 baselines (5 seeds x 2 horizons on GPU)
python scripts/run_experiments.py --suite baselines --device cuda

# 3. Reproduce Q3 CircWaveNet (5 seeds x 2 horizons on GPU)
python scripts/run_experiments.py --suite circwavenet --device cuda

# 4. Reproduce 4-way ablation & normalization front-end controlled studies
python scripts/run_experiments.py --suite ablation --device cuda
python scripts/run_experiments.py --suite norm_study --device cuda
```

---

## License

This project is released under the [MIT License](LICENSE).
