# CircWaveNet: A Cycle-Aligned Dual-Branch Convolutional Network for Long-Term Time Series Forecasting

Official PyTorch implementation for multivariate electricity transformer oil temperature forecasting on **ETTh1** ($I=96\text{h} \to O \in \{96\text{h}, 336\text{h}\}$), covering all three project parts:

1. **Question 1**: 2-Layer Encoder-Decoder **LSTM** (`src/models/lstm.py`)
2. **Question 2**: Standard Encoder-Decoder **Transformer** (`src/models/transformer.py`)
3. **Question 3**: Proposed lightweight non-Transformer architecture **CircWaveNet** (`src/models/circwavenet.py`) and its systematic model family (`CircWaveNet-CI`, `CircWaveNet-Direct`, `CircWaveNet-RevIN`, `CircWaveNet-Anchor`, `CircWaveNet-Base`), plus zero-parameter Seasonal Naive baseline **Repeat last 24h** (`src/models/naive.py`).

**Author**: Zhao Shen (Student ID: `20264227077`, Contact: `16638194569@163.com`)

---

## Architecture Overview

![CircWaveNet Architecture](results/figures/fig2_architecture.png)

**CircWaveNet** is a lightweight pure-1D convolutional architecture (only **44,087** params for 96h and **67,747** params for 336h — roughly **1/10** of Transformer) built from three targeted modules:
- **CARN (Cycle-Aligned Recency Normalization)**: Splits the 96h history into $4 \times 24\text{h}$ complete diurnal cycles and aggregates cycle means with learned channel-wise exponential recency weights, tracking seasonal shifts while weakening single-point diurnal phase bias.
- **Dual-Branch 1D Convolutional Backbone**: Separates the slow thermal envelope (modeled by 3-layer WaveNet-style gated dilated causal convolutions + order-preserving temporal projection) from the 24h diurnal residual (folded into a $4 \times 24$ clock ring and modeled via circular 1D convolutions + cross-day evolution).
- **ATLC (Asymmetric Thermal-Lag Coupling)**: Unidirectional 6-load-to-OT causal exponential kernel bank ($M=4$ learnable time constants, 48h lag) with smooth load clamping and near-zero initialized residual injection.

---

## Main Results on ETTh1 (5 Seeds: `42–46`, `mean ± std`, `ddof=1`)

Strict **6:2:2** chronological split (`14,400` unique hourly records), train-only Z-score standardization, independent training for `O=96h` and `O=336h`, forecasting all 7 variables (`HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`).

| Horizon | Model | 7-Var MSE (Std.) | 7-Var MAE (Std.) | OT MSE (Std.) | OT MAE (°C) | OT Bias (°C) | Params |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **96h** | LSTM | `0.8216 ± 0.0513` | `0.6995 ± 0.0327` | `0.6474 ± 0.1577` | `6.86 ± 0.86` | `+6.86 ± 0.86` | 422,023 |
| **96h** | Transformer | `0.6735 ± 0.0949` | `0.6102 ± 0.0735` | `0.3619 ± 0.1651` | `4.85 ± 1.39` | `+4.81 ± 1.44` | 467,207 |
| **96h** | *Repeat last 24h* | `0.5122` | `0.4333` | `0.0715` | `1.93` | `+0.14` | 0 |
| **96h** | CircWaveNet-CI | `0.3725 ± 0.0015` | `0.3940 ± 0.0026` | **`0.0559 ± 0.0005`** | **`1.66 ± 0.01`** | `+0.16 ± 0.12` | 43,233 |
| **96h** | **CircWaveNet (Full)** | **`0.3710 ± 0.0020`** | **`0.3939 ± 0.0019`** | `0.0568 ± 0.0006` | **`1.66 ± 0.01`** | `+0.30 ± 0.03` | **44,087** |
| **336h** | LSTM | `1.0535 ± 0.0715` | `0.8004 ± 0.0303` | `0.6650 ± 0.1038` | `6.82 ± 0.54` | `+6.79 ± 0.54` | 422,023 |
| **336h** | Transformer | `0.9002 ± 0.1269` | `0.7186 ± 0.0573` | `0.9212 ± 0.2079` | `8.17 ± 1.06` | `+8.15 ± 1.07` | 467,207 |
| **336h** | *Repeat last 24h* | `0.6499` | `0.5008` | `0.1108` | `2.42` | `+0.45` | 0 |
| **336h** | CircWaveNet-CI | `0.4546 ± 0.0038` | `0.4398 ± 0.0012` | **`0.0924 ± 0.0017`** | **`2.19 ± 0.02`** | `+0.56 ± 0.07` | 66,893 |
| **336h** | **CircWaveNet (Full)** | **`0.4541 ± 0.0056`** | **`0.4396 ± 0.0022`** | `0.0928 ± 0.0014` | **`2.19 ± 0.02`** | `+0.61 ± 0.06` | **67,747** |

---

## Repository Structure

```text
CircWaveNet-ETTh1/
├── data/                      # ETTh1 chronological 6:2:2 CSV splits
├── src/
│   ├── data.py                # Leak-free data loader & sliding window generator
│   ├── trainer.py             # Shared GPU training, evaluation & logging loop
│   └── models/
│       ├── lstm.py            # Q1: 2-layer Encoder-Decoder LSTM
│       ├── transformer.py     # Q2: Encoder-Decoder Transformer
│       ├── naive.py           # Zero-parameter Repeat last 24h baseline
│       └── circwavenet.py     # Q3: CircWaveNet & normalization/ablation variants
├── scripts/
│   ├── run_experiments.py     # Unified CLI runner for all suites
│   └── verify_results.py      # Print verified 5-seed summary tables
├── results/
│   ├── tables/                # Verified 5-seed CSV/JSON summary tables
│   └── figures/               # Publication-grade vector PDF & 300-dpi PNG figures
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Print verified 5-seed summary tables
python scripts/verify_results.py

# 2. Reproduce Q1 & Q2 baselines (5 seeds x 2 horizons on GPU)
python scripts/run_experiments.py --suite baselines --device cuda

# 3. Reproduce Q3 CircWaveNet (5 seeds x 2 horizons on GPU)
python scripts/run_experiments.py --suite circwavenet --device cuda

# 4. Reproduce 4-way ablation & normalization front-end studies
python scripts/run_experiments.py --suite ablation --device cuda
python scripts/run_experiments.py --suite norm_study --device cuda
```
