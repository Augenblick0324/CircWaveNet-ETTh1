"""Unified experiment runner for Q1 (LSTM), Q2 (Transformer), Q3 (CircWaveNet), ablations, and norm study."""

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data import DATA_DIR, HORIZONS, load_data
from src.models import CircWaveNet, LSTMForecaster, RepeatLastDay, TransformerForecaster, ValueSlopeLoss
from src.trainer import as_tensors, evaluate, set_seed, summarize_metrics, train_model_run


DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def run_baselines(splits, scaler, horizons, seeds, device, out_root):
    for horizon in horizons:
        # Zero-parameter Repeat last 24h reference
        rep_model = RepeatLastDay(horizon).to(device)
        test_data = as_tensors(splits["test"], horizon, device)
        rep_metrics = summarize_metrics("test", evaluate(rep_model, test_data, 128), scaler)
        print(
            f"[Repeat last 24h] h={horizon} test_mse={rep_metrics['test_standardized']['mse']:.4f} "
            f"test_mae={rep_metrics['test_standardized']['mae']:.4f} "
            f"ot_mae={rep_metrics['test_oil_temperature']['mae']:.2f}C",
            flush=True,
        )

    for model_name, cls in (("LSTM", LSTMForecaster), ("Transformer", TransformerForecaster)):
        for horizon in horizons:
            for seed in seeds:
                set_seed(seed)
                run_dir = out_root / "baselines" / model_name.lower() / f"seed_{seed}" / f"horizon_{horizon}"
                train_model_run(
                    model=cls(horizon),
                    model_name=model_name,
                    loss_fn=nn.MSELoss(),
                    splits=splits,
                    scaler=scaler,
                    horizon=horizon,
                    seed=seed,
                    device=device,
                    run_dir=run_dir,
                    epochs=40,
                    patience=8,
                    lr_patience=3,
                )


def run_circwavenet_suite(splits, scaler, horizons, seeds, device, out_root, variants):
    for key, label, kwargs, slope_w in variants:
        for horizon in horizons:
            for seed in seeds:
                set_seed(seed)
                run_dir = out_root / key / f"seed_{seed}" / f"horizon_{horizon}"
                train_model_run(
                    model=CircWaveNet(horizon, **kwargs),
                    model_name=label,
                    loss_fn=ValueSlopeLoss(slope_weight=slope_w),
                    splits=splits,
                    scaler=scaler,
                    horizon=horizon,
                    seed=seed,
                    device=device,
                    run_dir=run_dir,
                    epochs=50,
                    patience=10,
                    lr_patience=4,
                    extra_meta={"variant": key, "model_kwargs": kwargs, "slope_weight": slope_w},
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("baselines", "circwavenet", "ablation", "norm_study", "all"),
        default="circwavenet",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(args.device)
    splits, scaler = load_data(args.data_dir)

    if args.suite in ("baselines", "all"):
        run_baselines(splits, scaler, args.horizons, args.seeds, device, args.output_dir)

    if args.suite in ("circwavenet", "all"):
        run_circwavenet_suite(
            splits, scaler, args.horizons, args.seeds, device, args.output_dir,
            variants=[("circwavenet", "CircWaveNet", {"norm_mode": "carn", "use_phase": True, "use_atlc": True}, 0.05)],
        )

    if args.suite in ("ablation", "all"):
        run_circwavenet_suite(
            splits, scaler, args.horizons, args.seeds, device, args.output_dir / "ablation",
            variants=[
                ("wo_carn", "CircWaveNet-Base", {"norm_mode": "none", "use_phase": True, "use_atlc": True}, 0.05),
                ("wo_phase", "CircWaveNet-Direct", {"norm_mode": "carn", "use_phase": False, "use_atlc": True}, 0.05),
                ("wo_atlc", "CircWaveNet-CI", {"norm_mode": "carn", "use_phase": True, "use_atlc": False}, 0.05),
                ("wo_slope", "CircWaveNet (w/o Slope)", {"norm_mode": "carn", "use_phase": True, "use_atlc": True}, 0.0),
            ],
        )

    if args.suite in ("norm_study", "all"):
        run_circwavenet_suite(
            splits, scaler, args.horizons, args.seeds, device, args.output_dir / "norm_study",
            variants=[
                ("revin", "CircWaveNet-RevIN", {"norm_mode": "revin", "use_phase": True, "use_atlc": True}, 0.05),
                ("last_point", "CircWaveNet-Anchor", {"norm_mode": "last_point", "use_phase": True, "use_atlc": True}, 0.05),
            ],
        )


if __name__ == "__main__":
    main()
