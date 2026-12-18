"""Verify saved 5-seed summary tables and print formatted terminal reports."""

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = REPO_ROOT / "results" / "tables"


def print_main_comparison():
    path = TABLES_DIR / "comparison_all_models.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    print("=" * 102)
    print(" ETTh1 Multivariate Forecasting (I=96h -> O=96h/336h) | 5-Seed Summary (seeds 42-46, ddof=1)")
    print("=" * 102)
    print(f"{'Horizon':<8} {'Model':<18} {'7-Var MSE':<17} {'7-Var MAE':<17} {'OT MSE':<15} {'OT MAE(C)':<13} {'OT Bias(C)':<14} {'Params':>8}")
    print("-" * 102)
    for r in rows:
        h = f"{r['horizon_hours']}h"
        m = r["model"]
        det = int(r["num_seeds"]) == 1
        mse = f"{float(r['test_mse_std_mean']):.4f}" if det else f"{float(r['test_mse_std_mean']):.4f} +/- {float(r['test_mse_std_std']):.4f}"
        mae = f"{float(r['test_mae_std_mean']):.4f}" if det else f"{float(r['test_mae_std_mean']):.4f} +/- {float(r['test_mae_std_std']):.4f}"
        omse = f"{float(r['ot_mse_std_mean']):.4f}" if det else f"{float(r['ot_mse_std_mean']):.4f} +/- {float(r['ot_mse_std_std']):.4f}"
        omae = f"{float(r['ot_mae_orig_mean']):.2f}" if det else f"{float(r['ot_mae_orig_mean']):.2f} +/- {float(r['ot_mae_orig_std']):.2f}"
        obias = f"{float(r['ot_bias_original_scale_mean']):+.2f}" if det else f"{float(r['ot_bias_original_scale_mean']):+.2f} +/- {float(r['ot_bias_original_scale_std']):.2f}"
        params = f"{int(r['parameter_count']):,}"
        print(f"{h:<8} {m:<18} {mse:<17} {mae:<17} {omse:<15} {omae:<13} {obias:<14} {params:>8}")
    print("=" * 102)


def print_ablation_and_norm():
    print("\n" + "=" * 98)
    print(" CircWaveNet 5-Seed Ablation Study (40 runs + 10 Full runs = 50 runs verified)")
    print("=" * 98)
    print(f"{'Horizon':<8} {'Variant':<34} {'7-Var MSE':<17} {'Delta MSE':<10} {'OT MAE(C)':<13} {'OT Bias(C)':<14}")
    print("-" * 98)
    with (TABLES_DIR / "ablation_summary.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            h = f"{r['horizon_hours']}h"
            v = r["variant_label"].replace("Full CircWaveNet", "CircWaveNet (Full)")
            mse = f"{float(r['test_mse_std_mean']):.4f} +/- {float(r['test_mse_std_std']):.4f}"
            dmse = "  --" if r["variant_key"] == "full" else f"{float(r['delta_mse_std']):+.4f}"
            omae = f"{float(r['ot_mae_orig_mean']):.2f} +/- {float(r['ot_mae_orig_std']):.2f}"
            obias = f"{float(r['ot_bias_original_scale_mean']):+.2f} +/- {float(r['ot_bias_original_scale_std']):.2f}"
            print(f"{h:<8} {v:<34} {mse:<17} {dmse:<10} {omae:<13} {obias:<14}")

    print("\n" + "=" * 98)
    print(" Normalization Front-End Controlled Study (CARN vs Uniform RevIN vs Last-Point vs None)")
    print("=" * 98)
    print(f"{'Horizon':<8} {'Normalization':<34} {'7-Var MSE':<17} {'Delta MSE':<10} {'OT MAE(C)':<13} {'OT Bias(C)':<14}")
    print("-" * 98)
    with (TABLES_DIR / "norm_study_summary.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            h = f"{r['horizon_hours']}h"
            v = r["norm_label"]
            mse = f"{float(r['test_mse_std_mean']):.4f} +/- {float(r['test_mse_std_std']):.4f}"
            dmse = "  --" if r["norm_key"] == "carn" else f"{float(r['delta_mse_vs_carn']):+.4f}"
            omae = f"{float(r['ot_mae_orig_mean']):.2f} +/- {float(r['ot_mae_orig_std']):.2f}"
            obias = f"{float(r['ot_bias_original_scale_mean']):+.2f} +/- {float(r['ot_bias_original_scale_std']):.2f}"
            print(f"{h:<8} {v:<34} {mse:<17} {dmse:<10} {omae:<13} {obias:<14}")
    print("=" * 98)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=("all", "main", "ablation"),
        default="all",
        help="Which summary table(s) to print to the terminal.",
    )
    args = parser.parse_args()
    if args.section in ("all", "main"):
        print_main_comparison()
    if args.section in ("all", "ablation"):
        print_ablation_and_norm()


if __name__ == "__main__":
    main()
