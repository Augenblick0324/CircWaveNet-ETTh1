"""Shared GPU training, evaluation, and logging utilities."""

import csv
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import HISTORY, VARIABLES, make_windows


OT_INDEX = VARIABLES.index("OT")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_tensors(series, horizon: int, device: torch.device):
    inputs, targets = make_windows(series, horizon)
    return tuple(
        torch.tensor(np.ascontiguousarray(arr), dtype=torch.float32, device=device)
        for arr in (inputs, targets)
    )


@torch.inference_mode()
def evaluate(model: nn.Module, data, batch_size: int):
    model.eval()
    inputs, targets = data
    variable_count = targets.shape[-1]
    squared_error = torch.zeros(variable_count, device=targets.device)
    absolute_error = torch.zeros_like(squared_error)
    oil_signed_error = torch.zeros(targets.shape[1], device=targets.device)
    oil_absolute_error = torch.zeros_like(oil_signed_error)
    for features, truth in zip(inputs.split(batch_size), targets.split(batch_size), strict=True):
        error = model(features) - truth
        squared_error += error.square().sum(dim=(0, 1))
        absolute_error += error.abs().sum(dim=(0, 1))
        oil_error = error[..., OT_INDEX]
        oil_signed_error += oil_error.sum(dim=0)
        oil_absolute_error += oil_error.abs().sum(dim=0)

    count = targets.shape[0] * targets.shape[1]
    return {
        "mse": (squared_error / count).cpu().numpy(),
        "mae": (absolute_error / count).cpu().numpy(),
        "oil_bias_by_lead": (oil_signed_error / len(inputs)).cpu().numpy(),
        "oil_mae_by_lead": (oil_absolute_error / len(inputs)).cpu().numpy(),
    }


def summarize_metrics(split: str, metrics: dict, scaler):
    mse, mae = metrics["mse"], metrics["mae"]
    orig_mse = mse * (scaler.scale ** 2)
    orig_mae = mae * scaler.scale
    oil_scale = scaler.scale[OT_INDEX]
    oil_bias = metrics["oil_bias_by_lead"] * oil_scale
    oil_mae = metrics["oil_mae_by_lead"] * oil_scale
    return {
        f"{split}_standardized": {"mse": float(mse.mean()), "mae": float(mae.mean())},
        f"{split}_original_scale": {"mse": float(orig_mse.mean()), "mae": float(orig_mae.mean())},
        f"{split}_standardized_by_variable": {
            name: {"mse": float(mse[i]), "mae": float(mae[i])} for i, name in enumerate(VARIABLES)
        },
        f"{split}_original_scale_by_variable": {
            name: {"mse": float(orig_mse[i]), "mae": float(orig_mae[i])}
            for i, name in enumerate(VARIABLES)
        },
        f"{split}_oil_temperature": {
            "mae": float(oil_mae.mean()),
            "bias": float(oil_bias.mean()),
            "by_lead_hours": {
                f"{start + 1}-{stop}": {
                    "mae": float(oil_mae[start:stop].mean()),
                    "bias": float(oil_bias[start:stop].mean()),
                }
                for start, stop in ((0, 24), (24, 96), (96, len(oil_mae)))
                if start < stop
            },
        },
        f"{split}_ot_bias_original_scale": float(oil_bias.mean()),
    }


def save_oil_temperature_example(path: Path, model: nn.Module, data, series, scaler, horizon: int):
    inputs, targets = data
    model.eval()
    with torch.inference_mode():
        forecast_norm = model(inputs[:1])[0].cpu().numpy()

    history_norm = inputs[0].cpu().numpy()
    truth_norm = targets[0].cpu().numpy()
    history_orig = scaler.inverse_transform(history_norm)[:, -1]
    truth_orig = scaler.inverse_transform(truth_norm)[:, -1]
    forecast_orig = scaler.inverse_transform(forecast_norm)[:, -1]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp", "step", "observed_ot", "predicted_ot",
            "observed_ot_norm", "predicted_ot_norm",
        ])
        for step, date in enumerate(series.dates[: HISTORY + horizon]):
            if step < HISTORY:
                writer.writerow([str(date), step - HISTORY, history_orig[step], "", float(history_norm[step, -1]), ""])
            else:
                idx = step - HISTORY
                writer.writerow([
                    str(date), idx, truth_orig[idx], forecast_orig[idx],
                    float(truth_norm[idx, -1]), float(forecast_norm[idx, -1]),
                ])


def train_model_run(
    *,
    model: nn.Module,
    model_name: str,
    loss_fn: nn.Module,
    splits: dict,
    scaler,
    horizon: int,
    seed: int,
    device: torch.device,
    run_dir: Path,
    epochs: int = 40,
    patience: int = 8,
    lr_patience: int = 3,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    extra_meta: dict | None = None,
):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, lr_patience), min_lr=1e-5
    )

    train_data = as_tensors(splits["train"], horizon, device)
    val_data = as_tensors(splits["validation"], horizon, device)
    inputs, targets = train_data

    best_mse = math.inf
    best_state = None
    best_epoch = 0
    epoch_metrics = []

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(inputs), device=device)
        total_loss = torch.zeros((), device=device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs[indices]), targets[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.detach() * len(indices)

        validation = evaluate(model, val_data, batch_size)
        train_loss = total_loss.item() / len(inputs)
        val_mse = float(validation["mse"].mean())
        val_mae = float(validation["mae"].mean())
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_mse)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        epoch_metrics.append({
            "epoch": epoch, "lr": current_lr, "train_loss": train_loss,
            "validation_mse": val_mse, "validation_mae": val_mae, "seconds": elapsed,
        })
        print(
            f"[{model_name}] h={horizon} seed={seed} ep={epoch:02d} lr={current_lr:.2e} "
            f"train_loss={train_loss:.6f} val_mse={val_mse:.6f} {elapsed:.2f}s",
            flush=True,
        )
        if val_mse < best_mse:
            best_mse = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    test_data = as_tensors(splits["test"], horizon, device)
    result = {
        "model": model_name,
        "history": HISTORY,
        "horizon": horizon,
        "seed": seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "total_train_seconds": float(sum(e["seconds"] for e in epoch_metrics)),
        "avg_epoch_seconds": float(sum(e["seconds"] for e in epoch_metrics) / len(epoch_metrics)),
        "variables": list(VARIABLES),
        "epochs": epoch_metrics,
        **(extra_meta or {}),
    }
    for split_name, split_data in (("validation", val_data), ("test", test_data)):
        result.update(summarize_metrics(split_name, evaluate(model, split_data, batch_size), scaler))

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, run_dir / "model.pt")
    save_oil_temperature_example(run_dir / "oil_temperature.csv", model, test_data, splits["test"], scaler, horizon)
    if hasattr(model, "export_atlc_physics"):
        atlc_stats = model.export_atlc_physics()
        if atlc_stats is not None:
            (run_dir / "atlc_physics.json").write_text(json.dumps(atlc_stats, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    del model, optimizer, scheduler, train_data, val_data, test_data
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
