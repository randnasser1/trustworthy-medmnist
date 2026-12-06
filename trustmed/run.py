"""One-command experiment: train, calibrate, evaluate under shift, write results and figures.

    python -m trustmed.run --config configs/bloodmnist_28.yaml
    python -m trustmed.run --config configs/bloodmnist_28.yaml --set train.epochs=50 data.size=64
    python -m trustmed.run --config configs/bloodmnist_28.yaml --eval-only   # reuse model.pt

Everything lands in runs/<name>/: config.yaml, model.pt, history.csv,
temperature.json, results.csv, predictions.npz and figures/*.png.
"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Optional, Sequence

import matplotlib
import numpy as np
import pandas as pd
import torch

from .config import Config, load_config, save_config
from .data import MedMNISTData, load_medmnist
from .evaluate import (
    calibrate_temperature,
    clean_table,
    evaluate_under_shift,
    save_predictions,
    shift_table,
)
from .models import build_model
from .plots import make_figures, plot_training_curves, save_figure
from .train import train_model
from .utils import pick_device, seed_everything


def describe(data: MedMNISTData) -> str:
    counts = np.bincount(data.train.labels.numpy(), minlength=data.n_classes)
    lines = [
        f"{data.name} at {data.size}px, {data.n_channels} channel(s), task: {data.task}",
        f"train {len(data.train):,} | val {len(data.val):,} | test {len(data.test):,}",
        "train class counts: "
        + ", ".join(f"{name} {n:,}" for name, n in zip(data.class_names, counts)),
    ]
    return "\n".join(lines)


def run_experiment(
    cfg: Config, eval_only: bool = False, log: Callable[[str], None] = print
) -> pd.DataFrame:
    seed_everything(cfg.seed)
    device = pick_device()
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    log(f"Run directory: {out.resolve()}\nDevice: {device}")

    data = load_medmnist(cfg.data, cfg.seed)
    log(describe(data))
    model = build_model(cfg.model, data.n_classes, data.n_channels, data.size).to(device)

    checkpoint = out / "model.pt"
    if eval_only:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        log(f"Loaded {checkpoint}")
    else:
        history = train_model(model, data, cfg, device, log)
        history.to_csv(out / "history.csv", index=False)
        torch.save(model.state_dict(), checkpoint)
        save_figure(plot_training_curves(history), out / "figures" / "training_curves.png")

    calibration = calibrate_temperature(model, data.val, cfg, device)
    (out / "temperature.json").write_text(json.dumps(calibration, indent=2))
    log(
        f"Temperature {calibration['temperature']:.3f}: val NLL "
        f"{calibration['val_nll_before']:.4f} -> {calibration['val_nll_after']:.4f}, val ECE "
        f"{calibration['val_ece_before']:.4f} -> {calibration['val_ece_after']:.4f}"
    )

    results, predictions = evaluate_under_shift(
        model, data.test, calibration["temperature"], cfg, device, log
    )
    labels = data.test.labels.numpy()
    results.to_csv(out / "results.csv", index=False)
    save_predictions(out / "predictions.npz", predictions, labels)
    make_figures(
        results, predictions, labels, data.test.images,
        cfg.shift.corruptions, cfg.shift.severities, out / "figures",
        n_bins=cfg.eval.n_bins, reliability_severity=cfg.eval.reliability_severity,
        seed=cfg.shift.seed,
    )

    log("\nClean test set:\n" + clean_table(results).to_string(float_format="{:.4f}".format))
    log(
        "\nECE averaged over corruption types (severity 0 = clean):\n"
        + shift_table(results, "ece").to_string(float_format="{:.4f}".format)
    )
    log(f"\nSaved results and figures to {out.resolve()}")
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/bloodmnist_28.yaml", help="YAML config file")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="override config values, e.g. train.epochs=5 data.name=dermamnist",
    )
    parser.add_argument("--eval-only", action="store_true", help="skip training and load model.pt")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")  # the CLI only writes files
    run_experiment(load_config(args.config, args.set), eval_only=args.eval_only)


if __name__ == "__main__":
    main()
