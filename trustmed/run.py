"""One-command experiment: train, calibrate, evaluate under shift, write results and figures.

    python -m trustmed.run --config configs/bloodmnist_28.yaml
    python -m trustmed.run --config configs/bloodmnist_28.yaml --set train.epochs=50 data.size=64
    python -m trustmed.run --config configs/bloodmnist_28.yaml --eval-only   # reuse model.pt

Everything lands in runs/<name>/: config.yaml, model.pt (unless
save_model=false), history.csv, temperature.json, results.csv, predictions.npz
and figures/*.png; with eval.ood_dataset set, also ood.json and
ood_predictions.npz; with eval.gradcam, figures/gradcam.png.
"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import Config, load_config, save_config
from .corruptions import CORRUPTION_LABELS, corrupt
from .data import MedMNISTData, load_medmnist, load_ood_images
from .evaluate import (
    calibrate_temperature,
    clean_table,
    evaluate_ood,
    evaluate_under_shift,
    save_predictions,
    shift_table,
)
from .explain import grad_cam, pick_examples
from .models import ResNet18, build_model
from .plots import make_figures, plot_gradcam, plot_training_curves, save_figure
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


def _short(name: str) -> str:
    return name.split("(")[0].strip()[:16]


def gradcam_figure(
    model: ResNet18, data: MedMNISTData, cfg: Config, device: torch.device, n: int = 4
) -> plt.Figure:
    """Grad-CAM for random correct and the most confidently wrong predictions,
    on the clean test set and on one corrupted version of it."""
    conditions = [("clean", 0), (cfg.eval.gradcam_corruption, cfg.eval.gradcam_severity)]
    labels_all = data.test.labels.numpy()
    sections = []
    for corruption, severity in conditions:
        images = corrupt(data.test.images, corruption, severity, seed=cfg.shift.seed)
        _, probs = grad_cam(model, images, device)
        picks = pick_examples(probs, labels_all, n=n, seed=cfg.seed)
        label = "Clean" if severity == 0 else f"{CORRUPTION_LABELS[corruption]} s{severity}"
        for kind, idx in picks.items():
            if len(idx) == 0:
                continue
            idx_t = torch.as_tensor(idx)
            maps, p = grad_cam(model, images[idx_t], device)
            captions = [
                f"true {_short(data.class_names[t])}\npred {_short(data.class_names[q.argmax()])} {q.max():.0%}"
                for t, q in zip(labels_all[idx], p)
            ]
            sections.append((f"{label}\n{kind}", images[idx_t], maps, captions))
    return plot_gradcam(sections)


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
        if cfg.save_model:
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

    if cfg.eval.ood_dataset:
        ood_images = load_ood_images(cfg.data, cfg.eval.ood_dataset, data.n_channels, cfg.seed)
        scores, ood_probs = evaluate_ood(
            model, ood_images, predictions, calibration["temperature"], cfg, device
        )
        (out / "ood.json").write_text(
            json.dumps({"dataset": cfg.eval.ood_dataset, "auroc": scores}, indent=2)
        )
        np.savez_compressed(out / "ood_predictions.npz", **ood_probs)
        log(
            f"OOD AUROC vs {cfg.eval.ood_dataset} ({len(ood_images):,} images): "
            + ", ".join(f"{m} {v:.4f}" for m, v in scores.items())
        )

    if cfg.eval.gradcam and isinstance(model, ResNet18):
        fig = gradcam_figure(model, data, cfg, device)
        save_figure(fig, out / "figures" / "gradcam.png")
        plt.close(fig)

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
