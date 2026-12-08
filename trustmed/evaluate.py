"""Predictions, temperature fitting, the clean + corrupted evaluation grid, and OOD scoring."""

from __future__ import annotations

import contextlib
import time
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .calibration import ece, fit_temperature, nll, ood_auroc, softmax_np, summarize
from .config import Config
from .corruptions import CORRUPTION_LABELS, SEVERITY_PARAMS, corrupt
from .data import Split, to_float
from .models import enable_mc_dropout

METHODS = ("baseline", "temperature_scaling", "mc_dropout")  # computed per trained model
ENSEMBLE = "deep_ensemble"  # computed across seeds by trustmed.report
ALL_METHODS = METHODS + (ENSEMBLE,)
METHOD_LABELS = {
    "baseline": "Baseline (softmax)",
    "temperature_scaling": "Temperature scaling",
    "mc_dropout": "MC dropout",
    ENSEMBLE: "Deep ensemble",
}
TABLE_METRICS = [
    "accuracy", "ece", "ece_equal_mass", "nll", "brier", "mean_confidence",
    "misclf_auroc", "aurc", "acc_cov90", "acc_cov80",
]

Predictions = Dict[Tuple[str, int, str], np.ndarray]


def _autocast(device: torch.device, amp: bool):
    if amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
    amp: bool = False,
) -> torch.Tensor:
    """Deterministic forward pass (dropout off). Returns float32 logits on CPU."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        with _autocast(device, amp):
            logits = model(to_float(images[i : i + batch_size], device))
        out.append(logits.float().cpu())
    return torch.cat(out)


@torch.no_grad()
def predict_mc_dropout(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    n_samples: int = 20,
    batch_size: int = 512,
    seed: int = 0,
    amp: bool = False,
) -> np.ndarray:
    """Mean softmax over ``n_samples`` stochastic passes with dropout on (Gal & Ghahramani, 2016).

    Seeds torch's global RNG so the dropout masks, and the result, are repeatable.
    """
    enable_mc_dropout(model)
    torch.manual_seed(seed)
    try:
        chunks = []
        for i in range(0, len(images), batch_size):
            x = to_float(images[i : i + batch_size], device)
            total = torch.zeros(len(x), model.fc.out_features, device=device)
            for _ in range(n_samples):
                with _autocast(device, amp):
                    logits = model(x)
                total += torch.softmax(logits.float(), dim=1)
            chunks.append((total / n_samples).cpu().double())
    finally:
        model.eval()
    return torch.cat(chunks).numpy()


def predict_all_methods(
    model: nn.Module,
    images: torch.Tensor,
    temperature: float,
    cfg: Config,
    device: torch.device,
    mc_seed: int,
) -> Dict[str, np.ndarray]:
    """Probabilities from the softmax, the temperature-scaled softmax and MC dropout."""
    logits = predict_logits(model, images, device, cfg.eval.batch_size, cfg.train.amp)
    return {
        "baseline": softmax_np(logits),
        "temperature_scaling": softmax_np(logits, temperature),
        "mc_dropout": predict_mc_dropout(
            model, images, device, cfg.eval.mc_samples, cfg.eval.batch_size, mc_seed, cfg.train.amp
        ),
    }


def calibrate_temperature(
    model: nn.Module, val: Split, cfg: Config, device: torch.device
) -> dict:
    """Fit the temperature on the clean validation split; report val NLL/ECE before and after."""
    logits = predict_logits(model, val.images, device, cfg.eval.batch_size, cfg.train.amp)
    labels = val.labels.numpy()
    temperature = fit_temperature(logits, val.labels)
    before, after = softmax_np(logits), softmax_np(logits, temperature)
    return {
        "temperature": temperature,
        "val_nll_before": nll(before, labels),
        "val_nll_after": nll(after, labels),
        "val_ece_before": ece(before, labels, cfg.eval.n_bins),
        "val_ece_after": ece(after, labels, cfg.eval.n_bins),
    }


def evaluate_under_shift(
    model: nn.Module,
    test: Split,
    temperature: float,
    cfg: Config,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> Tuple[pd.DataFrame, Predictions]:
    """Score every method on the clean test set and on each corruption x severity.

    The temperature is fitted on clean validation data only, as it would be in
    deployment: the question is whether calibration learned in-distribution
    survives the shift.
    """
    unknown = [c for c in cfg.shift.corruptions if c not in SEVERITY_PARAMS]
    if unknown:
        raise ValueError(f"Unknown corruptions {unknown}. Options: {list(SEVERITY_PARAMS)}")

    labels = test.labels.numpy()
    conditions = [("clean", 0)] + [
        (c, s) for c in cfg.shift.corruptions for s in cfg.shift.severities
    ]
    rows, predictions = [], {}
    for i, (corruption, severity) in enumerate(conditions):
        start = time.time()
        images = (
            corrupt(test.images, corruption, severity, seed=cfg.shift.seed)
            if severity
            else test.images
        )
        probs = predict_all_methods(model, images, temperature, cfg, device, mc_seed=cfg.seed + i)
        for method, p in probs.items():
            predictions[(corruption, severity, method)] = p.astype(np.float32)
            rows.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    "method": method,
                    **summarize(p, labels, cfg.eval.n_bins),
                }
            )
        base, ts, mc = rows[-3:]
        log(
            f"{CORRUPTION_LABELS[corruption]:<15} s{severity}  "
            f"acc {base['accuracy']:.3f} (MC {mc['accuracy']:.3f})  "
            f"ECE base/TS/MC {base['ece']:.3f}/{ts['ece']:.3f}/{mc['ece']:.3f}  "
            f"AUROC base {base['misclf_auroc']:.3f}  "
            f"({time.time() - start:.1f}s)"
        )
    return pd.DataFrame(rows), predictions


def evaluate_ood(
    model: nn.Module,
    ood_images: torch.Tensor,
    clean_predictions: Predictions,
    temperature: float,
    cfg: Config,
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """AUROC for telling the clean test set (positives) from another dataset's
    test images (negatives) by confidence, for each method."""
    probs = predict_all_methods(model, ood_images, temperature, cfg, device, mc_seed=cfg.seed + 10_000)
    scores = {
        method: ood_auroc(clean_predictions[("clean", 0, method)], p) for method, p in probs.items()
    }
    return scores, {m: p.astype(np.float32) for m, p in probs.items()}


def clean_table(results: pd.DataFrame) -> pd.DataFrame:
    clean = results[results.corruption == "clean"].set_index("method")
    metrics = [m for m in TABLE_METRICS if m in clean.columns]
    return clean.loc[[m for m in ALL_METHODS if m in clean.index], metrics]


def shift_table(results: pd.DataFrame, metric: str = "ece") -> pd.DataFrame:
    """``metric`` averaged over corruption types, per severity (0 = clean) and method."""
    table = results.pivot_table(index="severity", columns="method", values=metric, aggfunc="mean")
    return table[[m for m in ALL_METHODS if m in table.columns]]


def save_predictions(path, predictions: Predictions, labels: np.ndarray) -> None:
    arrays = {"labels": labels}
    for (corruption, severity, method), probs in predictions.items():
        arrays[f"{corruption}__{severity}__{method}"] = probs
    np.savez_compressed(path, **arrays)


def load_predictions(path) -> Tuple[Predictions, np.ndarray]:
    with np.load(path) as f:
        labels = f["labels"]
        predictions = {}
        for key in f.files:
            if key == "labels":
                continue
            corruption, severity, method = key.split("__")
            predictions[(corruption, int(severity), method)] = f[key]
    return predictions, labels
