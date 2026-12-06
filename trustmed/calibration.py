"""Calibration metrics and temperature scaling.

Metrics work on predicted probabilities (N x K numpy arrays), not logits, so
that MC dropout, whose output is an average of softmax samples, is scored by
the same code as the single-pass models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    return float((probs.argmax(1) == labels).mean())


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood of the true class."""
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], eps, None)).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance to the one-hot label (0 is best, 2 worst)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(1).mean())


@dataclass
class ReliabilityBins:
    edges: np.ndarray  # n_bins + 1
    counts: np.ndarray  # samples per bin
    accuracy: np.ndarray  # fraction correct per bin (nan if empty)
    confidence: np.ndarray  # mean top-label confidence per bin (nan if empty)

    @property
    def ece(self) -> float:
        filled = self.counts > 0
        weights = self.counts[filled] / self.counts.sum()
        return float((weights * np.abs(self.accuracy[filled] - self.confidence[filled])).sum())


def reliability_bins(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, strategy: str = "uniform"
) -> ReliabilityBins:
    """Bin predictions by top-label confidence.

    ``uniform`` uses equal-width bins on [0, 1] (the usual ECE, Guo et al. 2017).
    ``quantile`` uses equal-mass bins (Nixon et al. 2019), which gives every bin
    the same number of samples and so is less dominated by the top bin.
    Bins are closed on the right: (lo, hi].
    """
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(np.float64)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        raise ValueError(f"strategy must be 'uniform' or 'quantile', got {strategy!r}")
    idx = np.clip(np.searchsorted(edges[1:-1], conf, side="left"), 0, n_bins - 1)

    counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.bincount(idx, weights=correct, minlength=n_bins) / counts
        mean_conf = np.bincount(idx, weights=conf, minlength=n_bins) / counts
    return ReliabilityBins(edges, counts, acc, mean_conf)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Expected calibration error (top-label): sum_b |B_b|/N * |acc(B_b) - conf(B_b)|."""
    return reliability_bins(probs, labels, n_bins, strategy).ece


def summarize(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    return {
        "accuracy": accuracy(probs, labels),
        "ece": ece(probs, labels, n_bins, "uniform"),
        "ece_equal_mass": ece(probs, labels, n_bins, "quantile"),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
        "mean_confidence": float(probs.max(1).mean()),
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> float:
    """Fit one temperature T > 0 that minimises NLL of softmax(logits / T).

    Guo et al. (2017). Fit on held-out validation logits; T does not change the
    argmax, so accuracy is untouched. Optimised over log T to keep T positive.
    """
    logits = logits.detach().double().cpu()
    labels = labels.detach().long().cpu()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_t], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def softmax_np(logits: torch.Tensor, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(logits.double() / temperature, dim=1).numpy()
