"""Calibration, selective-prediction and detection metrics, and temperature scaling.

Metrics work on predicted probabilities (N x K numpy arrays), not logits, so
that MC dropout and deep ensembles, whose outputs are averages of softmax
samples, are scored by the same code as the single-pass models. Every
uncertainty score here is the top-class probability (maximum softmax
probability, Hendrycks & Gimpel 2017), so the methods are compared on the
quality of their probabilities alone.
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


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values share the average of their ranks."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2.0)[inverse]


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Area under the ROC curve for scores where positives should score higher.

    Equals P(score of a random positive > score of a random negative), ties
    counting one half (the Mann-Whitney U statistic). NaN if either set is empty.
    """
    positive = np.asarray(positive, dtype=np.float64).ravel()
    negative = np.asarray(negative, dtype=np.float64).ravel()
    n_pos, n_neg = len(positive), len(negative)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(np.concatenate([positive, negative]))
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def misclassification_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    """How well confidence separates correct from wrong predictions (0.5 = not at all)."""
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    return auroc(conf[correct], conf[~correct])


def ood_auroc(in_dist_probs: np.ndarray, ood_probs: np.ndarray) -> float:
    """How well confidence separates in-distribution inputs (higher) from out-of-distribution ones."""
    return auroc(in_dist_probs.max(1), ood_probs.max(1))


def risk_coverage(probs: np.ndarray, labels: np.ndarray) -> tuple:
    """Selective prediction: answer the most confident fraction, refer the rest.

    Returns (coverage, risk): after sorting by confidence, the k-th point keeps
    the k most confident predictions; risk is their error rate.
    """
    conf = probs.max(1)
    errors = (probs.argmax(1) != labels).astype(np.float64)
    order = np.argsort(-conf, kind="stable")
    k = np.arange(1, len(labels) + 1)
    return k / len(labels), np.cumsum(errors[order]) / k


def aurc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better; Geifman et al. 2019)."""
    return float(risk_coverage(probs, labels)[1].mean())


def selective_accuracy(probs: np.ndarray, labels: np.ndarray, coverage: float) -> float:
    """Accuracy on the ``coverage`` fraction of predictions with the highest confidence."""
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    keep = max(1, int(np.ceil(coverage * len(labels))))
    return 1.0 - float(risk_coverage(probs, labels)[1][keep - 1])


def summarize(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    return {
        "accuracy": accuracy(probs, labels),
        "ece": ece(probs, labels, n_bins, "uniform"),
        "ece_equal_mass": ece(probs, labels, n_bins, "quantile"),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
        "mean_confidence": float(probs.max(1).mean()),
        "misclf_auroc": misclassification_auroc(probs, labels),
        "aurc": aurc(probs, labels),
        "acc_cov90": selective_accuracy(probs, labels, 0.9),
        "acc_cov80": selective_accuracy(probs, labels, 0.8),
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
