"""Figures: reliability diagrams, metrics vs. severity, corruption examples, training curves.

One style throughout. The three methods always keep the same colour and
marker (colour follows the method, never its position in a plot), and every
multi-series figure has a legend, so nothing depends on colour alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator, PercentFormatter

from .calibration import accuracy, reliability_bins
from .corruptions import CORRUPTION_LABELS, corrupt
from .evaluate import METHOD_LABELS, METHODS, Predictions

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9c9c9c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

METHOD_STYLE = {
    "baseline": {"color": BLUE, "marker": "o"},
    "temperature_scaling": {"color": ORANGE, "marker": "s"},
    "mc_dropout": {"color": AQUA, "marker": "^"},
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "ece": "ECE",
    "ece_equal_mass": "ECE (equal-mass bins)",
    "nll": "NLL",
    "brier": "Brier score",
    "mean_confidence": "Mean confidence",
}
PERCENT_METRICS = {"accuracy", "ece", "ece_equal_mass", "mean_confidence"}

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.0,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "grid.linestyle": "-",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "text.color": INK,
    "font.size": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}


def save_figure(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path


def _condition_label(corruption: str, severity: int) -> str:
    if corruption == "clean":
        return "Clean"
    return f"{CORRUPTION_LABELS.get(corruption, corruption)}, severity {severity}"


def _reliability_panel(ax, ax_hist, probs: np.ndarray, labels: np.ndarray, n_bins: int) -> None:
    rb = reliability_bins(probs, labels, n_bins)
    width = 1.0 / n_bins
    centers = rb.edges[:-1] + width / 2
    filled = rb.counts > 0
    c, acc, conf = centers[filled], rb.accuracy[filled], rb.confidence[filled]

    ax.plot([0, 1], [0, 1], color=NEUTRAL, linewidth=1, zorder=1)
    ax.bar(c, acc, width=0.8 * width, color=BLUE, zorder=2)
    ax.bar(
        c, np.abs(conf - acc), bottom=np.minimum(conf, acc),
        width=0.8 * width, color=ORANGE, alpha=0.35, zorder=3,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(labelbottom=False)
    ax.text(
        0.04, 0.96,
        f"ECE {rb.ece * 100:.1f}%\nAcc {accuracy(probs, labels) * 100:.1f}%",
        transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK,
    )

    ax_hist.bar(c, rb.counts[filled], width=0.8 * width, color=NEUTRAL)
    ax_hist.set_yscale("log")
    ax_hist.set_ylim(0.8, max(10.0, rb.counts.max() * 3))
    ax_hist.yaxis.set_major_locator(LogLocator(numticks=3))
    ax_hist.yaxis.set_minor_locator(NullLocator())
    ax_hist.set_xlim(0, 1)


def plot_reliability_grid(
    predictions: Predictions,
    labels: np.ndarray,
    conditions: Sequence[Tuple[str, int]],
    methods: Sequence[str] = METHODS,
    n_bins: int = 15,
) -> plt.Figure:
    """Rows are test conditions, columns are methods.

    Blue bars: accuracy per confidence bin. Orange band: the gap between the
    bin's accuracy and its mean confidence (orange above blue = overconfident).
    Grey line: perfect calibration. The small panel under each diagram counts
    predictions per bin (log scale), so sparse bins can be discounted.
    """
    with plt.rc_context(STYLE):
        n_rows, n_cols = len(conditions), len(methods)
        height = 3.2 * n_rows + 0.4
        fig = plt.figure(figsize=(3.0 * n_cols + 0.8, height))
        # Fixed margins in inches, so tall grids don't open a gap under the legend.
        outer = fig.add_gridspec(
            n_rows, n_cols, hspace=0.45, wspace=0.3, top=1 - 0.35 / height, bottom=0.55 / height
        )
        for r, (corruption, severity) in enumerate(conditions):
            for col, method in enumerate(methods):
                inner = outer[r, col].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.15)
                ax = fig.add_subplot(inner[0])
                ax_hist = fig.add_subplot(inner[1], sharex=ax)
                _reliability_panel(ax, ax_hist, predictions[(corruption, severity, method)], labels, n_bins)
                if r == 0:
                    ax.set_title(METHOD_LABELS[method], loc="left")
                if col == 0:
                    ax.set_ylabel(f"{_condition_label(corruption, severity)}\nAccuracy")
                    ax_hist.set_ylabel("Count")
                if r == n_rows - 1:
                    ax_hist.set_xlabel("Confidence (top class)")
        handles = [
            Patch(color=BLUE, label="Accuracy in bin"),
            Patch(color=ORANGE, alpha=0.35, label="Gap to mean confidence"),
            Line2D([], [], color=NEUTRAL, linewidth=1, label="Perfect calibration"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    return fig


def plot_metrics_vs_severity(
    results: pd.DataFrame,
    metrics: Sequence[str] = ("accuracy", "ece", "nll"),
    methods: Sequence[str] = METHODS,
) -> plt.Figure:
    """Small multiples: one row per metric, one column per corruption; severity 0 is the clean test set."""
    corruptions = [c for c in results.corruption.unique() if c != "clean"]
    clean = results[results.corruption == "clean"]
    severities = sorted(results.severity.unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(metrics), len(corruptions),
            figsize=(2.9 * len(corruptions), 2.3 * len(metrics)),
            sharex=True, sharey="row", squeeze=False,
        )
        for i, metric in enumerate(metrics):
            for j, corruption in enumerate(corruptions):
                ax = axes[i, j]
                for method in methods:
                    d = pd.concat(
                        [
                            clean[clean.method == method],
                            results[(results.corruption == corruption) & (results.method == method)],
                        ]
                    ).sort_values("severity")
                    ax.plot(
                        d.severity, d[metric], label=METHOD_LABELS[method],
                        markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                        **METHOD_STYLE[method],
                    )
                ax.set_xticks(severities)
                ax.set_xticklabels(["clean" if s == 0 else str(s) for s in severities])
                if metric in PERCENT_METRICS:
                    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
                if i == 0:
                    ax.set_title(CORRUPTION_LABELS.get(corruption, corruption), loc="left")
                if j == 0:
                    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
                if i == len(metrics) - 1:
                    ax.set_xlabel("Severity")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods))
        fig.tight_layout()
        if "accuracy" in metrics and {"baseline", "temperature_scaling"} <= set(methods):
            fig.text(
                0.5, -0.01,
                "Temperature scaling does not change the predicted class, "
                "so its accuracy line lies on top of the baseline's.",
                ha="center", va="top", fontsize=8, color=INK_2,
            )
    return fig


def plot_corruption_examples(
    images: torch.Tensor,
    corruptions: Sequence[str],
    severities: Sequence[int],
    seed: int = 0,
    indices: Sequence[int] = (0,),
) -> plt.Figure:
    """One row per corruption (per example image), columns clean then each severity."""
    columns = [0] + [s for s in severities if s > 0]
    rows = [(idx, c) for idx in indices for c in corruptions]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(rows), len(columns), figsize=(1.35 * len(columns), 1.45 * len(rows)), squeeze=False
        )
        for r, (idx, corruption) in enumerate(rows):
            image = images[idx : idx + 1]
            for col, severity in enumerate(columns):
                ax = axes[r, col]
                x = corrupt(image, corruption, severity, seed=seed)[0]
                if x.shape[0] == 1:
                    ax.imshow(x[0].numpy(), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                else:
                    ax.imshow(x.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if r == 0:
                    ax.set_title("Clean" if severity == 0 else f"Severity {severity}", fontsize=9)
                if col == 0:
                    ax.set_ylabel(CORRUPTION_LABELS.get(corruption, corruption), fontsize=9)
        fig.tight_layout()
    return fig


def plot_training_curves(history: pd.DataFrame) -> plt.Figure:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
        marker = "o" if len(history) <= 10 else None  # a 1-epoch run is otherwise invisible
        for ax, (metric, title) in zip(axes, [("loss", "Cross-entropy loss"), ("acc", "Accuracy")]):
            ax.plot(history.epoch, history[f"train_{metric}"], color=BLUE, marker=marker,
                    markersize=6, markeredgecolor="white", label="Train (augmented)")
            ax.plot(history.epoch, history[f"val_{metric}"], color=ORANGE, marker=marker,
                    markersize=6, markeredgecolor="white", label="Validation")
            ax.set_title(title, loc="left")
            ax.set_xlabel("Epoch")
            if len(history) <= 10:
                ax.set_xticks(history.epoch)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if metric == "acc":
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[0].legend(loc="upper right")
        fig.tight_layout()
    return fig


def make_figures(
    results: pd.DataFrame,
    predictions: Predictions,
    labels: np.ndarray,
    test_images: torch.Tensor,
    corruptions: Sequence[str],
    severities: Sequence[int],
    fig_dir: str | Path,
    n_bins: int = 15,
    reliability_severity: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, Path]:
    """Write every standard figure to ``fig_dir`` and return their paths."""
    fig_dir = Path(fig_dir)
    if reliability_severity not in severities:
        reliability_severity = max(severities)
    figures = {
        "corruption_examples": plot_corruption_examples(test_images, corruptions, severities, seed),
        "reliability_clean": plot_reliability_grid(predictions, labels, [("clean", 0)], n_bins=n_bins),
        "reliability_shift": plot_reliability_grid(
            predictions, labels,
            [("clean", 0)] + [(c, reliability_severity) for c in corruptions],
            n_bins=n_bins,
        ),
        "metrics_vs_severity": plot_metrics_vs_severity(results),
    }
    paths = {}
    for name, fig in figures.items():
        paths[name] = save_figure(fig, fig_dir / f"{name}.png")
        plt.close(fig)
    return paths
