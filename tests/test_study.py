"""Tests for the study-level features: detection and selective-prediction metrics,
colour jitter, the ViT, Grad-CAM, the sweep plan and the report (with ensembles)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from trustmed.calibration import (
    aurc,
    auroc,
    misclassification_auroc,
    ood_auroc,
    risk_coverage,
    selective_accuracy,
    summarize,
)
from trustmed.config import Config, ModelConfig, save_config
from trustmed.data import augment_batch, match_channels
from trustmed.evaluate import ENSEMBLE, save_predictions
from trustmed.explain import grad_cam, pick_examples
from trustmed.models import ViT, build_model, enable_mc_dropout
from trustmed.sweep import COMPLETE, load_plan, run_config

REPO = Path(__file__).resolve().parents[1]


# --- metrics -----------------------------------------------------------------

def test_auroc_hand_examples():
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert auroc([0.9, 0.4], [0.5, 0.1]) == 0.75  # 3 of 4 pairs ordered correctly
    assert auroc([0.5], [0.5]) == 0.5  # a tie counts one half
    assert np.isnan(auroc([], [0.3]))


def test_auroc_matches_sklearn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    pos = np.round(rng.normal(1, 1, 300), 1)  # rounding creates ties
    neg = np.round(rng.normal(0, 1, 200), 1)
    y = np.r_[np.ones(300), np.zeros(200)]
    assert auroc(pos, neg) == pytest.approx(metrics.roc_auc_score(y, np.r_[pos, neg]))


def test_risk_coverage_and_selective_accuracy():
    # Confidence order: correct (0.9), wrong (0.8), correct (0.6).
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    labels = np.array([0, 0, 0])
    coverage, risk = risk_coverage(probs, labels)
    np.testing.assert_allclose(coverage, [1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(risk, [0, 0.5, 1 / 3])
    assert aurc(probs, labels) == pytest.approx((0 + 0.5 + 1 / 3) / 3)
    assert selective_accuracy(probs, labels, 1 / 3) == 1.0
    assert selective_accuracy(probs, labels, 1.0) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        selective_accuracy(probs, labels, 0)


def test_misclassification_and_ood_auroc():
    probs = np.array([[0.95, 0.05], [0.9, 0.1], [0.4, 0.6], [0.45, 0.55]])
    labels = np.array([0, 0, 0, 0])  # the two least confident are the two wrong ones
    assert misclassification_auroc(probs, labels) == 1.0
    in_dist = np.array([[0.99, 0.01], [0.9, 0.1]])
    ood = np.array([[0.6, 0.4], [0.5, 0.5]])
    assert ood_auroc(in_dist, ood) == 1.0
    assert set(summarize(probs, labels)) >= {"misclf_auroc", "aurc", "acc_cov90", "acc_cov80"}


# --- data and models ---------------------------------------------------------

def test_color_jitter_changes_images_but_stays_in_range():
    torch.manual_seed(0)
    x = torch.rand(16, 3, 28, 28) * 0.8 + 0.1
    assert torch.equal(augment_batch(x, False, False, False, 0.0), x)
    y = augment_batch(x, False, False, False, 0.4)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert not torch.allclose(y, x)
    spread_in, spread_out = x.std(dim=(1, 2, 3)), y.std(dim=(1, 2, 3))
    ratio = spread_out / spread_in
    assert ratio.min() < 0.95 and ratio.max() > 1.05  # contrast moved both ways


def test_match_channels():
    grey = torch.randint(0, 256, (2, 1, 4, 4), dtype=torch.uint8)
    rgb = match_channels(grey, 3)
    assert rgb.shape == (2, 3, 4, 4) and torch.equal(rgb[:, 1], grey[:, 0])
    back = match_channels(rgb, 1)
    assert back.shape == (2, 1, 4, 4) and torch.equal(back, grey)


@pytest.mark.parametrize("channels", [1, 3])
def test_vit_forward_and_mc_dropout(channels):
    torch.manual_seed(0)
    cfg = ModelConfig(arch="vit", vit_dim=32, vit_depth=2, vit_heads=2, stage_dropout=0.2)
    model = build_model(cfg, n_classes=5, in_channels=channels, image_size=28)
    assert isinstance(model, ViT)
    x = torch.rand(3, channels, 28, 28)
    model.eval()
    assert model(x).shape == (3, 5) and torch.equal(model(x), model(x))
    assert enable_mc_dropout(model) >= 2
    assert not torch.equal(model(x), model(x))


def test_vit_rejects_bad_patch_size():
    with pytest.raises(ValueError):
        build_model(ModelConfig(arch="vit", vit_patch=5), 3, 3, 28)


def test_grad_cam_maps_and_example_picking():
    torch.manual_seed(0)
    model = build_model(ModelConfig(), n_classes=4, in_channels=3, image_size=28)
    images = torch.randint(0, 256, (5, 3, 28, 28), dtype=torch.uint8)
    maps, probs = grad_cam(model, images, torch.device("cpu"))
    assert maps.shape == (5, 28, 28) and maps.min() >= 0 and maps.max() <= 1 + 1e-6
    np.testing.assert_allclose(probs.sum(1), 1, rtol=1e-5)

    probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.45, 0.55], [0.8, 0.2]])
    picks = pick_examples(probs, np.array([0, 0, 0, 0]), n=1)
    assert list(picks["wrong"]) == [1]  # the most confident wrong prediction
    assert picks["correct"][0] in (0, 3)


# --- sweep plan --------------------------------------------------------------

def test_full_study_plan_expands_recipes():
    plan = load_plan(REPO / "configs" / "full_study.yaml")
    groups = [e.group for e in plan.experiments]
    assert groups[0] == "bloodmnist_28_resnet18" and len(groups) == len(set(groups)) == 7
    vit = next(e for e in plan.experiments if e.group == "bloodmnist_28_vit")
    cfg = run_config(plan, vit, seed=2)
    assert cfg.model.arch == "vit" and cfg.train.optimizer == "adamw" and cfg.seed == 2
    assert cfg.run_dir.as_posix() == "runs/bloodmnist_28_vit/seed2"
    assert not cfg.eval.gradcam and not cfg.save_model
    resnet = run_config(plan, plan.experiments[0], seed=0)
    assert resnet.eval.gradcam and resnet.eval.ood_dataset == "dermamnist"
    assert "low_resolution" in resnet.shift.corruptions
    jitter = next(e for e in plan.experiments if e.group.endswith("_jitter"))
    assert run_config(plan, jitter, seed=1).data.color_jitter == 0.4


def test_plan_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "plan.yaml"
    bad.write_text("seeds: [0]\nexperimnts: []\n")
    with pytest.raises(KeyError):
        load_plan(bad)


# --- report ------------------------------------------------------------------

def _fake_run(run_dir: Path, seed: int, rng: np.random.Generator, labels: np.ndarray) -> None:
    """A completed run with plausible predictions, without training anything."""
    run_dir.mkdir(parents=True)
    cfg = Config(seed=seed, name=f"seed{seed}")
    cfg.eval.ood_dataset = "dermamnist"
    save_config(cfg, run_dir / "config.yaml")
    rows, preds = [], {}
    for corruption, severity in [("clean", 0), ("contrast", 3), ("jpeg", 3)]:
        sharp = 3.0 if severity == 0 else 1.0
        for method in ("baseline", "temperature_scaling", "mc_dropout"):
            logits = rng.normal(size=(len(labels), 3))
            logits[np.arange(len(labels)), labels] += sharp
            p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
            preds[(corruption, severity, method)] = p.astype(np.float32)
            rows.append({"corruption": corruption, "severity": severity, "method": method, **summarize(p, labels)})
    pd.DataFrame(rows).to_csv(run_dir / "results.csv", index=False)
    save_predictions(run_dir / "predictions.npz", preds, labels)
    ood = {m: np.full((20, 3), 1 / 3, dtype=np.float32) for m in ("baseline", "temperature_scaling", "mc_dropout")}
    np.savez_compressed(run_dir / "ood_predictions.npz", **ood)
    (run_dir / "ood.json").write_text('{"dataset": "dermamnist", "auroc": {"baseline": 0.9, '
                                      '"temperature_scaling": 0.9, "mc_dropout": 0.91}}')
    pd.DataFrame({"epoch": [1], "seconds": [60.0], "val_acc": [0.8]}).to_csv(run_dir / "history.csv", index=False)
    (run_dir / "temperature.json").write_text('{"temperature": 1.1}')
    (run_dir / COMPLETE).write_text("ok\n")


def test_report_builds_ensemble_tables_and_figures(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from trustmed.report import build_report

    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 200)
    for seed in (0, 1):
        _fake_run(tmp_path / "runs" / "bloodmnist_28_resnet18" / f"seed{seed}", seed, rng, labels)
    out = build_report(tmp_path / "runs", tmp_path / "report", log=lambda m: None)

    clean = pd.read_csv(out / "clean.csv")
    assert set(clean.method) == {"baseline", "temperature_scaling", "mc_dropout", ENSEMBLE}
    base = clean[clean.method == "baseline"].iloc[0]
    assert base.n_seeds == 2 and base.accuracy_std >= 0
    ens = clean[clean.method == ENSEMBLE].iloc[0]
    assert ens.n_seeds == 1 and np.isnan(ens.accuracy_std)
    assert ens.accuracy_mean >= base.accuracy_mean - 0.05  # averaging seeds should not hurt
    assert ens.ood_auroc_mean == pytest.approx(1.0)  # uniform OOD outputs are always less confident
    shift = pd.read_csv(out / "shift.csv")
    assert set(shift.severity) == {0, 3}
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Deep ensemble" in summary and "OOD AUROC (vs dermamnist)" in summary
    for name in ("bloodmnist_28_resnet18_severity.png", "bloodmnist_28_resnet18_risk_coverage.png"):
        assert (out / "figures" / name).stat().st_size > 10_000
