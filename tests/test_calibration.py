import numpy as np
import pytest
import torch

from trustmed.calibration import (
    brier,
    ece,
    fit_temperature,
    nll,
    reliability_bins,
    softmax_np,
)


def _two_class(conf, top_class=0):
    probs = np.zeros((len(conf), 2))
    probs[:, top_class] = conf
    probs[:, 1 - top_class] = 1 - np.asarray(conf)
    return probs


def test_ece_hand_computed():
    # Two bins hit: conf 0.92 (1 of 2 correct) and conf 0.62 (2 of 2 correct).
    probs = _two_class([0.92, 0.92, 0.62, 0.62])
    labels = np.array([0, 1, 0, 0])
    expected = 0.5 * abs(0.5 - 0.92) + 0.5 * abs(1.0 - 0.62)
    assert ece(probs, labels, n_bins=15) == pytest.approx(expected)


def test_ece_near_zero_when_calibrated():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 200_000)
    labels = (rng.uniform(size=conf.size) > conf).astype(int)  # class 0 is right with prob = conf
    probs = _two_class(conf)
    assert ece(probs, labels) < 0.01
    assert ece(probs, labels, strategy="quantile") < 0.01


def test_ece_detects_overconfidence():
    rng = np.random.default_rng(1)
    labels = (rng.uniform(size=50_000) > 0.7).astype(int)  # 70% accurate
    probs = _two_class(np.full(labels.size, 0.99))  # but claims 99%
    assert ece(probs, labels) == pytest.approx(0.29, abs=0.01)


def test_reliability_bins_counts_and_empty_bins():
    probs = _two_class([0.55, 0.95, 0.96])
    rb = reliability_bins(probs, np.array([0, 0, 1]), n_bins=10)
    assert rb.counts.sum() == 3
    assert rb.counts[5] == 1 and rb.counts[9] == 2
    assert np.isnan(rb.accuracy[0])  # empty bin
    assert rb.accuracy[9] == pytest.approx(0.5)


def test_nll_and_brier_known_values():
    probs = np.array([[0.7, 0.3], [0.2, 0.8]])
    labels = np.array([0, 0])
    assert nll(probs, labels) == pytest.approx(-(np.log(0.7) + np.log(0.2)) / 2)
    assert brier(probs, labels) == pytest.approx(((0.3**2 + 0.3**2) + (0.8**2 + 0.8**2)) / 2)


def test_temperature_scaling_recovers_known_temperature():
    torch.manual_seed(0)
    z = 2 * torch.randn(20_000, 5)
    labels = torch.distributions.Categorical(logits=z).sample()  # labels are calibrated for z
    temperature = fit_temperature(3.0 * z, labels)  # so logits 3z need T = 3
    assert temperature == pytest.approx(3.0, rel=0.05)


def test_temperature_scaling_keeps_predictions():
    torch.manual_seed(1)
    logits = torch.randn(100, 4) * 5
    assert (softmax_np(logits, 2.5).argmax(1) == softmax_np(logits).argmax(1)).all()
