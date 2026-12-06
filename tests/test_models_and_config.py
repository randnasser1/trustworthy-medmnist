from pathlib import Path

import pytest
import torch
import torch.nn as nn

from trustmed.config import ModelConfig, load_config
from trustmed.data import Split, augment_batch, iterate_batches
from trustmed.evaluate import predict_logits, predict_mc_dropout
from trustmed.models import build_model, enable_mc_dropout


@pytest.mark.parametrize("channels,size", [(1, 28), (3, 28), (3, 64)])
def test_forward_shapes(channels, size):
    model = build_model(ModelConfig(), n_classes=7, in_channels=channels, image_size=size)
    assert model(torch.rand(2, channels, size, size)).shape == (2, 7)


def test_mc_dropout_samples_vary_but_batchnorm_stays_in_eval():
    torch.manual_seed(0)
    model = build_model(ModelConfig(head_dropout=0.5), n_classes=4, in_channels=3, image_size=28)
    x = torch.rand(4, 3, 28, 28)
    model.eval()
    assert torch.equal(model(x), model(x))

    assert enable_mc_dropout(model) == 5  # 4 stage dropouts + head dropout
    assert all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    assert not torch.allclose(model(x), model(x))


def test_mc_dropout_requires_dropout():
    model = build_model(ModelConfig(head_dropout=0, stage_dropout=0), 3, 3, 28)
    with pytest.raises(ValueError):
        enable_mc_dropout(model)


def test_predictions_are_probabilities_and_reproducible():
    torch.manual_seed(0)
    model = build_model(ModelConfig(), n_classes=3, in_channels=1, image_size=28)
    images = torch.randint(0, 256, (10, 1, 28, 28), dtype=torch.uint8)
    device = torch.device("cpu")
    assert predict_logits(model, images, device, batch_size=4).shape == (10, 3)
    p1 = predict_mc_dropout(model, images, device, n_samples=3, batch_size=4, seed=1)
    p2 = predict_mc_dropout(model, images, device, n_samples=3, batch_size=4, seed=1)
    assert p1.shape == (10, 3) and abs(p1.sum(1) - 1).max() < 1e-6
    assert (p1 == p2).all()
    assert not model.training and not model.head_dropout.training  # restored to eval


def test_batches_and_augmentation():
    split = Split(torch.zeros(10, 3, 28, 28, dtype=torch.uint8), torch.arange(10))
    sizes = [len(y) for _, y in iterate_batches(split, 4, shuffle=True, drop_last=True)]
    assert sizes == [4, 4]
    x = torch.rand(5, 3, 28, 28)
    assert augment_batch(x, random_crop=True, hflip=True, vflip=True).shape == x.shape
    assert torch.equal(augment_batch(x, random_crop=False, hflip=False), x)


def test_config_overrides_and_typos():
    smoke = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
    cfg = load_config(smoke, ["train.epochs=3", "shift.severities=[1, 5]"])
    assert cfg.train.epochs == 3 and cfg.shift.severities == [1, 5]
    assert cfg.data.train_subset == 256  # from the YAML
    assert cfg.model.head_dropout == 0.2  # dataclass default
    with pytest.raises(KeyError):
        load_config(None, ["train.epoch=3"])
