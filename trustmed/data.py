"""MedMNIST loading and batching.

Each split is held in memory as a uint8 tensor (N x C x H x W) plus int64
labels. MedMNIST is small enough for this at 28 and 64 px, and it lets
corruptions and augmentation run on whole batches instead of one PIL image at a
time, which matters on Kaggle's 4 CPU cores.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import DataConfig

SUPPORTED_TASKS = ("multi-class", "binary-class", "ordinal-regression")


@dataclass
class Split:
    images: torch.Tensor  # uint8, N x C x H x W
    labels: torch.Tensor  # int64, N

    def __len__(self) -> int:
        return len(self.labels)


@dataclass
class MedMNISTData:
    name: str
    size: int
    task: str
    class_names: List[str]
    train: Split
    val: Split
    test: Split

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_channels(self) -> int:
        return self.train.images.shape[1]


def _subset(split: Split, k: Optional[int], generator: torch.Generator) -> Split:
    if k is None or k >= len(split):
        return split
    idx = torch.randperm(len(split), generator=generator)[:k].sort().values
    return Split(split.images[idx].contiguous(), split.labels[idx].contiguous())


def load_medmnist(cfg: DataConfig, seed: int = 0) -> MedMNISTData:
    """Download (once) and load the train/val/test splits of one MedMNIST dataset."""
    import medmnist  # imported here so the rest of the package works without it

    flag = cfg.name.lower()
    if flag not in medmnist.INFO or flag.endswith("3d"):
        names = sorted(k for k in medmnist.INFO if not k.endswith("3d"))
        raise ValueError(f"Unknown 2D MedMNIST dataset {cfg.name!r}. Options: {names}")
    info = medmnist.INFO[flag]
    if info["task"] not in SUPPORTED_TASKS:
        raise ValueError(
            f"{flag} is a {info['task']} task; this repo handles single-label classification only"
        )
    dataset_cls = getattr(medmnist, info["python_class"])
    root = Path(cfg.root).expanduser()
    root.mkdir(parents=True, exist_ok=True)

    splits = {}
    for name in ("train", "val", "test"):
        ds = dataset_cls(split=name, download=(name == "train"), size=cfg.size, root=str(root))
        images = torch.from_numpy(np.ascontiguousarray(ds.imgs))
        images = images.unsqueeze(1) if images.ndim == 3 else images.permute(0, 3, 1, 2)
        labels = torch.from_numpy(ds.labels.reshape(-1).astype(np.int64))
        cap = cfg.train_subset if name == "train" else cfg.eval_subset
        # The training subset follows the run's seed; the evaluation subsets are
        # fixed, so runs with different seeds are scored on the same images.
        generator = torch.Generator().manual_seed(seed if name == "train" else 0)
        splits[name] = _subset(Split(images.contiguous(), labels), cap, generator)

    class_names = [info["label"][str(i)] for i in range(len(info["label"]))]
    return MedMNISTData(flag, cfg.size, info["task"], class_names, **splits)


def match_channels(images: torch.Tensor, n_channels: int) -> torch.Tensor:
    """Grey -> RGB by repetition, RGB -> grey by channel mean (uint8 in, uint8 out)."""
    c = images.shape[1]
    if c == n_channels:
        return images
    if c == 1:
        return images.expand(-1, n_channels, -1, -1).contiguous()
    if n_channels == 1:
        return images.float().mean(1, keepdim=True).round().to(torch.uint8)
    raise ValueError(f"Cannot convert {c}-channel images to {n_channels} channels")


def load_ood_images(cfg: DataConfig, name: str, n_channels: int, seed: int = 0) -> torch.Tensor:
    """Test images of another MedMNIST dataset, at the same size and channel count as the model's."""
    if name.lower() == cfg.name.lower():
        raise ValueError("The out-of-distribution dataset must differ from the training dataset")
    other = load_medmnist(dataclasses.replace(cfg, name=name), seed)
    return match_channels(other.test.images, n_channels)


def iterate_batches(
    split: Split,
    batch_size: int,
    shuffle: bool = False,
    drop_last: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    n = len(split)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    stop = n - n % batch_size if drop_last else n
    for start in range(0, stop, batch_size):
        idx = order[start : start + batch_size]
        yield split.images[idx], split.labels[idx]


def to_float(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 [0, 255] -> float32 [0, 1] on ``device``."""
    return images.to(device, non_blocking=True).float().div_(255.0)


def augment_batch(
    x: torch.Tensor,
    random_crop: bool = True,
    hflip: bool = True,
    vflip: bool = False,
    color_jitter: float = 0.0,
) -> torch.Tensor:
    """Per-sample random crop (reflect-padded by size // 8), flips and, if
    ``color_jitter`` > 0, brightness and contrast jitter, on any device.

    Contrast jitter scales each channel around its own mean, the same operation
    as the contrast corruption, so a jitter strength s covers contrast factors
    down to 1 - s.
    """
    n, c, h, w = x.shape
    if random_crop:
        pad = max(1, h // 8)
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        top = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
        left = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
        rows = (top[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
        cols = (left[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
        batch = torch.arange(n, device=x.device)[:, None, None, None]
        chan = torch.arange(c, device=x.device)[None, :, None, None]
        x = padded[batch, chan, rows, cols]
    if hflip:
        flip = torch.rand(n, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    if vflip:
        flip = torch.rand(n, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-2), x)
    if color_jitter > 0:
        lo, hi = 1.0 - color_jitter, 1.0 + color_jitter
        brightness = torch.empty(n, 1, 1, 1, device=x.device).uniform_(lo, hi)
        contrast = torch.empty(n, 1, 1, 1, device=x.device).uniform_(lo, hi)
        x = x * brightness
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - mean) * contrast + mean).clamp(0.0, 1.0)
    return x
