"""MedMNIST loading and batching.

Each split is held in memory as a uint8 tensor (N x C x H x W) plus int64
labels. MedMNIST is small enough for this at 28 and 64 px, and it lets
corruptions and augmentation run on whole batches instead of one PIL image at a
time, which matters on Kaggle's 4 CPU cores.
"""

from __future__ import annotations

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

    generator = torch.Generator().manual_seed(seed)
    splits = {}
    for name in ("train", "val", "test"):
        ds = dataset_cls(split=name, download=(name == "train"), size=cfg.size, root=str(root))
        images = torch.from_numpy(np.ascontiguousarray(ds.imgs))
        images = images.unsqueeze(1) if images.ndim == 3 else images.permute(0, 3, 1, 2)
        labels = torch.from_numpy(ds.labels.reshape(-1).astype(np.int64))
        cap = cfg.train_subset if name == "train" else cfg.eval_subset
        splits[name] = _subset(Split(images.contiguous(), labels), cap, generator)

    class_names = [info["label"][str(i)] for i in range(len(info["label"]))]
    return MedMNISTData(flag, cfg.size, info["task"], class_names, **splits)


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
    x: torch.Tensor, random_crop: bool = True, hflip: bool = True, vflip: bool = False
) -> torch.Tensor:
    """Per-sample random crop (reflect-padded by size // 8) and flips, on any device."""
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
    return x
