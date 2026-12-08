"""Experiment configuration.

Defaults live in the dataclasses below. A YAML file overrides any subset of
them, and ``key=value`` strings (e.g. ``train.epochs=5``) override the YAML.
Unknown keys raise an error so a typo in a config never passes silently.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Optional

import yaml


@dataclass
class DataConfig:
    name: str = "bloodmnist"  # any 2D, single-label MedMNIST flag
    size: int = 28  # 28, 64, 128 or 224 (MedMNIST+ sizes)
    root: str = "~/.medmnist"  # download cache
    train_subset: Optional[int] = None  # cap on training images (smoke tests)
    eval_subset: Optional[int] = None  # cap on val and test images (smoke tests)
    random_crop: bool = True  # pad by size // 8 (reflect), then crop back
    hflip: bool = True  # turn off when left/right carries meaning (X-ray, CT)
    vflip: bool = False
    color_jitter: float = 0.0  # s > 0: brightness and contrast factors drawn from U(1-s, 1+s) per image


@dataclass
class ModelConfig:
    arch: str = "resnet18"  # "resnet18" or "vit"
    stem: str = "auto"  # ResNet: "small" (3x3 conv, no max-pool), "imagenet", or "auto" (small if size <= 32)
    head_dropout: float = 0.2  # dropout on pooled features, before the classifier
    stage_dropout: float = 0.05  # ResNet: after each residual stage; ViT: inside each transformer block
    vit_patch: int = 4  # ViT patch size in pixels (must divide the image size)
    vit_dim: int = 192
    vit_depth: int = 6
    vit_heads: int = 3
    vit_mlp_ratio: float = 2.0


@dataclass
class TrainConfig:
    optimizer: str = "sgd"  # "sgd" (Nesterov momentum) or "adamw"
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.05
    warmup_epochs: float = 1.0  # linear warmup, then cosine decay to zero
    momentum: float = 0.9  # SGD only
    weight_decay: float = 5e-4
    amp: bool = True  # mixed precision, CUDA only


@dataclass
class ShiftConfig:
    corruptions: List[str] = field(
        default_factory=lambda: ["gaussian_blur", "gaussian_noise", "contrast", "jpeg", "low_resolution"]
    )
    severities: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    seed: int = 0


@dataclass
class EvalConfig:
    n_bins: int = 15
    mc_samples: int = 20
    batch_size: int = 512
    reliability_severity: int = 3  # severity shown in the shifted reliability diagrams
    ood_dataset: Optional[str] = None  # another MedMNIST dataset whose test images serve as out-of-distribution inputs
    gradcam: bool = False  # write Grad-CAM examples (ResNet only)
    gradcam_corruption: str = "contrast"  # shifted condition shown next to clean in the Grad-CAM figure
    gradcam_severity: int = 1


@dataclass
class Config:
    name: str = "bloodmnist_28"
    seed: int = 0
    output_dir: str = "runs"
    save_model: bool = True  # keep model.pt (about 45 MB for ResNet-18)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name


def _merge(target: Any, updates: dict, prefix: str = "") -> None:
    for key, value in updates.items():
        if not hasattr(target, key):
            raise KeyError(f"Unknown config key: {prefix}{key}")
        current = getattr(target, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"{prefix}{key} must be a mapping")
            _merge(current, value, prefix=f"{prefix}{key}.")
        else:
            setattr(target, key, value)


def apply_override(cfg: Config, override: str) -> None:
    """Apply one ``dotted.key=value`` override; the value is parsed as YAML."""
    if "=" not in override:
        raise ValueError(f"Override must look like key=value, got {override!r}")
    key, raw = override.split("=", 1)
    nested: dict = {}
    node = nested
    parts = key.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(raw)
    _merge(cfg, nested)


def load_config(path: Optional[str | Path] = None, overrides: Iterable[str] = ()) -> Config:
    cfg = Config()
    if path is not None:
        with open(path, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    for override in overrides:
        apply_override(cfg, override)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclasses.asdict(cfg), f, sort_keys=False)
