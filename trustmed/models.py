"""ResNet-18 and a small ViT, both with dropout layers, so one trained network
gives both a deterministic prediction (dropout off) and MC dropout samples
(dropout on)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from .config import ModelConfig


class ResNet18(nn.Module):
    """torchvision ResNet-18 with an optional small-image stem and dropout.

    Input is a float tensor in [0, 1]; normalisation happens inside the model
    so every caller (training, clean and corrupted evaluation) feeds the same
    thing.
    """

    def __init__(
        self,
        n_classes: int,
        in_channels: int = 3,
        small_stem: bool = True,
        head_dropout: float = 0.2,
        stage_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        net = torchvision.models.resnet18(weights=None, num_classes=n_classes)
        if small_stem:
            # 28 px inputs: a 7x7 stride-2 conv plus max-pool would shrink the
            # image to 7x7 before the first residual block.
            net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
        elif in_channels != 3:
            net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.stage_dropout = nn.ModuleList([nn.Dropout(stage_dropout) for _ in self.stages])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_dropout = nn.Dropout(head_dropout)
        self.fc = net.fc

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem((x - 0.5) / 0.5)
        for stage, drop in zip(self.stages, self.stage_dropout):
            x = drop(stage(x))
        return torch.flatten(self.pool(x), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.head_dropout(self.features(x)))


class ViT(nn.Module):
    """A small Vision Transformer (torchvision's implementation), trained from scratch.

    At 28 px with 4 px patches the image becomes 49 tokens plus a class token.
    ``block_dropout`` is applied after the embedding, after attention and inside
    each MLP, which is where MC dropout samples come from; ``head_dropout`` acts
    on the class token before the classifier, as in the ResNet.
    """

    def __init__(
        self,
        n_classes: int,
        in_channels: int,
        image_size: int,
        patch_size: int = 4,
        dim: int = 192,
        depth: int = 6,
        heads: int = 3,
        mlp_ratio: float = 2.0,
        block_dropout: float = 0.05,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if image_size % patch_size:
            raise ValueError(f"Patch size {patch_size} must divide the image size {image_size}")
        vit = torchvision.models.VisionTransformer(
            image_size=image_size,
            patch_size=patch_size,
            num_layers=depth,
            num_heads=heads,
            hidden_dim=dim,
            mlp_dim=int(dim * mlp_ratio),
            dropout=block_dropout,
            attention_dropout=0.0,
            num_classes=n_classes,
        )
        if in_channels != 3:
            vit.conv_proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        vit.heads = nn.Identity()  # forward() now returns the final class-token features
        self.vit = vit
        self.head_dropout = nn.Dropout(head_dropout)
        self.fc = nn.Linear(dim, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit((x - 0.5) / 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.head_dropout(self.features(x)))


def build_model(cfg: ModelConfig, n_classes: int, in_channels: int, image_size: int) -> nn.Module:
    if cfg.arch == "vit":
        return ViT(
            n_classes, in_channels, image_size, cfg.vit_patch, cfg.vit_dim, cfg.vit_depth,
            cfg.vit_heads, cfg.vit_mlp_ratio, cfg.stage_dropout, cfg.head_dropout,
        )
    if cfg.arch != "resnet18":
        raise ValueError(f"Unknown arch {cfg.arch!r}; options: resnet18, vit")
    if cfg.stem not in ("auto", "small", "imagenet"):
        raise ValueError(f"model.stem must be auto, small or imagenet, got {cfg.stem!r}")
    small = image_size <= 32 if cfg.stem == "auto" else cfg.stem == "small"
    return ResNet18(n_classes, in_channels, small, cfg.head_dropout, cfg.stage_dropout)


def enable_mc_dropout(model: nn.Module) -> int:
    """Eval mode everywhere except dropout layers, which keep sampling masks.

    BatchNorm must stay in eval mode: in train mode it would normalise with the
    statistics of the test batch, which is a different (and wrong) model.
    Returns the number of active dropout layers.
    """
    model.eval()
    active = 0
    for module in model.modules():
        if isinstance(module, nn.modules.dropout._DropoutNd) and module.p > 0:
            module.train()
            active += 1
    if active == 0:
        raise ValueError("MC dropout needs at least one dropout layer with p > 0")
    return active
