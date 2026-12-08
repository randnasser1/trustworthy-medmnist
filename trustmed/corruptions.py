"""Synthetic distribution shift: image corruptions at five severities.

The corruption types follow ImageNet-C / CIFAR-10-C (Hendrycks & Dietterich,
2019): Gaussian blur, Gaussian noise, contrast loss and JPEG compression stand
in for focus problems, sensor noise, exposure differences and lossy storage.
Low resolution (downsample, then upsample back) stands in for a lower-resolution
scanner or camera. Severity parameters are adapted to MedMNIST's small images.
Blur is defined at 28 px and scaled with image size so it means the same
optical blur at every resolution; low resolution is a fraction of the side
length, so it is scale-free too. Noise, contrast and JPEG act per pixel and are
not scaled.

All functions take and return uint8 tensors (N x C x H x W), so a corrupted
test set goes through exactly the same input pipeline as the clean one.
"""

from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

SEVERITY_PARAMS = {
    "gaussian_blur": (0.5, 0.75, 1.0, 1.25, 1.5),  # sigma in pixels at 28 px
    "gaussian_noise": (0.04, 0.08, 0.12, 0.16, 0.20),  # std on the [0, 1] scale
    "contrast": (0.75, 0.5, 0.4, 0.3, 0.15),  # scale factor around the image mean
    "jpeg": (75, 50, 30, 20, 10),  # JPEG quality
    "low_resolution": (0.75, 0.6, 0.5, 0.4, 0.3),  # fraction of the side length kept
}
PARAM_DESCRIPTIONS = {
    "gaussian_blur": "blur sigma, pixels at 28 px (scaled with image size)",
    "gaussian_noise": "noise standard deviation, intensities in [0, 1]",
    "contrast": "contrast factor around each image's mean",
    "jpeg": "JPEG quality (lower = more compression)",
    "low_resolution": "side length kept before upsampling back (fraction)",
}
CORRUPTIONS = tuple(SEVERITY_PARAMS)
CORRUPTION_LABELS = {
    "clean": "Clean",
    "gaussian_blur": "Gaussian blur",
    "gaussian_noise": "Gaussian noise",
    "contrast": "Contrast",
    "jpeg": "JPEG",
    "low_resolution": "Low resolution",
}


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    sigma = sigma * x.shape[-1] / 28.0
    k = 2 * math.ceil(3 * sigma) + 1
    return gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])


def _noise(x: torch.Tensor, std: float, generator: torch.Generator) -> torch.Tensor:
    return x + std * torch.randn(x.shape, generator=generator)


def _contrast(x: torch.Tensor, factor: float) -> torch.Tensor:
    mean = x.mean(dim=(2, 3), keepdim=True)
    return (x - mean) * factor + mean


def _low_resolution(x: torch.Tensor, fraction: float) -> torch.Tensor:
    """Area-downsample to ``fraction`` of the side length, then bilinear-upsample back."""
    h, w = x.shape[-2:]
    small = (max(1, round(h * fraction)), max(1, round(w * fraction)))
    x = F.interpolate(x, size=small, mode="area")
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


def _jpeg(images: torch.Tensor, quality: int) -> torch.Tensor:
    arr = images.permute(0, 2, 3, 1).numpy()  # N x H x W x C, uint8
    out = np.empty_like(arr)
    for i, img in enumerate(arr):
        pil = Image.fromarray(img[..., 0] if img.shape[-1] == 1 else img)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        decoded = np.asarray(Image.open(buf).convert(pil.mode))
        out[i] = decoded[..., None] if decoded.ndim == 2 else decoded
    return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()


def corrupt(
    images: torch.Tensor, name: str, severity: int, seed: int = 0, chunk_size: int = 1024
) -> torch.Tensor:
    """Return a corrupted copy of ``images`` (uint8, N x C x H x W, on CPU).

    ``severity`` 0 returns the input unchanged. Results are deterministic for a
    given ``seed`` (and chunk size, for the noise corruption).
    """
    if severity == 0:
        return images
    if name not in SEVERITY_PARAMS:
        raise ValueError(f"Unknown corruption {name!r}. Options: {list(SEVERITY_PARAMS)}")
    if not 1 <= severity <= len(SEVERITY_PARAMS[name]):
        raise ValueError(f"Severity must be 0-5, got {severity}")
    if images.dtype != torch.uint8:
        raise TypeError("corrupt() expects uint8 images")
    param = SEVERITY_PARAMS[name][severity - 1]
    images = images.cpu()

    if name == "jpeg":
        return _jpeg(images, int(param))

    generator = torch.Generator().manual_seed(seed * 100 + severity)
    out = torch.empty_like(images)
    for start in range(0, len(images), chunk_size):
        x = images[start : start + chunk_size].float() / 255.0
        if name == "gaussian_blur":
            x = _blur(x, param)
        elif name == "gaussian_noise":
            x = _noise(x, param, generator)
        elif name == "low_resolution":
            x = _low_resolution(x, param)
        else:
            x = _contrast(x, param)
        out[start : start + chunk_size] = (x.clamp(0, 1) * 255).round().to(torch.uint8)
    return out
