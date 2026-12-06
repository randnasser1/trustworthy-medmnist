import pytest
import torch

from trustmed.corruptions import CORRUPTIONS, _blur, corrupt


def _images(channels: int, n: int = 6, size: int = 28) -> torch.Tensor:
    """Structured images (gradients + blobs + texture) so every corruption has something to destroy."""
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    imgs = []
    for _ in range(n):
        cx, cy = torch.rand(2, generator=g)
        blob = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.02)
        texture = 0.15 * torch.sin(40 * xx) * torch.sin(40 * yy)
        base = 0.3 + 0.4 * blob + 0.2 * xx + texture
        imgs.append(torch.stack([base * (0.8 + 0.1 * k) for k in range(channels)]))
    return (torch.stack(imgs).clamp(0, 1) * 255).round().to(torch.uint8)


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("name", CORRUPTIONS)
def test_shape_dtype_and_severity_order(name, channels):
    clean = _images(channels)
    distortion = []
    for severity in range(1, 6):
        out = corrupt(clean, name, severity)
        assert out.shape == clean.shape and out.dtype == torch.uint8
        distortion.append((out.float() - clean.float()).abs().mean().item())
    assert distortion[0] > 0
    assert all(b >= a - 0.5 for a, b in zip(distortion, distortion[1:])), distortion
    assert distortion[-1] > distortion[0]


def test_severity_zero_is_identity_and_seed_is_deterministic():
    clean = _images(3)
    assert torch.equal(corrupt(clean, "gaussian_noise", 0), clean)
    assert torch.equal(
        corrupt(clean, "gaussian_noise", 3, seed=7), corrupt(clean, "gaussian_noise", 3, seed=7)
    )
    assert not torch.equal(
        corrupt(clean, "gaussian_noise", 3, seed=7), corrupt(clean, "gaussian_noise", 3, seed=8)
    )


def test_bad_arguments():
    clean = _images(1)
    with pytest.raises(ValueError):
        corrupt(clean, "fog", 1)
    with pytest.raises(ValueError):
        corrupt(clean, "contrast", 6)
    with pytest.raises(TypeError):
        corrupt(clean.float(), "contrast", 1)


def test_blur_scales_with_image_size():
    # The same severity should spread a point by the same fraction of the image width.
    relative_width = []
    for size in (28, 64):
        impulse = torch.zeros(1, 1, size, size)
        impulse[..., size // 2, size // 2] = 1.0
        profile = _blur(impulse, 1.0)[0, 0].sum(0)
        pos = torch.arange(size, dtype=torch.float32)
        mean = (profile * pos).sum() / profile.sum()
        std = (((pos - mean) ** 2 * profile).sum() / profile.sum()).sqrt()
        relative_width.append((std / size).item())
    assert relative_width[0] == pytest.approx(relative_width[1], rel=0.05)
