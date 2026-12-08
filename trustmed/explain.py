"""Grad-CAM (Selvaraju et al., 2017) for the ResNet-18.

The class-activation map is taken at the output of a residual stage: the
gradient of the predicted class's logit, averaged over space, weights each
channel of that stage's activations. At 28 px with the small stem the stages
are 28, 14, 7 and 4 pixels across, so the default (stage index 2, 7 x 7) keeps
more spatial detail than the last stage while still being high-level.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import to_float
from .models import ResNet18


def grad_cam(
    model: ResNet18,
    images: torch.Tensor,
    device: torch.device,
    stage: int = 2,
    target: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (maps, probs). Maps are N x H x W in [0, 1], one per image, for the
    predicted class (or ``target``); probs are the softmax outputs, N x K."""
    if not isinstance(model, ResNet18):
        raise TypeError("Grad-CAM is implemented for the ResNet-18 only")
    model.eval()
    store = {}
    handle = model.stages[stage].register_forward_hook(lambda m, i, out: store.__setitem__("a", out))
    try:
        with torch.enable_grad():
            x = to_float(images, device)
            logits = model(x).float()
            cls = logits.argmax(1) if target is None else target.to(device)
            score = logits.gather(1, cls[:, None]).sum()
            grads = torch.autograd.grad(score, store["a"])[0]
    finally:
        handle.remove()
    acts = store["a"].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    peak = cam.flatten(1).max(1).values.clamp_min(1e-12)
    cam = cam / peak[:, None, None]
    probs = torch.softmax(logits.detach(), 1)
    return cam.cpu().numpy(), probs.cpu().numpy()


def pick_examples(
    probs: np.ndarray, labels: np.ndarray, n: int = 4, seed: int = 0
) -> Dict[str, np.ndarray]:
    """Indices of ``n`` random correct predictions and the ``n`` most confident wrong ones."""
    pred, conf = probs.argmax(1), probs.max(1)
    correct = np.flatnonzero(pred == labels)
    wrong = np.flatnonzero(pred != labels)
    rng = np.random.default_rng(seed)
    picked_correct = np.sort(rng.choice(correct, size=min(n, len(correct)), replace=False))
    picked_wrong = wrong[np.argsort(-conf[wrong], kind="stable")[:n]]
    return {"correct": picked_correct, "wrong": picked_wrong}
