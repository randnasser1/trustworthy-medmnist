from __future__ import annotations

import contextlib
import math
import time
from typing import Callable

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import MedMNISTData, augment_batch, iterate_batches, to_float
from .evaluate import predict_logits


def train_model(
    model: nn.Module,
    data: MedMNISTData,
    cfg: Config,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """SGD with Nesterov momentum (ResNet) or AdamW (ViT), linear warmup then
    cosine decay, cross-entropy. Returns per-epoch history; ``lr`` is the
    learning rate at the start of the epoch.

    No label smoothing, mixup or early stopping: each of those changes
    calibration on its own, and the point here is to measure the plain model.
    """
    tc, dc = cfg.train, cfg.data
    if len(data.train) < tc.batch_size:
        raise ValueError(f"Training set ({len(data.train)}) is smaller than one batch ({tc.batch_size})")

    if tc.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=tc.lr, momentum=tc.momentum, nesterov=True,
            weight_decay=tc.weight_decay,
        )
    elif tc.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    else:
        raise ValueError(f"train.optimizer must be sgd or adamw, got {tc.optimizer!r}")
    steps_per_epoch = len(data.train) // tc.batch_size
    total_steps = tc.epochs * steps_per_epoch
    warmup_steps = max(1, min(int(tc.warmup_epochs * steps_per_epoch), total_steps))

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)  # stepped per batch
    use_amp = tc.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(cfg.seed)

    def autocast():
        if use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    history = []
    for epoch in range(1, tc.epochs + 1):
        start = time.time()
        model.train()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        lr = optimizer.param_groups[0]["lr"]
        for images, labels in iterate_batches(
            data.train, tc.batch_size, shuffle=True, drop_last=True, generator=generator
        ):
            x = augment_batch(
                to_float(images, device), dc.random_crop, dc.hflip, dc.vflip, dc.color_jitter
            )
            y = labels.to(device, non_blocking=True)
            with autocast():
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.detach() * len(y)
            correct += (logits.argmax(1) == y).sum()
            seen += len(y)

        val_logits = predict_logits(model, data.val.images, device, cfg.eval.batch_size, tc.amp)
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": loss_sum.item() / seen,
            "train_acc": correct.item() / seen,
            "val_loss": F.cross_entropy(val_logits, data.val.labels).item(),
            "val_acc": (val_logits.argmax(1) == data.val.labels).float().mean().item(),
            "seconds": time.time() - start,
        }
        history.append(row)
        log(
            f"epoch {epoch:>3}/{tc.epochs}  lr {lr:.4f}  "
            f"train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f}  |  "
            f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f}  ({row['seconds']:.1f}s)"
        )
    return pd.DataFrame(history)
