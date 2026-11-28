"""
Pętla treningowa i ewaluacja; scripts/train.py tylko je spina z configiem i W&B.
"""

import random
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from nilm.config import TrainConfig
from nilm.data.normalization import Normalizer
from nilm.data.windows import NILMWindowDataset
from nilm.metrics import compute_metrics


def set_seed(seed: int) -> None:
    """Ten sam seed = ta sama inicjalizacja wag i kolejność batchy."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool) -> torch.autocast:
    """Mieszana precyzja bf16 (train.amp); bf16 nie wymaga skalowania straty jak float16."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


LOSSES: dict[str, Callable[[], nn.Module]] = {
    "mse": nn.MSELoss,
    "huber": nn.HuberLoss,
    "l1": nn.L1Loss,
}


def make_loss(name: str) -> nn.Module:
    if name not in LOSSES:
        raise ValueError(f"Nieznana funkcja straty '{name}', dostępne: {sorted(LOSSES)}")
    return LOSSES[name]()


def make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def make_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Scheduler krokowy: wywołujemy go po każdym batchu, nie po epoce."""
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    if cfg.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=total_steps)
    raise ValueError(f"Nieznany scheduler '{cfg.scheduler}'")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    step: int,
    log_every_steps: int,
    log: Callable[..., object],
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float = 0.0,
    amp: bool = False,
) -> tuple[float, int]:
    """Jedna epoka. Strata (train.loss z configu) liczona na znormalizowanych danych."""
    model.train()
    total_loss, batches = 0.0, 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast(device, amp):
            output = model(x)
        loss = loss_fn(output.float(), y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_value = loss.item()
        total_loss += loss_value
        batches += 1
        step += 1
        if step % log_every_steps == 0:
            log({"train/loss": loss_value, "train/lr": optimizer.param_groups[0]["lr"]}, step=step)

    return total_loss / max(batches, 1), step


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, normalizer: Normalizer, device: torch.device, amp: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Predykcje i cele dla całego zbioru, w watach; oba o kształcie (N, liczba_urządzeń), na CPU.

    Pobór urządzenia nie może być ujemny, więc predykcje poniżej 0 W przycinamy do 0.
    """
    model.eval()
    predictions, targets = [], []

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device, amp):
            output = model(x)
        predictions.append(normalizer.denormalize_targets(output.float()).clamp(min=0).cpu())
        targets.append(normalizer.denormalize_targets(y).cpu())

    return torch.cat(predictions), torch.cat(targets)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    normalizer: Normalizer,
    device: torch.device,
    split: str,
    prefix: str = "",
    amp: bool = False,
) -> dict[str, float]:
    """Wszystkie metryki z metrics.py dla jednego zbioru, np. {"val/mae/kettle": ...}."""
    pred_w, target_w = predict(model, loader, normalizer, device, amp)
    return compute_metrics(pred_w, target_w, normalizer.appliances, split, prefix)


def window_targets(dataset: ConcatDataset) -> torch.Tensor:
    """
    Znormalizowane cele wszystkich okien naraz, (N, liczba_urządzeń).

    """
    windows: list[NILMWindowDataset] = dataset.datasets  # type: ignore[assignment]
    return torch.cat([ds.targets[ds.starts + ds.target_offset] for ds in windows])


def baseline_metrics(dataset: ConcatDataset, normalizer: Normalizer, split: str) -> dict[str, float]:
    """
    Punkty odniesienia bez uczenia; sieć, która ich nie bije, niczego się nie nauczyła.

    - baseline_mean: zawsze średni pobór z domów treningowych,
    - baseline_zero: zawsze 0 W; dla rzadko włączanych urządzeń (czajnik, mikrofalówka)
      zwykle trudniejszy do pobicia niż średnia.
    Nazwy w W&B np. val/baseline_mean_mae/kettle, val/baseline_zero_mae/kettle.
    """
    target_w = normalizer.denormalize_targets(window_targets(dataset))
    mean_w = torch.as_tensor(normalizer.target_mean, dtype=target_w.dtype).expand_as(target_w)
    zero_w = torch.zeros_like(target_w)

    appliances = normalizer.appliances
    return {
        **compute_metrics(mean_w, target_w, appliances, split, prefix="baseline_mean_"),
        **compute_metrics(zero_w, target_w, appliances, split, prefix="baseline_zero_"),
    }
