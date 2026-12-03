"""
Trening i ewaluacja modelu dla jednego urządzenia; każde urządzenie z configu to osobny run W&B.

Metryki logujemy jako zbiór/metryka/urządzenie (docs/wandb.md), np. val/mae/kettle.
"""

import copy
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import wandb
from nilm.config import ExperimentConfig
from nilm.data.appliances import ApplianceParams, appliance_params
from nilm.data.preprocessing.metadata import HouseMeta, load_houses
from nilm.data.preprocessing.pipeline import run_pipeline
from nilm.models import build_model
from nilm.tracking import init_run
from nilm.training.data import HouseSeries, NormStats, WindowSet, load_house_series
from nilm.training.metrics import nilm_metrics

EVAL_BATCH = 4096  # dla okna ~300 próbek; dla dłuższych okien proporcjonalnie mniej (pamięć GRU)
torch.backends.cudnn.benchmark = True
LOG_EVERY = 50


def target_offset(cfg: ExperimentConfig) -> int:
    w = cfg.data.window_size
    return w // 2 if cfg.data.target == "center" else w - 1


def run_experiment(cfg: ExperimentConfig, output_dir: str | Path = "outputs") -> dict[str, dict[str, float]]:
    """Przetwarza dane (z cache), trenuje osobny model dla każdego urządzenia, zwraca metryki testowe."""
    if not cfg.data.appliances:
        raise ValueError("data.appliances jest puste")
    houses = sorted({*cfg.data.train_houses, *cfg.data.val_houses, *cfg.data.test_houses})
    data_dir = run_pipeline(cfg.preprocess, houses=houses)
    results = {}
    for appliance in cfg.data.appliances:
        results[appliance] = train_appliance(cfg, appliance, data_dir, Path(output_dir))
    return results


def load_split(
    names: list[str], meta: dict[str, HouseMeta], appliance: str, data_dir: Path, split: str
) -> list[HouseSeries]:
    usable = [n for n in names if meta[n].channels_for(appliance)]
    skipped = sorted(set(names) - set(usable))
    if skipped:
        print(f"[{split}] {appliance}: pomijam domy bez tego urządzenia: {skipped}")
    return [load_house_series(data_dir, meta[n], appliance) for n in usable]


def _run_cfg(cfg: ExperimentConfig, appliance: str) -> ExperimentConfig:
    """Kopia configu dla runa jednego urządzenia (taka trafia do W&B)."""
    run_cfg = copy.deepcopy(cfg)
    run_cfg.data.appliances = [appliance]
    base = cfg.name or cfg.model.name
    run_cfg.name = f"{base}-{appliance}"
    run_cfg.wandb.group = cfg.wandb.group or base
    run_cfg.wandb.tags = sorted({*cfg.wandb.tags, appliance, cfg.model.name})
    return run_cfg


@dataclass
class Predictions:
    """Surowe wyjście modelu dla okien zbioru, w watach (przed post-processingiem)."""

    power: np.ndarray  # głowica mocy bez bramki [W]
    prob_on: np.ndarray  # sigmoid głowicy on/off
    gated_power: np.ndarray  # power * prob_on [W]
    true: np.ndarray  # prawdziwy pobór [W] (bez przycinania)
    windows: torch.Tensor  # numery okien
    loss: float  # MSE w skali celu, liczony jak w treningu


def predict(model: torch.nn.Module, ws: WindowSet, gated: bool, amp: bool, stride: int = 1) -> Predictions:
    """
    Przewidywania dla okien zbioru (co stride-te okno).

    Moc przycinamy do [0, min(max_power, Aggregate)] dopiero po bramkowaniu, tak jak w treningu:
    głowica mocy modelu gated przy wyłączonym urządzeniu może zwracać dowolne wartości.
    """
    model.eval()
    power, gated_power, prob, true, windows_all, losses = [], [], [], [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        batch = max(256, EVAL_BATCH * 300 // max(ws.window_size, 300))
        for windows in ws.sequential(batch, stride):
            x, y = ws.batch(windows)
            out = model(x).float()
            losses.append(F.mse_loss(_output_to_power(out, gated), y, reduction="sum"))
            t = ws.target_idx[windows]
            limit = torch.clamp(ws.aggregate_raw[t], max=ws.params.max_power)
            p_on = torch.sigmoid(out[:, 1])
            raw = out[:, 0] * ws.stats.target_scale
            power.append(torch.minimum(raw.clamp(min=0), limit))
            gated_power.append(torch.minimum((raw * p_on).clamp(min=0), limit))
            prob.append(p_on)
            true.append(ws.target_raw[t])
            windows_all.append(windows)
    model.train()
    windows = torch.cat(windows_all)
    cpu = lambda xs: torch.cat(xs).cpu().numpy()  # noqa: E731
    return Predictions(
        power=cpu(power),
        prob_on=cpu(prob),
        gated_power=cpu(gated_power),
        true=cpu(true),
        windows=windows,
        loss=float(torch.stack(losses).sum()) / len(windows),
    )


def _output_to_power(out: torch.Tensor, gated: bool) -> torch.Tensor:
    power = out[:, 0]
    return power * torch.sigmoid(out[:, 1]) if gated else power


def postprocess(pred: Predictions, cfg: ExperimentConfig) -> np.ndarray:
    """Końcowa moc [W] wg cfg.eval (twarda bramka, zerowanie małych wartości)."""
    e = cfg.eval
    if e.gate_threshold is not None:
        out = np.where(pred.prob_on >= e.gate_threshold, pred.power, 0.0)
    else:
        out = pred.gated_power if cfg.train.gated else pred.power
    if e.min_power_w > 0:
        out = np.where(out >= e.min_power_w, out, 0.0)
    return out


def evaluate(
    model, ws: WindowSet, cfg: ExperimentConfig, appliance: str, split: str, stride: int = 1
) -> tuple[dict[str, float], dict[str, dict[str, float]], np.ndarray, torch.Tensor]:
    """Metryki zbioru (split/metryka/urządzenie), metryki per dom, końcowe przewidywania i numery okien."""
    p = predict(model, ws, cfg.train.gated, cfg.train.amp, stride)
    return (*score(p, ws, cfg, appliance, split), postprocess(p, cfg), p.windows)


def score(p: Predictions, ws: WindowSet, cfg: ExperimentConfig, appliance: str, split: str):
    pred, thr = postprocess(p, cfg), ws.params.on_threshold
    metrics = {f"{split}/{k}/{appliance}": v for k, v in nilm_metrics(pred, p.true, thr).items()}
    metrics[f"{split}/loss"] = p.loss
    houses = ws.house_of_window[p.windows].cpu().numpy()
    per_house = {
        name: nilm_metrics(pred[houses == i], p.true[houses == i], thr) for i, name in enumerate(ws.house_names)
    }
    return metrics, per_house


def _loss(out: torch.Tensor, y: torch.Tensor, cfg: ExperimentConfig, on_level: float) -> torch.Tensor:
    t = cfg.train
    p = _output_to_power(out, t.gated)
    if t.loss == "mse":
        loss = F.mse_loss(p, y)
    elif t.loss == "mae":
        loss = F.l1_loss(p, y)
    else:
        loss = F.huber_loss(p, y, delta=0.1)
    if t.onoff_weight > 0:
        loss = loss + t.onoff_weight * F.binary_cross_entropy_with_logits(out[:, 1], (y >= on_level).float())
    return loss


def _lr_lambda(total_steps: int, warmup: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return f


def _plot_examples(ws: WindowSet, pred: np.ndarray, windows: torch.Tensor, appliance: str, n: int = 4, seed: int = 0):
    """Kilka fragmentów (ok. 3 h) wokół losowych włączeń urządzenia w zbiorze testowym."""
    t_idx = ws.target_idx[windows].cpu().numpy()
    agg = ws.aggregate_raw[ws.target_idx[windows]].cpu().numpy()
    true = ws.target_raw[ws.target_idx[windows]].cpu().numpy()
    on = np.flatnonzero(true >= ws.params.on_threshold)
    if len(on) == 0:
        return None
    rng = np.random.default_rng(seed)
    half = 675  # 675 próbek * 8 s = 1,5 h w każdą stronę
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.6 * n))
    for ax, centre in zip(np.atleast_1d(axes), rng.choice(on, size=min(n, len(on)), replace=False), strict=False):
        sl = slice(max(centre - half, 0), centre + half)
        x = t_idx[sl] - t_idx[centre]
        ax.plot(x, agg[sl], color="0.75", lw=0.8, label="aggregate")
        ax.plot(x, true[sl], color="tab:blue", lw=1.2, label="prawda")
        ax.plot(x, pred[sl], color="tab:orange", lw=1.2, label="predykcja")
        ax.set_ylim(0, max(ws.params.max_power, true[sl].max()) * 1.1)
        ax.set_xlabel("próbki (8 s) od włączenia")
    np.atleast_1d(axes)[0].legend(loc="upper right")
    np.atleast_1d(axes)[0].set_title(appliance)
    fig.tight_layout()
    return fig


def _ema_fn(decay: float, warmup: bool):
    if not warmup:
        return get_ema_multi_avg_fn(decay)

    @torch.no_grad()
    def update(ema_params, model_params, num_averaged):
        n = int(num_averaged)
        d = min(decay, (1 + n) / (10 + n))
        floats = [(e, m) for e, m in zip(ema_params, model_params, strict=True) if e.is_floating_point()]
        if floats:
            torch._foreach_lerp_([e for e, _ in floats], [m for _, m in floats], 1 - d)
        # Bufory całkowite (np. num_batches_tracked w BatchNorm) kopiujemy bez uśredniania
        for e, m in zip(ema_params, model_params, strict=True):
            if not e.is_floating_point():
                e.copy_(m)

    return update


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_appliance(cfg: ExperimentConfig, appliance: str, data_dir: Path, output_dir: Path) -> dict[str, float]:
    run_cfg = _run_cfg(cfg, appliance)
    params: ApplianceParams = appliance_params(appliance)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _set_seed(cfg.train.seed)
    t = cfg.train

    meta = load_houses()
    train_s = load_split(cfg.data.train_houses, meta, appliance, data_dir, "train")
    val_s = load_split(cfg.data.val_houses, meta, appliance, data_dir, "val")
    test_s = load_split(cfg.data.test_houses, meta, appliance, data_dir, "test")
    if not train_s or not val_s:
        raise ValueError(f"{appliance}: brak domów treningowych lub walidacyjnych z tym urządzeniem")

    stats = NormStats.from_series(train_s, params)
    offset = target_offset(cfg)
    make = lambda s: WindowSet(s, cfg.data.window_size, offset, stats, params, cfg.data.input_norm, device)  # noqa: E731
    train_ws, val_ws = make(train_s), make(val_s)
    test_ws = make(test_s) if test_s else None
    del train_s, val_s, test_s

    model = build_model(cfg.model, cfg.data.window_size, offset).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # Model do walidacji: EMA wag albo sam model
    ema = (
        AveragedModel(model, multi_avg_fn=_ema_fn(t.ema_decay, t.ema_warmup), use_buffers=True) if t.ema_decay else None
    )
    eval_model = ema.module if ema is not None else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    total_steps = t.epochs * t.steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(total_steps, max(total_steps // 50, 1)))
    generator = torch.Generator(device=device).manual_seed(t.seed)
    on_level = params.on_threshold / stats.target_scale

    run = init_run(run_cfg, "train", data_hash=data_dir.name)
    run.config.update(
        {
            "norm_stats": asdict(stats),
            "n_params": n_params,
            "train_windows": len(train_ws),
            "train_on_ratio": train_ws.on_ratio,
            "train_houses_used": train_ws.house_names,
            "val_houses_used": val_ws.house_names,
            "test_houses_used": test_ws.house_names if test_ws else [],
        }
    )
    print(
        f"[train] {run_cfg.name}: {n_params / 1e6:.2f}M parametrów, {len(train_ws) / 1e6:.1f}M okien "
        f"treningowych ({train_ws.on_ratio:.1%} włączone), val {len(val_ws) / 1e6:.1f}M"
    )

    ckpt_dir = output_dir / f"{run_cfg.name}-{run.id}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best.pt"
    monitor = f"val/mae/{appliance}"
    best, best_epoch, step, skipped_steps = float("inf"), -1, 0, 0

    for epoch in range(t.epochs):
        start, running = time.perf_counter(), []
        for _ in range(t.steps_per_epoch):
            windows = train_ws.sample(t.batch_size, t.on_fraction, generator)
            if t.aug_inject > 0 or t.aug_offset_w > 0:
                x, y = train_ws.augmented_batch(windows, t.aug_inject, t.aug_offset_w, generator)
            else:
                x, y = train_ws.batch(windows)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=t.amp):
                out = model(x).float()
            loss = _loss(out, y, cfg, on_level)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip if t.grad_clip > 0 else math.inf)
            # Pojedynczy krok z gradientem inf/NaN (np. bf16 na długich sekwencjach RNN) psułby wagi i EMA
            # na resztę treningu, więc go pomijamy; clip_grad_norm_ przed tym nie chroni.
            if torch.isfinite(grad_norm):
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
            else:
                skipped_steps += 1
            scheduler.step()
            running.append(loss.detach())
            step += 1
            if step % LOG_EVERY == 0:
                run.log(
                    {
                        "train/loss": float(torch.stack(running[-LOG_EVERY:]).nanmean()),
                        "lr": scheduler.get_last_lr()[0],
                    },
                    step=step,
                )

        train_time = time.perf_counter() - start
        val_metrics, _, _, _ = evaluate(eval_model, val_ws, cfg, appliance, "val", stride=t.val_stride)
        improved = val_metrics[monitor] < best
        if improved:
            best, best_epoch = val_metrics[monitor], epoch
            torch.save(
                {"model": eval_model.state_dict(), "config": asdict(run_cfg), "norm_stats": asdict(stats)}, ckpt_path
            )
        run.log(
            {**val_metrics, "epoch": epoch, "epoch_seconds": train_time, "train/skipped_steps": skipped_steps},
            step=step,
        )
        print(
            f"  epoka {epoch:2d}  train/loss {float(torch.stack(running).nanmean()):.5f}  "
            f"{monitor} {val_metrics[monitor]:7.2f}  val/f1 {val_metrics[f'val/f1/{appliance}']:.3f}  "
            f"({train_time:.0f}s){'  *' if improved else ''}"
        )
        if epoch - best_epoch >= t.patience:
            print(f"  early stopping: brak poprawy {monitor} od {t.patience} epok")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    run.summary["best_epoch"] = best_epoch
    run.summary[f"best/{monitor}"] = best
    results: dict[str, float] = {}

    # Pełna walidacja (bez stride) najlepszego modelu
    val_metrics, _, _, _ = evaluate(model, val_ws, cfg, appliance, "val_full")
    results.update(val_metrics)
    if test_ws is not None:
        test_metrics, per_house, pred, windows = evaluate(model, test_ws, cfg, appliance, "test")
        results.update(test_metrics)
        table = wandb.Table(columns=["house", *next(iter(per_house.values())).keys()])
        for house, m in per_house.items():
            table.add_data(house, *m.values())
        run.log({"test/per_house": table}, step=step)
        fig = _plot_examples(test_ws, pred, windows, appliance, seed=t.seed)
        if fig is not None:
            run.log({f"test/examples/{appliance}": wandb.Image(fig)}, step=step)
            plt.close(fig)
    for k, v in results.items():
        run.summary[k] = v
    print("  " + "  ".join(f"{k} {v:.4g}" for k, v in results.items() if k.startswith("test/")))
    run.finish()
    return results
