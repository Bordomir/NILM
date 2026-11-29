"""
Ocena zapisanych checkpointów (job_type "eval") i dobór post-processingu.

Przewidywania liczymy raz, a potem sprawdzamy siatkę wariantów cfg.eval. Wariant wybieramy
po walidacji (val/mae), test tylko raportujemy, żeby nie dopasowywać się do domów testowych.
"""

import copy
import itertools
from dataclasses import asdict
from pathlib import Path

import torch

import wandb
from nilm.config import ExperimentConfig
from nilm.config.loading import update_dataclass
from nilm.data.appliances import appliance_params
from nilm.data.preprocessing.metadata import load_houses
from nilm.data.preprocessing.pipeline import run_pipeline
from nilm.models import build_model
from nilm.tracking import init_run
from nilm.training.data import NormStats, WindowSet
from nilm.training.trainer import load_split, predict, score, target_offset

GATE_THRESHOLDS = [None, 0.3, 0.5, 0.7]
MIN_POWER_FRACTIONS = [0.0, 0.25, 0.5]  # ułamek progu on_threshold urządzenia


def load_checkpoint(path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    cfg = ExperimentConfig()
    update_dataclass(cfg, ckpt["config"])
    stats = NormStats(**ckpt["norm_stats"])
    model = build_model(cfg.model, cfg.data.window_size, target_offset(cfg)).to(device)
    model.load_state_dict(ckpt["model"])
    return cfg, stats, model


def evaluate_checkpoint(path: str | Path, log: bool = True) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, stats, model = load_checkpoint(path, device)
    appliance = cfg.data.appliances[0]
    params = appliance_params(appliance)
    data_dir = run_pipeline(cfg.preprocess, houses=sorted({*cfg.data.val_houses, *cfg.data.test_houses}))

    meta = load_houses()
    sets = {}
    for split, houses in [("val", cfg.data.val_houses), ("test", cfg.data.test_houses)]:
        series = load_split(houses, meta, appliance, data_dir, split)
        sets[split] = WindowSet(
            series, cfg.data.window_size, target_offset(cfg), stats, params, cfg.data.input_norm, device
        )
    preds = {split: predict(model, ws, cfg.train.gated, cfg.train.amp) for split, ws in sets.items()}

    gates = GATE_THRESHOLDS if cfg.train.onoff_weight > 0 else [None]
    rows, best = [], None
    for gate, frac in itertools.product(gates, MIN_POWER_FRACTIONS):
        variant = copy.deepcopy(cfg)
        variant.eval.gate_threshold, variant.eval.min_power_w = gate, frac * params.on_threshold
        m = {}
        for split, ws in sets.items():
            m.update(score(preds[split], ws, variant, appliance, split)[0])
        rows.append((gate, variant.eval.min_power_w, m))
        if best is None or m[f"val/mae/{appliance}"] < best[2][f"val/mae/{appliance}"]:
            best = (gate, variant.eval.min_power_w, m)

    print(f"{cfg.name}: wariant post-processingu (wybór po val/mae)")
    keys = [f"{s}/{k}/{appliance}" for s in ("val", "test") for k in ("mae", "sae", "f1")]
    print(f"  {'gate':>5} {'min_w':>6} " + " ".join(f"{k.split('/')[0]}/{k.split('/')[1]:>4}" for k in keys))
    for gate, min_w, m in rows:
        mark = " *" if (gate, min_w) == best[:2] else ""
        print(f"  {gate!s:>5} {min_w:6.0f} " + " ".join(f"{m[k]:8.3f}" for k in keys) + mark)

    gate, min_w, metrics = best
    cfg.eval.gate_threshold, cfg.eval.min_power_w = gate, min_w
    if log:
        cfg.name = f"{cfg.name}-eval"
        run = init_run(cfg, "eval", data_hash=data_dir.name)
        run.config.update({"checkpoint": str(path), "norm_stats": asdict(stats)})
        table = wandb.Table(columns=["gate_threshold", "min_power_w", *keys])
        for g, mw, m in rows:
            table.add_data(str(g), mw, *(m[k] for k in keys))
        run.log({"eval/postprocess_grid": table})
        for k, v in metrics.items():
            run.summary[k] = v
        run.finish()
    return metrics
