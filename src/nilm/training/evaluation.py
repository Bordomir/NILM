"""
Ocena zapisanych checkpointów (job_type "eval") i dobór post-processingu.

Przewidywania liczymy raz, a potem sprawdzamy siatkę wariantów cfg.eval. Wariant wybieramy
po walidacji (val/mae), test tylko raportujemy, żeby nie dopasowywać się do domów testowych.
"""

import copy
import functools
import itertools
from dataclasses import asdict
from pathlib import Path

import numpy as np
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
from nilm.training.trainer import Predictions, load_split, predict, score, target_offset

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


def _ensemble(parts: list[tuple[Predictions, WindowSet]]) -> tuple[Predictions, WindowSet]:
    """
    Uśrednia przewidywania kilku modeli tego samego urządzenia.

    Modele mogą mieć różne okna, więc łączymy je po indeksie próbki celu i bierzemy tylko próbki,
    które ma każdy model (dłuższe okno = mniej poprawnych okien przy granicach segmentów).
    """
    if len(parts) == 1:
        return parts[0]
    targets = [ws.target_idx[p.windows].cpu().numpy() for p, ws in parts]
    common = functools.reduce(np.intersect1d, targets)
    picks = [np.searchsorted(t, common) for t in targets]  # okna w kolejności rosnącej -> t posortowane
    mean = lambda f: np.mean([getattr(p, f)[i] for (p, _), i in zip(parts, picks, strict=True)], axis=0)  # noqa: E731
    first, ws = parts[0]
    pred = Predictions(
        power=mean("power"),
        prob_on=mean("prob_on"),
        gated_power=mean("gated_power"),
        true=first.true[picks[0]],
        windows=first.windows[torch.from_numpy(picks[0]).to(first.windows.device)],
        loss=float(np.mean([p.loss for p, _ in parts])),
    )
    return pred, ws


def evaluate_checkpoint(
    paths: str | Path | list[str | Path], log: bool = True, name: str | None = None
) -> dict[str, float]:
    """Ocena jednego checkpointu albo ensemble kilku (uśrednione przewidywania) tego samego urządzenia."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_houses()
    parts: dict[str, list[tuple[Predictions, WindowSet]]] = {"val": [], "test": []}
    cfgs = []
    for path in paths:
        cfg, stats, model = load_checkpoint(path, device)
        cfgs.append(cfg)
        appliance = cfg.data.appliances[0]
        params = appliance_params(appliance)
        houses = sorted({*cfg.data.val_houses, *cfg.data.test_houses})
        data_dir = run_pipeline(cfg.preprocess, houses=houses)
        for split, split_houses in [("val", cfg.data.val_houses), ("test", cfg.data.test_houses)]:
            series = load_split(split_houses, meta, appliance, data_dir, split)
            ws = WindowSet(series, cfg.data.window_size, target_offset(cfg), stats, params, cfg.data.input_norm, device)
            parts[split].append((predict(model, ws, cfg.train.gated, cfg.train.amp), ws))
        del model
        torch.cuda.empty_cache()

    cfg = cfgs[0]
    for other in cfgs[1:]:
        same = (other.data.appliances, other.data.val_houses, other.data.test_houses, other.train.gated)
        if same != (cfg.data.appliances, cfg.data.val_houses, cfg.data.test_houses, cfg.train.gated):
            raise ValueError("Ensemble wymaga tego samego urządzenia, domów val/test i trybu gated")
    cfg = copy.deepcopy(cfg)
    if name:
        cfg.name = name
    elif len(paths) > 1:
        cfg.name = f"{cfg.name}-ens{len(paths)}"
    sets, preds = {}, {}
    for split in ("val", "test"):
        preds[split], sets[split] = _ensemble(parts[split])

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
        run.config.update({"checkpoints": [str(p) for p in paths], "norm_stats": asdict(stats)})
        table = wandb.Table(columns=["gate_threshold", "min_power_w", *keys])
        for g, mw, m in rows:
            table.add_data(str(g), mw, *(m[k] for k in keys))
        run.log({"eval/postprocess_grid": table})
        for k, v in metrics.items():
            run.summary[k] = v
        run.finish()
    return metrics
