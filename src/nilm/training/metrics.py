"""
Metryki NILM liczone na pełnych szeregach w watach.

- mae: średni błąd bezwzględny [W],
- sae: |energia przewidziana - energia prawdziwa| / energia prawdziwa (błąd całkowitego zużycia),
- nde: suma kwadratów błędów / suma kwadratów celu (znormalizowany błąd rozkładu),
- precision / recall / f1: stan włączony = pobór >= on_threshold.
"""

import numpy as np


def nilm_metrics(pred: np.ndarray, true: np.ndarray, on_threshold: float) -> dict[str, float]:
    pred, true = pred.astype(np.float64), true.astype(np.float64)
    err = pred - true
    energy_true = true.sum()

    pred_on, true_on = pred >= on_threshold, true >= on_threshold
    tp = float((pred_on & true_on).sum())
    precision = tp / max(pred_on.sum(), 1)
    recall = tp / max(true_on.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "mae": float(np.abs(err).mean()),
        "sae": float(abs(pred.sum() - energy_true) / max(energy_true, 1e-9)),
        "nde": float((err**2).sum() / max((true**2).sum(), 1e-9)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
