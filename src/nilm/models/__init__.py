"""
Architektury sieci. Każdy model dostaje okno (B, 1, W) i zwraca (B, 2):
kolumna 0 to pobór (w skali celu), kolumna 1 to logit stanu włączone/wyłączone.

Nowy model: klasa z konstruktorem (window_size, target_offset, **params) + wpis w MODELS.
"""

from typing import Any

from torch import nn

from nilm.config import ModelConfig
from nilm.models.cnn import Seq2Point, TemporalConvNet
from nilm.models.rnn import ConvRNN
from nilm.models.transformer import WindowTransformer

MODELS: dict[str, type[nn.Module]] = {
    "seq2point": Seq2Point,
    "tcn": TemporalConvNet,
    "rnn": ConvRNN,
    "transformer": WindowTransformer,
}


def build_model(cfg: ModelConfig, window_size: int, target_offset: int) -> nn.Module:
    if cfg.name not in MODELS:
        raise ValueError(f"Nieznany model '{cfg.name}', dostępne: {sorted(MODELS)}")
    params: dict[str, Any] = dict(cfg.params)
    return MODELS[cfg.name](window_size=window_size, target_offset=target_offset, **params)
