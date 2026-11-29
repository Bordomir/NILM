"""Modele z atencją."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class WindowTransformer(nn.Module):
    """
    Enkoder transformera na oknie (w duchu BERT4NILM, ale z wyjściem seq2point).

    Okno dzielimy konwolucją na fragmenty po `patch` próbek (tokeny), dodajemy uczony
    embedding pozycji i przepuszczamy przez enkoder (pre-norm). Wynik: token z próbką celu
    połączony ze średnią po tokenach.
    """

    def __init__(
        self,
        window_size: int,
        target_offset: int,
        d_model: int = 128,
        heads: int = 8,
        layers: int = 4,
        patch: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch = patch
        self.tokens = math.ceil(window_size / patch)
        self.pad = self.tokens * patch - window_size
        self.target_token = target_offset // patch

        self.local = nn.Sequential(nn.Conv1d(1, d_model // 2, 5, padding=2), nn.GELU())
        self.embed = nn.Conv1d(d_model // 2, d_model, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, self.tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff_mult * d_model, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, self.pad), mode="replicate")
        h = self.embed(self.local(x)).transpose(1, 2) + self.pos  # (B, T, d)
        h = self.norm(self.encoder(h))
        return self.head(torch.cat([h[:, self.target_token], h.mean(dim=1)], dim=1))
