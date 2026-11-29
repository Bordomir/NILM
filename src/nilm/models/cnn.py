"""Modele konwolucyjne."""

import torch
from torch import nn


class Seq2Point(nn.Module):
    """
    Seq2point (Zhang i in. 2018): 5 warstw konwolucji, warstwa gęsta, pobór w jednej próbce okna.

    Pozycja celu (target_offset) jest zaszyta w warstwie gęstej, więc nie jest używana jawnie.
    """

    def __init__(self, window_size: int, target_offset: int, dense: int = 1024, dropout: float = 0.1):
        super().__init__()
        layers, ch_in = [], 1
        for ch_out, k in [(30, 10), (30, 8), (40, 6), (50, 5), (50, 5)]:
            layers += [nn.Conv1d(ch_in, ch_out, k, padding="same"), nn.ReLU()]
            ch_in = ch_out
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(50 * window_size, dense),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, dilation=dilation, padding="same"),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, dilation=dilation, padding="same"),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TemporalConvNet(nn.Module):
    """
    Rezydualna sieć z konwolucjami rozszerzanymi (dilation 1, 2, 4, ...), niekauzalna.

    Pole widzenia rośnie wykładniczo z liczbą bloków. Wynik bierzemy z cech w pozycji celu
    połączonych ze średnią po całym oknie (kontekst globalny, np. czy trwa cykl prania).
    """

    def __init__(
        self,
        window_size: int,
        target_offset: int,
        channels: int = 64,
        kernel: int = 3,
        blocks: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.target_offset = target_offset
        self.stem = nn.Conv1d(1, channels, 5, padding="same")
        self.blocks = nn.Sequential(*(_ResidualBlock(channels, kernel, 2 ** (i % 10), dropout) for i in range(blocks)))
        self.head = nn.Sequential(nn.Linear(2 * channels, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x))
        features = torch.cat([h[:, :, self.target_offset], h.mean(dim=2)], dim=1)
        return self.head(features)
