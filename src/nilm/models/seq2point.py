"""
Seq2point w pełnej wersji z artykułu Zhang i in. (2018), "Sequence-to-point learning
with neural networks for non-intrusive load monitoring".

5 warstw konwolucji (30, 30, 40, 50, 50 filtrów) -> dense 1024 -> pobór każdego urządzenia.
"""

from collections.abc import Sequence

import torch
from torch import nn

from nilm.models.base import NILMModel


class Seq2Point(NILMModel):
    def __init__(
        self,
        window_size: int,
        n_appliances: int,
        channels: Sequence[int] = (30, 30, 40, 50, 50),
        kernel_sizes: Sequence[int] = (10, 8, 6, 5, 5),
        hidden: int = 1024,
        dropout: float = 0.2,
    ):
        super().__init__(window_size, n_appliances)
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels i kernel_sizes muszą mieć tę samą długość")

        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels, kernel in zip(channels, kernel_sizes, strict=True):
            layers += [nn.Conv1d(in_channels, out_channels, kernel, padding="same"), nn.ReLU()]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels * window_size, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_appliances),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
