"""
TCN: stos rezydualnych bloków z konwolucjami dylatowanymi (Bai i in., 2018).

Dylatacja rośnie 1, 2, 4, ..., więc pole widzenia rośnie wykładniczo z liczbą bloków
przy małej liczbie parametrów. Konwolucje są symetryczne (padding "same"), bo cel
może leżeć w środku okna. Na końcu kanały zwężamy konwolucją 1x1 i spłaszczamy,
żeby głowa wiedziała, w którym miejscu okna coś się stało.
"""

import torch
from torch import nn

from nilm.models.base import NILMModel


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding="same", dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding="same", dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TCN(NILMModel):
    def __init__(
        self,
        window_size: int,
        n_appliances: int,
        channels: int = 64,
        n_blocks: int = 8,
        kernel_size: int = 3,
        bottleneck: int = 8,
        hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__(window_size, n_appliances)
        self.stem = nn.Conv1d(1, channels, kernel_size, padding="same")
        self.blocks = nn.Sequential(*[ResidualBlock(channels, kernel_size, 2**i, dropout) for i in range(n_blocks)])
        self.head = nn.Sequential(
            nn.Conv1d(channels, bottleneck, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(bottleneck * window_size, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_appliances),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x)))
