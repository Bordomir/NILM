"""
CNN + dwukierunkowy GRU: konwolucja wyciąga lokalne kształty (skoki, plateau),
GRU w obie strony łączy je w czasie. Wyjście z ostatniej warstwy GRU uśredniamy
po czasie i doklejamy stan ze środka okna (tam leży cel przy target_position: middle).
"""

import torch
from torch import nn

from nilm.models.base import NILMModel


class CNNBiGRU(NILMModel):
    def __init__(
        self,
        window_size: int,
        n_appliances: int,
        conv_channels: int = 32,
        kernel_size: int = 5,
        hidden: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__(window_size, n_appliances)
        self.conv = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size, padding="same"),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size, padding="same"),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            conv_channels,
            hidden,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(4 * hidden, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_appliances),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x).transpose(1, 2)  # (batch, czas, kanały)
        out, _ = self.gru(features)  # (batch, czas, 2 * hidden)
        pooled = torch.cat([out.mean(dim=1), out[:, self.window_size // 2]], dim=1)
        return self.head(pooled)
