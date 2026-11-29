"""Modele rekurencyjne."""

import torch
from torch import nn


class ConvRNN(nn.Module):
    """
    Konwolucja + dwukierunkowy GRU/LSTM (w duchu Kelly i Knottenbelt 2015).

    Konwolucja z krokiem `stride` skraca sekwencję, żeby RNN był szybszy na długich oknach.
    Wynik: stan RNN w pozycji celu połączony ze średnią po sekwencji.
    """

    def __init__(
        self,
        window_size: int,
        target_offset: int,
        conv_channels: int = 32,
        hidden: int = 128,
        layers: int = 2,
        cell: str = "gru",
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.target_pos = target_offset // stride
        self.conv = nn.Sequential(
            nn.Conv1d(1, conv_channels, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(conv_channels, conv_channels, stride, stride=stride) if stride > 1 else nn.Identity(),
        )
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn_cls(
            conv_channels, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.head = nn.Sequential(nn.Linear(4 * hidden, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.conv(x).transpose(1, 2))  # (B, L, 2*hidden)
        pos = min(self.target_pos, h.shape[1] - 1)
        return self.head(torch.cat([h[:, pos], h.mean(dim=1)], dim=1))
