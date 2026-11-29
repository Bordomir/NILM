"""
Dane do treningu jednego urządzenia: szeregi domów z warstwy 1 sklejone w jeden ciąg na GPU.

Okna wycinamy indeksowaniem na GPU (bez DataLoadera), co przy kilkudziesięciu milionach okien
jest o rzędy wielkości szybsze niż __getitem__ po jednym oknie.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nilm.config import InputNorm
from nilm.data.appliances import ApplianceParams
from nilm.data.dataset import NILMWindowDataset, appliance_target
from nilm.data.preprocessing.io import SEGMENT_COL
from nilm.data.preprocessing.metadata import HouseMeta


@dataclass
class HouseSeries:
    name: str
    aggregate: np.ndarray  # (N,) float32 [W]
    target: np.ndarray  # (N,) float32 [W], NaN = nieznany cel
    segments: np.ndarray  # (N,) int64


def load_house_series(processed_dir: str | Path, house: HouseMeta, appliance: str) -> HouseSeries:
    """Wczytuje z parquetu tylko kolumny potrzebne dla danego urządzenia."""
    columns = ["Aggregate", SEGMENT_COL, *(ch.column for ch in house.channels_for(appliance))]
    df = pd.read_parquet(Path(processed_dir) / f"{house.name}.parquet", columns=columns)
    return HouseSeries(
        name=house.name,
        aggregate=df["Aggregate"].to_numpy(np.float32),
        target=appliance_target(df, house, appliance).to_numpy(np.float32),
        segments=df[SEGMENT_COL].to_numpy(np.int64),
    )


@dataclass(frozen=True)
class NormStats:
    """Statystyki normalizacji, liczone tylko na domach treningowych."""

    agg_mean: float
    agg_std: float
    target_scale: float

    @staticmethod
    def from_series(series: list[HouseSeries], params: ApplianceParams) -> "NormStats":
        agg = np.concatenate([s.aggregate for s in series]).astype(np.float64)
        return NormStats(agg_mean=float(agg.mean()), agg_std=float(agg.std()), target_scale=params.max_power)


class WindowSet:
    """
    Okna z kilku domów; okno nigdy nie przechodzi przez granicę segmentu ani domu.

    Wejście: znormalizowany Aggregate (B, 1, W). Cel: pobór w próbce target_offset okna,
    przycięty do [0, max_power] i podzielony przez target_scale.
    """

    def __init__(
        self,
        series: list[HouseSeries],
        window_size: int,
        target_offset: int,
        stats: NormStats,
        params: ApplianceParams,
        input_norm: InputNorm,
        device: torch.device,
    ):
        if not series:
            raise ValueError("Pusty zbiór domów")
        self.window_size, self.target_offset = window_size, target_offset
        self.stats, self.params, self.input_norm, self.device = stats, params, input_norm, device
        self.house_names = [s.name for s in series]

        # Numery segmentów przesuwamy, żeby były unikalne w całym sklejonym ciągu
        segments, offset = [], 0
        for s in series:
            segments.append(s.segments + offset)
            offset = int(segments[-1].max()) + 1
        segments = np.concatenate(segments)
        aggregate = np.concatenate([s.aggregate for s in series])
        target = np.concatenate([s.target for s in series])
        house_idx = np.concatenate([np.full(len(s.aggregate), i, dtype=np.int64) for i, s in enumerate(series)])

        ends = NILMWindowDataset._valid_window_ends(target[:, None], segments, window_size, target_offset)
        target_idx = ends - window_size + 1 + target_offset

        self.aggregate_raw = torch.from_numpy(aggregate).to(device)
        self.aggregate = (self.aggregate_raw - stats.agg_mean) / stats.agg_std
        self.target_raw = torch.from_numpy(np.nan_to_num(target)).to(device)
        self.target_idx = torch.from_numpy(target_idx).to(device)
        self.house_of_window = torch.from_numpy(house_idx[target_idx]).to(device)
        is_on = target[target_idx] >= params.on_threshold
        self.on_windows = torch.from_numpy(np.flatnonzero(is_on)).to(device)
        self._offsets = torch.arange(window_size, device=device) - target_offset

    def __len__(self) -> int:
        return len(self.target_idx)

    @property
    def on_ratio(self) -> float:
        return len(self.on_windows) / max(len(self), 1)

    def batch(self, windows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """windows: numery okien (B,) -> (x (B, 1, W), y (B,)) w jednostkach znormalizowanych."""
        t = self.target_idx[windows]
        return self._finalize(self.aggregate[t[:, None] + self._offsets], self.target_raw[t])

    def augmented_batch(
        self, windows: torch.Tensor, inject_prob: float, offset_w: float, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Batch treningowy z augmentacją:

        - inject_prob: w oknach, gdzie urządzenie jest wyłączone, z tym prawdopodobieństwem dodajemy
          do Aggregate i do celu przebieg urządzenia z losowego okna "on" (przesunięty losowo w czasie),
          czyli syntetyczne włączenie na tle innego domu/momentu,
        - offset_w: do Aggregate dodajemy stałą z U(0, offset_w) [W] (inne obciążenie bazowe domu).
        """
        t = self.target_idx[windows]
        x = self.aggregate[t[:, None] + self._offsets]
        y = self.target_raw[t]
        b, n = len(windows), len(self.target_raw)
        rand = lambda: torch.rand(b, device=self.device, generator=generator)  # noqa: E731

        if inject_prob > 0 and len(self.on_windows):
            own = self.target_raw[t[:, None] + self._offsets]
            quiet = own.amax(dim=1) < self.params.on_threshold
            do = quiet & (rand() < inject_prob)
            src = self.on_windows[torch.randint(len(self.on_windows), (b,), device=self.device, generator=generator)]
            shift = ((rand() - 0.5) * self.window_size).long()
            src_idx = (self.target_idx[src] + shift)[:, None] + self._offsets
            trace = self.target_raw[src_idx.clamp(0, n - 1)] * do[:, None]
            x = x + trace / self.stats.agg_std
            y = y + trace[:, self.target_offset]

        if offset_w > 0:
            x = x + (rand() * offset_w / self.stats.agg_std)[:, None]
        return self._finalize(x, y)

    def _finalize(self, x: torch.Tensor, y_watts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.input_norm == "window":
            x = x - x.mean(dim=1, keepdim=True)
        y = y_watts.clamp(0, self.params.max_power) / self.stats.target_scale
        return x.unsqueeze(1), y

    def sample(self, batch_size: int, on_fraction: float, generator: torch.Generator) -> torch.Tensor:
        """Losowe numery okien; on_fraction z nich to okna z włączonym urządzeniem."""
        n_on = int(round(batch_size * on_fraction)) if len(self.on_windows) else 0
        rand = torch.randint(len(self), (batch_size - n_on,), device=self.device, generator=generator)
        if n_on == 0:
            return rand
        on = self.on_windows[torch.randint(len(self.on_windows), (n_on,), device=self.device, generator=generator)]
        return torch.cat([rand, on])

    def sequential(self, batch_size: int, stride: int = 1):
        """Kolejne numery okien (co stride-te okno), po batch_size naraz."""
        all_windows = torch.arange(0, len(self), stride, device=self.device)
        yield from torch.split(all_windows, batch_size)
