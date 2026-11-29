"""
Moduł do etapów. Tutaj umieszczamy wszystkie funkcje do czyszczenia danych.
Każda funkcja ma mieć sygnaturę StepFn, a do pipeline'u trafia opakowana w Step z nazwą.

"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nilm.config.preprocess import PreprocessConfig
from nilm.data.preprocessing.io import APPLIANCE_COLS, POWER_COLS, SEGMENT_COL

StepFn = Callable[[pd.DataFrame, PreprocessConfig], tuple[pd.DataFrame, dict]]


@dataclass(frozen=True)
class Step:
    """
    Etap obróbki z jawną nazwą.

    Nazwa trafia do hasha i raportu, więc musi być unikalna w STEPS;
    zmiana nazwy oznacza nowy hash, czyli ponowną obróbkę danych.
    """

    name: str
    fn: StepFn


def remove_spikes(df: pd.DataFrame, cfg: PreprocessConfig) -> tuple[pd.DataFrame, dict]:
    """
    Usuwa fizycznie niemożliwe odczyty.

    Próbki z Aggregate > max_aggregate_w albo < 0 są usuwane (resample potraktuje je jak dziurę),
    kanały urządzeń przycinamy do [0, max_appliance_w].
    """
    agg = df["Aggregate"]
    bad = (agg > cfg.max_aggregate_w) | (agg < 0)
    df = df.loc[~bad].copy()

    appliances = df[APPLIANCE_COLS]
    clipped = int(((appliances > cfg.max_appliance_w) | (appliances < 0)).to_numpy().sum())
    df[APPLIANCE_COLS] = appliances.clip(0, cfg.max_appliance_w)
    return df, {"aggregate_spikes_removed": int(bad.sum()), "appliance_values_clipped": clipped}


def resample(df: pd.DataFrame, cfg: PreprocessConfig) -> tuple[pd.DataFrame, dict]:
    """
    Przenosi dane na stałą siatkę co sample_period_s (średnia w przedziale).

    Puste przedziały do max_fill_gap_s uzupełniamy ostatnią wartością; dłuższe dziury zostają
    pominięte, a numer segmentu (kolumna SEGMENT_COL) rośnie za każdą z nich o 1.
    """
    period = f"{cfg.sample_period_s}s"
    out = df[POWER_COLS].astype("float32").resample(period).mean()
    limit = max(cfg.max_fill_gap_s // cfg.sample_period_s, 0)
    out = out.ffill(limit=limit)

    present = out["Aggregate"].notna().to_numpy()
    out = out.loc[present]
    # Nowy segment zaczyna się tam, gdzie poprzednia próbka siatki była pusta (po uzupełnieniu)
    starts = np.r_[True, ~present[:-1]][present]
    out[SEGMENT_COL] = np.cumsum(starts).astype("int64") - 1
    out[APPLIANCE_COLS] = out[APPLIANCE_COLS].fillna(0)
    return out, {"segments": int(out[SEGMENT_COL].iloc[-1]) + 1 if len(out) else 0}


def drop_short_segments(df: pd.DataFrame, cfg: PreprocessConfig) -> tuple[pd.DataFrame, dict]:
    """Usuwa segmenty krótsze niż min_segment_s i numeruje pozostałe od 0."""
    min_len = cfg.min_segment_s // cfg.sample_period_s
    sizes = df.groupby(SEGMENT_COL).size()
    keep = sizes.index[sizes >= min_len]
    df = df.loc[df[SEGMENT_COL].isin(keep)].copy()
    df[SEGMENT_COL] = pd.factorize(df[SEGMENT_COL])[0].astype("int64")
    return df, {"segments_dropped": int((sizes < min_len).sum()), "segments_kept": len(keep)}
