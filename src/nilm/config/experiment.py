"""Config eksperymentu: obróbka danych, dane, model, trening i W&B; pliki YAML w configs/."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nilm.config.loading import read_yaml, update_dataclass
from nilm.config.preprocess import PreprocessConfig

WandbMode = Literal["online", "offline", "disabled"]
TargetPosition = Literal["center", "end"]
InputNorm = Literal["global", "window"]
LossName = Literal["mse", "mae", "huber"]


@dataclass
class DataConfig:
    # Długość okna w próbkach (po resample, czyli domyślnie co 8 s); nieparzysta dla target=center
    window_size: int = 599
    # Każde urządzenie to osobny model i osobny run W&B
    appliances: list[str] = field(default_factory=list)
    # center: pobór w środku okna (seq2point, widzi "przyszłość"), end: w ostatniej próbce (przyczynowo)
    target: TargetPosition = "center"
    # global: (x - średnia) / odch. std z domów treningowych; window: dodatkowo odejmujemy średnią okna
    input_norm: InputNorm = "global"
    # Domy bez danego urządzenia są przy nim pomijane
    train_houses: list[str] = field(default_factory=list)
    val_houses: list[str] = field(default_factory=list)
    test_houses: list[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    # Nazwa z rejestru w src/nilm/models/ (MODELS)
    name: str = "seq2point"
    # Argumenty konstruktora modelu, np. {hidden: 128, layers: 4}
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 30
    # Epoka to steps_per_epoch losowych batchy (w domu jest kilka milionów okien, pełna epoka to za dużo)
    steps_per_epoch: int = 1_000
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.0
    # Ułamek batcha losowany z okien, w których urządzenie jest włączone (rzadkie urządzenia, np. kettle)
    on_fraction: float = 0.0
    loss: LossName = "mse"
    # Waga dodatkowej straty BCE na stan włączone/wyłączone (0 = wyłączona)
    onoff_weight: float = 0.0
    # gated: wynik = moc * sigmoid(logit stanu), wymaga onoff_weight > 0
    gated: bool = False
    # Early stopping: przerwij, gdy val/mae nie poprawia się przez tyle epok
    patience: int = 6
    # Walidacja po każdej epoce na co val_stride-tym oknie (szybciej); najlepszy model ocenia się na wszystkich
    val_stride: int = 4
    grad_clip: float = 1.0
    amp: bool = True
    # Wykładnicza średnia wag modelu (EMA); walidujemy i zapisujemy model uśredniony. 0 = wyłączona
    ema_decay: float = 0.0
    # Rozgrzewka EMA: decay = min(ema_decay, (1 + n) / (10 + n)) po n krokach, żeby na początku
    # uśredniony model nie był w dużej części losową inicjalizacją
    ema_warmup: bool = False
    # Augmentacja (WindowSet.augmented_batch): prawdopodobieństwo wstrzyknięcia syntetycznego włączenia
    # urządzenia w okno, w którym jest wyłączone, i maks. losowe przesunięcie Aggregate w górę [W]
    aug_inject: float = 0.0
    aug_offset_w: float = 0.0


@dataclass
class EvalConfig:
    """Post-processing przewidywań przy walidacji i teście (nie wpływa na trening)."""

    # Twarda bramka: moc = 0, gdy P(włączone) < gate_threshold; wtedy moc bierzemy z głowicy mocy
    # bez mnożenia przez sigmoid. None = bez twardej bramki. Ma sens tylko przy onoff_weight > 0
    gate_threshold: float | None = None
    # Przewidywania poniżej tej mocy [W] zerujemy (drobne "wycieki" energii przy wyłączonym urządzeniu)
    min_power_w: float = 0.0


@dataclass
class WandbConfig:
    # Wspólne miejsce logowania dla całego zespołu - nie zmieniać lokalnie
    entity: str = "DL_NILM"
    project: str = "nilm"
    # online | offline | disabled (zmienna środowiskowa WANDB_MODE ma pierwszeństwo)
    mode: WandbMode = "online"
    # debug=True loguje do osobnego projektu "<project>-dev", żeby nie zaśmiecać głównego
    debug: bool = False
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    notes: str | None = None


@dataclass
class ExperimentConfig:
    name: str | None = None
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    cfg = ExperimentConfig()
    update_dataclass(cfg, read_yaml(path))
    return cfg
