"""Config eksperymentu: obróbka danych, dane, model, trening i W&B; pliki YAML w configs/."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nilm.config.loading import read_yaml, update_dataclass
from nilm.config.preprocess import PreprocessConfig

WandbMode = Literal["online", "offline", "disabled"]
# Która próbka okna jest celem: ostatnia (model działa w czasie rzeczywistym)
# albo środkowa (seq2point; model widzi też to, co było po niej)
TargetPosition = Literal["last", "middle"]
LossName = Literal["mse", "huber", "l1"]
SchedulerName = Literal["none", "cosine", "onecycle"]


@dataclass
class DataConfig:
    window_size: int = 100
    target_position: TargetPosition = "last"
    # Bierzemy co k-te okno: stride dla treningu, eval_stride dla walidacji i testu.
    # Końcowe wyniki testowe liczymy z eval_stride = 1.
    stride: int = 1
    eval_stride: int = 1
    appliances: list[str] = field(default_factory=list)
    train_houses: list[str] = field(default_factory=list)
    val_houses: list[str] = field(default_factory=list)
    test_houses: list[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    # Nazwa z MODELS w src/nilm/models/__init__.py
    name: str = "cnn1d"
    # Hiperparametry przekazywane do konstruktora modelu, np. {"hidden": 64}
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 10
    batch_size: int = 256
    lr: float = 1e-3
    # Funkcja straty na znormalizowanych celach: mse | huber | l1
    loss: LossName = "mse"
    # Optymalizator AdamW; 0 = zwykły Adam
    weight_decay: float = 0.0
    # Zmiana lr w trakcie treningu: none | cosine (do 0 na końcu) | onecycle (rozgrzewka, potem spadek)
    scheduler: SchedulerName = "none"
    # Przycinanie normy gradientu; 0 = bez przycinania
    grad_clip: float = 0.0
    # Mieszana precyzja bf16 na GPU: szybszy trening, wagi i strata nadal w float32
    amp: bool = False
    # Koniec treningu po tylu epokach bez poprawy val/mae/mean; 0 = zawsze wszystkie epoki
    early_stopping_patience: int = 0
    # Procesy wczytujące dane równolegle z treningiem; 0 = w głównym procesie (łatwiejsze debugowanie)
    num_workers: int = 4
    # Co ile kroków logujemy train/loss do W&B
    log_every_steps: int = 100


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
    wandb: WandbConfig = field(default_factory=WandbConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    cfg = ExperimentConfig()
    update_dataclass(cfg, read_yaml(path))
    return cfg
