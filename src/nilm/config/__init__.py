"""
Configi projektu: dataclasses jako schemat + pliki YAML w configs/.

Importujemy z nilm.config, a nie z podmodułów; podział na pliki jest szczegółem implementacji.
"""

from nilm.config.experiment import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    InputNorm,
    LossName,
    ModelConfig,
    TargetPosition,
    TrainConfig,
    WandbConfig,
    WandbMode,
    load_config,
)
from nilm.config.preprocess import PreprocessConfig

__all__ = [
    "DataConfig",
    "EvalConfig",
    "ExperimentConfig",
    "InputNorm",
    "LossName",
    "ModelConfig",
    "PreprocessConfig",
    "TargetPosition",
    "TrainConfig",
    "WandbConfig",
    "WandbMode",
    "load_config",
]
