"""
Parametry urządzeń używane w treningu i ewaluacji.

- on_threshold: pobór [W], od którego urządzenie uznajemy za włączone (F1, losowanie okien "on"),
- max_power: górna granica poboru [W]; cel jest do niej przycinany i przez nią dzielony (skala celu).

Progi jak w literaturze dla REFIT (seq2point, Zhang i in. 2018; D'Incecco i in. 2019).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ApplianceParams:
    on_threshold: float
    max_power: float


APPLIANCE_PARAMS: dict[str, ApplianceParams] = {
    "kettle": ApplianceParams(on_threshold=2000, max_power=3200),
    "microwave": ApplianceParams(on_threshold=200, max_power=3000),
    "fridge_freezer": ApplianceParams(on_threshold=50, max_power=400),
    "dishwasher": ApplianceParams(on_threshold=10, max_power=2600),
    "washing_machine": ApplianceParams(on_threshold=20, max_power=2600),
    # Telewizor: w REFIT to zwykle "Television Site" (TV + dekoder/DVD/konsola na jednym IAM),
    # w trybie pracy ok. 30-300 W; 20 W odcina czuwanie większości gniazd
    "television": ApplianceParams(on_threshold=20, max_power=400),
}


def appliance_params(appliance: str) -> ApplianceParams:
    if appliance not in APPLIANCE_PARAMS:
        raise ValueError(f"Brak parametrów dla '{appliance}', dopisz je do APPLIANCE_PARAMS")
    return APPLIANCE_PARAMS[appliance]
