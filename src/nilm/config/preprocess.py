"""Config warstwy 1 obróbki danych (surowe CSV -> oczyszczone Parquet)."""

from dataclasses import dataclass


@dataclass
class PreprocessConfig:
    """
    Parametry preprocessingu z których liczony jest hash wyniku.

    Zasady:
    - tylko pola, które zmieniają zawartość plików wyjściowych, bo inaczej zmieniałyby hash bez powodu,
    - nowe pole dodajemy razem z etapem w steps.py, który go używa
    """

    # remove_spikes: Aggregate powyżej tej wartości to błąd pomiaru (przyłącze domowe w UK to ok. 23 kW);
    # takie próbki traktujemy jak brakujące. Kanały urządzeń przycinamy do max_appliance_w.
    max_aggregate_w: float = 20_000
    max_appliance_w: float = 4_000

    # resample: stała siatka czasu; dziury do max_fill_gap_s uzupełniamy ostatnią wartością,
    # dłuższe rozcinają dane na segmenty
    sample_period_s: int = 8
    max_fill_gap_s: int = 180

    # drop_short_segments: segmenty krótsze niż to są za krótkie na sensowne okna
    min_segment_s: int = 3_600
