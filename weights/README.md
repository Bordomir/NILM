# Wagi modeli

Wytrenowane modele trzymamy w gicie, żeby każdy mógł je ocenić i porównać ze swoimi bez ponownego treningu.
Reszta wyników (`outputs/`) zostaje poza gitem.

## Układ

```
weights/<urządzenie>/<nazwa runu W&B>-<id runu>.pt
```

Nazwa pliku to nazwa i id runu treningowego w W&B (projekt `DL_NILM/nilm`), więc po id łatwo znaleźć krzywe uczenia.
Każdy plik jest samowystarczalny: zawiera wagi (`model`), pełny config treningu (`config`) i statystyki normalizacji
(`norm_stats`). Nie potrzeba do niego pliku YAML.

Opis maszynowy (skład ensemble, post-processing, metryki) jest w [models.yaml](models.yaml).

## Aktualnie najlepsze modele (runda 5, podział v2)

Każde urządzenie to ensemble: średnia przewidywań kilku modeli BiGRU (3 seedy, czasem plus model z innym oknem).
Podział v2: walidacja na domach 5 i 9, test na domach 2 i 15, House_11 i House_21 (fotowoltaika) poza podziałem.

| urządzenie | modele | val MAE | test MAE | test SAE | test F1 | run ensemble w W&B |
|---|---|---|---|---|---|---|
| kettle | 3 × w299 | 8.89 | 4.12 | 0.025 | 0.893 | `r5-rnn-w299-kettle-ens3` |
| microwave | 3 × w599 + w299 | 15.39 | 3.12 | 0.044 | 0.518 | `r5-rnn-microwave-ens4-mixed` |
| fridge_freezer | 3 × w1199 | 30.73 | 19.52 | 0.173 | 0.776 | `r5-rnn-w1199-fridge-ens3` |
| dishwasher | 3 × w1199 + w599 | 24.44 | 13.91 | 0.098 | 0.770 | `r5-rnn-dishwasher-ens4-mixed` |
| washing_machine | 3 × w599 + w1199 | 18.36 | 5.58 | 0.043 | 0.851 | `r5-rnn-washing-ens4-mixed` |

Post-processing (próg bramki on/off i minimalna moc) wybieramy po walidacji. Test tylko raportujemy.

## Jak ocenić i porównać

Cały ensemble jednego urządzenia (siatka post-processingu, wybór po val):

```bash
uv run python scripts/evaluate.py weights/kettle/*.pt --ensemble --no-log
```

Pojedynczy model:

```bash
uv run python scripts/evaluate.py weights/kettle/r5-rnn-w299-kettle-f7gupb50.pt --no-log
```

Bez `--no-log` wynik trafia do W&B jako run typu `eval`. Do porównań używaj tego samego podziału domów
(`data.val_houses` / `data.test_houses` w configu w checkpoincie). Modele z innym podziałem nie są porównywalne.

## Dodawanie swoich modeli

1. Skopiuj `outputs/<run>/best.pt` do `weights/<urządzenie>/<nazwa runu>-<id runu>.pt`.
2. Dopisz wpis w `models.yaml`: pliki, metryki z `scripts/evaluate.py` i nazwę runu ensemble/eval w W&B.
3. Dodawaj tylko modele, które są coś warte (najlepsze w swojej rundzie albo do porównania), bo każdy plik zostaje
   w historii gita na zawsze. Jeden model BiGRU to ok. 2 MB.
