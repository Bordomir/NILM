# Szukanie najlepszego modelu NILM: podsumowanie eksperymentów

Okres: 29.11 do 3.12.2026, gałąź `model-experiments`. Wszystkie runy są w W&B (`DL_NILM/nilm`), a wagi finalnych
modeli w [weights/](../weights/README.md).

## Cel

Zbudować możliwie **użyteczny** model NILM na REFIT, czyli taki, który na domach niewidzianych przy treningu dobrze
oddaje zużycie energii i momenty pracy urządzeń. Dozwolone były dowolne zmiany: architektura, okno, obróbka danych,
hiperparametry.

Na początku traktowałem zadanie trochę jak porównanie architektur. Po doprecyzowaniu celu (2.12) liczy się już tylko
najlepszy wynik. Od rundy 5 przestałem więc porównywać rodziny modeli i dopracowywałem zwycięzcę.

## Jak eksperymenty były robione

### Zasady (zgodne z [workflow.md](workflow.md) i [wandb.md](wandb.md))

- Jeden plik YAML na eksperyment w `configs/<runda>/`, komentarz w nagłówku mówi, co i dlaczego zmieniam.
- Każdy run idzie przez `nilm.tracking.init_run`. Próby (`wandb.debug: true`, mało kroków) trafiają do `nilm-dev`,
  a prawdziwe runy do `nilm`, zawsze po commicie, więc każdy run ma w W&B swój commit.
- Metryki nazywane `zbiór/metryka/urządzenie`, np. `test/mae/kettle`.
- **Model wybieram tylko po walidacji. Test wyłącznie raportuję**, żeby nie dopasować się do domów testowych.
- Jeden model = jedno urządzenie (podejście seq2point, z którym porównuje się literatura). Config może wymieniać
  kilka urządzeń, ale każde dostaje osobną sieć, osobny run i osobny checkpoint.

### Dane

- REFIT, próbkowanie 8 s. Czyszczenie: przerwy do 180 s są wypełniane, krótsze niż godzina fragmenty odrzucane,
  odczyty powyżej 20 kW (licznik) i 4 kW (urządzenie) są obcinane.
- Kanały mapowane na urządzenia przez `houses.yaml`, z uwzględnieniem zmian urządzeń na kanale w czasie.
- Urządzenia: czajnik, mikrofalówka, lodówka (fridge_freezer), zmywarka, pralka. W rundzie 6 próbowałem też
  telewizora.
- Okna z sygnału licznika, cel to moc urządzenia w **środkowej** próbce okna (seq2point). Okna wycinane bezpośrednio
  na GPU, bez DataLoadera, co przy kilkudziesięciu milionach okien jest o rzędy wielkości szybsze.

**Podział domów:**

| | rundy 1-4 (podział v1) | rundy 5-6 (podział v2) |
|---|---|---|
| trening | 1, 3, 4, 6, 7, 8, 9, 10, 12, 13, 16, 17, 18, 19, 20 | to samo bez House_9 |
| walidacja | 5 | **5 i 9** |
| test | 2, 15 | 2, 15 |

House_11 i House_21 (fotowoltaika) są poza podziałem. Podział v2 wprowadziłem, bo przy jednym domu walidacyjnym
wybór modelu był bardzo zaszumiony. Wyniki v1 i v2 **nie są porównywalne** na walidacji. Test jest ten sam,
ale zbiory treningowe się różnią.

### Metryki

- **MAE** [W]: średni błąd mocy, główna metryka (po niej wybieram model).
- **SAE**: względny błąd całkowitej energii; mówi, czy model dobrze liczy zużycie w dłuższym okresie.
- **F1**: czy model trafia momenty pracy (próg włączenia per urządzenie, np. czajnik 2000 W, zmywarka 10 W).
- Do tego NDE, precision i recall.

### Przepis treningowy (wypracowany w rundach 1-4)

| element | co robi | dlaczego |
|---|---|---|
| głowica on/off (BCE) + bramkowanie mocy | sieć osobno przewiduje „czy włączone” i moc, moc mnożona przez p(on) | bez tego model rozmazuje małą moc po całym dniu (zawyżona energia, F1 ~0 dla mikrofalówki) |
| on_fraction 0.1 | 10% batcha to okna z włączonym urządzeniem | rzadkie urządzenia (czajnik, mikrofalówka) są włączone <1% czasu |
| EMA wag z rozgrzewką | uśrednione wagi do ewaluacji, rozgrzewka `min(decay, (1+n)/(10+n))` | bez rozgrzewki early stopping wybierał modele z epoki 0 |
| augmentacja (tylko długie cykle) | wstrzykiwanie syntetycznych włączeń (p=0.3) i przesunięcie tła ±300 W | pomaga lodówce, zmywarce i pralce; **szkodzi** czajnikowi i mikrofalówce (r3) |
| post-processing wybierany po val | siatka: próg bramki {brak, 0.3, 0.5, 0.7} × min. moc {0, 25%, 50% progu włączenia} | twarda bramka ucina fałszywe małe przewidywania; wybór po val, nie po teście |
| bf16, AdamW, grad clip 1.0, early stopping | | szybkość i stabilność |
| pomijanie kroków z nieskończonym gradientem | krok jest pomijany, a liczba pominiętych trafia do W&B | długie BiGRU w bf16 dostawały NaN (zmywarka w1199, pralka w599) |

## Przebieg: rundy

### Runda 1: punkt odniesienia (podział v1)

Seq2point (CNN, okno 599 ≈ 80 min) w dwóch wariantach: zwykły baseline oraz wersja z bramką on/off, EMA i 30% okien
z włączeniem (`s2p-gated-ema`).

| urządzenie | baseline val / test / F1 | s2p-gated-ema val / test / F1 |
|---|---|---|
| czajnik | 10.08 / 5.14 / 0.86 | 10.37 / 4.21 / 0.89 |
| mikrofalówka | 27.18 / 2.90 / **0.00** | 24.30 / 2.95 / 0.53 |
| lodówka | 43.54 / 17.27 / 0.77 | 35.90 / 21.39 / 0.77 |
| zmywarka | 39.81 / 18.65 / 0.61 | 43.87 / 14.36 / 0.80 |
| pralka | 34.74 / 9.68 / 0.64 | 32.23 / 8.42 / 0.81 |

**Wniosek:** bramka on/off jest konieczna. Baseline dla mikrofalówki ma niski MAE tylko dlatego, że przewiduje
prawie zero (F1 = 0).

### Runda 2: wspólny przepis dla 4 architektur (v1)

Seq2point, TCN, CNN + BiGRU i transformer, ten sam przepis treningowy. BiGRU od razu był najlepszy dla czajnika
i mikrofalówki. Okazało się jednak, że EMA bez rozgrzewki daje modele „z epoki 0”, co psuło porównanie.

### Runda 3: ablacja dla rzadkich urządzeń (v1)

Czajnik i mikrofalówka, BiGRU: rozgrzewka EMA, bez augmentacji, on_fraction 0.3 zamiast 0.1.

| wariant | czajnik val / test / F1 | mikrofalówka val / test / F1 |
|---|---|---|
| r2 BiGRU | 11.04 / 6.02 / 0.87 | 30.12 / 3.65 / 0.57 |
| + rozgrzewka EMA | 12.09 / 9.56 / 0.76 | 24.99 / 3.01 / 0.61 |
| + rozgrzewka, **bez augmentacji** | **10.19 / 4.14 / 0.89** | **23.47 / 2.92 / 0.53** |
| + rozgrzewka, on_fraction 0.3 | 10.54 / 4.22 / 0.89 | 24.57 / 2.93 / 0.54 |

**Wniosek:** augmentacja przez wstrzykiwanie szkodzi krótkim urządzeniom: sztuczne włączenia nie wyglądają jak
prawdziwe, a te urządzenia mają wyraźny, łatwy kształt. on_fraction 0.1 ≈ 0.3.

### Runda 4: wszystkie architektury z poprawionym przepisem (v1)

Rozgrzewka EMA wszędzie, augmentacja tylko dla lodówki, zmywarki i pralki. Najlepsze po val:

| urządzenie | BiGRU val / test | transformer val / test | seq2point val / test |
|---|---|---|---|
| czajnik | **10.91 / 4.36** | 13.37 / 4.98 | (r3: 10.19 / 4.14) |
| mikrofalówka | 27.97 / 3.30 | 29.49 / 3.78 | (r3: 23.47 / 2.92) |
| lodówka | **32.73 / 17.88** | 33.10 / 22.69 | 35.75 / 18.96 |
| zmywarka | 37.04 / 17.20 | **33.79 / 17.62** | 34.30 / 16.93 |
| pralka | **30.30 / 6.24** | 33.38 / 7.24 | 32.27 / 8.62 |

TCN wypadł słabo: wersja krótka utknęła na epoce 0 dla mikrofalówki, długa dała test 19.5 / 15.8 / 7.2 (lodówka /
zmywarka / pralka), czyli gorzej niż BiGRU.

**Wniosek:** BiGRU (konwolucja + 2-warstwowy dwukierunkowy GRU, ok. 0.5 mln parametrów) jest najlepszy lub
remisuje prawie wszędzie, a transformer daje gorsze wyniki dla większej mocy obliczeniowej. Od tej pory tylko BiGRU.

### Runda 5: dopracowanie BiGRU (podział v2)

Zmiany naraz, bo celem był już najlepszy model, a nie czyste porównanie:

- **podział v2** (walidacja na domach 5 i 9), żeby wybór mniej zależał od jednego domu;
- **dłuższy trening**: 40 epok, patience 8 (w r4 BiGRU poprawiał się do ostatniej epoki);
- **okno dobrane do urządzenia**: 299 (40 min), 599 (80 min) i 1199 (2.7 h).

| urządzenie | zwycięskie okno | val | test MAE | test F1 |
|---|---|---|---|---|
| czajnik | 299 | 9.87 | 4.32 | 0.888 |
| mikrofalówka | 599 | 17.22 | 3.49 | 0.50 |
| lodówka | 1199 | 32.04 | 20.9 | 0.74 |
| zmywarka | 1199 | 27.22 | 16.2 | 0.70 |
| pralka | 599 (1199 prawie remis) | 19.13 | 6.40 | 0.84 |

Krótkie urządzenia wolą krótkie okna, a urządzenia z długim cyklem (lodówka co ~1 h, programy zmywarki 1-2 h)
potrzebują widzieć cały cykl.

### Runda 5b: seedy i ensemble

Każdy zwycięski wariant wytrenowałem jeszcze na seedach 1 i 2. Do `scripts/evaluate.py` dodałem opcję
`--ensemble`: przewidywania kilku checkpointów są uśredniane po indeksie próbki celu, co działa także dla modeli
z różnymi oknami. Sprawdziłem też ensemble „mieszane”, czyli 3 seedy plus model z drugim najlepszym oknem.
O dołożeniu go decydowała walidacja.

Wynik: ensemble poprawił **każde** urządzenie, na walidacji i na teście (patrz niżej). Mieszane okna pomogły
mikrofalówce, zmywarce i pralce. Dla lodówki model w599 pogorszył walidację (30.93 wobec 30.73), więc go nie dodałem.

### Runda 6: telewizor (nieudana)

Dodałem telewizor (próg 20 W, maks. 400 W, House_10 poza treningiem, bo jego gniazdo ma stałe tło 35-47 W).
Sprawdziłem 4 warianty: okna 1199 i 599, z augmentacją, bez augmentacji i z mocną regularyzacją
(lr 3e-4, dropout 0.3, weight decay 0.05).

| | val MAE | test MAE | test F1 |
|---|---|---|---|
| przewidywanie stałego 0 W | **20.5** | **11.0** | - |
| w1199 + augmentacja | 31.1 | 17.5 | 0.45 |
| w1199 bez augmentacji (przerwany w ep. 11) | 47.5 | - | - |
| w599 + augmentacja | 26.3 | 14.5 | 0.12 |
| w599 + regularyzacja | 25.2 | 14.2 | 0.12 |

Każdy wariant przegrywa z przewidywaniem zera, a najlepsza walidacja wypada już w epokach 0-4, więc model nie
generalizuje między domami. Przyczyną są dane: „Television Site” w REFIT to w każdym domu inna mieszanka urządzeń
(TV, dekoder, DVD, konsola) o małym poborze (30-150 W), schowana w obciążeniu rzędu setek watów. Model działa
w House_9 (wykrywa 86% czasu oglądania), ale w House_5 daje 34% fałszywych alarmów, a w House_2 telewizor pobiera
~40 W i jest praktycznie niewidoczny. **Telewizora nie dodajemy do zestawu.**

## Wynik końcowy

Każde urządzenie to ensemble modeli BiGRU (podział v2, test na domach 2 i 15):

| urządzenie | skład | val MAE | test MAE | test SAE | test F1 | najlepszy pojedynczy (val / test / F1) |
|---|---|---|---|---|---|---|
| czajnik | 3 × w299 | 8.89 | **4.12** | 0.025 | **0.893** | 9.87 / 4.32 / 0.888 |
| mikrofalówka | 3 × w599 + w299 | 15.39 | **3.12** | 0.044 | 0.518 | 17.22 / 3.49 / 0.50 |
| lodówka | 3 × w1199 | 30.73 | **19.52** | 0.173 | 0.776 | 32.04 / 20.9 / 0.74 |
| zmywarka | 3 × w1199 + w599 | 24.44 | **13.91** | 0.098 | 0.770 | 27.22 / 16.2 / 0.70 |
| pralka | 3 × w599 + w1199 | 18.36 | **5.58** | 0.043 | 0.851 | 19.13 / 6.40 / 0.84 |

Runy ensemble w W&B: `r5-rnn-w299-kettle-ens3`, `r5-rnn-microwave-ens4-mixed`, `r5-rnn-w1199-fridge-ens3`,
`r5-rnn-dishwasher-ens4-mixed`, `r5-rnn-washing-ens4-mixed`. Wagi i skład: [weights/models.yaml](../weights/models.yaml).

### Na tle literatury

D'Incecco i in. (2019), seq2point na REFIT, MAE / SAE:

| urządzenie | literatura (dom testowy) | nasz wynik (domy 2 i 15) |
|---|---|---|
| czajnik | 6.83 / 0.13 (House 2) | 4.12 / 0.025 |
| mikrofalówka | 12.66 / 0.17 (House 4) | 3.12 / 0.044 |
| lodówka | 20.02 / 0.33 (House 15) | 19.52 / 0.173 |
| zmywarka | 12.26 / 0.26 (House 20) | 13.91 / 0.098 |
| pralka | 16.85 / 2.61 (House 8) | 5.58 / 0.043 |

Porównanie jest orientacyjne, bo domy testowe są inne. Jesteśmy porównywalni albo lepsi wszędzie poza MAE zmywarki,
a błąd energii (SAE) jest u nas wyraźnie niższy.

### Ocena użyteczności

- **Czajnik, pralka:** bardzo dobrze. Trafiane i moc, i momenty pracy (F1 0.85-0.89), energia z błędem 2-5%.
- **Lodówka, zmywarka:** dobrze. F1 ~0.77, energia z błędem 10-17%; nadaje się do raportów zużycia.
- **Mikrofalówka:** energia dobrze (SAE 0.04), ale momenty włączeń słabo (F1 0.52), bo krótkie, nieregularne
  włączenia łatwo pomylić z innymi urządzeniami 1 kW.
- **Telewizor:** nieużyteczny na tych danych.

## Najważniejsze wnioski

1. **Bramka on/off to największa pojedyncza poprawa.** Bez niej rzadkie urządzenia są „przewidywane” jako zero
   albo rozmazane po całym dniu.
2. **BiGRU > seq2point CNN, transformer, TCN** przy tej ilości danych.
3. **Okno trzeba dobrać do długości cyklu urządzenia.** Jedno okno dla wszystkich jest kompromisem.
4. **Augmentacja pomaga tylko urządzeniom o długim cyklu.** Krótkim szkodzi, a sygnałom o małej mocy (TV) bardzo
   szkodzi, gdy przesunięcie tła jest większe niż sam sygnał.
5. **Ensemble seedów to tania i pewna poprawa** (5-15% MAE). Dołożenie modelu z innym oknem pomaga, jeśli
   potwierdzi to walidacja.
6. **Jeden dom walidacyjny to za mało.** Ranking modeli potrafił się odwracać między walidacją a testem, a z dwoma
   domami (v2) wybór jest stabilniejszy.
7. **Pułapki techniczne:**
   - EMA bez rozgrzewki psuje early stopping;
   - lerp EMA nie działa na całkowitych buforach BatchNorm;
   - długie BiGRU w bf16 dostają NaN, więc kroki z nieskończonym gradientem trzeba pomijać;
   - ewaluacja okna 1199 przy batchu 4096 nie mieści się w GPU, więc batch skaluję długością okna.

## Co dalej

- Uzgodnić z zespołem podział v2 (dwa domy walidacyjne) jako standard.
- Mikrofalówka: najsłabsze F1. Do sprawdzenia większy BiGRU albo dodatkowe cechy wejścia (np. różnica sygnału).
- Suszarka bębnowa jako szóste urządzenie (dane w 9 domach, w tym w walidacyjnym 5 i testowym 15).
- Ewentualnie jeden model z wieloma wyjściami (wszystkie urządzenia naraz): prostsze wdrożenie, ale trudniejsze
  przez różne długości cykli i brakujące urządzenia w części domów.
- Raport W&B z tą tabelą dla zespołu.

## Odtworzenie

```bash
# trening jednego wariantu (np. seed 1 czajnika)
uv run python scripts/train.py configs/r5/seeds/rnn-w299-short-s1.yaml

# ocena ensemble z wag w repo
uv run python scripts/evaluate.py weights/kettle/*.pt --ensemble --no-log
```

Configi: `configs/r2` do `configs/r6`, `configs/recipe` (runda 1). Logi treningów i ewaluacji są tylko lokalnie
w `outputs/logs/`, natomiast metryki, krzywe i configi każdego runu są w W&B.
