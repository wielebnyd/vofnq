# vofnq.qubo — czy wyżarzacz „widzi” Twoje QUBO?

[English version](../en/qubo.md) · [Przewodnik](README.md)

Narzędzie ocenia model QUBO **przed** wysłaniem go na wyżarzacz kwantowy
(D-Wave): czy po przeskalowaniu do zakresu sprzętu różnice energii między
rozwiązaniami, które chcesz rozróżnić, są większe niż błędy sterowania.

```bash
pip install -e .[qubo]
vofnq-qubo check model.bqm --objective objective.bqm --solutions sols.json --json report.json
```

```python
from vofnq.qubo import NoiseModel, precision_report, compare_pair, ranking_report, compare_variants
noise = NoiseModel()                                   # wartości domyślne niżej
precision_report(bqm, noise, objective=obj_bqm)        # precyzja po skalowaniu
compare_pair(bqm, sol_a, sol_b, noise)                 # SNR i P(odwrócenia) jako qOFN
ranking_report(bqm, {"A": sol_a, "B": sol_b, ...}, noise)
compare_variants({"lambda=1": bqm1, "lambda=2": bqm2}, solutions, noise)
```

Model: `dimod.BinaryQuadraticModel` (plik z `bqm.to_file()`); dla CQM
`from_cqm(cqm, lagrange)`. Rozwiązanie: słownik zmienna → 0/1 (±1 dla SPIN)
albo lista zmiennych równych 1; musi obejmować wszystkie zmienne modelu.
`sols.json`: `{"nazwa": [zmienne = 1] | {zmienna: wartość}}`.

## Model błędów

Według dokumentacji D-Wave błędy sterowania (ICE) `δh`, `δJ` mają część
systematyczną μ i losową σ. Narzędzie opisuje je osobno:

| Część | Parametr (`NoiseModel`) | Domyślnie | Opis | Wynik |
| --- | --- | --- | --- | --- |
| losowa | `sigma_h`, `sigma_J` | 0,01 | niezależny błąd Gaussa każdego niezerowego h_i, J_ij | realistyczny rozrzut |
| systematyczna | `gain_h`, `gain_J` | 0,02 | względny błąd wzmocnienia wszystkich h i (niezależnie) wszystkich J | qOFN — gwarancja w granicach |
| systematyczna | `chi` | 0 (wył.); znak ignorowany (D-Wave podaje χ < 0) | podatność tła: J' = J + χ(J²), h' = h + χ(J h) | qOFN |
| sprzęt | `h_range`, `j_range` | ±4, ±1 | zakres do automatycznego skalowania | — |

Wartości domyślne to **założenia do kalibracji**; raport zawsze je wypisuje.
Wszystkie miary są w jednostkach sprzętowych, po podzieleniu modelu Isinga
przez `scale = max(max|h|/4, max|J|/1)`.

## Miary

Energia jest liniowa względem h i J, więc wszystko liczy się dokładnie:

- `dE0 = E(a) − E(b)` = wkład h + wkład J;
- `σ_eff² = σ_h²·Σ(s_i − t_i)² + σ_J²·Σ_{J_ij≠0}(s_i s_j − t_i t_j)²`;
- `SNR = |dE0| / σ_eff` — poniżej ~2 kolejność dwóch rozwiązań na sprzęcie
  jest w dużej mierze losowa;
- `P_flip` — prawdopodobieństwo, że sprzęt odwróci kolejność, jako **qOFN**:
  rdzeń przy nominalnych parametrach systematycznych, nośnik przy najgorszym
  dryfie systematycznym. Liczone po α-przekrojach (rozszerzenie Zadeha
  funkcji liniowej, [`qOFN.md`](qOFN.md) §2.7), z rozkładem Gaussa dla części losowej.
  Wspólne wzmocnienie h i J nie może odwrócić kolejności (tylko skaluje
  różnicę), dlatego wzmocnienia są niezależne.
- `undecidable` — liczba sąsiednich par w rankingu z rdzeniem
  `P_flip > 0,05`.

## Przykład: farma wiatrowa (1600 zmiennych)

`experiments/qubo_windfarm.py` buduje model funkcją `build_wind_farm_bqm`
z kodu użytkownika (dane nie są w repozytorium) i sprawdza 15 różnych układów
turbin z jego wyników:

- skala sprzętowa 350: człon kary za liczbę turbin daje |h| do ~1400;
- człony strat aerodynamicznych po skalowaniu: mediana 1,3·10⁻⁴, 100% poniżej σ_J;
- największe SNR sąsiednich par 4·10⁻⁵ (domyślny szum) i 4·10⁻⁴ (σ dziesięć
  razy mniejsze, bez części systematycznej): **wszystkie 14 par nierozstrzygalne**;
- zmiana wagi kary `λ_N` (1,0 / 1,5 / 2,5) tego nie naprawia: minimalne SNR
  ~10⁻⁷ we wszystkich wariantach.

Warianty formuły (`experiments/qubo_windfarm_variants.py`), te same 15 układów:

| Wariant | Zmienne | Skala | Człony celu < σ_J | SNR sąsiednich par: mediana (maks.) | Nierozstrzygalne |
| --- | --- | --- | --- | --- | --- |
| V0 oryginalny (kary λ_N i λ_safe) | 1600 | 350 | 100% | 8,5·10⁻⁶ (4,3·10⁻⁵) | 14/14 |
| V1 bez kary liczności (liczność jako ograniczenie CQM) | 1600 | 57 | 100% | 9,4·10⁻⁵ (4,7·10⁻⁴) | 14/14 |
| V3 sam cel, bez kar (górna granica) | 1600 | 4,5 | 50% | 1,4·10⁻³ (7,2·10⁻³) | 14/14 |
| V2 przeniesienie jednej turbiny (12 podproblemów, 8 najlepszych pozycji) | 7–81 | — | — | 0,001–1,5 | 76/82 |

Wniosek: przy obecnym modelu szumu **żadna** formuła oparta na tym celu nie
rozróżni najlepszych układów na czystym QPU — nawet sam cel bez kar (V3) daje
SNR < 0,01, bo układy różnią się o ~24 zmienne, a każda zmiana dotyka tysięcy
sprzężeń, z których każde wnosi szum. Usunięcie kary liczności (V1) daje 10×
lepsze SNR, ale to wciąż o 4 rzędy za mało. Odwrócenia rankingu na poziomie
~0,1 p.p. sprawności leżą poniżej rozdzielczości sprzętu; QPU może co najwyżej
wskazać region dobrych rozwiązań, a ranking musi rozstrzygnąć klasyczna ocena
(np. model Jensena–Katicia). Najlepiej wypadają małe podproblemy (V2, kilka
wolnych pozycji), ale i tam większość par jest nierozstrzygalna.

## Ograniczenia

- Ocenia model logiczny; osadzenie (łańcuchy) nie jest modelowane.
- Nie symuluje dynamiki wyżarzania — mówi, czy różnice są widoczne, nie czy
  wyżarzacz je znajdzie (to moduł B, w planach).
- Rozwiązania muszą być pełne; zmienne pomocnicze CQM trzeba podać.
- `chi > 0` wymaga macierzy gęstej (do 5000 zmiennych).
