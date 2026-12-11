# Wyniki eksperymentów (PL)

[English version](../en/experiment-results.md) · [Przewodnik](README.md)

Wszystkie skrypty są w `experiments/`, ziarna losowania są stałe. Wyniki
E1–E3 są w repozytorium (`experiments/results`, `experiments/results_gpu`);
E4 korzysta z niepublikowanych danych autora i nie jest w repozytorium.

> **Status: badania pilotowe.** n = 6 kubitów w E1–E2, jeden procesor GPU,
> jeden model szumu D-Wave z wartościami domyślnymi. Wyniki wymagają
> potwierdzenia na większych obwodach i na sprzęcie.

## E0. Poprawność

| Test | Wynik |
| --- | --- |
| Każda współrzędna qOFN = zwykły obwód (wyrocznia: Qiskit `Statevector`) | zgodność do 10⁻¹² dla wszystkich bramek |
| Ten sam obwód na CPU i GPU (RTX 3090) | zgodność do 10⁻¹⁶ (complex128), 10⁻⁵ (complex64) |
| Testy jednostkowe | 122 zaliczone na CPU, 125 z testami GPU (w tym moduł QUBO i relacje vOFN–qOFN) |

## E1. Dryf wspólny: qOFN a Monte Carlo

`mc_validation.py`. Obwody GHZ, QFT, HEA (3 warstwy), Ising (4 kroki
Trottera), 7–44 bramek z dryfem. Dryf e ∈ [−δ, δ]; qOFN liczy 2K obwodów,
Monte Carlo (MC) 4000.

Największe przekroczenie zakresu MC przez nośnik qOFN (najgorszy z 4 obwodów):

| K | Trójkąt, δ = 0,1 | Trójkąt, δ = 0,3 | Trapez, δ = 0,1 | Trapez, δ = 0,3 |
| --- | --- | --- | --- | --- |
| 2 | 1,9·10⁻³ | 4,3·10⁻² | 8,4·10⁻⁴ | 9,4·10⁻³ |
| 4 | 2,4·10⁻⁴ | 4,4·10⁻³ | 8,4·10⁻⁴ | 7,2·10⁻³ |
| 8 | 5·10⁻⁵ | 4,3·10⁻⁴ | 8,4·10⁻⁴ | 7,2·10⁻³ |
| 16 | 1·10⁻⁵ | 9·10⁻⁵ | 8,4·10⁻⁴ | 7,2·10⁻³ |

- Trójkąt zbiega do MC wraz z K; trapez utyka, bo jego płaski rdzeń nie ma
  punktów w okolicy nominału.
- Stosunek szerokości qOFN/MC = 1,00 w 88 z 96 konfiguracji (minimum 0,77).
- Kierunek zgodny ze znakiem korelacji MC: 100% dla δ ≤ 0,1 rad; przy
  δ = 0,3 rad 96% (HEA) i 80% (Ising), gdzie odpowiedź jest niemonotoniczna.
- Koszt: 4–32 obwody zamiast 4000; czas na CPU 6–35× krótszy (mediana 17×),
  na GPU przy n = 6 mediana 3× (dominuje uruchamianie jąder).

## E2. Błędy niezależne per bramka

`independent_validation.py`. MC: każda bramka ma własne e_g ~ U(−δ, δ).
Model: `run_with_independent` (poszerzenie α-przekrojów pierwszego rzędu),
σ_random = δ/√3. Dla porównania: sam dryf wspólny (trójkąt, K = 8).

| Obwód | δ | Pokrycie: sam dryf wspólny | Pokrycie: z błędami niezależnymi | Szerokość / MC | σ przewidywane / MC |
| --- | --- | --- | --- | --- | --- |
| GHZ | 0,02 / 0,1 / 0,3 | 75% / 75% / 76% | 100% / 99,9% / 97,8% | 1,1 / 1,1 / 0,8 | 1,00 |
| QFT | 0,02 / 0,1 / 0,3 | 65% / 66% / 69% | 100% / 100% / 99,9% | 2,6 / 2,0 / 1,3 | 1,07–1,13 |
| HEA | 0,02 / 0,1 / 0,3 | 67% / 66% / 65% | 100% / 100% / 100% | 2,2 / 1,7 / 1,3 | 1,00–1,03 |
| Ising | 0,02 / 0,1 / 0,3 | 83% / 74% / 73% | 100% / 100% / 100% | 2,5 / 1,7 / 1,4 | 1,00–1,12 |

Największe przekroczenie przy δ = 0,3 rad: 0,019 (granica linearyzacji).

## E3. Skalowanie na GPU (RTX 3090, 24 GB)

`gpu_scaling.py`. RY z rozmytym kątem na każdym kubicie + łańcuch CX;
limit 90% pamięci karty.

| Wariant | Maks. kubitów complex128 | Maks. kubitów complex64 | Czas n = 24, complex64 | Pamięć n = 24, complex64 |
| --- | --- | --- | --- | --- |
| zwykły wektor stanu | 28 | 29 | 0,09 s | 0,4 GiB |
| qOFN K = 2 | 26 | 27 | 0,35 s | 2,0 GiB |
| qOFN K = 4 | 25 | 26 | 0,68 s | 4,0 GiB |
| qOFN K = 8 | 24 | 25 | 1,36 s | 8,0 GiB |

- Czas rośnie liniowo z 2K; MC z 4000 próbek przy n = 24 zająłby ~350 s
  (~260× dłużej niż qOFN K = 8).
- complex64 jest na tej karcie ~15× szybszy niż complex128.
- `chunk_size` z `out_device="cpu"` trzyma na GPU jedną porcję (pomiar
  porcjowania bez odkładania do RAM: −25% szczytu pamięci, bez dodatkowych kubitów).

## E4. QUBO: układ farmy wiatrowej (1600 zmiennych)

`qubo_windfarm.py`, `qubo_windfarm_variants.py`; model i 15 układów turbin
z niepublikowanego badania autora. Szum: σ = 0,01, wzmocnienia ±2%
(jednostki sprzętowe D-Wave).

| Wariant formuły | Skala | Człony celu < σ_J | SNR sąsiednich par: mediana (maks.) | Nierozstrzygalne |
| --- | --- | --- | --- | --- |
| oryginalny (kary λ_N, λ_safe) | 350 | 100% | 8,5·10⁻⁶ (4,3·10⁻⁵) | 14/14 |
| bez kary liczności (CQM) | 57 | 100% | 9,4·10⁻⁵ (4,7·10⁻⁴) | 14/14 |
| sam cel, bez kar (górna granica) | 4,5 | 50% | 1,4·10⁻³ (7,2·10⁻³) | 14/14 |
| przeniesienie 1 turbiny (12 podproblemów) | — | — | 0,001–1,5 | 76/82 |

Wniosek: różnice między najlepszymi układami leżą kilka rzędów wielkości
poniżej szumu sterowania; czysty QPU nie rozstrzygnie rankingu niezależnie
od wag kar. Wynik pochodzi z analizy, nie z uruchomienia na sprzęcie.
