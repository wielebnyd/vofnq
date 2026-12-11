# vofnq — symulator kwantowy na qOFN

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **English summary.** vofnq is a quantum state-vector simulator (PyTorch,
> CPU/CUDA) whose gate parameters are **qOFN** — a stepped, K-level
> generalisation of the vectorial ordered fuzzy numbers (vOFN) of Zarzycki,
> Żak and Czerniak (2025). A circuit with qOFN parameters is exactly a direct
> sum of 2K ordinary circuits, which gives a sensitivity profile of every
> outcome probability (support, core, direction) under common device drift in
> 2K runs instead of thousands of Monte Carlo samples. The `vofnq.qubo`
> module checks whether a quantum annealer can resolve the energy differences
> of a QUBO after hardware autoscaling, combining a qOFN bound for systematic
> control errors with a Gaussian model for random ones. Documentation is in
> Polish: [`docs/qOFN.md`](docs/qOFN.md) (theory), [`docs/qubo.md`](docs/qubo.md)
> (QUBO tool).

Symulator wektora stanu (PyTorch, CPU/CUDA), w którym kąty bramek mogą być
liczbami rozmytymi. Używa **qOFN** — schodkowego (K-poziomowego) uogólnienia
wektorowych skierowanych liczb rozmytych (vOFN) Czerniaka. Historia zmian,
podstawy matematyczne i znaczenie dla rozwiązania: [`docs/qOFN.md`](docs/qOFN.md).
Wynik to rozmyte prawdopodobieństwa: nośnik, rdzeń, **kierunek** i centroid.
Na końcu moduł Mamdaniego decyduje: `continue` / `recalibrate` / `abort`.

> **Nazewnictwo.** **vOFN** = klasyczny vOFN z artykułu Zarzyckiego, Żaka
> i Czerniaka (trapez, 4 współrzędne). **qOFN** = liczby używane w vofnq
> (klasa `QOFN`; `StepVOFN` to alias zgodności). vOFN jest szczególnym
> przypadkiem qOFN (K = 2). Wyników z vofnq nie należy przypisywać klasycznemu
> vOFN.

## Instalacja

```bash
pip install -e ".[test,qubo]"
pytest
python examples/drift_demo.py
```

## Użycie

```python
from vofnq.grid import LevelGrid
from vofnq.vofn import QOFN
from vofnq.circuit import Circuit, run
from vofnq.measure import probabilities
from vofnq.inference import decide

G = LevelGrid(8)                                   # K = 8 punktów na każdym zboczu
theta = QOFN.drift(1.55, 0.3, G)               # trójkąt: rdzeń = nominał, ±0,3 rad dryfu
state = run(Circuit(3).ry(theta, 0).cx(0, 1).cx(1, 2), G, device="cuda")  # complex64 na GPU
p = probabilities(state)       # 2^n qOFN, kolejność wyników jak w Qiskit
print(p[0].support(), p[0].core(), p[0].direction(), p[0].centroid())
print(decide(state))
```

Obwody z Qiskit: `from_qiskit(qc, {param: theta})` (bramki h x y z s t cx cz
swap rx ry rz p crz; pomiar tylko na końcu).

## Klasyczny vOFN a qOFN

### Klasyczny vOFN (Czerniak i in.)

H. Zarzycki, A. Żak, J. M. Czerniak, *A Novel Approach to the Vectorial
Redefinition of Ordered Fuzzy Numbers for Improved Arithmetic and Directional
Representation*, Applied Sciences 15(13):7427, 2025.

- Liczba jest **trapezem** `A[a, b, c, d]`, zapisanym jako dwa wektory:
  zbocze rosnące `F_A` od (a, 0) do (b, 1) i zbocze opadające `G_A` od (c, 1)
  do (d, 0).
- **Rząd (kierunek)** `S_A ∈ {−1, 0, 1}`; odwrócenie rzędu zamienia `F_A`
  z `G_A`.
- **Arytmetyka po współrzędnych**: dodawanie, odejmowanie, mnożenie, dzielenie
  i potęgi działają osobno na a, b, c, d. Dzięki temu `A − A = 0`, czego nie
  dają klasyczne liczby rozmyte.
- Kształt zbocza jest zawsze **odcinkiem** — liczba ma 4 współrzędne.

### qOFN (vofnq, `QOFN`)

Rozszerzenie, które wprowadziliśmy w tym projekcie:

| Cecha | Klasyczny vOFN | qOFN (vofnq) |
| --- | --- | --- |
| Punkty na zboczu | 2 (początek i koniec odcinka) | **K ≥ 2** na każdym zboczu |
| Liczba współrzędnych | 4 | **2K** |
| Poziomy przynależności | 0 i 1 | **wspólna siatka** `μ_k = linspace(0, 1, K)` dla wszystkich liczb |
| Kształt zbocza | odcinek | łamana przez K punktów — dowolny monotoniczny lub niemonotoniczny kształt |
| Arytmetyka | po współrzędnych | **ta sama reguła**, po 2K współrzędnych |
| Typ współrzędnych | rzeczywiste | rzeczywiste; **zespolone** dla amplitud kwantowych |
| Liczby niewłaściwe | operator normalizacji kształtu (SNO) z artykułu | własna normalizacja: **sortowanie współrzędnych** (odpowiednik SNO, nie ta sama definicja) |
| Kierunek | `S_A` z definicji | liczony: `sign(ostatnia − pierwsza współrzędna)` |
| Defuzyfikacja | — | centroid łamanej (konfigurowalna, `defuzz=`) |

**Układ współrzędnych:** `[F_1, …, F_K, G_K, …, G_1]`, gdzie `F_k` i `G_k`
leżą na poziomie `μ_k`. Liczba właściwa ma współrzędne niemalejące w tym
układzie. Dla **K = 2** qOFN jest **dokładnie** klasycznym trapezem
`[a, b, c, d]` z tą samą arytmetyką — testy sprawdzają to na przykładach
z artykułu (mnożenie i dzielenie; przykład dodawania w artykule zawiera błąd
rachunkowy, więc test używa reguły, nie przykładu).

**Skąd „schodkowy” i „q”:** zbocze jest opisane na skończonej liczbie poziomów
przynależności (schodkach `μ_1 … μ_K`), a nie jedną prostą. Między punktami
przynależność jest interpolowana liniowo, więc przy K = 2 dostajemy trapez,
a przy większym K — dokładniejszy kształt. Wariant ściśle schodkowy (stała
przynależność między poziomami) nie jest zaimplementowany. „q” oznacza
zastosowanie kwantowe: współrzędne mogą być zespolonymi amplitudami.

```
μ
1 |        F4───G4                 K = 4  →  8 współrzędnych
  |      F3       G3
  |    F2           G2             klasyczny vOFN (K = 2):
0 |──F1               G1──         tylko F1, F4(=b), G4(=c), G1
```

Wspólna siatka poziomów jest warunkiem koniecznym: działanie po współrzędnych
ma sens tylko wtedy, gdy j-ta współrzędna każdej liczby leży na tym samym
poziomie przynależności. Liczby z różnych siatek (różne K) nie dają się łączyć
— vofnq zgłasza wtedy `ValueError`.

## Jak działa symulator

1. **Parametry.** Kąt bramki to qOFN, np. `QOFN.drift(θ, δ, G)`:
   trójkąt z rdzeniem w nominale θ i zboczami do θ ± δ.
2. **Stan.** Tensor o kształcie `(2K, 2, …, 2)` — po jednym wektorze stanu na
   każdą współrzędną. Arytmetyka jest po współrzędnych, a bramki są liniowe,
   więc **współrzędna j to zwykły obwód z kątami θ_j**. Tak właśnie jest
   testowany: każda współrzędna musi zgadzać się z Qiskitem co do 10⁻¹².
3. **Bramki.** Bramka ostra działa tak samo na wszystkie współrzędne; bramka
   rozmyta dostaje na współrzędnej j macierz z kątem θ_j. Na GPU to jeden
   wsadowy iloczyn tensorów.
4. **Pomiar.** Reguła Borna osobno dla każdej współrzędnej daje
   prawdopodobieństwo każdego wyniku jako qOFN.
5. **Odczyt.** Nośnik i rdzeń (na kształcie posortowanym), kierunek (na
   surowym), centroid. Kierunek −1 oznacza, że prawdopodobieństwo maleje, gdy
   parametry przechodzą od strony F do strony G.
6. **Decyzja.** Moduł Mamdaniego czyta szerokość nośnika i odchylenie od
   wyniku nominalnego i zwraca `continue` / `recalibrate` / `abort`.

```
kąty θ~ (qOFN, 2K wsp.) ─► stan (2K × 2ⁿ) ─► bramki per współrzędna
        ─► |amplituda|² per współrzędna ─► P(wynik) jako qOFN ─► decyzja
```

### Co to oznacza dla interpretacji

Na poziomie k **wszystkie bramki mylą się razem** — każda współrzędna to jeden
scenariusz dryfu całego urządzenia. Dwa kąty o przeciwnym kierunku modelują
dryf przeciwnie skorelowany. Profil jest modelem **możliwościowym**
(scenariusze brzegowe), nie rozkładem prawdopodobieństwa szumu.

## Kształt dryfu

Do opisu dryfu używaj `QOFN.drift(nominał, delta, G)` (trójkąt z rdzeniem
w nominale). Trapez z płaskim rdzeniem nie próbkuje okolicy nominału:
w walidacji z Monte Carlo jego błąd utykał na ~0,007 niezależnie od K, a trójkąt
z K = 8 schodził poniżej 0,0005 (δ ≤ 0,3 rad). Szczegóły: `experiments/`.

## Precyzja i pamięć

- Domyślny typ stanu: complex64 na CUDA, complex128 na CPU (`run(..., dtype=...)`
  nadpisuje). Na RTX 3090 complex64 jest ~15× szybszy i daje kubit więcej.
- Pamięć: 2K × zwykły wektor stanu. Zmierzone maksimum na RTX 3090 (24 GB,
  complex64): zwykły symulator 29 kubitów, qOFN K = 2/4/8: 27/26/25.
- `run(..., chunk_size=c, out_device="cpu")` liczy po `c` współrzędnych na GPU
  i odkłada gotowe porcje do RAM-u: GPU trzyma wtedy tylko jedną porcję. Bez
  `out_device="cpu"` porcjowanie obniża tylko szczyt pamięci, nie daje kubitów.

## Walidacja (skrót)

Porównanie z Monte Carlo (4000 losowań, 4 obwody, 6 kubitów; `experiments/`):

- **Dryf wspólny:** zakres qOFN pokrywa się z Monte Carlo; trójkąt,
  K = 16: przekroczenie ≤ 0,0001 przy 32 przebiegach zamiast 4000.
- **Błędy niezależne per bramka:** sam dryf wspólny daje przedział 2–4× za
  wąski; `vofnq.independent` domyka lukę (pokrycie 100% dla δ ≤ 0,1 rad).

## Narzędzie QUBO (`vofnq.qubo`)

Ocena, czy wyżarzacz kwantowy „widzi” różnice między rozwiązaniami QUBO po
przeskalowaniu do zakresu sprzętu: precyzja współczynników, SNR, prawdopodobieństwo
odwrócenia kolejności jako qOFN (część systematyczna błędów) z rozkładem Gaussa
(część losowa), porównanie wariantów formuły. `pip install -e .[qubo]`,
polecenie `vofnq-qubo check`. Opis i przykład farmy wiatrowej: [`docs/qubo.md`](docs/qubo.md).

## Błędy niezależne per bramka (`vofnq.independent`)

Arytmetyka qOFN po współrzędnych modeluje dryf wspólny i ukierunkowany. Błędy
niezależne każdej bramki dodaje `run_with_independent`:

```python
from vofnq.independent import run_with_independent
r = run_with_independent(circuit, G, delta_independent=0.1, sigma_random=0.05)
r.probabilities   # qOFN: dryf wspólny (położenie, kierunek) + poszerzenie od błędów niezależnych
r.common          # sam dryf wspólny; r.common.direction() = trend odpowiedzi na dryf
r.radius, r.sigma # najgorszy przypadek i odchylenie części losowej, dla każdego wyniku
```

Poziom μ_k poszerza się o `(1 − μ_k)·Σ_g δ_g·|∂P/∂θ_g|` (pochodne w jednym
wsadowym przebiegu, różnice centralne), punkty F odsuwają się od G, więc
kierunek części wspólnej zostaje zachowany. Bez dryfu ukierunkowanego wynik
jest liczbą właściwą (S = +1), a trend odczytuje się z `r.common`.

Walidacja z Monte Carlo (błędy niezależne U(−δ, δ), 4 obwody, 6 kubitów,
`experiments/independent_validation.py`): pokrycie 100% dla δ ≤ 0,1 rad
(≥ 97,8% przy δ = 0,3), przedział 1,1–2,6× szerszy od rozrzutu MC
(ostrożny), przewidywane σ zgodne z MC w granicach 0–13%. Sam dryf wspólny
dawał w tym teście pokrycie 65–83%. Model jest pierwszego rzędu: przy
δ = 0,3 rad próbki wychodzą poza przedział najwyżej o 0,019.

## Ograniczenia

- Arytmetyka qOFN po współrzędnych opisuje dryf wspólny; błędy niezależne
  dodaje `vofnq.independent` w przybliżeniu pierwszego rzędu (dokładne dla
  małych δ).
- Tylko obwody unitarne i pomiar końcowy; brak prawdziwego QPU; wnioskowanie po
  zakończeniu obwodu.
- Domyślne progi reguł (`vofnq.rules_default`) są punktem startowym i wymagają
  strojenia na rzeczywistych obwodach.

## Cytowanie

Klasyczny vOFN: Zarzycki, Żak, Czerniak, Applied Sciences 15(13):7427, 2025.
qOFN i symulator: to repozytorium (vofnq), opis w `docs/qOFN.md`.
