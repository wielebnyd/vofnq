# vofnq — Quantum Simulation with qOFN Fuzzy Parameters

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-122%20passing-brightgreen)
![Accuracy](https://img.shields.io/badge/Qiskit%20match-1e--12-brightgreen)
![GPU](https://img.shields.io/badge/GPU-CUDA%20(RTX%203090%20tested)-76b900)
![Status](https://img.shields.io/badge/status-Pilot%20Research-yellow)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25097079-blue)](https://doi.org/10.5281/zenodo.25097079)



**vofnq** is a quantum state-vector simulator (PyTorch, CPU/CUDA) whose gate
parameters are **qOFN** — stepped ordered fuzzy numbers, a K-level
generalisation of the vectorial ordered fuzzy numbers (vOFN) of Zarzycki,
Żak and Czerniak (2025) — plus a tool that checks whether a quantum annealer
can resolve a QUBO under control errors.

**vofnq** to symulator wektora stanu (PyTorch, CPU/CUDA), w którym parametry
bramek są **qOFN** — schodkowymi skierowanymi liczbami rozmytymi,
K-poziomowym uogólnieniem vOFN Zarzyckiego, Żaka i Czerniaka (2025) — oraz
narzędzie, które sprawdza, czy wyżarzacz kwantowy rozróżni rozwiązania QUBO
przy błędach sterowania.

---

## 🌐 Language / Język

| | English | Polski |
| --- | --- | --- |
| User guide / Przewodnik | [docs/en/README.md](docs/en/README.md) | [docs/pl/README.md](docs/pl/README.md) |
| qOFN theory / Teoria qOFN | [docs/en/qOFN.md](docs/en/qOFN.md) | [docs/pl/qOFN.md](docs/pl/qOFN.md) |
| QUBO tool / Narzędzie QUBO | [docs/en/qubo.md](docs/en/qubo.md) | [docs/pl/qubo.md](docs/pl/qubo.md) |
| Experiment results / Wyniki | [docs/en/experiment-results.md](docs/en/experiment-results.md) | [docs/pl/experiment-results.md](docs/pl/experiment-results.md) |

---

## 🧪 Pilot Research (Badania Pilotowe)

> vofnq asks how much a quantum computation can be trusted when the device's
> parameters are uncertain — and answers with ordered fuzzy numbers instead of
> thousands of Monte Carlo samples.
>
> vofnq pyta, na ile można ufać obliczeniu kwantowemu, gdy parametry
> urządzenia są niepewne — i odpowiada skierowanymi liczbami rozmytymi zamiast
> tysięcy losowań Monte Carlo.

### 🔬 Research Hypotheses / Hipotezy Badawcze

| # | Hypothesis / Hipoteza | Status | Evidence / Dowód |
| --- | --- | --- | --- |
| H0 | vOFN arithmetic is qOFN arithmetic projected to the end levels; for K > 2 qOFN products keep the curvature that vOFN linearises / Arytmetyka vOFN to rzut arytmetyki qOFN na końce zboczy; dla K > 2 iloczyny qOFN zachowują krzywiznę linearyzowaną przez vOFN | ✅ proved + tested / udowodniona i przetestowana | docs §2.8, `tests/test_vofn_vs_qofn.py` |
| H1 | A circuit with qOFN parameters is exactly a direct sum of 2K ordinary circuits / Obwód z parametrami qOFN jest dokładnie sumą prostą 2K zwykłych obwodów | ✅ confirmed / potwierdzona | theorem + Qiskit agreement to 1e-12 |
| H2 | The qOFN profile reproduces the Monte Carlo range under common drift with 2K runs / Profil qOFN odtwarza zakres Monte Carlo przy dryfie wspólnym w 2K przebiegach | ✅ confirmed (triangle) / potwierdzona (trójkąt) | K = 16: excess ≤ 1e-4; trapezoid stalls at 7e-3 |
| H3 | First-order widening of alpha-cuts covers independent per-gate errors / Poszerzenie α-przekrojów pierwszego rzędu obejmuje błędy niezależne bramek | ✅ δ ≤ 0.1 rad, ⚠️ δ = 0.3 | coverage 100% / ≥ 97.8% |
| H4 | The qOFN direction matches the trend of the response to drift / Kierunek qOFN zgadza się z trendem odpowiedzi na dryf | ✅ δ ≤ 0.1 rad, ⚠️ δ = 0.3 | 100% / 80–96% |
| H5 | Hardware-unresolvable QUBO rankings can be detected before using a QPU / Nierozstrzygalne na sprzęcie rankingi QUBO da się wykryć przed użyciem QPU | 🔄 analysis only / tylko analiza | wind farm: 14/14 pairs below noise; not yet checked on hardware |

---

## 📚 Related Work — Positioning in Literature / Prace Pokrewne — Pozycjonowanie w Literaturze

| Work / Praca | What it gives / Co daje | Relation to vofnq / Związek z vofnq |
| --- | --- | --- |
| OFN — Kosiński, Prokopowicz, Ślęzak (2002–2003) | ordered fuzzy numbers, pointwise arithmetic, `A − A = 0` | qOFN is an exact sampling of OFN arithmetic on K levels / qOFN to dokładne próbkowanie arytmetyki OFN na K poziomach |
| vOFN — Zarzycki, Żak, Czerniak, *Applied Sciences* 15(13):7427 (2025) | trapezoid as two vectors, componentwise arithmetic, order S | K = 2 case of qOFN; vofnq extends to K levels and complex coordinates / przypadek K = 2 qOFN |
| [QFS — Quantum Fuzzy Sets](https://github.com/wielebnyd/qfs) (sister project / projekt siostrzany) | fuzzy sets with complex membership and a gate algebra | QFS puts fuzziness into the state; vofnq into the device parameters / QFS wprowadza rozmytość do stanu, vofnq do parametrów urządzenia |
| Noise simulators (Qiskit Aer, NVIDIA cuQuantum) | exact simulation, stochastic noise by sampling | vofnq replaces sampling of systematic drift by 2K deterministic scenarios / vofnq zastępuje losowanie dryfu systematycznego 2K scenariuszami |
| D-Wave ICE documentation (integrated control errors) | δh, δJ = systematic μ + random σ | the error model of `vofnq.qubo` / model błędów w `vofnq.qubo` |

---

## 🚀 What vofnq Adds / Co Wnosi vofnq

- **Ordered fuzzy numbers as quantum gate parameters**, with an exactness
  theorem and a test oracle (Qiskit) for every coordinate. / **Skierowane
  liczby rozmyte jako parametry bramek**, z twierdzeniem o dokładności
  i wyrocznią testową dla każdej współrzędnej.
- **Direction of the output** — whether a probability rises or falls under
  drift — which a Monte Carlo point cloud does not give. / **Kierunek
  wyniku**, którego nie daje chmura punktów Monte Carlo.
- **A hybrid error model**: qOFN for systematic (bounded) errors, Gaussian for
  random ones, independent per-gate errors by first-order alpha-cuts. /
  **Hybrydowy model błędów**: qOFN dla systematycznych, Gauss dla losowych,
  błędy niezależne przez α-przekroje pierwszego rzędu.
- **A pre-QPU check for QUBO**: precision after autoscaling, SNR and the
  probability of a ranking reversal. / **Sprawdzian QUBO przed QPU**.

---

## 🎯 Who Is It For / Dla Kogo

**A. For quantum physicists / Dla fizyków kwantowych** — sensitivity of every
outcome to calibration drift in 2K runs, on GPU. / Wrażliwość każdego wyniku
na dryf kalibracji w 2K przebiegach, na GPU.

**B. For fuzzy-logic researchers / Dla badaczy logiki rozmytej** — a
quantum application of OFN/vOFN with a formal basis (sampling homomorphism,
scenario decomposition) in [docs/en/qOFN.md](docs/en/qOFN.md). / Zastosowanie
OFN/vOFN w obliczeniach kwantowych z formalną podstawą.

**C. For QUBO / annealing practitioners / Dla praktyków QUBO i wyżarzania** —
`vofnq-qubo check` before spending QPU time. / `vofnq-qubo check` przed
zużyciem czasu na QPU.

**D. For reviewers / Dla recenzentów** — every claim has a script in
`experiments/` and a test; limitations are listed below. / Każde twierdzenie
ma skrypt i test; ograniczenia są wypisane niżej.

---

## 📋 Research Gap / Luka Publikacyjna

| Question / Pytanie | Usual approach / Zwykłe podejście | vofnq |
| --- | --- | --- |
| How does an outcome depend on calibration drift? / Jak wynik zależy od dryfu? | Monte Carlo, 10³–10⁴ runs | 2K runs, direction included / 2K przebiegów, z kierunkiem |
| Is a QUBO ranking resolvable on hardware? / Czy ranking QUBO jest rozstrzygalny na sprzęcie? | run it on the QPU and compare / uruchomić na QPU | analytic check, seconds, no QPU / analiza w sekundach, bez QPU |
| Fuzzy numbers in quantum simulation / Liczby rozmyte w symulacji kwantowej | to our knowledge not with ordered fuzzy numbers / według naszej wiedzy nie z OFN | qOFN with exactness theorem / qOFN z twierdzeniem o dokładności |

---

## ⚡ Fast & Correct / Szybkie i Poprawne

| Check / Sprawdzian | Result / Wynik |
| --- | --- |
| Agreement with Qiskit, every gate and coordinate / Zgodność z Qiskit | ≤ 1e-12 |
| CPU vs GPU (RTX 3090) | ≤ 1e-16 (complex128), ≤ 1e-5 (complex64) |
| 24 qubits, qOFN K = 8, complex64 | 1.36 s (≈ 16 ordinary runs / zwykłych przebiegów) |
| Same sensitivity by Monte Carlo (4000 samples) / Ta sama wrażliwość metodą Monte Carlo | ≈ 350 s (~260× slower / wolniej) |
| Max qubits on 24 GB, complex64 / Maks. kubitów na 24 GB | plain 29; qOFN K = 2/4/8: 27/26/25 |
| Wind-farm QUBO, 1600 variables, full check / pełna analiza | ≈ 10 s |

---

## 📚 Documentation / Dokumentacja

### Key Documents / Kluczowe Dokumenty

| Document / Dokument | Content / Zawartość |
| --- | --- |
| [User guide (EN)](docs/en/README.md) · [Przewodnik (PL)](docs/pl/README.md) | installation, usage, how the simulator works / instalacja, użycie, działanie |
| [qOFN theory (EN)](docs/en/qOFN.md) · [Teoria (PL)](docs/pl/qOFN.md) | history OFN → vOFN → qOFN, mathematics, formal vOFN vs qOFN comparison (§2.8), significance / historia, matematyka, formalne porównanie vOFN i qOFN (§2.8), znaczenie |
| [QUBO tool (EN)](docs/en/qubo.md) · [Narzędzie QUBO (PL)](docs/pl/qubo.md) | error model, measures, wind-farm example / model błędów, miary, przykład |
| [Results (EN)](docs/en/experiment-results.md) · [Wyniki (PL)](docs/pl/experiment-results.md) | all experiments with numbers / wszystkie eksperymenty z liczbami |
| [CHANGELOG](CHANGELOG.md) · [CONTRIBUTING](CONTRIBUTING.md) · [SECURITY](SECURITY.md) · [CITATION.cff](CITATION.cff) | project files / pliki projektu |

---

## ⚡ Quickstart / Szybki Start

```python
from vofnq import LevelGrid, QOFN
from vofnq.circuit import Circuit, run
from vofnq.measure import probabilities
from vofnq.independent import run_with_independent

G = LevelGrid(8)                                  # K = 8 levels / poziomów
theta = QOFN.drift(1.55, 0.1, G)                  # triangle: nominal ±0.1 rad / trójkąt
c = Circuit(3).ry(theta, 0).cx(0, 1).cx(1, 2)     # GHZ with drifting RY / GHZ z dryfującym RY

p = probabilities(run(c, G))                      # each outcome as a qOFN / każdy wynik jako qOFN
print(p[0].support(), p[0].core(), p[0].direction())

r = run_with_independent(c, G, delta_independent=0.05)   # + independent per-gate errors
print(r.probabilities[0].support(), r.common[0].direction())
```

```bash
vofnq-qubo check model.bqm --objective objective.bqm --solutions sols.json
```

---

## 📊 Key Results / Kluczowe Wyniki

| Result / Wynik | Value / Wartość |
| --- | --- |
| Common drift: excess over Monte Carlo range, triangle K = 16 / Przekroczenie zakresu MC | ≤ 1e-4 (32 runs vs 4000) |
| Independent errors: coverage of Monte Carlo, δ ≤ 0.1 rad / Pokrycie MC przy błędach niezależnych | 100% (common drift alone: 65–83%) |
| Predicted random spread vs Monte Carlo / Przewidywany rozrzut losowy | within 0–13% |
| Direction agreement, δ ≤ 0.1 rad / Zgodność kierunku | 100% |
| Wind-farm QUBO: adjacent layout pairs resolvable on a QPU / Pary układów rozstrzygalne na QPU | 0 of 14, in every formulation tested / w każdej badanej formule |

Details / Szczegóły: [docs/en/experiment-results.md](docs/en/experiment-results.md).

---

## 🚀 Installation / Instalacja

```bash
# PyTorch first (CPU or CUDA build, see pytorch.org) / najpierw PyTorch
pip install "vofnq[qubo] @ git+https://github.com/wielebnyd/vofnq.git@v0.1.0"

# development / rozwój
git clone https://github.com/wielebnyd/vofnq.git
cd vofnq
pip install -e ".[test,qubo]"
pytest
```

Requirements / Wymagania: Python 3.10+, PyTorch 2.2+, NumPy; optional /
opcjonalnie: dimod 0.12+ (QUBO), Qiskit 1.0+ (tests, circuit import).

---

## 📖 Detailed Results / Szczegółowe Wyniki

| Experiment / Eksperyment | Script / Skrypt | Data / Dane |
| --- | --- | --- |
| E1 common drift vs Monte Carlo | `experiments/mc_validation.py` | `experiments/results/mc_validation_*.csv` |
| E2 independent errors vs Monte Carlo | `experiments/independent_validation.py` | `experiments/results/independent_validation.json` |
| E3 GPU scaling (RTX 3090) | `experiments/gpu_scaling.py` | `experiments/results_gpu/` |
| E4 wind-farm QUBO | `experiments/qubo_windfarm*.py` | needs the author's data / wymaga danych autora |

---

## 🧪 Pilot Research Disclaimer

> Results come from small circuits (6 qubits in the Monte Carlo validations),
> one GPU, and a D-Wave noise model with default, uncalibrated values. The
> independent-error model is first order. H5 is an analysis, not a hardware
> experiment. Needed next: larger circuits, calibrated noise parameters,
> validation on a real annealer.
>
> Wyniki pochodzą z małych obwodów (6 kubitów w walidacjach Monte Carlo),
> jednego GPU i modelu szumu D-Wave z domyślnymi, nieskalibrowanymi
> wartościami. Model błędów niezależnych jest pierwszego rzędu. H5 to analiza,
> nie eksperyment na sprzęcie. Potrzebne dalej: większe obwody, skalibrowane
> parametry szumu, walidacja na prawdziwym wyżarzaczu.

---

## 📜 License / Licencja

MIT — see / zob. [LICENSE](LICENSE).

## 👤 Author / Autor

**Dr inż. Dawid Ewald** (PhD Eng.)  
prof. PBS — Faculty of Telecommunications, Computer Science and Electrical Engineering  
Department of Intelligent Systems  
Bydgoszcz University of Science and Technology  
[wtiie.pbs.edu.pl](https://wtiie.pbs.edu.pl) — [dewald.edu.pl](https://dewald.edu.pl) · [GitHub @wielebnyd](https://github.com/wielebnyd)

How to cite / Jak cytować: 
Ewald, D. (2026) “vofnq: quantum state-vector simulator with qOFN parameters and a QUBO resolvability checker”. Zenodo. Available at: https://doi.org/10.5281/zenodo.25097079. https://doi.org/10.5281/zenodo.25097079

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=wielebnyd/vofnq&type=Date)](https://star-history.com/#wielebnyd/vofnq&Date)
