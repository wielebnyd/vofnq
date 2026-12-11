# vofnq — user guide (EN)

[Polska wersja](../pl/README.md) · [qOFN theory](qOFN.md) · [QUBO tool](qubo.md) · [Experiment results](experiment-results.md)

A state-vector simulator (PyTorch, CPU/CUDA) in which gate angles can be fuzzy
numbers. It uses **qOFN** — a stepped (K-level) generalisation of the
vectorial ordered fuzzy numbers (vOFN) of Czerniak et al. History, mathematical
basis and significance: [`qOFN.md`](qOFN.md). The output is fuzzy
probabilities: support, core, **direction** and centroid. A Mamdani module
finally decides: `continue` / `recalibrate` / `abort`.

> **Naming.** **vOFN** = the classical vOFN of Zarzycki, Żak and Czerniak
> (a trapezoid, 4 coordinates). **qOFN** = the numbers used in vofnq (class
> `QOFN`; `StepVOFN` is a compatibility alias). vOFN is the special case K = 2
> of qOFN. Results of vofnq should not be attributed to the classical vOFN.

## Installation

```bash
pip install -e ".[test,qubo]"
pytest
python examples/drift_demo.py
```

## Usage

```python
from vofnq.grid import LevelGrid
from vofnq.vofn import QOFN
from vofnq.circuit import Circuit, run
from vofnq.measure import probabilities
from vofnq.inference import decide

G = LevelGrid(8)                        # K = 8 points on each slope
theta = QOFN.drift(1.55, 0.3, G)        # triangle: core = nominal, ±0.3 rad drift
state = run(Circuit(3).ry(theta, 0).cx(0, 1).cx(1, 2), G, device="cuda")  # complex64 on GPU
p = probabilities(state)                # 2^n qOFN, outcome order as in Qiskit
print(p[0].support(), p[0].core(), p[0].direction(), p[0].centroid())
print(decide(state))
```

Qiskit circuits: `from_qiskit(qc, {param: theta})` (gates h x y z s t cx cz
swap rx ry rz p crz; measurement at the end only).

## Classical vOFN vs qOFN

### Classical vOFN (Czerniak et al.)

H. Zarzycki, A. Żak, J. M. Czerniak, *A Novel Approach to the Vectorial
Redefinition of Ordered Fuzzy Numbers for Improved Arithmetic and Directional
Representation*, Applied Sciences 15(13):7427, 2025.

- A number is a **trapezoid** `A[a, b, c, d]` written as two vectors: the
  rising slope `F_A` from (a, 0) to (b, 1) and the falling slope `G_A` from
  (c, 1) to (d, 0).
- **Order (direction)** `S_A ∈ {−1, 0, 1}`; reversing the order swaps `F_A`
  and `G_A`.
- **Componentwise arithmetic**: addition, subtraction, multiplication,
  division and powers act on a, b, c, d separately, hence `A − A = 0`, which
  classical fuzzy numbers do not give.
- A slope is always a **segment** — the number has 4 coordinates.

### qOFN (vofnq, `QOFN`)

The extension introduced in this project:

| Property | Classical vOFN | qOFN (vofnq) |
| --- | --- | --- |
| Points per slope | 2 (segment end points) | **K ≥ 2** per slope |
| Coordinates | 4 | **2K** |
| Membership levels | 0 and 1 | **shared grid** `μ_k = linspace(0, 1, K)` for all numbers |
| Slope shape | segment | polyline through K points — any monotone or non-monotone shape |
| Arithmetic | componentwise | **the same rule**, over 2K coordinates |
| Coordinate type | real | real; **complex** for quantum amplitudes |
| Improper numbers | shape normalisation operator (SNO) of the paper | own normalisation: **sorting the coordinates** (an analogue of SNO, not the same definition) |
| Direction | `S_A` by definition | computed: `sign(last − first coordinate)` |
| Defuzzification | — | centroid of the polyline (configurable, `defuzz=`) |

**Coordinate layout:** `[F_1, …, F_K, G_K, …, G_1]`, where `F_k` and `G_k` lie
on level `μ_k`. A proper number has non-decreasing coordinates in this layout.
For **K = 2** a qOFN **is exactly** the classical trapezoid `[a, b, c, d]` with
the same arithmetic — the tests check this on the paper's examples
(multiplication and division; the paper's addition example contains an
arithmetic slip, so the test uses the rule, not the example).

**Why "stepped" and "q":** a slope is described on a finite number of
membership levels (steps `μ_1 … μ_K`) instead of one straight line. Between
points, membership is interpolated linearly, so K = 2 gives a trapezoid and
larger K a finer shape. A strictly stepped variant (constant membership
between levels) is not implemented. "q" stands for the quantum use:
coordinates can be complex amplitudes.

```
μ
1 |        F4───G4                 K = 4  →  8 coordinates
  |      F3       G3
  |    F2           G2             classical vOFN (K = 2):
0 |──F1               G1──         only F1, F4(=b), G4(=c), G1
```

The shared level grid is required: componentwise operations make sense only
if coordinate j of every number lies on the same membership level. Numbers on
different grids (different K) cannot be combined — vofnq raises `ValueError`.

## How the simulator works

1. **Parameters.** A gate angle is a qOFN, e.g. `QOFN.drift(θ, δ, G)`: a
   triangle with its core at the nominal θ and slopes to θ ± δ.
2. **State.** A tensor of shape `(2K, 2, …, 2)` — one state vector per
   coordinate. Arithmetic is componentwise and gates are linear, so
   **coordinate j is an ordinary circuit with angles θ_j**. This is exactly
   how it is tested: each coordinate must match Qiskit to 1e-12.
3. **Gates.** A crisp gate acts identically on all coordinates; a fuzzy gate
   gets, on coordinate j, the matrix with angle θ_j. On the GPU this is one
   batched tensor product.
4. **Measurement.** The Born rule applied per coordinate gives each outcome
   probability as a qOFN.
5. **Readout.** Support and core (on the sorted shape), direction (on the raw
   one), centroid. Direction −1 means the probability decreases as the
   parameters move from the F side to the G side.
6. **Decision.** The Mamdani module reads the support width and the deviation
   from the nominal result and returns `continue` / `recalibrate` / `abort`.

```
angles θ~ (qOFN, 2K coords) ─► state (2K × 2ⁿ) ─► gates per coordinate
        ─► |amplitude|² per coordinate ─► P(outcome) as qOFN ─► decision
```

### What this means for interpretation

At level k **all gates err together** — each coordinate is one scenario of a
drift of the whole device. Two angles with opposite directions model
anti-correlated drift. The profile is a **possibilistic** model (boundary
scenarios), not a probability distribution of noise.

## Drift shape

Describe drift with `QOFN.drift(nominal, delta, G)` (a triangle with its core
at the nominal value). The triangle is the default shape throughout the
project; `from_trapezoid` remains only for compatibility with the classical
vOFN (K = 2) and as a reference in validation (`mc_validation.py --shape
trap`). A trapezoid with a flat core does not sample the neighbourhood of the
nominal value: in the Monte Carlo validation its error stalled at ~0.007
regardless of K, while the triangle with K = 8 went below 0.0005
(δ ≤ 0.3 rad). Details: [`experiment-results.md`](experiment-results.md).

## Precision and memory

- Default state dtype: complex64 on CUDA, complex128 on CPU (`run(...,
  dtype=...)` overrides). On an RTX 3090 complex64 is ~15× faster and gives one
  more qubit.
- Memory: 2K × a plain state vector. Measured maximum on an RTX 3090 (24 GB,
  complex64): plain simulator 29 qubits, qOFN K = 2/4/8: 27/26/25.
- `run(..., chunk_size=c, out_device="cpu")` processes `c` coordinates at a
  time on the GPU and offloads finished chunks to RAM, so the GPU holds one
  chunk only. Without `out_device="cpu"` chunking only lowers the peak memory
  and gives no extra qubits.

## Independent per-gate errors (`vofnq.independent`)

Componentwise qOFN arithmetic models common, oriented drift. Independent
errors of each gate are added by `run_with_independent`:

```python
from vofnq.independent import run_with_independent
r = run_with_independent(circuit, G, delta_independent=0.1, sigma_random=0.05)
r.probabilities   # qOFN: common drift (position, direction) + widening by independent errors
r.common          # common drift only; r.common.direction() = trend of the response to drift
r.radius, r.sigma # worst case and std of the random part, per outcome
```

Level μ_k is widened by `(1 − μ_k)·Σ_g δ_g·|∂P/∂θ_g|` (derivatives in one
batched run, central differences); F points move away from G points, so the
direction of the common part is kept. Without oriented drift the result is a
proper number (S = +1) and the trend is read from `r.common`.

Monte Carlo validation (independent U(−δ, δ) errors, 4 circuits, 6 qubits):
coverage 100% for δ ≤ 0.1 rad (≥ 97.8% at δ = 0.3), interval 1.1–2.6× wider
than the MC spread (conservative), predicted σ within 0–13% of MC. Common
drift alone gave 65–83% coverage in the same test. The model is first-order:
at δ = 0.3 rad samples exceed the interval by at most 0.019.

## QUBO tool (`vofnq.qubo`)

Checks whether a quantum annealer "sees" the differences between QUBO
solutions after scaling to the hardware range: coefficient precision, SNR,
probability of an order reversal as a qOFN (systematic errors) with a Gaussian
(random errors), comparison of formulation variants. `pip install -e
.[qubo]`, command `vofnq-qubo check`. Description and the wind-farm example:
[`qubo.md`](qubo.md).

## Limitations

- Componentwise qOFN arithmetic describes common drift; independent errors are
  added by `vofnq.independent` to first order (exact for small δ).
- Unitary circuits with final measurement only; no real QPU; inference after
  the circuit has finished.
- Default rule thresholds (`vofnq.rules_default`) are a starting point and
  need tuning on real circuits.

## Citation

Classical vOFN: Zarzycki, Żak, Czerniak, Applied Sciences 15(13):7427, 2025.
qOFN and the simulator: this repository (vofnq), described in
[`qOFN.md`](qOFN.md); see `CITATION.cff`.
