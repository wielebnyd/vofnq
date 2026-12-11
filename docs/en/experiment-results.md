# Experiment results (EN)

[Polska wersja](../pl/experiment-results.md) · [User guide](README.md)

All scripts are in `experiments/`; random seeds are fixed. Results of E1–E3
are in the repository (`experiments/results`, `experiments/results_gpu`);
E4 uses the author's unpublished data and is not in the repository.

> **Status: pilot research.** n = 6 qubits in E1–E2, a single GPU, one D-Wave
> noise model with default values. Results need confirmation on larger
> circuits and on hardware.

## E0. Correctness

| Test | Result |
| --- | --- |
| Every qOFN coordinate = an ordinary circuit (oracle: Qiskit `Statevector`) | agreement to 1e-12 for all gates |
| Same circuit on CPU and GPU (RTX 3090) | agreement to 1e-16 (complex128), 1e-5 (complex64) |
| Unit tests | 122 passing on CPU, 125 with GPU tests (incl. QUBO module and vOFN–qOFN relations) |

## E1. Common drift: qOFN vs Monte Carlo

`mc_validation.py`. Circuits GHZ, QFT, HEA (3 layers), Ising (4 Trotter
steps), 7–44 drifting gates. Drift e ∈ [−δ, δ]; qOFN evaluates 2K circuits,
Monte Carlo (MC) 4000.

Largest amount by which an MC sample falls outside the qOFN support (worst of 4 circuits):

| K | Triangle, δ = 0.1 | Triangle, δ = 0.3 | Trapezoid, δ = 0.1 | Trapezoid, δ = 0.3 |
| --- | --- | --- | --- | --- |
| 2 | 1.9e-3 | 4.3e-2 | 8.4e-4 | 9.4e-3 |
| 4 | 2.4e-4 | 4.4e-3 | 8.4e-4 | 7.2e-3 |
| 8 | 5e-5 | 4.3e-4 | 8.4e-4 | 7.2e-3 |
| 16 | 1e-5 | 9e-5 | 8.4e-4 | 7.2e-3 |

- The triangle converges to MC as K grows; the trapezoid stalls because its
  flat core has no points near the nominal value.
- qOFN/MC width ratio = 1.00 in 88 of 96 configurations (minimum 0.77).
- Direction agrees with the sign of the MC correlation: 100% for δ ≤ 0.1 rad;
  at δ = 0.3 rad 96% (HEA) and 80% (Ising), where the response is non-monotone.
- Cost: 4–32 circuits instead of 4000; CPU time 6–35× shorter (median 17×);
  on GPU at n = 6 median 3× (kernel launch overhead dominates).

## E2. Independent per-gate errors

`independent_validation.py`. MC: every gate gets its own e_g ~ U(−δ, δ).
Model: `run_with_independent` (first-order widening of alpha-cuts),
σ_random = δ/√3. For comparison: common drift alone (triangle, K = 8).

| Circuit | δ | Coverage: common drift only | Coverage: with independent errors | Width / MC | Predicted σ / MC |
| --- | --- | --- | --- | --- | --- |
| GHZ | 0.02 / 0.1 / 0.3 | 75% / 75% / 76% | 100% / 99.9% / 97.8% | 1.1 / 1.1 / 0.8 | 1.00 |
| QFT | 0.02 / 0.1 / 0.3 | 65% / 66% / 69% | 100% / 100% / 99.9% | 2.6 / 2.0 / 1.3 | 1.07–1.13 |
| HEA | 0.02 / 0.1 / 0.3 | 67% / 66% / 65% | 100% / 100% / 100% | 2.2 / 1.7 / 1.3 | 1.00–1.03 |
| Ising | 0.02 / 0.1 / 0.3 | 83% / 74% / 73% | 100% / 100% / 100% | 2.5 / 1.7 / 1.4 | 1.00–1.12 |

Largest excess at δ = 0.3 rad: 0.019 (limit of the linearisation).

## E3. GPU scaling (RTX 3090, 24 GB)

`gpu_scaling.py`. RY with a fuzzy angle on every qubit + a CX chain;
memory capped at 90% of the card.

| Variant | Max qubits complex128 | Max qubits complex64 | Time n = 24, complex64 | Memory n = 24, complex64 |
| --- | --- | --- | --- | --- |
| plain state vector | 28 | 29 | 0.09 s | 0.4 GiB |
| qOFN K = 2 | 26 | 27 | 0.35 s | 2.0 GiB |
| qOFN K = 4 | 25 | 26 | 0.68 s | 4.0 GiB |
| qOFN K = 8 | 24 | 25 | 1.36 s | 8.0 GiB |

- Time grows linearly with 2K; 4000-sample MC at n = 24 would take ~350 s
  (~260× longer than qOFN K = 8).
- complex64 is ~15× faster than complex128 on this card.
- `chunk_size` with `out_device="cpu"` keeps one chunk on the GPU (chunking
  without offloading measured: −25% peak memory, no extra qubits).

## E4. QUBO: wind-farm layout (1600 variables)

`qubo_windfarm.py`, `qubo_windfarm_variants.py`; model and 15 turbine layouts
from the author's unpublished study. Noise: σ = 0.01, gains ±2%
(D-Wave hardware units).

| Formulation | Scale | Objective terms < σ_J | SNR of adjacent pairs: median (max) | Undecidable |
| --- | --- | --- | --- | --- |
| original (penalties λ_N, λ_safe) | 350 | 100% | 8.5e-6 (4.3e-5) | 14/14 |
| no cardinality penalty (CQM) | 57 | 100% | 9.4e-5 (4.7e-4) | 14/14 |
| objective only, no penalties (ceiling) | 4.5 | 50% | 1.4e-3 (7.2e-3) | 14/14 |
| one-turbine relocation (12 subproblems) | — | — | 0.001–1.5 | 76/82 |

Conclusion: the differences between the best layouts lie several orders of
magnitude below the control noise; a pure QPU cannot settle the ranking,
whatever the penalty weights. This is an analysis result, not a hardware run.
