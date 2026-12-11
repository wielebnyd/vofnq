# Changelog

All notable changes to this project are documented here. / Wszystkie istotne zmiany projektu.

## [0.1.0] — 2026-12-11

### Added / Dodano
- `QOFN` — stepped ordered fuzzy numbers (K levels, 2K coordinates, componentwise
  arithmetic; K = 2 equals the classical vOFN), `QOFN.drift` (triangle drift model);
  `StepVOFN` alias.
- State-vector simulator with qOFN gate parameters (PyTorch, CPU/CUDA), Qiskit import,
  chunked runs with `out_device`, complex64 default on CUDA.
- Fuzzy measurement (probabilities, marginals, sampling with configurable defuzzification)
  and post-circuit Mamdani inference (`continue` / `recalibrate` / `abort`).
- `vofnq.independent` — independent per-gate errors as a first-order widening of alpha-cuts
  that keeps the direction of the common part; random part as a standard deviation.
- `vofnq.qubo` — QUBO resolvability check for quantum annealers: precision after
  autoscaling, SNR, reversal probability as a qOFN (systematic errors) with a Gaussian
  (random errors), rankings, formulation variants, `vofnq-qubo` command.
- Experiments: Monte Carlo validation (common and independent errors), RTX 3090 scaling,
  wind-farm QUBO case study (requires the author's data).
- Bilingual documentation (EN/PL).
