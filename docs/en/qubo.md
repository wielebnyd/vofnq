# vofnq.qubo — does the annealer "see" your QUBO?

[Polska wersja](../pl/qubo.md) · [User guide](README.md)

The tool evaluates a QUBO model **before** it is sent to a quantum annealer
(D-Wave): after scaling to the hardware range, are the energy differences
between the solutions you want to distinguish larger than the control errors?

```bash
pip install -e ".[qubo]"
vofnq-qubo check model.bqm --objective objective.bqm --solutions sols.json --json report.json
```

```python
from vofnq.qubo import NoiseModel, precision_report, compare_pair, ranking_report, compare_variants
noise = NoiseModel()                                   # defaults below
precision_report(bqm, noise, objective=obj_bqm)        # precision after scaling
compare_pair(bqm, sol_a, sol_b, noise)                 # SNR and P(reversal) as a qOFN
ranking_report(bqm, {"A": sol_a, "B": sol_b, ...}, noise)
compare_variants({"lambda=1": bqm1, "lambda=2": bqm2}, solutions, noise)
```

Model: `dimod.BinaryQuadraticModel` (a file from `bqm.to_file()`); for a CQM
`from_cqm(cqm, lagrange)` (binary variables only). Solution: a mapping
variable → 0/1 (±1 for SPIN) or a list of the variables equal to 1; it must
cover all model variables. `sols.json`: `{"name": [variables = 1] | {variable: value}}`.

## Error model

According to the D-Wave documentation, control errors (ICE) `δh`, `δJ` have a
systematic part μ and a random part σ. The tool describes them separately:

| Part | Parameter (`NoiseModel`) | Default | Description | Output |
| --- | --- | --- | --- | --- |
| random | `sigma_h`, `sigma_J` | 0.01 | independent Gaussian error of each nonzero h_i, J_ij | realistic spread |
| systematic | `gain_h`, `gain_J` | 0.02 | relative gain error of all h and (independently) all J | qOFN — a guarantee within the bounds |
| systematic | `chi` | 0 (off); sign ignored (D-Wave reports χ < 0) | background susceptibility: J' = J + χ(J²), h' = h + χ(J h) | qOFN |
| hardware | `h_range`, `j_range` | ±4, ±1 | range for autoscaling | — |

Defaults are **assumptions to be calibrated**; the report always prints them.
All measures are in hardware units, after dividing the Ising model by
`scale = max(max|h|/4, max|J|/1)`.

## Measures

The energy is linear in h and J, so everything is computed exactly:

- `dE0 = E(a) − E(b)` = h contribution + J contribution;
- `σ_eff² = σ_h²·Σ(s_i − t_i)² + σ_J²·Σ_{J_ij≠0}(s_i s_j − t_i t_j)²`;
- `SNR = |dE0| / σ_eff` — below ~2 the order of two solutions on hardware is
  largely random;
- `P_flip` — the probability that the hardware reverses the order, as a
  **qOFN**: core at nominal systematic parameters, support at the worst
  systematic drift. Computed on alpha-cuts (Zadeh extension of a linear
  function, [`qOFN.md`](qOFN.md) §2.7), with a Gaussian for the random part. A
  common gain of h and J cannot reverse the order (it only scales the
  difference), which is why the gains are independent.
- `undecidable` — the number of adjacent pairs in the ranking with core
  `P_flip > 0.05`.

## Example: wind farm (1600 variables)

`experiments/qubo_windfarm.py` builds the model with `build_wind_farm_bqm`
from the user's code (data not in the repository) and checks 15 distinct
turbine layouts from its results:

- hardware scale 350: the cardinality penalty gives |h| up to ~1400;
- wake-loss terms after scaling: median 1.3e-4, 100% below σ_J;
- largest SNR of adjacent pairs 4e-5 (default noise) and 4e-4 (σ ten times
  smaller, no systematic part): **all 14 pairs undecidable**;
- changing the penalty weight `λ_N` (1.0 / 1.5 / 2.5) does not help: minimum
  SNR ~1e-7 in all variants.

Formulation variants (`experiments/qubo_windfarm_variants.py`), same 15 layouts:

| Variant | Variables | Scale | Objective terms < σ_J | SNR of adjacent pairs: median (max) | Undecidable |
| --- | --- | --- | --- | --- | --- |
| V0 original (penalties λ_N and λ_safe) | 1600 | 350 | 100% | 8.5e-6 (4.3e-5) | 14/14 |
| V1 no cardinality penalty (cardinality as a CQM constraint) | 1600 | 57 | 100% | 9.4e-5 (4.7e-4) | 14/14 |
| V3 objective only, no penalties (ceiling) | 1600 | 4.5 | 50% | 1.4e-3 (7.2e-3) | 14/14 |
| V2 one-turbine relocation (12 subproblems, 8 best positions) | 7–81 | — | — | 0.001–1.5 | 76/82 |

Conclusion: with this noise model **no** formulation built on this objective
can distinguish the best layouts on a pure QPU — even the objective alone (V3)
gives SNR < 0.01, because layouts differ in ~24 variables and every change
touches thousands of couplers, each contributing noise. Removing the
cardinality penalty (V1) gives a 10× better SNR, still 4 orders of magnitude
short. Ranking reversals at ~0.1 pp of efficiency lie below the hardware
resolution; a QPU can at best point to a region of good solutions, and the
ranking has to be settled by a classical evaluation (e.g. the Jensen–Katić
model). Small subproblems do best (V2, a few free positions), but even there
most pairs are undecidable.

## Limitations

- Evaluates the logical model; embedding (chains) is not modelled.
- Does not simulate annealing dynamics — it says whether differences are
  visible, not whether the annealer will find them (module B, planned).
- Solutions must be complete; CQM auxiliary variables must be supplied.
- `chi > 0` needs a dense matrix (up to 5000 variables).
