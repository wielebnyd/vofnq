"""Which wind-farm QUBO formulation can a quantum annealer resolve?

python experiments/qubo_windfarm_variants.py --code DIR --results DIR [--out experiments/results_qubo]

Variants (all from the user's build_wind_farm_bqm cache, normalised units):
  V0 original   : full BQM (cardinality penalty lambda_N + safety penalty lambda_safe)
  V1 no-card    : objective + safety penalty only; the cardinality N is left to a
                  hybrid/CQM solver as a constraint, so the QPU never sees lambda_N
  V3 obj-only   : wake objective alone, no penalties: the best any QUBO built
                  on this objective can do (upper bound on resolvability)
  V2 relocate-1 : move one turbine, the other N-1 fixed (best known layout):
                  one-hot choice of a free safe node, linear wake cost, small penalty
Each variant is checked with vofnq.qubo.ranking_report on solutions meaningful for it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import dimod
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from qubo_windfarm import load_solutions  # noqa: E402
from vofnq.qubo import NoiseModel, precision_report, ranking_report  # noqa: E402


def summarize(name, bqm, obj, sols, noise):
    p = precision_report(bqm, noise, objective=obj)
    r = ranking_report(bqm, sols, noise)
    snr = [q["snr"] for q in r["adjacent"]]
    return {
        "variant": name, "n_vars": p["n_vars"], "n_couplers": p["n_couplers"], "scale": p["scale"],
        "objective_share_below_sigma": p["objective"]["share_J_below_sigma"] if p["objective"]["J_abs_quantiles"]["1"] > 0
        else p["objective"]["share_h_below_sigma"],
        "n_solutions": len(r["order"]), "min_snr": min(snr), "median_snr": float(np.median(snr)),
        "max_snr": max(snr), "undecidable": r["undecidable"], "n_pairs": len(snr),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="experiments/results_qubo")
    ap.add_argument("--move", type=int, default=None, help="turbine (index in best layout) to relocate; default: all")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import wind_farm_bqm_v4 as W

    cfg = dict(W.CONFIG)
    coords = W.generate_candidate_grid(cfg["L_x"], cfg["L_y"], cfg["grid_size"], cfg["border_margin"])
    bqm0, cache = W.build_wind_farm_bqm(coords, cfg)
    M = len(coords)
    Wk = np.triu(cache["W_wake"], 1)
    unsafe = np.triu(cache["dist_matrix"] < cache["d_safe"], 1)
    lam_s = cfg["lambda_safe_factor"]
    sols = load_solutions(Path(a.results))
    noise = NoiseModel()
    obj = dimod.BinaryQuadraticModel(np.zeros(M), Wk, 0.0, dimod.BINARY)
    rows = [summarize("V0 original", bqm0, obj, sols, noise)]

    bqm1 = dimod.BinaryQuadraticModel(-np.ones(M), Wk + lam_s * unsafe, 0.0, dimod.BINARY)
    rows.append(summarize("V1 no-cardinality (CQM/hybrid)", bqm1, obj, sols, noise))

    rows.append(summarize("V3 objective only (ceiling, no penalties)", obj, obj, sols, noise))

    best = sols["best_known"]
    Wsym = cache["W_wake"] + cache["W_wake"].T
    D = cache["dist_matrix"]
    movers = range(len(best)) if a.move is None else [a.move]
    reloc = []
    for t in movers:
        fixed = [n for k, n in enumerate(best) if k != t]
        free = [i for i in range(M) if i not in fixed and all(D[i, f] >= cache["d_safe"] for f in fixed)]
        cost = np.array([Wsym[i, fixed].sum() for i in free])
        lam = 2.0 * float(np.abs(cost).max() + 1e-12)
        n = len(free)
        lin = cost - lam            # lam*(sum x - 1)^2 = lam*(sum_{i<j} 2 x_i x_j - sum x_i + 1)
        quad = {(i, j): 2 * lam for i in range(n) for j in range(i + 1, n)}
        bqm2 = dimod.BinaryQuadraticModel(dict(enumerate(lin)), quad, lam, dimod.BINARY)
        obj2 = dimod.BinaryQuadraticModel(dict(enumerate(cost)), {}, 0.0, dimod.BINARY)
        top = np.argsort(cost)[:8]
        s2 = {f"node_{free[i]}": [int(i)] for i in top}
        row = summarize(f"V2 relocate turbine {t}", bqm2, obj2, s2, noise)
        row["free_nodes"] = n
        reloc.append(row)
        print(f"  turbine {t}: {n} free nodes, min SNR {row['min_snr']:.2g}, median {row['median_snr']:.2g}", flush=True)
    rows += reloc
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "variants_formulation.json").write_text(json.dumps(rows, indent=1, default=str))
    for r in rows[:3]:
        print(f"{r['variant']}: vars {r['n_vars']}, scale {r['scale']:.3g}, objective below sigma "
              f"{r['objective_share_below_sigma']:.0%}, SNR min/median/max {r['min_snr']:.2g}/{r['median_snr']:.2g}/"
              f"{r['max_snr']:.2g}, undecidable {r['undecidable']}/{r['n_pairs']}")
    med = [r["median_snr"] for r in reloc]
    und = sum(r["undecidable"] for r in reloc); tot = sum(r["n_pairs"] for r in reloc)
    print(f"V2 relocate (all {len(reloc)} turbines): median SNR range {min(med):.2g}-{max(med):.2g}, "
          f"undecidable {und}/{tot}, vars {min(r['n_vars'] for r in reloc)}-{max(r['n_vars'] for r in reloc)}")


if __name__ == "__main__":
    main()
