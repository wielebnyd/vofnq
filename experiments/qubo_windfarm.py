"""Case study: wind-farm layout QUBO (user's code and results, not in this repo).

python experiments/qubo_windfarm.py --code DIR --results DIR [--out experiments/results_qubo]

DIR (--code) must contain wind_farm_bqm_v4.py; DIR (--results) the CSV files
table3_control_vs_annealing.csv, table4_reference_layouts.csv, bounds.csv,
annealing_layouts.csv. The objective model is the normalised pairwise wake loss
(cache["W_wake"]), i.e. the BQM without penalty terms.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import dimod
import numpy as np

from vofnq.qubo import NoiseModel, compare_variants, precision_report, ranking_report


def _nodes(text):
    return [int(x) for x in text.split()]


def load_solutions(results: Path) -> dict:
    sols = {}
    lay = {}
    for r in csv.DictReader(open(results / "table4_reference_layouts.csv")):
        lay.setdefault(r["layout"], []).append(int(r["node"]))
    for k, v in lay.items():
        sols[f"layout_{k}"] = v
    for r in csv.DictReader(open(results / "bounds.csv")):
        if r["item"] == "lower_bound_layout":
            sols["best_known"] = _nodes(r["nodes_or_detail"])
    for r in csv.DictReader(open(results / "table3_control_vs_annealing.csv")):
        sols[r["initialization"]] = _nodes(r["best_nodes"])
    for i, r in enumerate(csv.DictReader(open(results / "annealing_layouts.csv"))):
        if i >= 10:
            break
        sols[f"SA_{r['path'].split(',')[-1].strip()}_{r['sample_id']}"] = _nodes(r["nodes_refined"])
    return sols


def build(W, cfg):
    coords = W.generate_candidate_grid(cfg["L_x"], cfg["L_y"], cfg["grid_size"], cfg["border_margin"])
    bqm, cache = W.build_wind_farm_bqm(coords, cfg)
    obj = dimod.BinaryQuadraticModel(np.zeros(len(coords)), np.triu(cache["W_wake"], 1), 0.0, dimod.BINARY)
    return bqm, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="experiments/results_qubo")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import wind_farm_bqm_v4 as W  # user's model

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    noise = NoiseModel()
    sols = load_solutions(Path(a.results))
    t0 = time.perf_counter()
    bqm, obj = build(W, dict(W.CONFIG))
    prec = precision_report(bqm, noise, objective=obj)
    rank = ranking_report(bqm, sols, noise)
    # gentler noise: 10x smaller random errors, systematic part off
    rank_gentle = ranking_report(bqm, sols, NoiseModel(sigma_h=0.001, sigma_J=0.001, gain_h=0.0, gain_J=0.0))
    variants, objectives = {}, {}
    for lam in (1.0, 1.5, 2.5):
        cfg = dict(W.CONFIG); cfg["lambda_N_factor"] = lam
        variants[f"lambda_N={lam}"], objectives[f"lambda_N={lam}"] = build(W, cfg)
    var = compare_variants(variants, sols, noise, objectives=objectives)
    for name, data in (("precision", prec), ("ranking", rank), ("ranking_gentle", rank_gentle), ("variants", var)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=str))
    o = prec["objective"]
    print(f"variables {prec['n_vars']}, couplers {prec['n_couplers']}, scale {prec['scale']:.1f}")
    print(f"objective |J| after scaling: median {o['J_abs_quantiles']['0.5']:.2e}, max {o['J_abs_quantiles']['1']:.2e}; "
          f"below sigma_J: {o['share_J_below_sigma']:.1%}")
    for label, r in (("default noise", rank), ("sigma=0.001, no systematic", rank_gentle)):
        snrs = [p["snr"] for p in r["adjacent"]]
        print(f"{label}: {len(r['order'])} distinct layouts, undecidable adjacent pairs {r['undecidable']}/{len(snrs)}, "
              f"SNR max {max(snrs):.2e}")
    for row in var:
        print(f"  {row['name']}: scale {row['scale']:.1f}, min SNR {row['min_snr']:.2e}, undecidable {row['undecidable']}/{row['n_pairs']}")
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
