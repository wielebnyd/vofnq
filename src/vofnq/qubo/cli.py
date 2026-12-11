"""vofnq-qubo check MODEL [--objective OBJ] [--solutions SOLS.json] [...]"""
from __future__ import annotations

import argparse
import json
import math
import sys

from .noise import NoiseModel
from .report import precision_report, ranking_report


def _load(path):
    import dimod
    with open(path, "rb") as f:
        return dimod.BinaryQuadraticModel.from_file(f)


def _fix_label(v, variables):
    if isinstance(v, list):  # JSON has no tuples
        v = tuple(_fix_label(x, ()) if isinstance(x, list) else x for x in v)
    if v in variables:
        return v
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return v
    return iv if iv in variables else v


def _load_solutions(path, bqm):
    with open(path) as f:
        raw = json.load(f)
    vs = set(bqm.variables)
    out = {}
    for name, sol in raw.items():
        if isinstance(sol, dict):
            out[name] = {_fix_label(k, vs): v for k, v in sol.items()}
        else:
            out[name] = [_fix_label(v, vs) for v in sol]
    return out


def _fmt(x):
    return "inf" if isinstance(x, float) and math.isinf(x) else f"{x:.3g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vofnq-qubo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="precision and ranking robustness of a dimod BQM file")
    c.add_argument("model")
    c.add_argument("--objective")
    c.add_argument("--solutions")
    d = NoiseModel()
    c.add_argument("--sigma-h", type=float, default=d.sigma_h)
    c.add_argument("--sigma-J", type=float, default=d.sigma_J)
    c.add_argument("--gain-h", type=float, default=d.gain_h)
    c.add_argument("--gain-J", type=float, default=d.gain_J)
    c.add_argument("--chi", type=float, default=d.chi)
    c.add_argument("--K", type=int, default=d.K)
    c.add_argument("--threshold", type=float, default=0.05)
    c.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        return _check(a)
    except ValueError as e:
        print(f"vofnq-qubo: error: {e}", file=sys.stderr)
        return 2


def _check(a) -> int:

    noise = NoiseModel(sigma_h=a.sigma_h, sigma_J=a.sigma_J, gain_h=a.gain_h, gain_J=a.gain_J,
                       chi=a.chi, K=a.K)
    bqm = _load(a.model)
    obj = _load(a.objective) if a.objective else None
    report = {"precision": precision_report(bqm, noise, objective=obj)}
    p = report["precision"]
    print(f"model: {p['n_vars']} variables, {p['n_couplers']} couplers, autoscale divisor {_fmt(p['scale'])}")
    print(f"assumptions: sigma_h={noise.sigma_h} sigma_J={noise.sigma_J} gain_h={noise.gain_h} "
          f"gain_J={noise.gain_J} chi={noise.chi} (hardware units)")
    print(f"|J| after scaling: median {_fmt(p['J_abs_quantiles']['0.5'])}, max {_fmt(p['J_abs_quantiles']['1'])}")
    if obj is not None:
        o = p["objective"]
        print(f"objective |J| after scaling: median {_fmt(o['J_abs_quantiles']['0.5'])}; "
              f"{o['share_J_below_sigma']:.1%} of objective couplers below sigma_J")
    if a.solutions:
        r = ranking_report(bqm, _load_solutions(a.solutions, bqm), noise, a.threshold)
        report["ranking"] = r
        print(f"ranking ({len(r['order'])} distinct solutions, best first): {', '.join(map(str, r['order']))}")
        for q in r["adjacent"]:
            lo, hi = q["p_flip_support"]
            print(f"  {q['a']} vs {q['b']}: SNR {_fmt(q['snr'])}, P(flip) core {_fmt(q['p_flip_core'])}, "
                  f"support [{_fmt(lo)}, {_fmt(hi)}]")
        print(f"undecidable adjacent pairs (P(flip) core > {a.threshold}): {r['undecidable']} of {len(r['adjacent'])}")
    print("note: logical model only; embedding/chains are not modelled")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
