"""Validation of independent per-gate errors (vofnq.independent) against Monte Carlo.

MC: every drifting gate gets its own e_g ~ U(-delta, delta) (4000 samples).
Model: crisp nominal angles + run_with_independent(delta_independent=delta)
       (worst case) and sigma_random = delta/sqrt(3) (std of U(-delta, delta)).
Compared with the common-drift-only model (componentwise qOFN, triangle K=8).

python experiments/independent_validation.py [--n 6] [--samples 4000] [--out experiments/results]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from mc_validation import CIRCUITS, nominal, run_mc  # noqa: E402
from vofnq.grid import LevelGrid  # noqa: E402
from vofnq.independent import run_with_independent  # noqa: E402
from vofnq.measure import probabilities  # noqa: E402
from vofnq.circuit import run  # noqa: E402
from vofnq.vofn import QOFN  # noqa: E402


def coverage(lo, hi, mc, tol=1e-9):
    inside = (mc >= lo[:, None] - tol) & (mc <= hi[:, None] + tol)
    miss = torch.maximum(lo[:, None] - mc, mc - hi[:, None]).clamp_min(0)
    w = mc.max(1).values - mc.min(1).values
    ok = w > 1e-12
    return float(inside.double().mean()), float(miss.max()), float(((hi - lo)[ok] / w[ok]).median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.1, 0.3])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="experiments/results")
    a = ap.parse_args()
    G = LevelGrid(a.K)
    rows = []
    for name, b in CIRCUITS.items():
        mask = nominal(b, a.n) > 1e-3
        for d in a.deltas:
            mc, _, _ = run_mc(b, a.n, d, a.samples, a.device, independent=True, seed=1)
            mc = mc[mask]
            r = run_with_independent(b(a.n, lambda t: t), G, delta_independent=d,
                                     sigma_random=d / math.sqrt(3), device=a.device)
            lo, hi = (t[mask] for t in r.probabilities.support())
            cov, miss, wr = coverage(lo, hi, mc)
            common = probabilities(run(b(a.n, lambda t: QOFN.drift(t, d, G)), G, device=a.device))
            clo, chi = (t.cpu()[mask] for t in common.support())
            ccov, cmiss, cwr = coverage(clo, chi, mc)
            std_ratio = float((r.sigma[mask] / mc.std(1).clamp_min(1e-15)).median())
            row = {"circuit": name, "n": a.n, "delta": d, "K": a.K, "gates": int(r.sensitivity.shape[0]),
                   "indep_coverage": cov, "indep_max_miss": miss, "indep_width_ratio": wr,
                   "common_coverage": ccov, "common_max_miss": cmiss, "common_width_ratio": cwr,
                   "sigma_pred_over_mc_std": std_ratio}
            rows.append(row)
            print(f"{name:6} d={d:<5} indep: cov {cov:.3f} miss {miss:.4f} width x{wr:.1f} | "
                  f"common: cov {ccov:.3f} width x{cwr:.2f} | sigma pred/MC {std_ratio:.2f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "independent_validation.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
