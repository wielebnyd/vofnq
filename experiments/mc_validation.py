"""Validation: stepped-vOFN sensitivity profile vs Monte Carlo over gate-angle drift.

For each circuit, every parametrised gate g has a nominal angle theta_g and a
drift e_g in [-delta, delta].
  * vOFN:  angle = theta_g + E,  E = trapezoid(-d, -d/3, d/3, d) (or triangle
           (-d, 0, 0, d) with --shape tri) on K levels
           (componentwise -> all gates share the drift at each level).
  * MC common:      e_g = e ~ U(-d, d), the same for all gates (M samples).
  * MC independent: e_g ~ U(-d, d) i.i.d. per gate (M samples).
MC batches are run through the same simulator: a batch of M crisp circuits is
just a "vOFN" with M coordinates (arithmetic is componentwise).

Metrics per (circuit, delta, K, MC variant), over outcomes with nominal P > 1e-3:
  coverage   fraction of MC (outcome, sample) probabilities inside the vOFN support
  max_miss   largest amount an MC probability falls outside the support
  width_ratio median of (vOFN support width) / (MC max - MC min)
  dir_agree  (common MC only) share of outcomes whose vOFN direction equals the
             sign of the Spearman correlation between e and P (|rho| > 0.5)
  evals      circuit evaluations (2K for vOFN, M for MC) and wall time.

Usage: python experiments/mc_validation.py [--n 6] [--samples 4000] [--device cpu] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.measure import probabilities
from vofnq.vofn import QOFN


# ---------------------------------------------------------------- circuits
# Each builder gets n and `ang(theta_nominal)` returning the angle object to use
# (float, or QOFN with drift); it must call ang() once per drifting gate in a
# fixed order so independent drift can index gates.

def _cp(c: Circuit, lam, ctrl: int, tgt: int):
    half = lam * 0.5
    c.p(half, ctrl).cx(ctrl, tgt).p(-half, tgt).cx(ctrl, tgt).p(half, tgt)


def ghz(n, ang):
    c = Circuit(n).ry(ang(math.pi / 2), 0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(n):
        c.rx(ang(0.4), q)
    return c


def qft(n, ang):
    g = torch.Generator().manual_seed(11)
    c = Circuit(n)
    for q in range(n):
        c.ry(ang(float(torch.rand(1, generator=g)) * math.pi), q)
    for j in reversed(range(n)):
        c.h(j)
        for k in reversed(range(j)):
            _cp(c, ang(math.pi / 2 ** (j - k)), k, j)
    return c


def hea(n, ang, layers=3):
    g = torch.Generator().manual_seed(7)
    c = Circuit(n)
    for _ in range(layers):
        for q in range(n):
            c.ry(ang(float(torch.rand(1, generator=g)) * 2 * math.pi), q)
            c.rz(ang(float(torch.rand(1, generator=g)) * 2 * math.pi), q)
        for q in range(n):
            c.cx(q, (q + 1) % n)
    return c


def ising(n, ang, steps=4, jdt=0.4, hdt=0.3):
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(steps):
        for q in range(n - 1):
            c.cx(q, q + 1).rz(ang(2 * jdt), q + 1).cx(q, q + 1)
        for q in range(n):
            c.rx(ang(2 * hdt), q)
    return c


CIRCUITS = {"ghz": ghz, "qft": qft, "hea": hea, "ising": ising}


# ---------------------------------------------------------------- drivers

def count_gates(builder, n):
    k = [0]
    def ang(t):
        k[0] += 1
        return t
    builder(n, ang)
    return k[0]


def run_vofn(builder, n, delta, K, device, shape="trap"):
    G = LevelGrid(K)
    core = delta / 3 if shape == "trap" else 0.0
    E = QOFN.from_trapezoid(-delta, -core, core, delta, G)
    c = builder(n, lambda t: E + t)
    t0 = time.perf_counter()
    p = probabilities(run(c, G, device=device))
    if device != "cpu":
        torch.cuda.synchronize()
    return p, time.perf_counter() - t0


def run_mc(builder, n, delta, M, device, independent, seed=0):
    G = LevelGrid(M // 2)
    gen = torch.Generator().manual_seed(seed)
    common = (torch.rand(G.size, generator=gen, dtype=torch.float64) * 2 - 1) * delta
    def ang(t):
        e = (torch.rand(G.size, generator=gen, dtype=torch.float64) * 2 - 1) * delta if independent else common
        return QOFN(e + t, G)
    c = builder(n, ang)
    t0 = time.perf_counter()
    p = probabilities(run(c, G, device=device))
    if device != "cpu":
        torch.cuda.synchronize()
    return p.coords.cpu(), common, time.perf_counter() - t0  # (2^n, M)


def nominal(builder, n):
    G = LevelGrid(2)
    return probabilities(run(builder(n, lambda t: t), G)).coords[:, 0]


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = (ra.norm() * rb.norm()).item()
    return 0.0 if den == 0 else float((ra * rb).sum() / den)


def compare(pv: QOFN, mc: torch.Tensor, mask: torch.Tensor, e: torch.Tensor | None, tol=1e-9):
    lo, hi = (t.cpu() for t in pv.support())
    lo, hi, mcm = lo[mask], hi[mask], mc[mask]
    inside = (mcm >= lo[:, None] - tol) & (mcm <= hi[:, None] + tol)
    miss = torch.maximum(lo[:, None] - mcm, mcm - hi[:, None]).clamp_min(0)
    mc_w = mcm.max(1).values - mcm.min(1).values
    v_w = hi - lo
    ok = mc_w > 1e-12
    out = {
        "coverage": float(inside.double().mean()),
        "max_miss": float(miss.max()),
        "width_ratio": float((v_w[ok] / mc_w[ok]).median()) if ok.any() else float("nan"),
    }
    if e is not None:
        dirs = pv.direction().cpu()[mask]
        agree = total = 0
        for i in range(mcm.shape[0]):
            rho = spearman(e, mcm[i])
            if abs(rho) > 0.5 and dirs[i] != 0:
                total += 1
                agree += int((rho > 0) == (dirs[i] > 0))
        out["dir_agree"] = agree / total if total else float("nan")
        out["dir_n"] = total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.1, 0.3])
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="experiments/results")
    ap.add_argument("--shape", choices=["trap", "tri"], default="trap",
                    help="drift vOFN: trapezoid (core +-delta/3) or triangle (core = nominal)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, b in CIRCUITS.items():
        nom = nominal(b, a.n)
        mask = nom > 1e-3
        ng = count_gates(b, a.n)
        for d in a.deltas:
            mc_c, e, t_c = run_mc(b, a.n, d, a.samples, a.device, independent=False)
            mc_i, _, t_i = run_mc(b, a.n, d, a.samples, a.device, independent=True, seed=1)
            for K in a.ks:
                pv, t_v = run_vofn(b, a.n, d, K, a.device, a.shape)
                for variant, mc, ee, t_mc in (("common", mc_c, e, t_c), ("independent", mc_i, None, t_i)):
                    r = {"shape": a.shape, "circuit": name, "n": a.n, "drift_gates": ng, "delta": d, "K": K,
                         "mc": variant, "outcomes": int(mask.sum()),
                         "vofn_evals": 2 * K, "mc_evals": a.samples,
                         "vofn_s": t_v, "mc_s": t_mc}
                    r.update(compare(pv, mc, mask, ee))
                    rows.append(r)
                    print(json.dumps(r))
    (out / f"mc_validation_{a.shape}.json").write_text(json.dumps(rows, indent=1))
    keys = list(rows[0].keys() | {"dir_agree", "dir_n"})
    order = ["shape", "circuit", "n", "drift_gates", "delta", "K", "mc", "outcomes", "coverage", "max_miss",
             "width_ratio", "dir_agree", "dir_n", "vofn_evals", "mc_evals", "vofn_s", "mc_s"]
    with open(out / f"mc_validation_{a.shape}.csv", "w") as f:
        f.write(",".join(order) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in order) + "\n")


if __name__ == "__main__":
    main()
