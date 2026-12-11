"""GPU scaling: largest qubit count, time and peak memory per K and dtype.

Circuit: RY(theta~) on every qubit, then a CX chain (2n-1 gates). theta~ is a
stepped vOFN (triangle, +-0.1 rad). Baseline "crisp" = one ordinary state
vector (batch 1) through the same backend.

Usage: python experiments/gpu_scaling.py [--out experiments/results_gpu] [--nmin 16] [--nmax 34]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from vofnq.backend import TorchBackend
from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.state import FuzzyState
from vofnq.vofn import QOFN
from vofnq import gates


def circuit(n, theta):
    c = Circuit(n)
    for q in range(n):
        c.ry(theta, q)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c


def crisp_run(n, dtype):
    t = torch.zeros((1,) + (2,) * n, dtype=dtype, device="cuda")
    t.view(1, -1)[:, 0] = 1
    be = TorchBackend()
    for q in range(n):
        t = be.apply(t, gates.ry(1.0), (q,), n)
    for q in range(n - 1):
        t = be.apply(t, gates.cx(), (q, q + 1), n)
    return t


def fuzzy_run(n, K, dtype, chunk):
    G = LevelGrid(K)
    th = QOFN.from_trapezoid(0.9, 1.0, 1.0, 1.1, G)
    init = FuzzyState.zero(n, G, device="cuda", dtype=dtype)
    return run(circuit(n, th), G, initial=init, device="cuda", chunk_size=chunk).tensor


def measure(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del out
    return dt, torch.cuda.max_memory_allocated() / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/results_gpu")
    ap.add_argument("--nmin", type=int, default=16)
    ap.add_argument("--nmax", type=int, default=34)
    ap.add_argument("--mem-fraction", type=float, default=0.9,
                    help="cap on dedicated GPU memory; above it PyTorch raises OOM instead of "
                         "the Windows driver spilling into (very slow) shared system memory")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    live = open(out / "gpu_scaling.jsonl", "w")
    configs = [("crisp", None, None)] + [("vofn", K, None) for K in (2, 4, 8)] + [("vofn-chunk1", 4, 1)]
    for dtype in (torch.complex128, torch.complex64):
        for mode, K, chunk in configs:
            for n in range(a.nmin, a.nmax + 1):
                fn = (lambda: crisp_run(n, dtype)) if mode == "crisp" else (lambda: fuzzy_run(n, K, dtype, chunk))
                try:
                    dt, mem = measure(fn)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"{mode} K={K} {dtype} n={n}: OOM")
                    break
                r = {"gpu": torch.cuda.get_device_name(0), "dtype": str(dtype).split(".")[-1],
                     "mode": mode, "K": K, "n": n, "gates": 2 * n - 1, "seconds": dt, "peak_gib": mem}
                rows.append(r)
                print(json.dumps(r), flush=True)
                live.write(json.dumps(r) + "\n"); live.flush()
                if dt > 120:
                    break
    (out / "gpu_scaling.json").write_text(json.dumps(rows, indent=1))
    with open(out / "gpu_scaling.csv", "w") as f:
        keys = list(rows[0])
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
