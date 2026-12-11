"""qOFN built from alpha-cuts (exact Zadeh extension of linear functions)."""
from __future__ import annotations

import math

import torch

from ..grid import LevelGrid
from ..vofn import QOFN


def interval_qofn(center: float, radius: float, grid: LevelGrid) -> QOFN:
    """Level mu_k -> alpha-cut [center - (1-mu_k) r, center + (1-mu_k) r]."""
    r = (1.0 - grid.levels) * float(radius)
    F = float(center) - r
    G = float(center) + r
    return QOFN(torch.cat([F, G.flip(0)]), grid)


def _tail(x: float, sigma: float) -> float:
    """P(N(0, sigma^2) > x) = Phi(-x / sigma); step function when sigma == 0."""
    if sigma == 0.0:
        return 0.0 if x > 0 else (1.0 if x < 0 else 0.5)
    return 0.5 * math.erfc(x / (sigma * math.sqrt(2.0)))


def flip_qofn(margin: float, radius: float, sigma: float, grid: LevelGrid) -> QOFN:
    """P(order flips) as qOFN: margin in [m - r_k, m + r_k] at level k."""
    F, G = [], []
    for mu in grid.levels.tolist():
        r = (1.0 - mu) * float(radius)
        F.append(_tail(margin + r, sigma))
        G.append(_tail(margin - r, sigma))
    return QOFN(torch.tensor(F + G[::-1], dtype=torch.float64), grid)
