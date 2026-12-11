"""Independent per-gate angle errors on top of the qOFN simulator.

The qOFN arithmetic (componentwise) models a common, oriented drift: it sets
the position and the direction of the result. Independent errors of each gate
cannot be expressed by that arithmetic (opposite orientations would cancel,
A - A = 0), so they are added as a first-order, symmetric widening of every
alpha-cut:

    radius(x) = sum_g delta_g * |dP(x)/dtheta_g|     (worst case, exact for a
                                                      linearised response)
    sigma(x)  = sigma_random * sqrt(sum_g (dP(x)/dtheta_g)^2)   (random part)

Level mu_k of the result is widened by (1 - mu_k) * radius, F points moving
away from G points, so the orientation (direction) of the common part is kept.
With no oriented drift the widened number is proper, i.e. positively ordered
(S = +1, as for any proper OFN); the response trend to drift is then read from
``IndependentResult.common.direction()``, which is 0. Derivatives are central finite
differences, evaluated in one batched run (the batch axis is the same one the
qOFN coordinates use).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .circuit import Circuit, run
from .grid import LevelGrid
from .measure import probabilities
from .vofn import QOFN

_H = 1e-4


@dataclass
class IndependentResult:
    probabilities: QOFN   # common drift (componentwise) + independent widening, clamped to [0, 1]
    common: QOFN          # common drift only
    sensitivity: torch.Tensor  # (n_param_gates, 2^n): dP(outcome)/dtheta_g at nominal angles
    radius: torch.Tensor  # (2^n,): worst-case shift from independent errors (support level)
    sigma: torch.Tensor   # (2^n,): std of the random part


def _nominal(angle) -> float:
    if isinstance(angle, QOFN):
        K = angle.grid.K
        return float(angle.coords[K - 1:K + 1].mean())
    return float(angle)


def sensitivities(circuit: Circuit, device="cpu") -> torch.Tensor:
    """dP(outcome)/dtheta_g for every parametrised gate g, at nominal angles."""
    params = [i for i, (_, ang, _) in enumerate(circuit.ops) if ang is not None]
    n_out = 2 ** circuit.n_qubits
    if not params:
        return torch.zeros((0, n_out), dtype=torch.float64)
    B = 2 * len(params) + 2
    grid = LevelGrid(B // 2)
    c = Circuit(circuit.n_qubits)
    for i, (name, ang, q) in enumerate(circuit.ops):
        if ang is None:
            c._add(name, None, q)
            continue
        coords = torch.full((B,), _nominal(ang), dtype=torch.float64)
        g = params.index(i)
        coords[2 * g] += _H
        coords[2 * g + 1] -= _H
        c._add(name, QOFN(coords, grid), q)
    P = probabilities(run(c, grid, device=device, dtype=torch.complex128)).coords.cpu()  # (2^n, B)
    return ((P[:, 0:2 * len(params):2] - P[:, 1:2 * len(params):2]) / (2 * _H)).T.contiguous()


def run_with_independent(circuit: Circuit, grid: LevelGrid, delta_independent: float,
                         sigma_random: float = 0.0, device="cpu", dtype=None) -> IndependentResult:
    if delta_independent < 0 or sigma_random < 0:
        raise ValueError("delta_independent and sigma_random must be >= 0")
    common = probabilities(run(circuit, grid, device=device, dtype=dtype))
    cc = common.coords.cpu().to(torch.float64)
    S = sensitivities(circuit, device=device)
    radius = delta_independent * S.abs().sum(0)
    sigma = sigma_random * S.pow(2).sum(0).sqrt()
    K = grid.K
    w = (1.0 - grid.levels)[None, :] * radius[:, None]          # (2^n, K) at levels mu_1..mu_K
    sgn = torch.where(QOFN(cc, grid).direction() < 0, -1.0, 1.0).to(torch.float64)[:, None]
    F = cc[:, :K] - sgn * w
    Gs = cc[:, K:] + sgn * w.flip(1)                             # stored G_K..G_1
    out = torch.cat([F, Gs], dim=1).clamp(0.0, 1.0)
    return IndependentResult(QOFN(out, grid), QOFN(cc, grid), S, radius, sigma)
