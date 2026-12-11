"""Final measurement: fuzzy outcome probabilities (Born rule per coordinate)."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from .state import FuzzyState
from .vofn import QOFN


def _coord_probs(state: FuzzyState) -> torch.Tensor:
    """(2K, 2, ..., 2) real probabilities, each coordinate normalised to 1."""
    pr = state.tensor.abs() ** 2
    total = pr.reshape(pr.shape[0], -1).sum(-1)
    return pr / total.reshape((-1,) + (1,) * state.n_qubits)


def probabilities(state: FuzzyState) -> QOFN:
    """Batch of 2^n QOFNs (Qiskit outcome order); coords shape (2^n, 2K)."""
    pr = _coord_probs(state).reshape(state.grid.size, -1)
    return QOFN(pr.transpose(0, 1).contiguous(), state.grid)


def marginal(state: FuzzyState, qubits: Sequence[int]) -> QOFN:
    """Marginal over ``qubits``; qubits[0] is the least significant outcome bit."""
    n = state.n_qubits
    qubits = [int(q) for q in qubits]
    if not qubits or any(q < 0 or q >= n for q in qubits) or len(set(qubits)) != len(qubits):
        raise ValueError(f"invalid qubit list {qubits} for {n} qubits")
    pr = _coord_probs(state)
    keep = [1 + (n - 1 - q) for q in reversed(qubits)]  # most significant first
    drop = [a for a in range(1, n + 1) if a not in keep]
    if drop:
        pr = pr.sum(dim=drop, keepdim=True)
    pr = pr.permute([0] + keep + drop).reshape(state.grid.size, -1)
    return QOFN(pr.transpose(0, 1).contiguous(), state.grid)


Defuzz = Callable[[QOFN], torch.Tensor]


def sample(state: FuzzyState, shots: int, generator: torch.Generator | None = None,
           defuzz: Optional[Defuzz] = None) -> dict[str, int]:
    """Draw shots from the defuzzified distribution (default: centroid), renormalised."""
    if shots < 0:
        raise ValueError("shots must be >= 0")
    p = probabilities(state)
    c = (defuzz or QOFN.centroid)(p).to(torch.float64).clamp_min(0).cpu()
    c = c / c.sum()
    idx = torch.multinomial(c, shots, replacement=True, generator=generator) if shots else torch.empty(0, dtype=torch.long)
    n = state.n_qubits
    counts: dict[str, int] = {}
    for i in idx.tolist():
        k = format(i, f"0{n}b")
        counts[k] = counts.get(k, 0) + 1
    return counts
