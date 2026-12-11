"""Fuzzy quantum state: 2K independent state vectors, one per vOFN coordinate."""
from __future__ import annotations

import torch

from .grid import LevelGrid


class FuzzyState:
    def __init__(self, tensor: torch.Tensor, grid: LevelGrid):
        if tensor.shape[0] != grid.size or any(d != 2 for d in tensor.shape[1:]):
            raise ValueError(f"expected shape ({grid.size}, 2, ..., 2), got {tuple(tensor.shape)}")
        self.tensor = tensor
        self.grid = grid

    @property
    def n_qubits(self) -> int:
        return self.tensor.ndim - 1

    @classmethod
    def zero(cls, n: int, grid: LevelGrid, device="cpu",
             dtype: torch.dtype = torch.complex128) -> "FuzzyState":
        if n < 1:
            raise ValueError("need at least one qubit")
        t = torch.zeros((grid.size,) + (2,) * n, dtype=dtype, device=device)
        t.view(grid.size, -1)[:, 0] = 1
        return cls(t, grid)

    def flat(self) -> torch.Tensor:
        """(2K, 2^n) amplitudes in Qiskit order."""
        return self.tensor.reshape(self.grid.size, -1)

    def coordinate(self, j: int) -> torch.Tensor:
        return self.flat()[j]

    def to(self, device) -> "FuzzyState":
        return FuzzyState(self.tensor.to(device), self.grid)
