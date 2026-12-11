"""Backends applying gate matrices to a batched state tensor.

State tensor shape: (B, 2, ..., 2) with n qubit axes; qubit q lives on axis
1 + (n-1-q), so ``tensor.reshape(B, -1)`` is in Qiskit (little-endian) order.
Gate matrices use Qiskit's convention for the given qubit tuple: qubits[0] is
the least significant bit of the matrix index.
"""
from __future__ import annotations

from typing import Protocol

import torch


class Backend(Protocol):
    def apply(self, tensor: torch.Tensor, matrix: torch.Tensor,
              qubits: tuple[int, ...], n: int) -> torch.Tensor: ...


class TorchBackend:
    def apply(self, tensor: torch.Tensor, matrix: torch.Tensor,
              qubits: tuple[int, ...], n: int) -> torch.Tensor:
        m = len(qubits)
        B = tensor.shape[0]
        # matrix index bits, most significant first: qubits[m-1] ... qubits[0]
        axes = [1 + (n - 1 - q) for q in reversed(qubits)]
        dest = list(range(n + 1 - m, n + 1))
        t = torch.movedim(tensor, axes, dest)
        moved_shape = t.shape
        t = t.reshape(B, -1, 2 ** m)
        matrix = matrix.to(device=t.device, dtype=t.dtype)
        if matrix.ndim == 2:
            t = t @ matrix.transpose(0, 1)
        elif matrix.ndim == 3 and matrix.shape[0] == B:
            t = torch.einsum("brj,bij->bri", t, matrix)
        else:
            raise ValueError(f"matrix shape {tuple(matrix.shape)} incompatible with batch {B}")
        t = t.reshape(moved_shape)
        return torch.movedim(t, dest, axes)
