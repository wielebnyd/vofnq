"""Gate matrices (Qiskit conventions) for crisp or fuzzy (QOFN) angles.

A crisp angle gives a (2^m, 2^m) matrix; a QOFN angle gives a batch
(2K, 2^m, 2^m) where batch entry j uses the angle's coordinate j.
For multi-qubit gates qubits[0] is the least significant bit of the matrix
index (Qiskit little-endian); for controlled gates qubits = (control, target).
"""
from __future__ import annotations

import math
from typing import Union

import torch

from .backend import Backend
from .state import FuzzyState
from .vofn import QOFN

Angle = Union[float, QOFN]
C128 = torch.complex128


def _const(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=C128)


def h() -> torch.Tensor:
    r = 1 / math.sqrt(2)
    return _const([[r, r], [r, -r]])


def x() -> torch.Tensor: return _const([[0, 1], [1, 0]])
def y() -> torch.Tensor: return _const([[0, -1j], [1j, 0]])
def z() -> torch.Tensor: return _const([[1, 0], [0, -1]])
def s() -> torch.Tensor: return _const([[1, 0], [0, 1j]])
def t() -> torch.Tensor: return _const([[1, 0], [0, complex(math.cos(math.pi / 4), math.sin(math.pi / 4))]])


def cx() -> torch.Tensor:
    return _const([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])


def cz() -> torch.Tensor:
    return torch.diag(_const([1, 1, 1, -1]))


def swap() -> torch.Tensor:
    return _const([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def _theta(theta: Angle) -> torch.Tensor:
    if isinstance(theta, QOFN):
        if theta.coords.ndim != 1 or theta.coords.is_complex():
            raise ValueError("fuzzy angle must be a single real QOFN")
        return theta.coords.to(torch.float64)
    return torch.tensor(float(theta), dtype=torch.float64)


def _stack(entries) -> torch.Tensor:
    """entries: nested list (rows x cols) of tensors broadcastable to theta shape."""
    rows = [torch.stack([e.to(C128) for e in row], dim=-1) for row in entries]
    return torch.stack(rows, dim=-2)


def rx(theta: Angle) -> torch.Tensor:
    th = _theta(theta)
    c, sn = torch.cos(th / 2).to(C128), torch.sin(th / 2).to(C128)
    return _stack([[c, -1j * sn], [-1j * sn, c]])


def ry(theta: Angle) -> torch.Tensor:
    th = _theta(theta)
    c, sn = torch.cos(th / 2), torch.sin(th / 2)
    return _stack([[c, -sn], [sn, c]])


def rz(theta: Angle) -> torch.Tensor:
    th = _theta(theta)
    zero = torch.zeros_like(th)
    return _stack([[torch.exp(-0.5j * th), zero], [zero, torch.exp(0.5j * th)]])


def p(theta: Angle) -> torch.Tensor:
    th = _theta(theta)
    zero, one = torch.zeros_like(th), torch.ones_like(th)
    return _stack([[one, zero], [zero, torch.exp(1j * th)]])


def crz(theta: Angle) -> torch.Tensor:
    th = _theta(theta)
    one = torch.ones_like(th).to(C128)
    d = torch.stack([one, torch.exp(-0.5j * th), one, torch.exp(0.5j * th)], dim=-1)
    return torch.diag_embed(d)


def check_qubits(qubits: tuple[int, ...], n: int) -> tuple[int, ...]:
    qubits = tuple(int(q) for q in qubits)
    if any(q < 0 or q >= n for q in qubits):
        raise ValueError(f"qubit index out of range 0..{n - 1}: {qubits}")
    if len(set(qubits)) != len(qubits):
        raise ValueError(f"repeated qubit in {qubits}")
    return qubits


def apply_gate(state: FuzzyState, matrix: torch.Tensor, qubits: tuple[int, ...],
               backend: Backend) -> FuzzyState:
    n = state.n_qubits
    qubits = check_qubits(qubits, n)
    dim = 2 ** len(qubits)
    if matrix.shape[-2:] != (dim, dim):
        raise ValueError(f"matrix {tuple(matrix.shape)} does not act on {len(qubits)} qubit(s)")
    if matrix.ndim == 3 and matrix.shape[0] != state.grid.size:
        raise ValueError(f"fuzzy gate has {matrix.shape[0]} coordinates, state has {state.grid.size}")
    if matrix.ndim not in (2, 3):
        raise ValueError("matrix must be 2-D (crisp) or 3-D (fuzzy)")
    return FuzzyState(backend.apply(state.tensor, matrix, qubits, n), state.grid)
