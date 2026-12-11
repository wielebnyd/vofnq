"""Circuit description, runner (with optional chunking over vOFN coordinates)
and Qiskit import. Phase 1: unitary circuits only, measurement at the end."""
from __future__ import annotations

from typing import Mapping, Optional

import torch

from . import gates
from .backend import Backend, TorchBackend
from .grid import LevelGrid
from .state import FuzzyState
from .vofn import QOFN

_FIXED = {"h": 1, "x": 1, "y": 1, "z": 1, "s": 1, "t": 1, "cx": 2, "cz": 2, "swap": 2}
_PARAM = {"rx": 1, "ry": 1, "rz": 1, "p": 1, "crz": 2}


class Circuit:
    def __init__(self, n_qubits: int):
        if n_qubits < 1:
            raise ValueError("need at least one qubit")
        self.n_qubits = n_qubits
        self.ops: list[tuple[str, Optional[gates.Angle], tuple[int, ...]]] = []

    def _add(self, name, angle, qubits):
        arity = _FIXED.get(name) or _PARAM.get(name)
        if len(qubits) != arity:
            raise ValueError(f"gate {name!r} acts on {arity} qubit(s), got {tuple(qubits)}")
        self.ops.append((name, angle, gates.check_qubits(qubits, self.n_qubits)))
        return self

    def __getattr__(self, name):
        if name in _FIXED:
            return lambda *q: self._add(name, None, q)
        if name in _PARAM:
            return lambda theta, *q: self._add(name, theta, q)
        raise AttributeError(name)

    def matrices(self, grid: LevelGrid):
        for name, angle, qubits in self.ops:
            if angle is None:
                yield getattr(gates, name)(), qubits
            else:
                if isinstance(angle, QOFN) and angle.grid != grid:
                    raise ValueError(f"angle grid {angle.grid} differs from run grid {grid}")
                yield getattr(gates, name)(angle), qubits


def _default_dtype(device) -> torch.dtype:
    # consumer GPUs are ~15x slower in double precision (RTX 3090 measurement)
    return torch.complex64 if torch.device(device).type == "cuda" else torch.complex128


def run(circuit: Circuit, grid: LevelGrid, *, initial: FuzzyState | None = None,
        backend: Backend | None = None, device="cpu", dtype: torch.dtype | None = None,
        chunk_size: int | None = None, out_device=None) -> FuzzyState:
    """Run ``circuit`` on all 2K vOFN coordinates.

    dtype: state dtype when ``initial`` is None; default complex64 on CUDA,
        complex128 elsewhere.
    chunk_size: process this many coordinates at a time. Without ``initial``,
        each chunk's |0...0> is created on its own, so the device only holds one
        chunk at a time.
    out_device: where finished chunks are collected (default: ``device``).
        Use "cpu" with chunk_size to fit circuits larger than GPU memory allows.
    """
    backend = backend or TorchBackend()
    n = circuit.n_qubits
    if initial is not None and (initial.grid != grid or initial.n_qubits != n):
        raise ValueError("initial state grid/qubit count does not match the run")
    dtype = initial.tensor.dtype if initial is not None else (dtype or _default_dtype(device))
    out_device = device if out_device is None else out_device
    mats = [(m.to(device), q) for m, q in circuit.matrices(grid)]
    B = grid.size
    if chunk_size is None:
        chunk_size = B
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    parts = []
    for start in range(0, B, chunk_size):
        sl = slice(start, min(start + chunk_size, B))
        if initial is None:
            t = torch.zeros((sl.stop - sl.start,) + (2,) * n, dtype=dtype, device=device)
            t.view(t.shape[0], -1)[:, 0] = 1
        else:
            t = initial.tensor[sl].to(device)
        for m, q in mats:
            t = backend.apply(t, m[sl] if m.ndim == 3 else m, q, n)
        parts.append(t.to(out_device))
        del t
    return FuzzyState(torch.cat(parts, dim=0), grid)


def _angle(param, params: Mapping) -> gates.Angle:
    from qiskit.circuit import ParameterExpression
    if isinstance(param, ParameterExpression):
        if param.parameters:
            if len(param.parameters) == 1:
                (p,) = param.parameters
                if p in params and param == p:
                    return params[p]
            raise ValueError(f"unbound or composite parameter expression: {param}")
        return float(param)
    return float(param)


def from_qiskit(qc, params: Mapping | None = None) -> Circuit:
    params = params or {}
    c = Circuit(qc.num_qubits)
    data = list(qc.data)
    for i, inst in enumerate(data):
        op = inst.operation
        name = op.name
        qubits = tuple(qc.find_bit(b).index for b in inst.qubits)
        if name == "barrier":
            continue
        if name == "measure":
            if any(d.operation.name not in ("measure", "barrier") for d in data[i + 1:]):
                raise NotImplementedError("mid-circuit measurement is out of scope in phase 1")
            continue
        if name in _FIXED:
            c._add(name, None, qubits)
        elif name in _PARAM:
            c._add(name, _angle(op.params[0], params), qubits)
        else:
            raise NotImplementedError(f"gate {name!r} not supported")
    return c
