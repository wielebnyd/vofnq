import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit

from conftest import qiskit_statevector
from vofnq.backend import TorchBackend
from vofnq.grid import LevelGrid
from vofnq.state import FuzzyState
from vofnq.vofn import StepVOFN
from vofnq import gates

G = LevelGrid(3)
THETA = StepVOFN.from_trapezoid(0.3, 0.5, 0.6, 0.9, G)
FIXED = {"h": (0,), "x": (0,), "y": (0,), "z": (0,), "s": (0,), "t": (0,),
         "cx": (0, 2), "cz": (0, 2), "swap": (0, 2)}
PARAM = {"rx": (0,), "ry": (0,), "rz": (0,), "p": (0,), "crz": (0, 2)}


def _prepared(n=3):
    s = FuzzyState.zero(n, G)
    for q in range(n):
        s = gates.apply_gate(s, gates.h(), (q,), TorchBackend())
    # break symmetry so that swaps / controls are actually tested
    s = gates.apply_gate(s, gates.t(), (1,), TorchBackend())
    s = gates.apply_gate(s, gates.ry(0.37), (2,), TorchBackend())
    return s


def _qiskit_prefix(n=3):
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    qc.t(1)
    qc.ry(0.37, 2)
    return qc


@pytest.mark.parametrize("name", list(FIXED) + list(PARAM))
def test_each_gate_matches_qiskit_per_coordinate(name):
    qubits = FIXED.get(name) or PARAM[name]
    if name in FIXED:
        mat = getattr(gates, name)()
    else:
        mat = getattr(gates, name)(THETA)
        assert mat.shape[0] == G.size
    s = gates.apply_gate(_prepared(), mat, qubits, TorchBackend())
    for j in range(G.size):
        qc = _qiskit_prefix()
        if name in FIXED:
            getattr(qc, name)(*qubits)
        else:
            getattr(qc, name)(float(THETA.coords[j]), *qubits)
        np.testing.assert_allclose(s.coordinate(j).numpy(), qiskit_statevector(qc), atol=1e-12)


def test_crisp_angle_gives_2d_matrix():
    assert gates.rx(0.4).shape == (2, 2)


def test_qubit_out_of_range_raises():  # Review Focus 3
    with pytest.raises(ValueError):
        gates.apply_gate(FuzzyState.zero(2, LevelGrid(2)), gates.h(), (2,), TorchBackend())
    with pytest.raises(ValueError):
        gates.apply_gate(FuzzyState.zero(2, LevelGrid(2)), gates.h(), (-1,), TorchBackend())


def test_two_qubit_gate_same_qubit_raises():  # Review Focus 3
    with pytest.raises(ValueError):
        gates.apply_gate(FuzzyState.zero(2, LevelGrid(2)), gates.cx(), (1, 1), TorchBackend())


def test_matrix_qubit_count_mismatch_raises():
    with pytest.raises(ValueError):
        gates.apply_gate(FuzzyState.zero(2, LevelGrid(2)), gates.cx(), (0,), TorchBackend())


def test_fuzzy_angle_grid_mismatch_raises():
    with pytest.raises(ValueError):
        gates.apply_gate(FuzzyState.zero(2, LevelGrid(2)), gates.rx(THETA), (0,), TorchBackend())
