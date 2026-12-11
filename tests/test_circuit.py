import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from conftest import qiskit_statevector
from vofnq.circuit import Circuit, from_qiskit, run
from vofnq.grid import LevelGrid
from vofnq.vofn import StepVOFN

G4 = LevelGrid(4)
TH = StepVOFN.from_trapezoid(0.8, 1.0, 1.1, 1.4, G4)


def _ghz_fuzzy(n=4):
    c = Circuit(n).ry(TH, 0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c


def test_ghz_with_fuzzy_ry_matches_qiskit_all_coordinates():
    s = run(_ghz_fuzzy(), G4)
    for j in range(G4.size):
        qc = QuantumCircuit(4)
        qc.ry(float(TH.coords[j]), 0)
        for q in range(3):
            qc.cx(q, q + 1)
        np.testing.assert_allclose(s.coordinate(j).numpy(), qiskit_statevector(qc), atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 3, 5, 8, 100])
def test_chunked_equals_full(chunk):  # Review Focus 4
    c = _ghz_fuzzy().rz(TH, 2).h(3).crz(TH, 1, 3)
    full = run(c, G4)
    chunked = run(c, G4, chunk_size=chunk)
    assert torch.allclose(full.tensor, chunked.tensor, atol=0, rtol=0)


def test_invalid_chunk_size_raises():
    with pytest.raises(ValueError):
        run(_ghz_fuzzy(), G4, chunk_size=0)


def test_from_qiskit_parameterized_roundtrip():
    a = Parameter("a")
    qc = QuantumCircuit(3)
    qc.h(0); qc.rx(a, 1); qc.cz(0, 1); qc.p(0.3, 2); qc.swap(0, 2); qc.measure_all()
    s = run(from_qiskit(qc, {a: TH}), G4)
    for j in range(G4.size):
        ref = qc.assign_parameters({a: float(TH.coords[j])})
        np.testing.assert_allclose(s.coordinate(j).numpy(), qiskit_statevector(ref), atol=1e-12)


def test_from_qiskit_midcircuit_measure_raises():
    qc = QuantumCircuit(2, 1)
    qc.h(0); qc.measure(0, 0); qc.x(1)
    with pytest.raises(NotImplementedError):
        from_qiskit(qc)


def test_from_qiskit_unsupported_gate_raises():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    with pytest.raises(NotImplementedError):
        from_qiskit(qc)


def test_from_qiskit_unbound_parameter_raises():
    qc = QuantumCircuit(1)
    qc.rx(Parameter("b"), 0)
    with pytest.raises(ValueError):
        from_qiskit(qc)


def test_run_accepts_initial_state():
    c1 = Circuit(3).h(0).ry(TH, 1)
    c2 = Circuit(3).cx(0, 2).rz(TH, 1)
    both = Circuit(3).h(0).ry(TH, 1).cx(0, 2).rz(TH, 1)
    assert torch.allclose(run(c2, G4, initial=run(c1, G4)).tensor, run(both, G4).tensor)


def test_initial_state_size_mismatch_raises():
    with pytest.raises(ValueError):
        run(Circuit(3).h(0), G4, initial=run(Circuit(2).h(0), G4))
