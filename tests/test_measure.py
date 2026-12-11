import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.measure import marginal, probabilities, sample
from vofnq.vofn import StepVOFN

G3 = LevelGrid(3)
TH = StepVOFN.from_trapezoid(0.4, 0.6, 0.7, 1.0, G3)


def _state():
    return run(Circuit(3).h(0).ry(TH, 1).cx(1, 2).rz(TH, 0), G3)


def test_probabilities_sum_to_one_per_coordinate():
    p = probabilities(_state())
    assert p.coords.shape == (8, G3.size)
    assert not p.coords.is_complex()
    assert torch.allclose(p.coords.sum(0), torch.ones(G3.size, dtype=torch.float64))


def test_direction_of_decreasing_probability():
    th = StepVOFN.from_trapezoid(2.0, 2.2, 2.4, 2.8, G3)   # below pi: cos^2(θ/2) decreasing
    p = probabilities(run(Circuit(1).ry(th, 0), G3))
    assert p[0].direction() == -1
    assert p[1].direction() == 1


def test_improper_result_from_pi_rotation():  # Review Focus 5
    th = StepVOFN.from_trapezoid(2.8, 3.0, 3.3, 3.5, G3)   # straddles pi: P(0) non-monotone
    p = probabilities(run(Circuit(1).ry(th, 0), G3))
    assert not torch.equal(p[0].coords, p[0].normalized().coords)   # improper, kept raw
    c = p.centroid()
    assert torch.all((c >= 0) & (c <= 1))
    assert torch.allclose(p.coords.sum(0), torch.ones(G3.size, dtype=torch.float64))


def test_marginal_matches_qiskit_marginal():
    m = marginal(_state(), [2, 0])
    assert m.coords.shape == (4, G3.size)
    for j in range(G3.size):
        qc = QuantumCircuit(3)
        th = float(TH.coords[j])
        qc.h(0); qc.ry(th, 1); qc.cx(1, 2); qc.rz(th, 0)
        ref = Statevector.from_instruction(qc).probabilities([2, 0])
        np.testing.assert_allclose(m.coords[:, j].numpy(), ref, atol=1e-12)


def test_sample_counts_total_and_keys():
    gen = torch.Generator().manual_seed(1)
    counts = sample(_state(), 1000, generator=gen)
    assert sum(counts.values()) == 1000
    assert all(len(k) == 3 and set(k) <= {"0", "1"} for k in counts)
    # qubit 0 is in uniform superposition, qubits 1,2 correlated: only 00x / 11x occur
    assert all(k[0] == k[1] for k in counts)
