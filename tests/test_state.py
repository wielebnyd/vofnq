import torch
from vofnq.grid import LevelGrid
from vofnq.state import FuzzyState
from vofnq.backend import TorchBackend


def test_zero_state_each_coordinate_is_000():
    s = FuzzyState.zero(3, LevelGrid(3))
    assert s.tensor.shape == (6, 2, 2, 2)
    assert s.n_qubits == 3
    for j in range(6):
        v = s.coordinate(j)
        assert v[0] == 1 and torch.all(v[1:] == 0)


def test_backend_x_on_qubit0_sets_lsb():
    s = FuzzyState.zero(3, LevelGrid(2))
    X = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    t = TorchBackend().apply(s.tensor, X, (0,), 3)
    v = FuzzyState(t, LevelGrid(2)).coordinate(0)
    assert v[1] == 1  # qiskit little-endian: |001> index 1
