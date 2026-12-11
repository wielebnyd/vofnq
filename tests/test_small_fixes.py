import pytest
import torch

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.vofn import StepVOFN


def test_drift_is_triangle_around_nominal():
    v = StepVOFN.drift(1.0, 0.3, LevelGrid(3))
    assert torch.allclose(v.coords, torch.tensor([0.7, 0.85, 1.0, 1.0, 1.15, 1.3], dtype=torch.float64))
    lo, hi = v.core()
    assert lo == hi == 1.0


def test_drift_rejects_negative_width():
    with pytest.raises(ValueError):
        StepVOFN.drift(1.0, -0.1, LevelGrid(2))


def test_run_default_dtype_cpu_is_complex128():
    assert run(Circuit(2).h(0), LevelGrid(2)).tensor.dtype == torch.complex128


def test_run_explicit_dtype():
    s = run(Circuit(2).h(0).ry(StepVOFN.drift(0.5, 0.1, LevelGrid(2)), 1), LevelGrid(2), dtype=torch.complex64)
    assert s.tensor.dtype == torch.complex64


def test_chunked_without_initial_streams_and_matches():
    G = LevelGrid(4)
    th = StepVOFN.drift(1.0, 0.2, G)
    c = Circuit(4).ry(th, 0).cx(0, 1).rz(th, 2).crz(th, 1, 3)
    full = run(c, G)
    for chunk in (1, 3, 8):
        part = run(c, G, chunk_size=chunk, out_device="cpu")
        assert part.tensor.device.type == "cpu"
        assert torch.equal(part.tensor, full.tensor)


def test_qofn_name_and_alias():
    from vofnq import QOFN, StepVOFN
    assert StepVOFN is QOFN
    assert repr(QOFN.crisp(1.0, LevelGrid(2))).startswith("QOFN(")
