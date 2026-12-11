import pytest
import torch

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.inference import features
from vofnq.measure import probabilities, sample
from vofnq.vofn import StepVOFN


def test_centroid_follows_coords_device():
    # meta device stands in for CUDA: grid levels must follow the coords' device
    v = StepVOFN(torch.zeros(8, dtype=torch.float64, device="meta"), LevelGrid(4))
    assert v.centroid().device.type == "meta"


@pytest.mark.parametrize("bad", [lambda c: c.cx(0), lambda c: c.h(0, 1),
                                 lambda c: c.rx(0.3), lambda c: c.crz(0.3, 1)])
def test_wrong_gate_arity_raises_on_add(bad):
    with pytest.raises(ValueError):
        bad(Circuit(2))


def test_centroid_float32_crisp_values():
    g = LevelGrid(5)
    x = torch.rand(2000, generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    v = StepVOFN(x[:, None].expand(-1, g.size).contiguous(), g)
    assert torch.allclose(v.centroid().to(torch.float32), x, atol=1e-6)


def test_centroid_float32_trapezoid():
    v = StepVOFN(StepVOFN.from_trapezoid(0.1, 0.2, 0.4, 0.5, LevelGrid(5)).coords.float(), LevelGrid(5))
    assert abs(float(v.centroid()) - 0.3) < 1e-6


def test_defuzzification_is_configurable():
    G = LevelGrid(3)
    th = StepVOFN.from_trapezoid(2.0, 2.2, 2.4, 2.8, G)
    st = run(Circuit(1).ry(th, 0), G)
    p = probabilities(st)
    core_mean = lambda q: q.core_coords().mean(-1)
    f = features(p, defuzz=core_mean)
    assert torch.allclose(f["deviation"], torch.zeros(2, dtype=torch.float64))
    gen = torch.Generator().manual_seed(0)
    counts = sample(st, 100, generator=gen, defuzz=core_mean)
    assert sum(counts.values()) == 100
