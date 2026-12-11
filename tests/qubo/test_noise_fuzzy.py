import math

from vofnq.grid import LevelGrid
from vofnq.qubo.fuzzy import flip_qofn, interval_qofn
from vofnq.qubo.noise import NoiseModel


def test_interval_qofn_k3():
    q = interval_qofn(1.0, 0.5, LevelGrid(3))
    assert q.coords.tolist() == [0.5, 0.75, 1.0, 1.0, 1.25, 1.5]


def test_flip_qofn_core_and_support():
    q = flip_qofn(margin=0.1, radius=0.3, sigma=0.05, grid=LevelGrid(4))
    lo, hi = q.support()
    c, _ = q.core()
    assert abs(float(c) - 0.5 * math.erfc(0.1 / 0.05 / math.sqrt(2))) < 1e-12
    assert float(hi) > 0.5 > float(lo)


def test_flip_qofn_zero_sigma():  # Review Focus 5
    assert flip_qofn(0.2, 0.1, 0.0, LevelGrid(2)).coords.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert flip_qofn(0.0, 0.0, 0.0, LevelGrid(2)).coords.tolist() == [0.5, 0.5, 0.5, 0.5]
    assert flip_qofn(0.1, 0.3, 0.0, LevelGrid(2)).coords.tolist() == [0.0, 0.0, 0.0, 1.0]


def test_noise_defaults():
    n = NoiseModel()
    assert (n.sigma_h, n.sigma_J, n.gain_h, n.gain_J, n.chi, n.K) == (0.01, 0.01, 0.02, 0.02, 0.0, 8)
    assert n.h_range == (-4.0, 4.0) and n.j_range == (-1.0, 1.0)
    assert n.as_dict()["sigma_J"] == 0.01
