import math

import numpy as np
import pytest

dimod = pytest.importorskip("dimod")
from vofnq.qubo.ising import spins, to_ising
from vofnq.qubo.noise import NoiseModel
from vofnq.qubo.pairs import energy_parts
from vofnq.qubo.report import compare_pair

H = {0: 1.0, 1: -0.5, 2: 0.0}
J = {(0, 1): 0.5, (1, 2): -0.25}


def test_pair_hand_values():
    r = compare_pair(dimod.BQM(H, J, 0.0, "SPIN"), {0: 1, 1: 1, 2: 1}, {0: -1, 1: 1, 2: 1})
    assert r["dE_h"] == 4.0 and r["dE_J"] == 2.0 and r["dE0"] == 6.0
    assert abs(r["sigma_eff"] - math.sqrt(0.0008)) < 1e-12
    assert abs(r["snr"] - 6.0 / math.sqrt(0.0008)) < 1e-9
    assert r["better"] == "b"
    assert len(r["p_flip"]) == 16 and len(r["margin_qofn"]) == 16


def test_opposite_contributions_can_flip():
    bqm = dimod.BQM({0: 0.5}, {(0, 1): -0.55}, 0.0, "SPIN")
    noise = NoiseModel(gain_h=0.1, gain_J=0.1, sigma_h=0.001, sigma_J=0.001)
    r = compare_pair(bqm, {0: 1, 1: 1}, {0: -1, 1: 1}, noise)
    assert r["p_flip_core"] < 0.5 < r["p_flip_support"][1]


def _energy(h, Jd, s):
    return float(h @ s + 0.5 * s @ Jd @ s)


def test_chi_matches_bruteforce():
    rng = np.random.default_rng(3)
    n = 6
    lin = {i: float(rng.normal()) for i in range(n)}
    quad = {(i, j): float(rng.normal()) for i in range(n) for j in range(i + 1, n)}
    bqm = dimod.BQM(lin, quad, 0.0, "SPIN")
    a = to_ising(bqm, NoiseModel())
    Jd = np.zeros((n, n))
    Jd[a.rows, a.cols] = a.vals
    Jd = Jd + Jd.T
    s = spins(a, {i: (1 if i % 2 else -1) for i in range(n)}, "SPIN")
    t = spins(a, {i: (1 if i < 3 else -1) for i in range(n)}, "SPIN")
    chi = 1e-3
    h2 = a.h + chi * Jd @ a.h   # D-Wave: h + chi*J*h, J + chi*J^2
    J2 = Jd + chi * (Jd @ Jd)
    np.fill_diagonal(J2, 0.0)
    d0 = _energy(a.h, Jd, s) - _energy(a.h, Jd, t)
    d1 = _energy(h2, J2, s) - _energy(h2, J2, t)
    parts = energy_parts(a, s, t, chi_needed=True)
    assert abs((d1 - d0) / chi - parts["dE_chi"]) < 1e-9
    assert abs(parts["dE_h"] + parts["dE_J"] - d0) < 1e-12


def test_identical_solutions_raise():  # Review Focus 1
    with pytest.raises(ValueError, match="identical"):
        compare_pair(dimod.BQM(H, J, 0.0, "SPIN"), {0: 1, 1: 1, 2: 1}, {0: 1, 1: 1, 2: 1})


def test_zero_noise_is_deterministic():  # Review Focus 5
    r = compare_pair(dimod.BQM(H, J, 0.0, "SPIN"), {0: 1, 1: 1, 2: 1}, {0: -1, 1: 1, 2: 1},
                     NoiseModel(sigma_h=0.0, sigma_J=0.0, gain_h=0.0, gain_J=0.0))
    assert r["p_flip_core"] == 0.0 and math.isinf(r["snr"])


def test_chi_widens_margin():
    bqm = dimod.BQM(H, J, 0.0, "SPIN")
    a, b = {0: 1, 1: 1, 2: 1}, {0: -1, 1: -1, 2: 1}
    r0 = compare_pair(bqm, a, b, NoiseModel())
    r1 = compare_pair(bqm, a, b, NoiseModel(chi=0.05))
    w = lambda r: r["margin_qofn"][-1] - r["margin_qofn"][0]
    assert w(r1) >= w(r0)
