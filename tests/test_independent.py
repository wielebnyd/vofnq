import math

import pytest
import torch

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.independent import run_with_independent
from vofnq.measure import probabilities
from vofnq.vofn import QOFN

G = LevelGrid(4)


def test_sensitivity_matches_analytic():
    r = run_with_independent(Circuit(1).ry(1.0, 0), G, delta_independent=0.1)
    assert r.sensitivity.shape == (1, 2)
    assert abs(float(r.sensitivity[0, 0]) - (-math.sin(1.0) / 2)) < 1e-7
    assert abs(float(r.sensitivity[0, 1]) - (math.sin(1.0) / 2)) < 1e-7


def test_crisp_angle_gives_symmetric_qofn():
    r = run_with_independent(Circuit(1).ry(1.0, 0), G, delta_independent=0.1)
    p0 = math.cos(0.5) ** 2
    lo, hi = r.probabilities[0].support()
    c0, c1 = r.probabilities[0].core()
    assert abs(float(c0) - p0) < 1e-12 and abs(float(c1) - p0) < 1e-12
    assert abs(float(lo) - (p0 - 0.1 * math.sin(1.0) / 2)) < 1e-7
    assert abs(float(hi) - (p0 + 0.1 * math.sin(1.0) / 2)) < 1e-7
    # a widened crisp value is a proper (positively ordered) number; the trend lives in .common
    assert int(r.probabilities[0].direction()) == 1
    assert int(r.common[0].direction()) == 0


def test_radius_sums_over_gates_and_sigma():
    c = Circuit(2).ry(0.7, 0).ry(1.3, 1).cx(0, 1)
    r = run_with_independent(c, G, delta_independent=0.05, sigma_random=0.02)
    S = r.sensitivity
    assert torch.allclose(r.radius, 0.05 * S.abs().sum(0), atol=1e-12)
    assert torch.allclose(r.sigma, 0.02 * S.pow(2).sum(0).sqrt(), atol=1e-12)
    # brute force derivative of P(|00>) wrt first angle
    h = 1e-5
    pp = probabilities(run(Circuit(2).ry(0.7 + h, 0).ry(1.3, 1).cx(0, 1), G)).coords[0, 0]
    pm = probabilities(run(Circuit(2).ry(0.7 - h, 0).ry(1.3, 1).cx(0, 1), G)).coords[0, 0]
    assert abs(float((pp - pm) / (2 * h)) - float(S[0, 0])) < 1e-7


def test_common_drift_direction_preserved_and_widened():
    th = QOFN.drift(1.0, 0.1, G)
    c = Circuit(1).ry(th, 0)
    common = probabilities(run(c, G))
    r = run_with_independent(c, G, delta_independent=0.05)
    for i in range(2):
        assert int(r.probabilities[i].direction()) == int(common[i].direction()) != 0
        lo, hi = r.probabilities[i].support()
        clo, chi = common[i].support()
        assert lo < clo and hi > chi
        assert torch.allclose(r.probabilities[i].core_coords(), common[i].core_coords())


def test_probabilities_clamped_to_unit_interval():
    r = run_with_independent(Circuit(1).ry(0.05, 0), G, delta_independent=0.5)
    assert float(r.probabilities.coords.min()) >= 0.0 and float(r.probabilities.coords.max()) <= 1.0


def test_negative_delta_raises():
    with pytest.raises(ValueError):
        run_with_independent(Circuit(1).ry(1.0, 0), G, delta_independent=-0.1)


def test_no_parametrised_gates():
    r = run_with_independent(Circuit(2).h(0).cx(0, 1), G, delta_independent=0.1)
    assert r.sensitivity.shape == (0, 4) and float(r.radius.abs().max()) == 0.0
