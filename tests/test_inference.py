import torch
import pytest

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.inference import Decision, MamdaniEngine, Rule, Term, decide, features
from vofnq.measure import probabilities
from vofnq.vofn import StepVOFN

G = LevelGrid(4)


def _circ(theta):
    return Circuit(3).ry(theta, 0).cx(0, 1).rx(theta, 1).cx(1, 2).ry(theta, 2)


def test_crisp_circuit_continues():
    d = decide(run(_circ(0.7), G))
    assert d.label == "continue"


def test_wide_drift_aborts():
    th = StepVOFN.from_trapezoid(0.2, 0.6, 0.8, 1.2, G)
    d = decide(run(_circ(th), G))
    assert d.label == "abort"


def test_moderate_drift_recalibrates():
    th = StepVOFN.from_trapezoid(0.64, 0.69, 0.71, 0.76, G)
    f = features(probabilities(run(_circ(th), G)))
    assert 0.05 < float(f["support_width"].max()) < 0.2   # sanity of the scenario
    assert decide(run(_circ(th), G)).label == "recalibrate"


def test_features_expected_defaults_to_core():
    p = probabilities(run(_circ(StepVOFN.from_trapezoid(0.5, 0.6, 0.8, 0.9, G)), G))
    f = features(p)
    expected = p.core_coords().mean(-1)
    assert torch.allclose(f["deviation"], (p.centroid() - expected).abs())
    assert set(f) == {"support_width", "core_width", "direction", "deviation"}
    f2 = features(p, expected=torch.zeros(8, dtype=torch.float64))
    assert torch.allclose(f2["deviation"], p.centroid().abs())


def test_decision_degree_in_unit_interval():
    for th in (0.7, StepVOFN.from_trapezoid(0.2, 0.6, 0.8, 1.2, G)):
        d = decide(run(_circ(th), G))
        assert isinstance(d, Decision) and 0.0 <= d.degree <= 1.0


def test_custom_engine():
    eng = MamdaniEngine(
        inputs={"support_width": [Term("any", -1, -1, 2, 2)]},
        output=[Term("abort", -1, -1, 2, 2)],
        rules=[Rule({"support_width": "any"}, "abort")],
    )
    assert decide(run(_circ(0.7), G), engine=eng).label == "abort"


def test_unknown_term_in_rule_raises():
    with pytest.raises(ValueError):
        MamdaniEngine(inputs={"x": [Term("a", 0, 0, 1, 1)]},
                      output=[Term("continue", 0, 0, 1, 1)],
                      rules=[Rule({"x": "nope"}, "continue")])
