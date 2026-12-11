import pytest

dimod = pytest.importorskip("dimod")
from vofnq.qubo.ising import spins, to_ising
from vofnq.qubo.noise import NoiseModel
from vofnq.qubo.report import precision_report

H = {0: 1.0, 1: -0.5, 2: 0.0}
J = {(0, 1): 0.5, (1, 2): -0.25}


def test_to_ising_scales_to_hardware():
    a = to_ising(dimod.BQM(H, J, 0.0, "SPIN"), NoiseModel())
    assert a.scale == 0.5
    assert [a.h[a.index[v]] for v in (0, 1, 2)] == [2.0, -1.0, 0.0]
    assert sorted(a.vals.tolist()) == [-0.5, 1.0]
    assert all(r < c for r, c in zip(a.rows, a.cols))


def test_precision_report_objective_below_sigma():
    full = dimod.BQM(H, J, 0.0, "SPIN")
    obj = dimod.BQM({}, {(0, 1): 0.001}, 0.0, "SPIN")
    r = precision_report(full, NoiseModel(), objective=obj)
    assert r["scale"] == 0.5 and r["n_vars"] == 3 and r["n_couplers"] == 2
    assert r["objective"]["share_J_below_sigma"] == 1.0
    assert r["J_abs_quantiles"]["1"] == 1.0
    assert r["assumptions"]["sigma_J"] == 0.01


def test_string_labels():  # Review Focus 4
    bqm = dimod.BQM({"a": 1.0, ("x", 1): -0.5}, {("a", ("x", 1)): 0.5}, 0.0, "SPIN")
    a = to_ising(bqm, NoiseModel())
    s = spins(a, {"a": 1, ("x", 1): -1}, "SPIN")
    assert s[a.index["a"]] == 1 and s[a.index[("x", 1)]] == -1


def test_missing_or_unknown_variable_raises():  # Review Focus 2
    a = to_ising(dimod.BQM(H, J, 0.0, "SPIN"), NoiseModel())
    with pytest.raises(ValueError, match="missing"):
        spins(a, {0: 1, 1: 1}, "SPIN")
    with pytest.raises(ValueError, match="unknown"):
        spins(a, {0: 1, 1: 1, 2: 1, 9: 1}, "SPIN")
    with pytest.raises(ValueError, match="unknown"):
        spins(a, [0, 9], "BINARY")


def test_empty_model_raises():  # Review Focus 3
    with pytest.raises(ValueError, match="empty model"):
        to_ising(dimod.BQM({0: 0.0, 1: 0.0}, {}, 0.0, "SPIN"), NoiseModel())


def test_binary_solution_as_list_of_ones():
    bqm = dimod.BQM({0: 1.0, 1: 1.0}, {(0, 1): 1.0}, 0.0, "BINARY")
    a = to_ising(bqm, NoiseModel())
    s = spins(a, [1], "BINARY")
    assert s[a.index[0]] == -1 and s[a.index[1]] == 1


def test_invalid_values_raise():
    a = to_ising(dimod.BQM(H, J, 0.0, "SPIN"), NoiseModel())
    with pytest.raises(ValueError):
        spins(a, {0: 0, 1: 1, 2: 1}, "SPIN")


def test_from_cqm_binary_equality():
    from vofnq.qubo.report import from_cqm
    x = [dimod.Binary(i) for i in range(3)]
    cqm = dimod.ConstrainedQuadraticModel()
    cqm.set_objective(x[0] + 2 * x[1] - x[0] * x[2])
    cqm.add_constraint(x[0] + x[1] + x[2] == 1, label="one")
    bqm, obj = from_cqm(cqm, lagrange=5.0)
    assert set(obj.variables) <= set(bqm.variables)
    assert obj.get_linear(1) == 2.0 and obj.get_quadratic(0, 2) == -1.0
    r = precision_report(bqm, objective=obj)
    assert r["n_vars"] == 3
