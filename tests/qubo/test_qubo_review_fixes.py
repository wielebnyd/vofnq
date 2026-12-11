import json

import pytest

dimod = pytest.importorskip("dimod")
from vofnq.qubo.cli import main
from vofnq.qubo.ising import spins, to_ising
from vofnq.qubo.noise import NoiseModel
from vofnq.qubo.report import compare_pair, from_cqm

H = {0: 1.0, 1: -0.5, 2: 0.0}
J = {(0, 1): 0.5, (1, 2): -0.25}


def test_negative_chi_is_a_bound_not_ignored():
    bqm = dimod.BQM(H, J, 0.0, "SPIN")
    a, b = {0: 1, 1: 1, 2: 1}, {0: -1, 1: -1, 2: 1}
    rp = compare_pair(bqm, a, b, NoiseModel(chi=0.03))
    rn = compare_pair(bqm, a, b, NoiseModel(chi=-0.03))
    assert rn["systematic_radius"] == rp["systematic_radius"] > compare_pair(bqm, a, b)["systematic_radius"]


@pytest.mark.parametrize("kw", [{"gain_h": -0.1}, {"gain_J": -0.1}, {"sigma_h": -0.01}, {"sigma_J": -1.0},
                                {"j_range": (0.0, 1.0)}, {"h_range": (-4.0, 0.0)}, {"K": 1}])
def test_invalid_noise_model_raises(kw):
    with pytest.raises(ValueError):
        NoiseModel(**kw)


def test_dense_01_vector_is_rejected():
    a = to_ising(dimod.BQM({i: 1.0 for i in range(4)}, {}, 0.0, "BINARY"), NoiseModel())
    with pytest.raises(ValueError, match="repeated"):
        spins(a, [0, 1, 1, 0], "BINARY")
    b = to_ising(dimod.BQM({0: 1.0, 1: 1.0}, {}, 0.0, "BINARY"), NoiseModel())
    with pytest.raises(ValueError, match="ambiguous"):
        spins(b, [1, 0], "BINARY")


def test_from_cqm_rejects_integer_objective():
    i = dimod.Integer("i", upper_bound=3)
    x = dimod.Binary("x")
    cqm = dimod.ConstrainedQuadraticModel()
    cqm.set_objective(i + x)
    cqm.add_constraint(i + x <= 3)
    with pytest.raises(ValueError, match="BINARY"):
        from_cqm(cqm, lagrange=2.0)


def test_cli_tuple_labels_and_user_errors(tmp_path, capsys):
    bqm = dimod.BQM({("x", 1): -1.0, ("x", 2): 0.5}, {(("x", 1), ("x", 2)): 1.0}, 0.0, "BINARY")
    mp, sp = tmp_path / "m.bqm", tmp_path / "s.json"
    with open(mp, "wb") as f:
        f.write(bqm.to_file().read())
    sp.write_text(json.dumps({"a": [["x", 1]], "b": [["x", 2]]}))
    assert main(["check", str(mp), "--solutions", str(sp)]) == 0
    sp.write_text(json.dumps({"a": [["x", 9]], "b": [["x", 2]]}))
    assert main(["check", str(mp), "--solutions", str(sp)]) == 2
    assert "unknown" in capsys.readouterr().err
