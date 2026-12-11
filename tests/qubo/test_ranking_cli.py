import json

import pytest

dimod = pytest.importorskip("dimod")
from vofnq.qubo.cli import main
from vofnq.qubo.noise import NoiseModel
from vofnq.qubo.report import compare_variants, ranking_report


def _bqm(penalty=2.0):
    # 3 binary vars, objective + one-hot penalty
    obj = dimod.BQM({0: -1.0, 1: -1.1, 2: -0.9}, {}, 0.0, "BINARY")
    pen = dimod.BQM({0: -1.0, 1: -1.0, 2: -1.0}, {(0, 1): 2.0, (0, 2): 2.0, (1, 2): 2.0}, 1.0, "BINARY")
    return obj + penalty * pen, obj


SOLS = {"x0": [0], "x1": [1], "x2": [2], "x1_again": {0: 0, 1: 1, 2: 0}}


def test_ranking_orders_and_merges_duplicates():
    bqm, _ = _bqm()
    r = ranking_report(bqm, SOLS, NoiseModel())
    assert r["order"] == ["x1", "x0", "x2"]
    assert r["duplicates"] == {"x1": ["x1_again"]}
    assert len(r["adjacent"]) == 2 and r["adjacent"][0]["a"] == "x1"
    assert r["min_snr"] == min(p["snr"] for p in r["adjacent"])
    assert isinstance(r["undecidable"], int)


def test_compare_variants_rows():
    small, obj = _bqm(1.0)
    big, _ = _bqm(50.0)
    rows = compare_variants({"small": small, "big": big}, SOLS, NoiseModel(), objectives={"small": obj, "big": obj})
    assert [r["name"] for r in rows] == ["small", "big"]
    assert rows[1]["scale"] > rows[0]["scale"]
    assert rows[1]["min_snr"] < rows[0]["min_snr"]
    assert set(rows[0]) >= {"name", "scale", "min_snr", "max_p_flip_core", "undecidable", "n_pairs",
                            "objective_share_J_below_sigma"}


def test_cli_writes_json(tmp_path):
    bqm, obj = _bqm()
    mp, op, sp, out = tmp_path / "m.bqm", tmp_path / "o.bqm", tmp_path / "s.json", tmp_path / "r.json"
    with open(mp, "wb") as f:
        f.write(bqm.to_file().read())
    with open(op, "wb") as f:
        f.write(obj.to_file().read())
    sp.write_text(json.dumps({"x0": [0], "x1": {"0": 0, "1": 1, "2": 0}, "x2": [2]}))
    assert main(["check", str(mp), "--objective", str(op), "--solutions", str(sp), "--sigma-J", "0.02",
                 "--json", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert {"precision", "ranking"} <= set(rep)
    assert rep["precision"]["assumptions"]["sigma_J"] == 0.02
    assert rep["ranking"]["order"][0] == "x1"
