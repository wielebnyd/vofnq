import pytest
import torch
from vofnq.grid import LevelGrid
from vofnq.vofn import StepVOFN

F64 = torch.float64
g2 = LevelGrid(2)


def test_trapezoid_k2_matches_paper_layout():
    assert StepVOFN.from_trapezoid(3, 5, 5, 8, g2).coords.tolist() == [3, 5, 5, 8]


def test_trapezoid_k3_interpolates_slopes():
    v = StepVOFN.from_trapezoid(0, 2, 4, 8, LevelGrid(3))
    assert v.coords.tolist() == [0, 1, 2, 4, 6, 8]


def test_mul_componentwise_paper_example():
    a = StepVOFN.from_trapezoid(3, 5, 5, 8, g2)
    b = StepVOFN.from_trapezoid(1.5, 1.5, 2, 2.5, g2)
    assert torch.allclose((a * b).coords, torch.tensor([4.5, 7.5, 10, 20], dtype=F64))


def test_div_componentwise_paper_example():
    a = StepVOFN.from_trapezoid(3, 6, 6, 8, g2)
    b = StepVOFN.from_trapezoid(1.5, 1.5, 2, 2.5, g2)
    assert torch.allclose((a / b).coords, torch.tensor([2, 4, 3, 3.2], dtype=F64))


def test_add_follows_rule_not_paper_typo():
    a = StepVOFN.from_points([-2, -4], [-4, -7], g2)  # coords [-2,-4,-4,-7]
    b = StepVOFN.from_points([8, 3], [3, 1], g2)
    assert (a + b).coords.tolist() == [6, -1, -1, -6]


def test_a_minus_a_is_zero():
    a = StepVOFN.from_trapezoid(1, 2, 3, 5, LevelGrid(4))
    assert torch.all((a - a).coords == 0)
    assert (-a).direction() == -1


def test_scalar_and_power():
    a = StepVOFN.from_trapezoid(1, 2, 3, 4, g2)
    assert (2 * a).coords.tolist() == [2, 4, 6, 8]
    assert (a * 2).coords.tolist() == [2, 4, 6, 8]
    assert (a ** 2).coords.tolist() == [1, 4, 9, 16]
    assert (a ** 0).coords.tolist() == [1, 1, 1, 1]


def test_direction():
    assert StepVOFN.from_trapezoid(1, 2, 3, 4, g2).direction() == 1
    assert StepVOFN.from_points([4, 3], [2, 1], g2).direction() == -1
    assert StepVOFN.crisp(2.0, g2).direction() == 0


def test_centroid_symmetric_trapezoid():
    c = StepVOFN.from_trapezoid(0, 1, 3, 4, LevelGrid(4)).centroid()
    assert torch.isclose(c, torch.tensor(2.0, dtype=F64))


def test_centroid_of_crisp_is_value():
    assert torch.isclose(StepVOFN.crisp(0.7, g2).centroid(), torch.tensor(0.7, dtype=F64))


def test_centroid_triangle():
    # triangle (0,0)-(3,1)-(3,0) right-angled: centroid x = 2
    c = StepVOFN.from_trapezoid(0, 3, 3, 3, g2).centroid()
    assert torch.isclose(c, torch.tensor(2.0, dtype=F64))


def test_membership_trapezoid():
    m = StepVOFN.from_trapezoid(0, 1, 3, 4, g2).membership(torch.tensor([0.5, 2.0, 5.0], dtype=F64))
    assert torch.allclose(m, torch.tensor([0.5, 1.0, 0.0], dtype=F64))


def test_normalized_support_core_of_improper():
    v = StepVOFN.from_points([4, 3], [2, 1], g2)
    assert v.normalized().coords.tolist() == [1, 2, 3, 4]
    lo, hi = v.support(); assert (lo.item(), hi.item()) == (1, 4)
    lo, hi = v.core(); assert (lo.item(), hi.item()) == (2, 3)
    assert v.core_coords().tolist() == [3, 2]


def test_batch_shapes():
    v = StepVOFN(torch.tensor([[0., 1, 2, 3], [3, 2, 1, 0]], dtype=F64), g2)
    assert v.direction().tolist() == [1, -1]
    assert v.centroid().shape == (2,)


def test_grid_mismatch_raises():  # Review Focus 1
    with pytest.raises(ValueError):
        StepVOFN.crisp(1.0, LevelGrid(2)) + StepVOFN.crisp(1.0, LevelGrid(3))


def test_wrong_coordinate_count_raises():
    with pytest.raises(ValueError):
        StepVOFN(torch.zeros(3, dtype=F64), g2)


def test_divide_by_zero_coordinate_raises():  # Review Focus 2
    with pytest.raises(ZeroDivisionError):
        StepVOFN.crisp(1.0, g2) / StepVOFN.from_trapezoid(0, 1, 1, 2, g2)
    with pytest.raises(ZeroDivisionError):
        StepVOFN.crisp(1.0, g2) / 0.0
