import pytest
import torch
from vofnq.grid import LevelGrid


def test_levels_k4():
    g = LevelGrid(4)
    assert torch.allclose(g.levels, torch.tensor([0, 1/3, 2/3, 1], dtype=torch.float64))
    assert torch.allclose(g.layout_levels, torch.tensor([0, 1/3, 2/3, 1, 1, 2/3, 1/3, 0], dtype=torch.float64))


def test_k_below_2_rejected():
    with pytest.raises(ValueError):
        LevelGrid(1)
