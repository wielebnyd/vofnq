"""Formal relations between the classical vOFN (K = 2) and qOFN (docs/*/qOFN.md §2.8)."""
import torch

from vofnq.grid import LevelGrid
from vofnq.vofn import QOFN


def proj(q: QOFN) -> torch.Tensor:
    """pi: qOFN -> vOFN, keeps the end levels (F_1, F_K, G_K, G_1) = (a, b, c, d)."""
    K = q.grid.K
    return q.coords[[0, K - 1, K, 2 * K - 1]]


def emb(v, grid: LevelGrid) -> QOFN:
    """iota: vOFN -> qOFN, linear interpolation of both slopes."""
    return QOFN.from_trapezoid(*v, grid)


G = LevelGrid(5)
A = QOFN(torch.tensor([0.3, 0.9, 1.2, 1.4, 2.0, 2.1, 2.5, 2.6, 3.0, 3.7], dtype=torch.float64), G)
B = QOFN(torch.tensor([-1.0, -0.5, 0.2, 0.4, 0.8, 1.1, 1.5, 1.6, 2.2, 2.9], dtype=torch.float64), G)


def test_projection_is_ring_homomorphism():
    for op in (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, lambda x, y: x / y):
        assert torch.allclose(proj(op(A, B)), op(proj(A), proj(B)))


def test_embedding_is_section_and_linear():
    a, b = [0.0, 1.0, 2.0, 4.0], [1.0, 1.5, 1.5, 3.0]
    assert torch.allclose(proj(emb(a, G)), torch.tensor(a, dtype=torch.float64))
    assert torch.allclose((emb(a, G) + emb(b, G)).coords, emb([x + y for x, y in zip(a, b)], G).coords)
    assert torch.allclose((2.5 * emb(a, G)).coords, emb([2.5 * x for x in a], G).coords)


def test_embedding_not_multiplicative_closed_form():
    a, b = [0.0, 1.0, 2.0, 4.0], [1.0, 1.5, 1.5, 3.0]
    q = (emb(a, G) * emb(b, G)).coords            # qOFN product (pointwise on levels)
    v = emb([x * y for x, y in zip(a, b)], G).coords  # vOFN product, then interpolated
    mu = G.levels
    dF = -mu * (1 - mu) * (a[1] - a[0]) * (b[1] - b[0])
    dG = -mu * (1 - mu) * (a[2] - a[3]) * (b[2] - b[3])
    assert torch.allclose(q - v, torch.cat([dF, dG.flip(0)]))


def test_direction_agrees_with_vofn_order():
    for q in (A, B, -A, QOFN.crisp(1.0, G)):
        p = proj(q)
        expected = 0 if p[3] == p[0] else (1 if p[3] > p[0] else -1)
        assert int(q.direction()) == expected
