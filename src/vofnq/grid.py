"""Global grid of membership levels shared by all stepped vOFNs."""
from __future__ import annotations

import torch


class LevelGrid:
    """Membership levels mu_1=0 < ... < mu_K=1 (uniform).

    Coordinate layout of a stepped vOFN is [F_1..F_K, G_K..G_1], so
    ``layout_levels`` = [mu_1..mu_K, mu_K..mu_1].
    """

    def __init__(self, K: int):
        if not isinstance(K, int) or K < 2:
            raise ValueError(f"K must be an int >= 2, got {K!r}")
        self.K = K
        self.levels = torch.linspace(0.0, 1.0, K, dtype=torch.float64)
        self.layout_levels = torch.cat([self.levels, self.levels.flip(0)])

    @property
    def size(self) -> int:
        """Number of coordinates (2K)."""
        return 2 * self.K

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LevelGrid) and other.K == self.K

    def __hash__(self) -> int:
        return hash(("LevelGrid", self.K))

    def __repr__(self) -> str:
        return f"LevelGrid(K={self.K})"
