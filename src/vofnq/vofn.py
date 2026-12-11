"""qOFN (``QOFN``, alias ``StepVOFN``) - this project's stepped generalisation of vOFN.

NOT the classical vOFN. The classical vOFN (Zarzycki, Zak, Czerniak, Applied
Sciences 15(13):7427, 2025) is a trapezoid A[a, b, c, d] given by two vectors
(rising slope F, falling slope G) with componentwise arithmetic.

The qOFN keeps the componentwise arithmetic but describes each slope by
K >= 2 points on a global grid of membership levels mu_k = linspace(0, 1, K):
coordinate layout [F_1..F_K, G_K..G_1], 2K coordinates. K = 2 is exactly the
classical trapezoid. Differences from the paper that are our own definitions:
K points per slope, complex coordinates (for quantum amplitudes), shape
normalisation by sorting (an analogue of the paper's SNO, not its definition),
direction = sign(last - first coordinate), centroid of the piecewise-linear
membership.
"""
from __future__ import annotations

from typing import Sequence, Union

import torch

from .grid import LevelGrid

Scalar = Union[int, float, complex]
_ATOL = 1e-12


class QOFN:
    __slots__ = ("coords", "grid")

    def __init__(self, coords: torch.Tensor, grid: LevelGrid):
        if not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords, dtype=torch.float64)
        if coords.ndim == 0 or coords.shape[-1] != grid.size:
            raise ValueError(
                f"last dimension must be 2K={grid.size}, got shape {tuple(coords.shape)}")
        self.coords = coords
        self.grid = grid

    # ---- constructors -------------------------------------------------
    @classmethod
    def crisp(cls, x: float, grid: LevelGrid) -> "QOFN":
        return cls(torch.full((grid.size,), float(x), dtype=torch.float64), grid)

    @classmethod
    def from_trapezoid(cls, a: float, b: float, c: float, d: float, grid: LevelGrid) -> "QOFN":
        """F rises a->b over levels mu_1..mu_K, G falls d->c (stored G_K..G_1 = c..d)."""
        lv = grid.levels
        F = a + (b - a) * lv
        G = d + (c - d) * lv  # G_k at level mu_k
        return cls(torch.cat([F, G.flip(0)]).to(torch.float64), grid)

    @classmethod
    def drift(cls, nominal: float, delta: float, grid: LevelGrid) -> "QOFN":
        """Recommended drift model: triangle with its core at the nominal value
        and support [nominal - delta, nominal + delta]. (A flat trapezoid core
        leaves the region around the nominal value unsampled.)"""
        if delta < 0:
            raise ValueError("delta must be >= 0")
        return cls.from_trapezoid(nominal - delta, nominal, nominal, nominal + delta, grid)

    @classmethod
    def from_points(cls, F: Sequence[float], G: Sequence[float], grid: LevelGrid) -> "QOFN":
        """F given for mu_1..mu_K, G given for mu_K..mu_1 (layout order)."""
        if len(F) != grid.K or len(G) != grid.K:
            raise ValueError(f"F and G need K={grid.K} points each")
        return cls(torch.tensor(list(F) + list(G), dtype=torch.float64), grid)

    # ---- arithmetic (componentwise) ----------------------------------
    def _other(self, other) -> torch.Tensor:
        if isinstance(other, QOFN):
            if other.grid != self.grid:
                raise ValueError(f"grid mismatch: {self.grid} vs {other.grid}")
            return other.coords
        if isinstance(other, (int, float, complex)):
            return other
        if isinstance(other, torch.Tensor) and other.ndim == 0:
            return other
        return NotImplemented

    def _wrap(self, t: torch.Tensor) -> "QOFN":
        return QOFN(t, self.grid)

    def __add__(self, other):
        o = self._other(other)
        return NotImplemented if o is NotImplemented else self._wrap(self.coords + o)

    __radd__ = __add__

    def __sub__(self, other):
        o = self._other(other)
        return NotImplemented if o is NotImplemented else self._wrap(self.coords - o)

    def __rsub__(self, other):
        o = self._other(other)
        return NotImplemented if o is NotImplemented else self._wrap(o - self.coords)

    def __mul__(self, other):
        o = self._other(other)
        return NotImplemented if o is NotImplemented else self._wrap(self.coords * o)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._other(other)
        if o is NotImplemented:
            return o
        if (torch.as_tensor(o) == 0).any():
            raise ZeroDivisionError("division by a vOFN with a zero coordinate")
        return self._wrap(self.coords / o)

    def __rtruediv__(self, other):
        o = self._other(other)
        if o is NotImplemented:
            return o
        if (self.coords == 0).any():
            raise ZeroDivisionError("division by a vOFN with a zero coordinate")
        return self._wrap(o / self.coords)

    def __neg__(self) -> "QOFN":
        # mirror image about OY: coordinates negated in place -> direction flips
        return self._wrap(-self.coords)

    def __pow__(self, n: int) -> "QOFN":
        if not isinstance(n, int) or n < 0:
            raise ValueError("only natural powers are defined")
        return self._wrap(self.coords ** n)

    def __getitem__(self, idx) -> "QOFN":
        """Index the batch dimensions."""
        return self._wrap(self.coords[idx])

    @property
    def batch_shape(self) -> torch.Size:
        return self.coords.shape[:-1]

    # ---- shape properties (real coordinates only) --------------------
    def _real(self) -> torch.Tensor:
        if self.coords.is_complex():
            raise TypeError("shape operations need real coordinates")
        return self.coords

    def direction(self) -> torch.Tensor:
        """S in {-1,0,1}: sign(last coordinate - first coordinate)."""
        c = self._real()
        diff = c[..., -1] - c[..., 0]
        s = torch.sign(diff)
        s[diff.abs() <= _ATOL] = 0
        return s.to(torch.int8)

    def normalized(self) -> "QOFN":
        """Shape normalisation (SNO analogue): sorted coordinates."""
        return self._wrap(torch.sort(self._real(), dim=-1).values)

    def support(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.normalized().coords
        return n[..., 0], n[..., -1]

    def core(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.normalized().coords
        K = self.grid.K
        return n[..., K - 1], n[..., K]

    def core_coords(self) -> torch.Tensor:
        """Raw coordinates at level mu_K (indices K-1 and K)."""
        K = self.grid.K
        return self.coords[..., K - 1:K + 1]

    def centroid(self) -> torch.Tensor:
        """Centroid of the piecewise-linear membership of the normalised shape.

        Computed in float64, shifted to the leftmost point to avoid cancellation;
        returned in the coordinates' dtype."""
        n = self.normalized().coords
        x = n.to(torch.float64)
        x0 = x[..., :1]
        xs = x - x0
        y = self.grid.layout_levels.to(device=x.device, dtype=torch.float64).expand_as(xs)
        x1, y1 = torch.roll(xs, -1, dims=-1), torch.roll(y, -1, dims=-1)
        cross = xs * y1 - x1 * y
        area = cross.sum(-1) / 2
        width = xs[..., -1]
        degenerate = area.abs() <= _ATOL * torch.clamp(width, min=1.0)
        safe_area = torch.where(degenerate, torch.ones_like(area), area)
        cx = ((xs + x1) * cross).sum(-1) / (6 * safe_area)
        out = torch.where(degenerate, xs.mean(-1), cx) + x0[..., 0]
        return out.to(n.dtype)

    def membership(self, x: torch.Tensor) -> torch.Tensor:
        """Membership of points x (single, unbatched number)."""
        if self.coords.ndim != 1:
            raise ValueError("membership is defined for a single (unbatched) number")
        px = self.normalized().coords
        py = self.grid.layout_levels.to(device=px.device, dtype=px.dtype)
        x = torch.as_tensor(x, dtype=px.dtype)
        out = torch.zeros_like(x)
        for i in range(px.numel() - 1):
            x0, x1, y0, y1 = px[i], px[i + 1], py[i], py[i + 1]
            inside = (x >= x0) & (x <= x1)
            if x1 > x0:
                val = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
            else:
                val = torch.full_like(x, float(max(y0, y1)))
            out = torch.where(inside, torch.maximum(out, val), out)
        return out

    def __repr__(self) -> str:
        return f"QOFN({self.coords.tolist()}, K={self.grid.K})"


# Backwards-compatible name used before the qOFN rename.
StepVOFN = QOFN
