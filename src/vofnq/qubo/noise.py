"""Control-error model of a quantum annealer (D-Wave ICE style).

Errors = systematic part (bounded, unknown -> qOFN, a guarantee) + random part
(independent Gaussian per nonzero coefficient -> realistic spread). All values
are in hardware units, i.e. after autoscaling the Ising model into
``h_range`` / ``j_range``. Defaults are assumptions to be calibrated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NoiseModel:
    h_range: tuple[float, float] = (-4.0, 4.0)
    j_range: tuple[float, float] = (-1.0, 1.0)
    sigma_h: float = 0.01   # random error of each h_i
    sigma_J: float = 0.01   # random error of each nonzero J_ij
    gain_h: float = 0.02    # systematic relative gain error of all h (independent of J)
    gain_J: float = 0.02    # systematic relative gain error of all J
    chi: float = 0.0        # bound on |chi|, background susceptibility (0 = off; sign ignored)
    K: int = 8              # qOFN levels

    def __post_init__(self):
        for name in ("sigma_h", "sigma_J", "gain_h", "gain_J"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("h_range", "j_range"):
            lo, hi = getattr(self, name)
            if not (lo < 0 < hi):
                raise ValueError(f"{name} must satisfy low < 0 < high, got {(lo, hi)}")
        if self.K < 2:
            raise ValueError("K must be >= 2")
        # D-Wave reports chi < 0; it is used here as a symmetric bound on |chi|
        object.__setattr__(self, "chi", abs(self.chi))

    def as_dict(self) -> dict:
        return asdict(self)
