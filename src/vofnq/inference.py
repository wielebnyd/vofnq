"""Post-circuit fuzzy inference (Mamdani) on fuzzy outcome probabilities.

Phase 1 evaluates a finished state; ``decide`` only reads a FuzzyState, so a
later mid-circuit loop can call it on intermediate states.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

import torch

from .measure import Defuzz, probabilities
from .state import FuzzyState
from .vofn import QOFN

Label = Literal["continue", "recalibrate", "abort"]
LABELS = ("continue", "recalibrate", "abort")


def features(p: QOFN, expected: torch.Tensor | None = None,
             defuzz: Defuzz | None = None) -> dict[str, torch.Tensor]:
    """Per-outcome features; ``expected`` defaults to the mean core coordinate
    (the nominal circuit)."""
    lo, hi = p.support()
    clo, chi = p.core()
    if expected is None:
        expected = p.core_coords().mean(-1)
    return {
        "support_width": hi - lo,
        "core_width": chi - clo,
        "direction": p.direction(),
        "deviation": ((defuzz or QOFN.centroid)(p) - expected).abs(),
    }


@dataclass(frozen=True)
class Term:
    """Crisp trapezoid a <= b <= c <= d used for linguistic terms."""
    name: str
    a: float
    b: float
    c: float
    d: float

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=torch.float64)
        one = torch.ones_like(x)
        up = (x - self.a) / (self.b - self.a) if self.b > self.a else torch.where(x >= self.b, one, 0 * one)
        down = (self.d - x) / (self.d - self.c) if self.d > self.c else torch.where(x <= self.c, one, 0 * one)
        return torch.clamp(torch.minimum(up, down), 0.0, 1.0)


@dataclass(frozen=True)
class Rule:
    if_: Mapping[str, str]
    then: str


@dataclass(frozen=True)
class Decision:
    label: Label
    degree: float


@dataclass
class MamdaniEngine:
    inputs: dict[str, list[Term]]
    output: list[Term]
    rules: list[Rule]
    resolution: int = 1001
    _in: dict = field(init=False, repr=False)
    _out: dict = field(init=False, repr=False)

    def __post_init__(self):
        self._in = {v: {t.name: t for t in ts} for v, ts in self.inputs.items()}
        self._out = {t.name: t for t in self.output}
        for t in self._out:
            if t not in LABELS:
                raise ValueError(f"output term {t!r} must be one of {LABELS}")
        for r in self.rules:
            if r.then not in self._out:
                raise ValueError(f"rule output {r.then!r} unknown")
            for var, term in r.if_.items():
                if var not in self._in or term not in self._in[var]:
                    raise ValueError(f"rule term {var}={term} unknown")

    def evaluate(self, values: Mapping[str, float]) -> Decision:
        y = torch.linspace(0.0, 1.0, self.resolution, dtype=torch.float64)
        agg = torch.zeros_like(y)
        for r in self.rules:
            w = min(float(self._in[v][t](torch.tensor(float(values[v])))) for v, t in r.if_.items())
            agg = torch.maximum(agg, torch.clamp(self._out[r.then](y), max=w))
        if float(agg.sum()) == 0.0:
            return Decision("continue", 0.0)  # no rule fired: nothing to act on
        cy = float((agg * y).sum() / agg.sum())
        best = max(self._out.values(), key=lambda t: float(t(torch.tensor(cy))))
        return Decision(best.name, float(best(torch.tensor(cy))))


def decide(state: FuzzyState, engine: MamdaniEngine | None = None,
           expected: torch.Tensor | None = None, defuzz: Defuzz | None = None) -> Decision:
    if engine is None:
        from .rules_default import default_engine
        engine = default_engine()
    f = features(probabilities(state), expected, defuzz)
    agg = {k: float(v.to(torch.float64).abs().max()) for k, v in f.items()}
    return engine.evaluate(agg)
