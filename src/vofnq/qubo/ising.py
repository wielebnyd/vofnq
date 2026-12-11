"""Ising form of a dimod model in hardware units, and solution handling."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .noise import NoiseModel


@dataclass
class IsingArrays:
    variables: list
    index: dict
    h: np.ndarray       # scaled linear biases, order of ``variables``
    rows: np.ndarray    # coupler endpoints, rows < cols, nonzero only
    cols: np.ndarray
    vals: np.ndarray    # scaled couplings
    scale: float        # divisor applied (hardware autoscale)


def hardware_scale(h: np.ndarray, j: np.ndarray, noise: NoiseModel) -> float:
    h_max = min(abs(noise.h_range[0]), abs(noise.h_range[1]))
    j_max = min(abs(noise.j_range[0]), abs(noise.j_range[1]))
    return max(np.abs(h).max(initial=0.0) / h_max, np.abs(j).max(initial=0.0) / j_max)


def to_ising(bqm, noise: NoiseModel, scale: float | None = None) -> IsingArrays:
    """Ising arrays of ``bqm`` divided by the hardware autoscale factor
    (or by ``scale`` when given, e.g. the full model's scale for an objective)."""
    sb = bqm.spin
    variables = list(sb.variables)
    index = {v: i for i, v in enumerate(variables)}
    h, (r, c, q), _ = sb.to_numpy_vectors(variable_order=variables)
    h = np.asarray(h, dtype=np.float64)
    r, c, q = np.asarray(r), np.asarray(c), np.asarray(q, dtype=np.float64)
    keep = q != 0
    r, c, q = r[keep], c[keep], q[keep]
    rows, cols = np.minimum(r, c), np.maximum(r, c)
    if scale is None:
        scale = hardware_scale(h, q, noise)
        if scale == 0.0:
            raise ValueError("empty model: all coefficients are zero")
    return IsingArrays(variables, index, h / scale, rows.astype(np.int64),
                       cols.astype(np.int64), q / scale, float(scale))


def spins(arrays: IsingArrays, solution, vartype) -> np.ndarray:
    """Spin vector (+-1) in the order of ``arrays.variables``.

    ``solution``: mapping variable -> value (0/1 for BINARY, -1/+1 for SPIN), or a
    sequence of the variables equal to 1 (BINARY)."""
    vt = str(getattr(vartype, "name", vartype)).upper()
    n = len(arrays.variables)
    if isinstance(solution, Mapping):
        unknown = [v for v in solution if v not in arrays.index]
        if unknown:
            raise ValueError(f"unknown variables in solution: {unknown[:10]}")
        missing = [v for v in arrays.variables if v not in solution]
        if missing:
            raise ValueError(f"missing variables in solution: {missing[:10]} ({len(missing)} total)")
        vals = np.array([solution[v] for v in arrays.variables], dtype=np.float64)
        if vt == "BINARY":
            if not np.isin(vals, (0, 1)).all():
                raise ValueError("BINARY solution values must be 0 or 1")
            return 2 * vals - 1
        if not np.isin(vals, (-1, 1)).all():
            raise ValueError("SPIN solution values must be -1 or +1")
        return vals
    if isinstance(solution, (Sequence, set, frozenset)) and not isinstance(solution, str):
        if vt != "BINARY":
            raise ValueError("a list of ones is only valid for BINARY models")
        items = list(solution)
        unknown = [v for v in items if v not in arrays.index]
        if unknown:
            raise ValueError(f"unknown variables in solution: {unknown[:10]}")
        if len(set(items)) != len(items):
            raise ValueError("repeated variables in a list-of-ones solution "
                             "(a 0/1 vector? pass a mapping variable -> value instead)")
        if len(items) == n and n > 1 and set(items) <= {0, 1}:
            raise ValueError("ambiguous solution: looks like a 0/1 vector; pass a mapping variable -> value")
        s = -np.ones(n)
        s[[arrays.index[v] for v in solution]] = 1
        return s
    raise ValueError("solution must be a mapping or a sequence of variables equal to 1")
