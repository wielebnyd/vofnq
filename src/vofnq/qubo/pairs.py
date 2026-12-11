"""Energy difference of two solutions split into parts linear in the error
parameters (all in hardware units)."""
from __future__ import annotations

import numpy as np

from .ising import IsingArrays

MAX_DENSE_CHI = 5000


def energy_parts(a: IsingArrays, s: np.ndarray, t: np.ndarray, chi_needed: bool) -> dict:
    ds = s - t
    dss = s[a.rows] * s[a.cols] - t[a.rows] * t[a.cols]
    out = {
        "dE_h": float(a.h @ ds),
        "dE_J": float(a.vals @ dss),
        "sum_ds2": float(ds @ ds),
        "sum_dss2": float(dss @ dss),
        "dE_chi": 0.0,
    }
    if chi_needed:
        n = len(a.variables)
        if n > MAX_DENSE_CHI:
            raise ValueError(f"chi > 0 needs a dense {n}x{n} matrix; limit is {MAX_DENSE_CHI} variables")
        Jd = np.zeros((n, n))
        Jd[a.rows, a.cols] = a.vals
        Jd += Jd.T
        dJ = Jd @ Jd
        np.fill_diagonal(dJ, 0.0)
        dh = Jd @ a.h  # D-Wave background susceptibility: h + chi*J*h, J + chi*J^2
        out["dE_chi"] = float(dh @ ds + 0.5 * (s @ dJ @ s - t @ dJ @ t))
    return out
