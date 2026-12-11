"""Reports: precision after autoscaling, pair comparison, ranking, variants."""
from __future__ import annotations

import numpy as np

from .ising import to_ising
from .noise import NoiseModel

_QS = (0.0, 0.5, 0.9, 1.0)


def _quantiles(x: np.ndarray) -> dict:
    if x.size == 0:
        return {f"{q:g}": 0.0 for q in _QS}
    return {f"{q:g}": float(np.quantile(x, q)) for q in _QS}


def precision_report(bqm, noise: NoiseModel = NoiseModel(), objective=None) -> dict:
    a = to_ising(bqm, noise)
    out = {
        "n_vars": len(a.variables),
        "n_couplers": int(a.vals.size),
        "scale": a.scale,
        "h_abs_quantiles": _quantiles(np.abs(a.h)),
        "J_abs_quantiles": _quantiles(np.abs(a.vals)),
        "assumptions": noise.as_dict(),
    }
    if objective is not None:
        o = to_ising(objective, noise, scale=a.scale)
        oh = np.abs(o.h[o.h != 0])
        oj = np.abs(o.vals)
        out["objective"] = {
            "h_abs_quantiles": _quantiles(oh),
            "J_abs_quantiles": _quantiles(oj),
            "share_h_below_sigma": float((oh < noise.sigma_h).mean()) if oh.size else 0.0,
            "share_J_below_sigma": float((oj < noise.sigma_J).mean()) if oj.size else 0.0,
        }
    return out


def from_cqm(cqm, lagrange: float):
    """(bqm, objective_bqm) for a CQM; auxiliary variables added by the
    conversion must be present in solutions."""
    import dimod
    bad = [v for v in cqm.variables if cqm.vartype(v) is not dimod.BINARY]
    if bad:
        raise ValueError(f"from_cqm supports BINARY variables only; non-binary: {bad[:10]}")
    bqm, _ = dimod.cqm_to_bqm(cqm, lagrange_multiplier=lagrange)
    obj = dimod.BinaryQuadraticModel(cqm.objective.linear, cqm.objective.quadratic,
                                     cqm.objective.offset, dimod.BINARY)
    return bqm, obj


def _pair_from_arrays(a, s, t, noise: NoiseModel) -> dict:
    import math

    from ..grid import LevelGrid
    from .fuzzy import flip_qofn, interval_qofn
    from .pairs import energy_parts

    if np.array_equal(s, t):
        raise ValueError("identical solutions")
    p = energy_parts(a, s, t, chi_needed=noise.chi > 0)
    dE0 = p["dE_h"] + p["dE_J"]
    m0 = abs(dE0)
    R = noise.gain_h * abs(p["dE_h"]) + noise.gain_J * abs(p["dE_J"]) + noise.chi * abs(p["dE_chi"])
    sigma = math.sqrt(noise.sigma_h ** 2 * p["sum_ds2"] + noise.sigma_J ** 2 * p["sum_dss2"])
    if sigma > 0:
        snr = m0 / sigma
    else:
        snr = math.inf if m0 > 0 else 0.0
    G = LevelGrid(noise.K)
    flip = flip_qofn(m0, R, sigma, G)
    lo, hi = flip.support()
    return {
        "dE0": dE0, "dE_h": p["dE_h"], "dE_J": p["dE_J"], "dE_chi": p["dE_chi"],
        "systematic_radius": R, "sigma_eff": sigma, "snr": snr,
        "margin_qofn": interval_qofn(m0, R, G).coords.tolist(),
        "p_flip": flip.coords.tolist(),
        "p_flip_core": float(flip.coords[noise.K - 1]),
        "p_flip_support": [float(lo), float(hi)],
        "better": "a" if dE0 < 0 else ("b" if dE0 > 0 else "tie"),
    }


def compare_pair(bqm, sol_a, sol_b, noise: NoiseModel = NoiseModel()) -> dict:
    """Robustness of the order of two solutions under control errors.

    p_flip: qOFN (coordinates) of the probability that the hardware reverses
    the nominal order; core = nominal systematic parameters, support = worst
    systematic case within the gain/chi bounds."""
    from .ising import spins
    a = to_ising(bqm, noise)
    return _pair_from_arrays(a, spins(a, sol_a, bqm.vartype), spins(a, sol_b, bqm.vartype), noise)


def ranking_report(bqm, solutions, noise: NoiseModel = NoiseModel(), threshold: float = 0.05) -> dict:
    """Nominal ranking of named solutions and robustness of each adjacent pair."""
    import math

    from .ising import spins
    a = to_ising(bqm, noise)
    vecs, duplicates = {}, {}
    for name, sol in solutions.items():
        s = spins(a, sol, bqm.vartype)
        same = next((k for k, v in vecs.items() if np.array_equal(v, s)), None)
        if same is not None:
            duplicates.setdefault(same, []).append(name)
        else:
            vecs[name] = s
    energies = {k: float(a.h @ s + a.vals @ (s[a.rows] * s[a.cols])) for k, s in vecs.items()}
    order = sorted(vecs, key=lambda k: energies[k])
    adjacent = []
    for x, y in zip(order, order[1:]):
        p = _pair_from_arrays(a, vecs[x], vecs[y], noise)
        p.update(a=x, b=y)
        adjacent.append(p)
    return {
        "order": order,
        "energies": energies,
        "duplicates": duplicates,
        "adjacent": adjacent,
        "undecidable": sum(p["p_flip_core"] > threshold for p in adjacent),
        "threshold": threshold,
        "min_snr": min((p["snr"] for p in adjacent), default=math.inf),
        "scale": a.scale,
    }


def compare_variants(variants, solutions, noise: NoiseModel = NoiseModel(), objectives=None) -> list[dict]:
    """One row per formulation variant; each in its own hardware units."""
    rows = []
    for name, bqm in variants.items():
        r = ranking_report(bqm, solutions, noise)
        row = {
            "name": name,
            "scale": r["scale"],
            "min_snr": r["min_snr"],
            "max_p_flip_core": max((p["p_flip_core"] for p in r["adjacent"]), default=0.0),
            "undecidable": r["undecidable"],
            "n_pairs": len(r["adjacent"]),
        }
        if objectives and name in objectives:
            pr = precision_report(bqm, noise, objective=objectives[name])
            row["objective_share_J_below_sigma"] = pr["objective"]["share_J_below_sigma"]
        rows.append(row)
    return rows
