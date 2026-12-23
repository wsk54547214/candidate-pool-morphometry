"""Exact weighted medians (half-weight averaging) and partial-lattice spatial references (R0, RU, RX, Rfull)."""
from __future__ import annotations
import numpy as np


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median matching frozen a3_reference_analysis.py.

    If cumulative weight lands strictly on 0.5 * total_weight, returns the
    arithmetic mean of the current and next ordered values (e.g., [1, 3] with
    equal weights returns 2.0, matching numpy.nanmedian).
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[ok], w[ok]
    if len(v) == 0:
        return float("nan")
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cw = np.cumsum(w)
    half = 0.5 * cw[-1]
    idx = int(np.searchsorted(cw, half, side="left"))
    if idx + 1 < len(v) and np.isclose(cw[idx], half, rtol=1e-15, atol=1e-15):
        return float(0.5 * (v[idx] + v[idx + 1]))
    return float(v[idx])


def build_reference_lattice(vals_x: np.ndarray, vals_u: np.ndarray,
                            vals_r0: np.ndarray, n_z: int) -> dict[str, float]:
    """Compute partial-lattice references R0 (Z), RU (U+Z), RX (X+Z), and Rfull (X+U+Z).

    Matches frozen pipeline conventions:
      - R0 uses np.nanmedian over valid R0 tiles.
      - Extended reference tile weight w_R = n_z / len(vals_r0) is computed from
        the total sampled R0 count BEFORE dropping missing/NaN values.
    """
    vx = np.asarray(vals_x, dtype=float)
    vu = np.asarray(vals_u, dtype=float)
    vr = np.asarray(vals_r0, dtype=float)
    n_r_total = len(vr)
    w_r = np.full(n_r_total, float(n_z) / max(n_r_total, 1), dtype=float)
    w_x = np.ones(len(vx), dtype=float)
    w_u = np.ones(len(vu), dtype=float)
    r0_val = float(np.nanmedian(vr)) if np.isfinite(vr).any() else float("nan")
    return {
        "R0": r0_val,
        "RU": weighted_median(np.concatenate([vu, vr]), np.concatenate([w_u, w_r])),
        "RX": weighted_median(np.concatenate([vx, vr]), np.concatenate([w_x, w_r])),
        "Rfull": weighted_median(np.concatenate([vx, vu, vr]), np.concatenate([w_x, w_u, w_r])),
    }
