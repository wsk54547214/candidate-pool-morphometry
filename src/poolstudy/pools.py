"""Controlled proxy-quota pool construction (Q0/Q3) and implemented gate pools (S -> A / C)."""
from __future__ import annotations
import numpy as np


def make_controlled_quota_pool(layer: np.ndarray, high_count: int, capacity: int,
                               rng: np.random.Generator) -> np.ndarray:
    """Sample an equal-capacity pool matching exact high/low proxy stratum counts."""
    hi = np.flatnonzero(layer == 1)
    lo = np.flatnonzero(layer == 0)
    low_count = capacity - high_count
    if len(hi) < high_count or len(lo) < low_count:
        raise ValueError("Insufficient stratum capacity for requested quota.")
    sel_hi = rng.choice(hi, size=high_count, replace=False)
    sel_lo = rng.choice(lo, size=low_count, replace=False)
    return np.concatenate([sel_hi, sel_lo])


def make_actual_gate_pools(s_mask: np.ndarray, proxy_vals: np.ndarray,
                           proxy_min: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return gated pool A = S ∩ {proxy >= proxy_min} and equal-capacity control C drawn from S."""
    s_idx = np.flatnonzero(s_mask)
    a_idx = np.flatnonzero(s_mask & (proxy_vals >= proxy_min))
    k = len(a_idx)
    c_idx = rng.choice(s_idx, size=k, replace=False) if k > 0 else np.array([], dtype=int)
    return a_idx, c_idx
