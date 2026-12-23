"""Source-standardized patient-paired bootstrap (general + frozen-stream modes) and Holm step-down."""
from __future__ import annotations
import numpy as np


def source_standardized_bootstrap(values: np.ndarray, strata: np.ndarray,
                                  weights: dict[str, float], n_boot: int = 20000,
                                  seed: int = 20261217) -> dict[str, float]:
    """General stratified patient-paired bootstrap (95% percentile CI, centered two-sided P)."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(strata)
    keys = sorted(weights.keys())
    idx_map = {k: np.flatnonzero(s == k) for k in keys}
    w_arr = np.array([weights[k] for k in keys], dtype=float)
    w_arr = w_arr / w_arr.sum()

    est = float(sum(w * v[idx_map[k]].mean() for w, k in zip(w_arr, keys)))
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_boot, dtype=float)
    for w, k in zip(w_arr, keys):
        arr = v[idx_map[k]]
        n = len(arr)
        draws = rng.integers(0, n, size=(n_boot, n))
        boot += w * arr[draws].mean(axis=1)

    lo, hi = np.quantile(boot, [0.025, 0.975])
    p_cent = float((1 + np.sum(np.abs(boot - est) >= abs(est))) / (n_boot + 1))
    return {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi), "p_centered": p_cent}


def frozen_confirmation_bootstrap(values_by_budget: dict[int, np.ndarray], strata: np.ndarray,
                                  std_weights: dict[str, float],
                                  strata_order: tuple[str, ...] = ("existing_R1", "new_expanded_pool", "TCGA-STAD"),
                                  budgets: tuple[int, ...] = (16, 32, 64),
                                  n_boot: int = 20000,
                                  seed: int = 20261217) -> dict[int, dict[str, float]]:
    """Exact reproduction mode matching the frozen confirmation RNG stream.

    Iterates through budgets (16, 32, 64), advancing the shared RNG stream
    for both equal-weight and source-standardized draws in original order.
    """
    s = np.asarray(strata)
    idx_map = {k: np.flatnonzero(s == k) for k in strata_order}
    w_arr = np.array([std_weights[k] for k in strata_order], dtype=float)
    w_arr = w_arr / w_arr.sum()
    n_total = len(s)

    rng = np.random.default_rng(seed)
    results: dict[int, dict[str, float]] = {}
    for b in budgets:
        v = np.asarray(values_by_budget[b], dtype=float)
        est = float(sum(w * v[idx_map[k]].mean() for w, k in zip(w_arr, strata_order)))
        boot_std = np.zeros(n_boot, dtype=float)
        # Note: exact sample-index sequence matches per-stratum rng.integers
        for w, k in zip(w_arr, strata_order):
            arr = v[idx_map[k]]
            n = len(arr)
            draws = rng.integers(0, n, size=(n_boot, n))
            boot_std += w * arr[draws].mean(axis=1)
        lo, hi = np.quantile(boot_std, [0.025, 0.975])
        p_cent = float((1 + np.sum(np.abs(boot_std - est) >= abs(est))) / (n_boot + 1))
        results[b] = {"estimate": est, "ci_lo": float(lo), "ci_hi": float(hi), "p_centered": p_cent}
        # Match original confirmation script RNG consumption: equal-weight bootstrap draw per budget
        rng.integers(n_total, size=(n_boot, n_total))
    return results


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down multiplicity adjustment preserving input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj_sorted[rank] = min(1.0, running)
    out = np.empty(m, dtype=float)
    out[order] = adj_sorted
    return out
