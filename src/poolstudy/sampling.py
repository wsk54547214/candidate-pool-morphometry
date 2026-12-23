"""Spatial sampling strategies (Random, Maximin, Quota-matched Random) and coverage distances."""
from __future__ import annotations
import math
import numpy as np


def serpentine_order(x: np.ndarray, y: np.ndarray, patch_id: np.ndarray | None = None,
                     n_bands: int = 8) -> np.ndarray:
    """Order candidate fields across n_bands equal-width y-bands with alternating x-direction."""
    n = len(x)
    if patch_id is None:
        pid = np.arange(n).astype(str)
    else:
        pid = np.asarray(patch_id).astype(str)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
    if y_max <= y_min:
        return np.lexsort((pid, y_arr, x_arr))
    edges = np.linspace(y_min, y_max, n_bands + 1)
    band = np.searchsorted(edges[1:-1], y_arr, side="right")
    parts = []
    for b in range(n_bands):
        idx = np.flatnonzero(band == b)
        if len(idx) == 0:
            continue
        loc = (
            np.lexsort((pid[idx], y_arr[idx], x_arr[idx]))
            if (b % 2 == 0)
            else np.lexsort((pid[idx], y_arr[idx], -x_arr[idx]))
        )
        parts.append(idx[loc])
    return np.concatenate(parts)


def exact_circular_systematic(order: np.ndarray, budget: int) -> tuple[np.ndarray, float]:
    """Exhaustive exact equal-inclusion-probability circular systematic sampling.

    For pool size N >= budget B, let g = gcd(N, B) and K = N / g.
    Enumerating m = 0, ..., K - 1 via i_k(m) = floor((m*g + k*N) / B) mod N guarantees
    exact inclusion probability B / N for every candidate field and B unique fields per draw.
    """
    n = len(order)
    if budget <= 0 or budget > n:
        raise ValueError(f"budget={budget} must satisfy 1 <= budget <= N={n}")
    g = math.gcd(n, budget)
    k_starts = n // g
    k_idx = np.arange(budget, dtype=np.int64)
    m_arr = np.arange(k_starts, dtype=np.int64)[:, None]
    pos = ((m_arr * g + k_idx[None, :] * n) // budget) % n
    counts = np.bincount(pos.ravel(), minlength=n)
    expected = (budget * k_starts) / float(n)
    max_inc_err = float(np.max(np.abs(counts - expected) / float(k_starts)))
    return order[pos], max_inc_err


def sample_random(n_pool: int, budget: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(n_pool, size=budget, replace=False)


def sample_maximin(coords: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point Euclidean selection starting from a random candidate field."""
    n = len(coords)
    chosen = np.empty(budget, dtype=int)
    chosen[0] = int(rng.integers(0, n))
    d2 = np.sum((coords - coords[chosen[0]]) ** 2, axis=1)
    d2[chosen[0]] = -1.0
    for k in range(1, budget):
        nxt = int(np.argmax(d2))
        chosen[k] = nxt
        nd2 = np.sum((coords - coords[nxt]) ** 2, axis=1)
        d2 = np.minimum(d2, nd2)
        d2[nxt] = -1.0
    return chosen


def sample_quota_matched(layer: np.ndarray, target_sel: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """Draw a random subset matching target_sel's exact high/low proxy counts."""
    budget = len(target_sel)
    n_hi = int((layer[target_sel] == 1).sum())
    n_lo = budget - n_hi
    hi = np.flatnonzero(layer == 1)
    lo = np.flatnonzero(layer == 0)
    return np.concatenate([
        rng.choice(hi, size=n_hi, replace=False),
        rng.choice(lo, size=n_lo, replace=False),
    ])


def mean_p90_nn_distance(all_coords: np.ndarray, sel_coords: np.ndarray) -> tuple[float, float]:
    """Mean and 90th-percentile nearest-neighbor Euclidean distance from candidate grid to selected points."""
    d2 = np.sum((all_coords[:, None, :] - sel_coords[None, :, :]) ** 2, axis=2)
    nn = np.sqrt(d2.min(axis=1))
    return float(nn.mean()), float(np.quantile(nn, 0.90))
