"""Scale-invariant nuclear morphometry endpoint, patient error D, gap g, and interaction J."""
from __future__ import annotations
import numpy as np


def field_iqr_log_area(nuclear_areas: np.ndarray) -> float:
    """Field-level IQR of natural-log nuclear area (scale-invariant to uniform area factor c)."""
    pos = np.asarray(nuclear_areas, dtype=float)
    pos = pos[pos > 0]
    if len(pos) == 0:
        return float("nan")
    la = np.log(pos)
    q25, q75 = np.quantile(la, [0.25, 0.75])
    return float(q75 - q25)


def patient_mae(draw_estimates: np.ndarray, ref_value: float) -> float:
    """Mean absolute error D = mean(|L - R|) across repeated draws."""
    return float(np.nanmean(np.abs(np.asarray(draw_estimates, dtype=float) - float(ref_value))))


def strategy_gap(d_maximin: float, d_random: float) -> float:
    return float(d_maximin - d_random)


def interaction_j(g_pool2: float, g_pool1: float) -> float:
    """Negative J indicates pool shift favors Maximin over Random."""
    return float(g_pool2 - g_pool1)
