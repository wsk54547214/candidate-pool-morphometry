"""Exact two-stage squared-error MSD identity and four-step gate ladder algebraic closure."""
from __future__ import annotations
import numpy as np


def msd_decompose(draws: np.ndarray, y_pool: float, ref: float) -> dict[str, float]:
    """Decompose MSD = A^2 + 2*A*mu_B + mu_B^2 + Var(B) with exact algebraic closure."""
    a = float(y_pool - ref)
    b = np.asarray(draws, dtype=float) - float(y_pool)
    mu_b = float(np.mean(b))
    var_b = float(np.var(b, ddof=0))
    msd = float(np.mean((np.asarray(draws, dtype=float) - float(ref)) ** 2))
    cross = 2.0 * a * mu_b
    net_sys = cross + mu_b ** 2
    return {
        "A2": a ** 2,
        "cross_2AmuB": cross,
        "mu_B2": mu_b ** 2,
        "net_systematic": net_sys,
        "Var_B": var_b,
        "MSD": msd,
        "closure_err": abs((a ** 2 + net_sys + var_b) - msd),
    }


def gate_ladder_decompose(j_q: float, t_u256: float, t_uk: float, t_sk: float) -> dict[str, float]:
    """Fixed-order decomposition from controlled J_Q to implemented gate J_F (= T_SK).

    Note: ``delta_U256`` combines Steps 1 (Q0 -> U_rand256) and 2 (Q3 -> U_top256);
    Step 3 shifts pool capacity 256 -> K, and Step 4 applies U512 -> S structural QC.
    """
    s1_and_s2 = t_u256 - j_q   # combined shift to U_rand256 / U_top256
    s3 = t_uk - t_u256         # pool size 256 -> K
    s4 = t_sk - t_uk           # U512 -> S structural prefilter
    total = t_sk - j_q
    return {
        "delta_U256": float(s1_and_s2),
        "step3_256_to_K": float(s3),
        "step4_U_to_S": float(s4),
        "total_JF_minus_JQ": float(total),
        "closure_err": abs((s1_and_s2 + s3 + s4) - total),
    }
