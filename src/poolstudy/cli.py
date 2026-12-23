"""CLI entry points using importlib.resources (wheel-safe): demo, report, verify."""
from __future__ import annotations

import argparse
import importlib.resources as res
import json
from io import StringIO
import numpy as np
import pandas as pd

from .sampling import sample_random, sample_maximin, sample_quota_matched, mean_p90_nn_distance
from .endpoint import field_iqr_log_area, patient_mae, strategy_gap, interaction_j
from .reference import weighted_median, build_reference_lattice
from .decomposition import msd_decompose, gate_ladder_decompose


def _load_resource_text(filename: str) -> str:
    return res.files("poolstudy").joinpath("resources").joinpath(filename).read_text(encoding="utf-8")


def run_demo(seed: int = 42) -> dict[str, float]:
    """Full 4-arm paired crossover simulation (H/U x Random/Maximin) on strictly synthetic disjoint X/U/Z."""
    rng = np.random.default_rng(seed)
    n_x, n_u, n_r0, n_z = 40, 64, 160, 400
    # Disjoint synthetic coordinates and field-level IQR(ln area) values
    coords_x = rng.uniform(0.0, 500.0, size=(n_x, 2))
    coords_u = rng.uniform(0.0, 1000.0, size=(n_u, 2))
    coords_h = np.vstack([coords_x, rng.uniform(0.0, 1000.0, size=(n_u - n_x, 2))])

    vals_x = np.array([field_iqr_log_area(rng.lognormal(4.0, 0.48, size=30)) for _ in range(n_x)])
    vals_u = np.array([field_iqr_log_area(rng.lognormal(4.0, 0.35 + 0.14 * (c[0] < 500), size=30)) for c in coords_u])
    vals_h = np.concatenate([vals_x, np.array([field_iqr_log_area(rng.lognormal(4.0, 0.40, size=30)) for _ in range(n_u - n_x)])])
    vals_r0 = np.array([field_iqr_log_area(rng.lognormal(4.0, 0.40, size=30)) for _ in range(n_r0)])
    # Introduce one missing tile to verify nanmedian / total-count weighting
    vals_r0_miss = vals_r0.copy()
    vals_r0_miss[0] = np.nan

    ref_lat = build_reference_lattice(vals_x, vals_u, vals_r0_miss, n_z=n_z)
    r0 = ref_lat["R0"]

    budget, repeats = 16, 40
    # True patient-level MEDIAN across selected fields (matching manuscript estimand!)
    est_hr = np.array([np.nanmedian(vals_h[sample_random(len(vals_h), budget, rng)]) for _ in range(repeats)])
    est_hm = np.array([np.nanmedian(vals_h[sample_maximin(coords_h, budget, rng)]) for _ in range(repeats)])
    est_ur = np.array([np.nanmedian(vals_u[sample_random(len(vals_u), budget, rng)]) for _ in range(repeats)])
    est_um = np.array([np.nanmedian(vals_u[sample_maximin(coords_u, budget, rng)]) for _ in range(repeats)])

    d_hr, d_hm = patient_mae(est_hr, r0), patient_mae(est_hm, r0)
    d_ur, d_um = patient_mae(est_ur, r0), patient_mae(est_um, r0)
    g_h, g_u = strategy_gap(d_hm, d_hr), strategy_gap(d_um, d_ur)
    j_hu = interaction_j(g_h, g_u)

    msd = msd_decompose(est_hm, float(np.nanmedian(vals_h)), r0)
    m_sel = sample_maximin(coords_u, budget, rng)
    layer_u = (coords_u[:, 0] < 500).astype(int)
    qm_sel = sample_quota_matched(layer_u, m_sel, rng)
    d_mean, d_p90 = mean_p90_nn_distance(coords_u, coords_u[m_sel])

    return {
        "R0": r0, "RU": ref_lat["RU"], "RX": ref_lat["RX"], "Rfull": ref_lat["Rfull"],
        "D_H_random": d_hr, "D_H_maximin": d_hm,
        "D_U_random": d_ur, "D_U_maximin": d_um,
        "g_H": g_h, "g_U": g_u, "J_HU_demo": j_hu,
        "maximin_mean_nn": d_mean, "maximin_p90_nn": d_p90,
        "msd_closure_err": msd["closure_err"],
        "matched_quota_ok": float((layer_u[qm_sel] == 1).sum() == (layer_u[m_sel] == 1).sum()),
    }


def run_report() -> pd.DataFrame:
    return pd.read_csv(StringIO(_load_resource_text("summary_estimates.csv")))


def run_verify(df_override: pd.DataFrame | None = None) -> dict[str, bool]:
    g = json.loads(_load_resource_text("golden_results.json"))
    df_raw = df_override.copy() if df_override is not None else run_report()
    exp_rows = g["aggregate_rows"]
    checks: dict[str, bool] = {
        "no_duplicate_keys": bool(df_raw["key"].is_unique),
        "exact_key_set": bool(set(df_raw["key"]) == set(exp_rows.keys()) and len(df_raw) == len(exp_rows)),
        "no_null_core_fields": bool(df_raw[["population", "n", "weighting", "reference", "contrast", "unit", "estimate", "ci_lo", "ci_hi", "p_raw"]].notna().all().all()),
    }
    if not checks["no_duplicate_keys"]:
        return checks
    df = df_raw.set_index("key")

    # Field-by-field regression check on ALL 7 rows (metadata + numeric + exact p_holm nullness)
    for key, exp in exp_rows.items():
        if key not in df.index:
            checks[f"row_{key}_exact"] = False
            continue
        row = df.loc[key]
        meta_ok = (
            str(row["population"]) == str(exp["population"])
            and int(row["n"]) == int(exp["n"])
            and str(row["weighting"]) == str(exp["weighting"])
            and str(row["reference"]) == str(exp["reference"])
            and str(row["contrast"]) == str(exp["contrast"])
            and str(row["unit"]) == str(exp["unit"])
        )
        num_ok = (
            abs(float(row["estimate"]) - exp["estimate"]) < 1e-10
            and abs(float(row["ci_lo"]) - exp["ci_lo"]) < 1e-10
            and abs(float(row["ci_hi"]) - exp["ci_hi"]) < 1e-10
            and abs(float(row["p_raw"]) - exp["p_raw"]) < 1e-9
        )
        if exp.get("p_holm") is None:
            holm_ok = bool(pd.isna(row["p_holm"]))
        else:
            holm_ok = (not pd.isna(row["p_holm"])) and abs(float(row["p_holm"]) - exp["p_holm"]) < 1e-9
        checks[f"row_{key}_exact"] = bool(meta_ok and num_ok and holm_ok)

    # 2. Algorithm-level checks (weighted median tie rule, MSD closure, gate ladder closure)
    checks["weighted_median_even_tie_exact"] = (weighted_median([1.0, 3.0], [1.0, 1.0]) == 2.0)
    gl = gate_ladder_decompose(-0.00499, -0.00146, -0.00160, -0.00065)
    checks["gate_ladder_closure"] = bool(gl["closure_err"] < g["gate_ladder_closure_tol"])
    demo = run_demo()
    checks["demo_4arm_msd_closure"] = bool(demo["msd_closure_err"] < g["msd_decomposition_closure_tol"])
    for name in EXPECTED:
        checks[name]=not extension(name).empty
    v=example()
    checks["reference_identity"]=abs(v["net"]-v["capacity"]-v["selection"]-v["reference_shift"])<1e-12
    return checks


from .automated_selection import example
import hashlib
EXPECTED = {'S13A': 'a89ce8add7452b082c99f1343db287e57f946bb178338ee6d7a2078d8467c174', 'S13B': '4feceb1e861df378be77512603d33557ffab9d6970d08cd880429bc1bd7cf1d4', 'S13C': '3784c7bea9456a2861bfcdcd9d42c4a83d719f52bc140873bff4be42901281d2', 'S13D': 'fafcea4bf69822ef910046083419859b25a4700c472baad63870b74a2b8cc965', 'S13E': '6af240658759f4c465ae9f726968049aed5f6d31612e643ee44010fa5caeb5fd', 'S13E_draws': '95f960c96f8401ad25e7a6cbfcbd9a7ef503022a2e7897e250f6e3c81d48731b', 'S13F': 'ba5542d9fffcbe0b5e8c7904b1caae9ddcc80ad37f39ba861c160e20568c1f9a', 'S13G': 'e9939412c3eeee835c6659819bbfc1a82997c26d187e1033bddcfef4cad3698d'}
def extension(name):
    if name not in EXPECTED: raise ValueError("Unknown supplement")
    txt=_load_resource_text(name+".csv").replace("\r\n","\n")
    if hashlib.sha256(txt.encode()).hexdigest()!=EXPECTED[name]: raise ValueError("Invalid aggregate")
    return pd.read_csv(StringIO(txt))

def main() -> None:
    parser = argparse.ArgumentParser(description="candidate-pool-morphometry CLI (v1.0.0)")
    parser.add_argument("mode", choices=["demo", "report", "verify", "restricted", "tables"])
    parser.add_argument("table", nargs="?", default="S13D")
    args = parser.parse_args()
    if args.mode == "demo":
        print(json.dumps(run_demo(), indent=2))
    elif args.mode=="restricted": print(json.dumps(example(),indent=2))
    elif args.mode=="tables": print(extension(args.table).to_csv(index=False))
    elif args.mode == "report":
        print(run_report().to_string(index=False))
    else:
        res = run_verify()
        print(json.dumps(res, indent=2))
        if not all(res.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
