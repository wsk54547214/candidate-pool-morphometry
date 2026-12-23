"""Unit tests for candidate-pool-morphometry v1.0.0 core functions."""
from __future__ import annotations

import numpy as np
from poolstudy import (
    rgb_blue_excess_metrics, passes_structural_qc,
    make_controlled_quota_pool, make_actual_gate_pools,
    sample_maximin, sample_quota_matched, mean_p90_nn_distance,
    field_iqr_log_area, weighted_median, build_reference_lattice,
    source_standardized_bootstrap, frozen_confirmation_bootstrap, holm_adjust,
    msd_decompose, gate_ladder_decompose,
)
from poolstudy.cli import run_demo, run_verify


def test_scale_invariance_iqr_log_area():
    areas = np.array([15.0, 22.0, 35.0, 48.0, 72.0, 110.0])
    assert abs(field_iqr_log_area(areas) - field_iqr_log_area(areas * 2.37)) < 1e-12


def test_blue_excess_proxy_formula():
    img = np.full((16, 16, 3), [100, 100, 180], dtype=np.uint8)
    m = rgb_blue_excess_metrics(img)
    assert abs(m["blue_excess_proxy"] - (180 - 100) / 255.0) < 1e-6
    assert passes_structural_qc(m)


def test_weighted_median_half_weight_averaging_and_missing():
    # Exact tie at 50% cumulative weight must average adjacent ordered values!
    assert weighted_median([1.0, 3.0], [1.0, 1.0]) == 2.0
    assert weighted_median([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]) == 2.5
    assert weighted_median([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 10.0, 1.0]) == 3.0
    vr = np.array([1.0, 2.0, 3.0, np.nan])
    lat = build_reference_lattice(np.array([1.0, 2.0]), np.array([2.0, 3.0]), vr, n_z=100)
    assert lat["R0"] == 2.0  # nanmedian
    assert set(lat.keys()) == {"R0", "RU", "RX", "Rfull"}


def test_controlled_and_gate_pools():
    rng = np.random.default_rng(7)
    layer = np.array([0] * 10 + [1] * 10)
    p = make_controlled_quota_pool(layer, high_count=7, capacity=10, rng=rng)
    assert len(p) == 10 and int(layer[p].sum()) == 7
    a, c = make_actual_gate_pools(np.ones(20, dtype=bool), np.linspace(0.0, 0.04, 20), 0.02, rng)
    assert len(a) == len(c) == 10


def test_maximin_and_quota_matched():
    rng = np.random.default_rng(9)
    coords = rng.uniform(0, 100, size=(30, 2))
    layer = (rng.random(30) > 0.5).astype(int)
    sel_m = sample_maximin(coords, 8, rng)
    sel_q = sample_quota_matched(layer, sel_m, rng)
    assert len(np.unique(sel_m)) == 8
    assert int(layer[sel_m].sum()) == int(layer[sel_q].sum())
    d_mean, d_p90 = mean_p90_nn_distance(coords, coords[sel_m])
    assert d_p90 >= d_mean >= 0.0


def test_msd_and_gate_ladder_closure():
    d = msd_decompose(np.array([0.04, 0.06, 0.05]), y_pool=0.045, ref=0.03)
    assert d["closure_err"] < 1e-12
    g = gate_ladder_decompose(-0.00499, -0.00146, -0.00160, -0.00065)
    assert g["closure_err"] < 1e-12


def test_bootstrap_general_and_frozen_mode_and_holm():
    vals = np.array([-0.01, -0.02, -0.005, -0.015, -0.008, -0.012])
    strata = np.array(["existing_R1", "existing_R1", "new_expanded_pool", "new_expanded_pool", "TCGA-STAD", "TCGA-STAD"])
    w = {"existing_R1": 1/3, "new_expanded_pool": 1/3, "TCGA-STAD": 1/3}
    res = source_standardized_bootstrap(vals, strata, w, n_boot=1000, seed=1)
    assert res["ci_lo"] <= res["estimate"] <= res["ci_hi"]
    fres = frozen_confirmation_bootstrap({16: vals, 32: vals, 64: vals}, strata, w, n_boot=1000, seed=1)
    assert set(fres.keys()) == {16, 32, 64}
    assert np.allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_config_yaml_keys_work_with_frozen_bootstrap():
    from pathlib import Path
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "primary.yaml").read_text(encoding="utf-8"))
    vals = np.array([-0.01, -0.02, -0.005, -0.015, -0.008, -0.012])
    strata = np.array(["existing_R1", "existing_R1", "new_expanded_pool", "new_expanded_pool", "TCGA-STAD", "TCGA-STAD"])
    res = frozen_confirmation_bootstrap({16: vals, 32: vals, 64: vals}, strata, cfg["source_weights_std"], n_boot=500, seed=1)
    assert set(res.keys()) == {16, 32, 64}


def test_demo_4arm_and_verify_all_7_rows():
    out = run_demo()
    assert "J_HU_demo" in out and out["msd_closure_err"] < 1e-12 and out["matched_quota_ok"] == 1.0
    checks = run_verify()
    assert all(checks.values()), f"Golden checks failed: {checks}"


def test_verify_catches_all_7_fault_injections():
    import pandas as pd
    from poolstudy.cli import run_report
    base = run_report()

    # 1. Wrong n
    d = base.copy(); d.loc[0, "n"] = 999
    assert not all(run_verify(d).values())
    # 2. Wrong weighting
    d = base.copy(); d.loc[0, "weighting"] = "equal_weight"
    assert not all(run_verify(d).values())
    # 3. Wrong reference
    d = base.copy(); d.loc[0, "reference"] = "Rfull"
    assert not all(run_verify(d).values())
    # 4. Wrong unit
    d = base.copy(); d.loc[0, "unit"] = "wrong_unit"
    assert not all(run_verify(d).values())
    # 5. Unexpected non-null p_holm
    d = base.copy(); d.loc[0, "p_holm"] = 0.01
    assert not all(run_verify(d).values())
    # 6. Extra unknown row
    d = pd.concat([base, base.iloc[[0]].assign(key="unknown_extra")], ignore_index=True)
    assert not all(run_verify(d).values())
    # 7. Duplicate key (must return False cleanly, NO TypeError)
    d = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    res_dup = run_verify(d)
    assert res_dup["no_duplicate_keys"] is False
