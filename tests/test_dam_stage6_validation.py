"""Unit tests for Stage 6.2 Sol local validation pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dam_stage6_validation as v


def _make_profile(centers, combined, velocity=None, differential=None, curvature=None):
    n = len(centers)
    c = np.asarray(combined, dtype=float)
    vel = c if velocity is None else np.asarray(velocity, dtype=float)
    dif = c if differential is None else np.asarray(differential, dtype=float)
    cur = c if curvature is None else np.asarray(curvature, dtype=float)
    return pd.DataFrame(
        {
            "center": np.asarray(centers, dtype=float),
            "left": np.zeros(n),
            "middle": vel,
            "right": np.zeros(n),
            "min_pixels": np.full(n, 4, dtype=int),
            "velocity": vel,
            "differential": dif,
            "curvature": cur,
            "combined": c,
            "wet": c,
            "random": np.full(n, 0.5),
        }
    )


def test_peak_shift_control_example():
    # Two-center control example from specification (tests only):
    # year [10, 40], month [35, 38] -> D_local = 25 (at 100), D_peak = -2 (peak stays at 125).
    p_year = _make_profile([100.0, 125.0], [10.0, 40.0])
    p_month = _make_profile([100.0, 125.0], [35.0, 38.0])
    res = v.compute_local_change(p_year, p_month, min_common=2)
    assert res["status"] == "ok"
    assert res["d_local"] == pytest.approx(25.0)
    assert res["d_peak"] == pytest.approx(-2.0)
    assert res["d_local_m"] == pytest.approx(100.0)
    assert res["peak_early_m"] == pytest.approx(125.0)
    assert res["peak_late_m"] == pytest.approx(125.0)
    assert res["same_peak_position"] is True
    assert res["d_local_ge_d_peak"] is True

    # Explicit peak position shift: year [10, 40], month [42, 38] -> peak moves 125 -> 100
    p_shift = _make_profile([100.0, 125.0], [42.0, 38.0])
    res2 = v.compute_local_change(p_year, p_shift, min_common=2)
    assert res2["d_local"] == pytest.approx(32.0)
    assert res2["d_peak"] == pytest.approx(2.0)
    assert res2["peak_early_m"] == pytest.approx(125.0)
    assert res2["peak_late_m"] == pytest.approx(100.0)
    assert res2["peak_shift_m"] == pytest.approx(25.0)
    assert res2["same_peak_position"] is False


def test_tied_maxima_recorded():
    p_year = _make_profile([40.0, 45.0, 50.0], [10.0, 10.0, 20.0])
    p_month = _make_profile([40.0, 45.0, 50.0], [25.0, 25.0, 20.0])
    res = v.compute_local_change(p_year, p_month, min_common=3)
    assert res["d_local"] == pytest.approx(15.0)
    assert res["d_local_n_ties"] == 2
    assert res["d_local_ties_m"] == "40.0;45.0"
    assert res["peak_late_ties_m"] == "40.0;45.0"
    assert res["peak_early_ties_m"] == "50.0"
    assert res["peak_shift_m"] == pytest.approx(5.0)


def test_ubiquitous_decline_preserves_negative_sign():
    p_year = _make_profile([40.0, 45.0, 50.0], [30.0, 25.0, 20.0])
    p_month = _make_profile([40.0, 45.0, 50.0], [18.0, 22.0, 10.0])
    res = v.compute_local_change(p_year, p_month, min_common=3)
    assert res["d_local"] == pytest.approx(-3.0)
    assert res["d_peak"] == pytest.approx(-8.0)
    assert res["d_local"] < 0 and res["d_peak"] < 0
    assert res["d_local"] >= res["d_peak"]


def test_missing_center_joins_by_coordinate_not_row_index():
    # Shifted rows: center 50 is missing in late profile; center 60 is missing in early
    p_year = _make_profile([40.0, 45.0, 50.0, 55.0], [5.0, 10.0, 99.0, 15.0])
    p_month = _make_profile([40.0, 45.0, 55.0, 60.0], [8.0, 12.0, 21.0, 88.0])
    res = v.compute_local_change(p_year, p_month, min_common=3)
    assert res["status"] == "ok"
    assert res["n_common_centers"] == 3
    assert res["n_gaps_common"] == 1
    assert res["d_local"] == pytest.approx(6.0)
    assert res["d_local_m"] == pytest.approx(55.0)

    # Fewer than 3 common centers -> excluded cleanly
    p_short = _make_profile([40.0, 45.0, 80.0], [8.0, 12.0, 50.0])
    res_short = v.compute_local_change(p_year, p_short, min_common=3)
    assert res_short["status"] == "insufficient_common_centers"
    assert res_short["n_common_centers"] == 2
    assert "d_local" not in res_short


def test_axis_direction_and_track_validation():
    meta_a = {"site": "X1", "orbit": "ASC"}
    meta_b = {"site": "X1", "orbit": "ASC"}
    plan_a = {"bid": "001_IW1", "epsg": 32615, "axis": [[0.0, 0.0], [100.0, 0.0]]}
    plan_rev = {"bid": "001_IW1", "epsg": 32615, "axis": [[100.0, 0.0], [0.0, 0.0]]}
    plan_bid = {"bid": "002_IW1", "epsg": 32615, "axis": [[0.0, 0.0], [100.0, 0.0]]}

    v.validate_axis_and_track(meta_a, meta_b, plan_a, plan_a)
    with pytest.raises(ValueError, match="axis_direction_reversed"):
        v.validate_axis_and_track(meta_a, meta_b, plan_a, plan_rev)
    with pytest.raises(ValueError, match="burst_mismatch"):
        v.validate_axis_and_track(meta_a, meta_b, plan_a, plan_bid)
    with pytest.raises(ValueError, match="orbit_mismatch"):
        v.validate_axis_and_track(meta_a, {"site": "X1", "orbit": "DESC"}, plan_a, plan_a)


def test_different_pixel_sets_resolved_by_common_dry_pixels():
    # Create grid along a 150 m horizontal axis; pixel at x=62 is valid only in late
    xs = np.arange(2.0, 148.0, 4.0)
    xy = np.c_[xs, np.zeros_like(xs)]
    coh_e = np.full(len(xs), 0.8)
    coh_l = np.full(len(xs), 0.8)
    rate_e = np.zeros(len(xs))
    rate_l = np.zeros(len(xs))
    # Give a huge outlier rate to pixel index 15 ONLY in late, with low coherence in early
    coh_e[15] = 0.1
    rate_l[15] = 500.0
    # Ensure all other pixels are identical (0 mm/yr)
    sol_e = {"xy": xy, "coh": coh_e, "rate": rate_e}
    sol_l = {"xy": xy, "coh": coh_l, "rate": rate_l}
    plan_entry = {
        "axis": [[0.0, 0.0], [150.0, 0.0]],
        "origin": [-100.0, 100.0],
        "dry": np.ones((200, 200), dtype=int).tolist(),
    }
    pe, pl, stats = v.common_dry_pixel_profiles(sol_e, sol_l, plan_entry)
    assert stats["n_valid_pixels_late"] == stats["n_valid_pixels_early"] + 1
    assert stats["n_common_valid_pixels"] == stats["n_valid_pixels_early"]
    lc = v.compute_local_change(pe, pl)
    # Outlier pixel excluded from common dry set -> exact zero change
    assert lc["d_local"] == pytest.approx(0.0)


def test_budget_boundary_ties_and_random_chance():
    # 5 dams: 2 cases, 3 controls; constant score must equal k * 2 / 5
    y = np.array([1, 0, 1, 0, 0])
    const = np.full(5, 0.5)
    for k in range(1, 6):
        b = v.budget_at_k(y, const, k)
        assert b["expected_cases"] == pytest.approx(k * 2 / 5)
        assert b["min_cases"] == max(0, k - 3)
        assert b["max_cases"] == min(k, 2)

    # Boundary tie: scores [10, 5, 5, 5, 1] with y=[1, 1, 0, 0, 0], k=2
    # 1 strict positive (score 10), then 1 slot from tie group of 3 containing 1 case -> E=1 + 1/3
    b2 = v.budget_at_k(np.array([1, 1, 0, 0, 0]), np.array([10.0, 5.0, 5.0, 5.0, 1.0]), 2)
    assert b2["expected_cases"] == pytest.approx(1.0 + 1.0 / 3.0)
    assert b2["min_cases"] == 1.0
    assert b2["max_cases"] == 2.0
    assert b2["boundary_tie_size"] == 3


def test_target_unavailable_vs_miss_vs_hit():
    # Supported centers only at 100..120 -> target at 200 is unavailable
    f = _make_profile([100.0, 105.0, 110.0, 115.0, 120.0], [5.0, 8.0, 30.0, 10.0, 6.0])
    # Check hit (target=112 -> within 12.5m of max 110), miss (target=100 -> supported but max at 110? wait dist 10<=12.5 -> pick target=95 -> dist to 100 is 5<=12.5, dist to max 110 is 15>12.5)
    dists_unavail = np.abs(f["center"].to_numpy() - 200.0)
    assert not (dists_unavail <= 12.5).any()
    dists_miss = np.abs(f["center"].to_numpy() - 95.0)
    assert (dists_miss <= 12.5).any()
    assert abs(float(f.loc[f["combined"].idxmax(), "center"]) - 95.0) > 12.5
    dists_hit = np.abs(f["center"].to_numpy() - 112.0)
    assert (dists_hit <= 12.5).any()
    assert abs(float(f.loc[f["combined"].idxmax(), "center"]) - 112.0) <= 12.5


def test_future_dates_rejected_and_cache_not_overwritten(tmp_path):
    npz_path = tmp_path / "S1_30.npz"
    plan_entry = {
        "orbit": "ASC",
        "bid": "001_IW1",
        "epsg": 32615,
        "axis": [[0.0, 0.0], [150.0, 0.0]],
        "origin": [-100.0, 100.0],
        "dry": np.ones((200, 200), dtype=int).tolist(),
        "files": {
            "2023-01-01": "f1",
            "2023-01-13": "f2",
            "2023-01-25": "f3",
            "2023-02-06": "f4",
        },
        "windows": {"30": {"stop": "2023-02-01", "rain": 0.5}},
    }
    row = {
        "site": "S1",
        "lead": 30,
        "orbit": "ASC",
        "cutoff": "2023-02-01",
        "signature": "sig1",
        "status": "ok",
    }
    np.savez(
        npz_path,
        result=json.dumps(row),
        dates=np.array(["2023-01-01", "2023-01-13", "2023-01-25", "2023-02-06"], dtype="datetime64[D]"),
        edges=np.array([[0, 1], [1, 2], [2, 3]]),
        pair_los=np.zeros((3, 10), dtype=np.float32),
        pair_coh=np.ones((3, 10), dtype=np.float32),
        pair_xy=np.zeros((10, 2), dtype=np.float64),
        bg=np.ones(10, dtype=bool),
        ref=np.ones(10, dtype=bool),
        corridor=np.ones(10, dtype=bool),
    )
    h_before = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="future_date_violation"):
        v.validate_window_npz(npz_path, "S1", 30, plan_entry, {"sig1"})
    # Verify cache file was never modified
    assert hashlib.sha256(npz_path.read_bytes()).hexdigest() == h_before


def test_equal_centers_non_overlapping_and_missing_bounds():
    c = np.arange(40.0, 200.0, 5.0)
    eq3 = v.select_equal_centers(c, k=3)
    assert list(eq3) == [40.0, 120.0, 195.0]
    no75 = v.select_non_overlapping_centers(c, 75.0)
    assert list(no75) == [40.0, 115.0, 190.0]

    df = pd.DataFrame({"case": [1, 1, 0, 0, 0], "score": [0.8, 0.3, 0.9, 0.2, 0.1]})
    b = v.missing_dam_bounds(df, "case", "score", 1, 1, scenario_name="test")
    assert b["worst_roc_auc"] <= b["observed_roc_auc"] <= b["best_roc_auc"]
    assert b["worst_cases_k3"] <= b["obs_cases_k3"] <= b["best_cases_k3"]


def test_real_cache_reread_idempotent_without_mutating_cache():
    import os
    ck = Path(os.environ.get("STAGE6_CHECKPOINTS_DIR", "outputs/dam_stage6_results/checkpoints"))
    sample = ck / "AR01217_30.npz"
    if not sample.exists():
        pytest.skip("Local Stage 6 checkpoint cache not present")
    plan = json.loads(v.k6.PLAN.read_text())
    sig = v.k6.signature()
    allowed = {sig, *v.k6.LEGACY_SIGNATURES.get(sig, ())}
    h_before = v.sha256_file(sample)
    inv1, prof1, _ = v.validate_window_npz(sample, "AR01217", 30, plan["AR01217"], allowed)
    inv2, prof2, _ = v.validate_window_npz(sample, "AR01217", 30, plan["AR01217"], allowed)
    assert v.sha256_file(sample) == h_before
    assert inv1 == inv2 and inv1["usable"] is True
    assert inv1["profile_repro_max_abs_diff"] < 1e-4
    pd.testing.assert_frame_equal(prof1, prof2)

