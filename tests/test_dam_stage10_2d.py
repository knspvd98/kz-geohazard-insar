"""Unit tests for Stage 10 Pure 2D Area-Based Tailings Dam SBAS plan and worker."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import dam_stage10_2d_kaggle as s10  # noqa: E402

AOI_DIR = REPO / "aoi" / "transfer" / "stage10_tsf2d"
PLAN_GZ = AOI_DIR / "plan.json.gz"
LABELS_CSV = AOI_DIR / "labels.csv"
PROTOCOL_JSON = AOI_DIR / "protocol.json"

FORBIDDEN_KEYS = {
    "role",
    "label",
    "case",
    "case_site_id",
    "source_id",
    "name",
    "country",
    "continent",
    "mechanism",
    "mechanism_sub",
    "event_date",
    "prior_study",
    "non_breach_flag",
    "v2_tier",
    "qc_ov_status",
    "is_case",
}


def _collect_all_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


def test_plan_blind_causal_and_complete() -> None:
    assert PLAN_GZ.exists(), "Missing plan.json.gz"
    assert LABELS_CSV.exists(), "Missing labels.csv"
    assert PROTOCOL_JSON.exists(), "Missing protocol.json"

    plan_sha = hashlib.sha256(PLAN_GZ.read_bytes()).hexdigest()
    proto = json.loads(PROTOCOL_JSON.read_text())
    assert proto["plan_sha256"] == plan_sha
    assert proto["n_sites"] == 34

    plan = json.loads(gzip.decompress(PLAN_GZ.read_bytes()).decode("utf-8"))
    labels = pd.read_csv(LABELS_CSV)

    assert len(plan) == 34
    assert len(labels) == 34
    assert set(plan.keys()) == set(labels["blind_id"])
    for dropped in ("TSF_0008", "TSF_0013", "TSF_0031"):
        assert dropped not in plan
        assert dropped not in set(labels["blind_id"])

    # Zero forbidden label keys anywhere in plan.json.gz
    all_keys = _collect_all_keys(plan)
    assert not (all_keys & FORBIDDEN_KEYS), f"Label leak keys: {all_keys & FORBIDDEN_KEYS}"

    # Zero future dates across primary and optional second orbit
    for bid, sp in plan.items():
        c7 = sp["cutoff_7"]
        assert sp["max_date"] <= c7, f"{bid}: primary max_date {sp['max_date']} > {c7}"
        assert max(sp["dates"]) <= c7
        assert sp["margin_m"] >= 500.0, f"{bid}: margin {sp['margin_m']} < 500m"
        assert len(sp["bids"]) in (1, 2)
        for b in sp["bids"]:
            assert max(sp["burst_files"][b].keys()) <= c7
        for w in ("365", "180", "30", "7"):
            assert sp["window_date_counts"][w] >= 4, f"{bid} w={w}: too few dates"
            assert sp["windows"][w]["stop"] <= c7
        if sp.get("dual_orbit_ok"):
            sec = sp["second_orbit"]
            assert sec["max_date"] <= c7
            assert max(sec["dates"]) <= c7
            for b in sec["bids"]:
                assert max(sec["burst_files"][b].keys()) <= c7


def test_fit_quadratic_accel_2d_exact_recovery() -> None:
    dates = [(np.datetime64("2022-01-01") + np.timedelta64(12 * i, "D")).astype(str) for i in range(16)]
    t0 = np.datetime64(dates[0], "D")
    t_days = np.array([(np.datetime64(d, "D") - t0).astype(float) for d in dates])
    t_yr = (t_days - t_days.mean()) / 365.25

    ny, nx = 6, 8
    rng = np.random.default_rng(42)
    a0 = rng.uniform(-5.0, 5.0, size=(ny, nx))
    a1_true = rng.uniform(-40.0, 40.0, size=(ny, nx))
    a2_true = rng.uniform(-200.0, 200.0, size=(ny, nx))

    cube = a0[None, :, :] + a1_true[None, :, :] * t_yr[:, None, None] + 0.5 * a2_true[None, :, :] * (t_yr[:, None, None] ** 2)
    # Inject partial NaNs on one pixel and all-NaN on another
    cube[2, 1, 3] = np.nan
    cube[5, 1, 3] = np.nan
    cube[:, 4, 5] = np.nan

    vel, acc = s10.fit_quadratic_accel_2d(cube, dates)
    assert vel.dtype == np.float32
    assert acc.dtype == np.float32
    assert np.isnan(vel[4, 5]) and np.isnan(acc[4, 5])

    ok = np.ones((ny, nx), dtype=bool)
    ok[4, 5] = False
    assert np.max(np.abs(vel[ok] - a1_true[ok])) < 1e-4
    assert np.max(np.abs(acc[ok] - a2_true[ok])) < 1e-4

    # Noisy recovery sanity check (sigma = 0.05 mm)
    noisy = cube + rng.normal(0.0, 0.05, size=cube.shape)
    noisy[:, 4, 5] = np.nan
    _, acc_noisy = s10.fit_quadratic_accel_2d(noisy, dates)
    assert float(np.median(np.abs(acc_noisy[ok] - a2_true[ok]))) < 2.0


def test_local_spatial_contrast_2d_hotspot_vs_plane() -> None:
    grid_m = 12.0
    xs = np.arange(0.0, 1200.0, grid_m)
    ys = np.arange(0.0, 1200.0, grid_m)
    xx, yy = np.meshgrid(xs, ys)
    coh = np.full_like(xx, 0.75)
    # Keep ROI >= 320 m inside the raster boundary so every patch has a full symmetric annulus
    roi = (xx >= 320.0) & (xx <= 880.0) & (yy >= 320.0) & (yy <= 880.0)

    # 1) Constant field -> 0 contrast
    const_field = np.full_like(xx, -12.5)
    r_const = s10.compute_local_spatial_contrast_2d(
        const_field, coh, roi, xs, ys, patch_m=48.0, inner_m=160.0, outer_m=320.0, coh_min=0.45, min_patch_pixels=12
    )
    assert r_const["n_patches"] > 100
    assert r_const["d_local_abs_max"] < 1e-9

    # 2) Pure uniform planar gradient -> ~0 contrast (symmetric annulus cancels linear trend)
    plane_field = 0.03 * (xx - 600.0) - 0.02 * (yy - 600.0)
    r_plane = s10.compute_local_spatial_contrast_2d(
        plane_field, coh, roi, xs, ys, patch_m=48.0, inner_m=160.0, outer_m=320.0, coh_min=0.45, min_patch_pixels=12
    )
    assert r_plane["d_local_abs_max"] < 0.25

    # 3) Localized 20 mm/yr hotspot (48x48 m patch centered at (600, 600))
    hot = const_field.copy()
    hot[(xx >= 576.0) & (xx < 624.0) & (yy >= 576.0) & (yy < 624.0)] += 20.0
    r_hot = s10.compute_local_spatial_contrast_2d(
        hot, coh, roi, xs, ys, patch_m=48.0, inner_m=160.0, outer_m=320.0, coh_min=0.45, min_patch_pixels=12
    )
    assert r_hot["d_local_abs_max"] == pytest.approx(20.0, abs=1e-6)
    assert r_hot["d_local_pos_max"] == pytest.approx(20.0, abs=1e-6)
    assert abs(r_hot["peak_x_utm"] - 600.0) <= 24.0
    assert abs(r_hot["peak_y_utm"] - 600.0) <= 24.0


def test_sanitize_json_handles_nonfinite() -> None:
    raw = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "np_nan": np.float32("nan"),
        "np_ok": np.float64(3.25),
        "np_int": np.int64(7),
        "np_bool": np.bool_(True),
        "nested": [1.0, float("nan"), {"x": float("inf")}],
    }
    clean = s10.sanitize_json(raw)
    encoded = json.dumps(clean, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["nan"] is None
    assert decoded["inf"] is None
    assert decoded["ninf"] is None
    assert decoded["np_nan"] is None
    assert decoded["np_ok"] == pytest.approx(3.25)
    assert decoded["np_int"] == 7
    assert decoded["np_bool"] is True
    assert decoded["nested"] == [1.0, None, {"x": None}]


def test_partition_and_valid_checkpoint() -> None:
    label, n, p = s10.parse_part_spec("2/5")
    assert (label, n, p) == ("2of5", 5, "2")
    items = [f"TSF_{i:04d}" for i in range(34)]
    parts = [s10.partition_list(items, 5, str(i)) for i in range(1, 6)]
    assert sorted(sum(parts, [])) == items

    sig = "abc123"
    meta = {"site": "TSF_0004", "tag": "30", "status": "ok", "cutoff": "2017-05-31", "signature": sig}
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        meta=json.dumps(meta),
        vel_2d=np.zeros((4, 5), dtype=np.float32),
        accel_2d=np.zeros((4, 5), dtype=np.float32),
        coh_2d=np.full((4, 5), 0.7, dtype=np.float32),
        x_utm=np.arange(5, dtype=np.float64),
        y_utm=np.arange(4, dtype=np.float64),
        dates=np.array(["2017-01-01", "2017-02-01", "2017-03-01", "2017-05-31"], dtype="U10"),
    )
    assert s10.valid_checkpoint(buf.getvalue(), sig, "TSF_0004_30.npz")
    assert not s10.valid_checkpoint(buf.getvalue(), "wrong", "TSF_0004_30.npz")

    # Future leak must be rejected
    buf_leak = io.BytesIO()
    np.savez_compressed(
        buf_leak,
        meta=json.dumps(meta),
        vel_2d=np.zeros((4, 5), dtype=np.float32),
        accel_2d=np.zeros((4, 5), dtype=np.float32),
        coh_2d=np.full((4, 5), 0.7, dtype=np.float32),
        x_utm=np.arange(5, dtype=np.float64),
        y_utm=np.arange(4, dtype=np.float64),
        dates=np.array(["2017-01-01", "2017-02-01", "2017-03-01", "2017-06-01"], dtype="U10"),
    )
    assert not s10.valid_checkpoint(buf_leak.getvalue(), sig, "TSF_0004_30.npz")
