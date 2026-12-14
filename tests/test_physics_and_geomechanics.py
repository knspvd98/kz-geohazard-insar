"""Automated verification suite for KZ-GeoInSAR core physics, geomechanics, 2D kinematics, and HTTP Range."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kz_insar.geomechanics import (
    compute_fukuzono_inverse_velocity_score,
    fit_hst_model,
)
from kz_insar.network import build_closed_loop_sbas_network, decompose_asc_desc_2d
from kz_insar.physics_suite import (
    causal_cusum_subsidence,
    fit_deseasonalized_physics_grid,
    robust_zscore_scene,
)
from kz_insar.streaming import HTTPRangeFile


def test_core_physics_does_not_import_torch():
    """Pure-physics modules must never pull PyTorch into sys.modules."""
    assert "torch" not in sys.modules or sys.modules["torch"] is None


def test_masked_ols_handles_nans_without_zero_imputation():
    t = np.linspace(0.0, 1.5, 30)
    ts = np.zeros((30, 3, 3), dtype=np.float32)
    true_curve = (-20.0 * t + 5.0 * np.sin(2.0 * np.pi * t)).astype(np.float32)
    ts[:, 0, 0] = true_curve  # dense pixel
    ts[:, 0, 1] = true_curve
    ts[[4, 5, 12, 19, 25], 0, 1] = np.nan  # 17% missing NaN holes (NOT zero deformation!)
    ts[:, 0, 2] = true_curve
    ts[:15, 0, 2] = np.nan  # 50% missing -> must return NaN

    res = fit_deseasonalized_physics_grid(ts, t, min_valid_frac=0.70)
    assert np.isclose(res["vel_deseas"][0, 0], -20.0, atol=0.05)
    assert np.isclose(res["vel_deseas"][0, 1], -20.0, atol=0.05), "NaN holes distorted velocity!"
    assert np.isclose(res["seas_amp_mm"][0, 1], 5.0, atol=0.05)
    assert np.isnan(res["vel_deseas"][0, 2]), "Insufficient-valid pixel must return NaN"


def test_masked_cusum_no_spurious_spike_on_nan():
    T = 25
    ts = np.zeros((T, 2, 2), dtype=np.float32)
    # Pixel (0,0): steady -1.0 mm/step subsidence; Pixel (0,1): same with 3 NaN gaps
    seq = -1.0 * np.arange(T, dtype=np.float32)
    ts[:, 0, 0] = seq
    ts[:, 0, 1] = seq
    ts[[6, 7, 15], 0, 1] = np.nan
    # Pixel (1,0): flat 0 mm with NaN gap; Pixel (1,1): >50% NaN
    ts[:, 1, 0] = 0.0
    ts[[5, 10], 1, 0] = np.nan
    ts[:, 1, 1] = np.nan
    ts[:5, 1, 1] = 0.0

    _, cu_fin = causal_cusum_subsidence(ts, drift_mm=0.25, min_valid_frac=0.70)
    # Proportional gap drift gives identical total accumulation (24 * 0.75 = 18.0 mm)
    assert np.isclose(cu_fin[0, 0], 18.0, atol=1e-3)
    assert np.isclose(cu_fin[0, 1], 18.0, atol=1e-3)
    assert np.isclose(cu_fin[1, 0], 0.0, atol=1e-5)
    assert np.isnan(cu_fin[1, 1])


def test_fukuzono_inverse_velocity_nan_aware():
    t = np.linspace(0.0, 1.5, 30)
    ts = np.zeros((30, 2, 2), dtype=np.float32)
    # Accelerating subsidence: slow first half, fast second half
    ts[:, 0, 0] = np.where(t < 0.75, -5.0 * t, -5.0 * 0.75 - 30.0 * (t - 0.75))
    # Linear constant subsidence (no acceleration)
    ts[:, 0, 1] = -15.0 * t
    # Missing second half -> must return NaN
    ts[:, 1, 0] = ts[:, 0, 0]
    ts[16:, 1, 0] = np.nan

    sc = compute_fukuzono_inverse_velocity_score(ts, t)
    assert sc[0, 0] > 1.0
    assert np.isclose(sc[0, 1], 0.0, atol=0.1)
    assert np.isnan(sc[1, 0])


def test_decompose_asc_desc_2d_exact_recovery_and_conditioning_guard():
    inc_a, inc_d = 38.0, 43.0
    az_a, az_d = 100.0, -100.0  # MintPy CCW-from-North convention
    true_up = np.full((4, 4), -22.5, dtype=np.float32)
    true_ew = np.full((4, 4), +8.4, dtype=np.float32)

    # Forward LOS projection: los = u*cos(inc) - e*sin(inc)*sin(az)
    los_a = true_up * np.cos(np.deg2rad(inc_a)) - true_ew * np.sin(np.deg2rad(inc_a)) * np.sin(np.deg2rad(az_a))
    los_d = true_up * np.cos(np.deg2rad(inc_d)) - true_ew * np.sin(np.deg2rad(inc_d)) * np.sin(np.deg2rad(az_d))

    rec_up, rec_ew = decompose_asc_desc_2d(los_a, los_d, inc_a, inc_d, az_a, az_d)
    assert np.allclose(rec_up, true_up, atol=1e-4)
    assert np.allclose(rec_ew, true_ew, atol=1e-4)

    # Guard must raise ValueError if same-sign ill-conditioned azimuth angles are passed
    with pytest.raises(ValueError, match="Ill-conditioned 2D decomposition"):
        decompose_asc_desc_2d(los_a, los_d, inc_a, inc_d, az_asc_deg=10.0, az_desc_deg=10.0)


def test_hst_fixed_lag_and_block_bootstrap():
    dates = [f"2025{m:02d}01" for m in range(1, 13)] + [f"2026{m:02d}01" for m in range(1, 7)]
    t_yr = np.linspace(0.0, 1.42, len(dates))
    w_dates = [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in dates]
    water = 30.0 + 10.0 * np.sin(2.0 * np.pi * t_yr)
    disp = -18.0 * t_yr + 1.5 * np.cos(2.0 * np.pi * t_yr)

    res = fit_hst_model(dates, disp, w_dates, water, n_boot=150, block_len=3, seed=7)
    assert res["hst_ok"] is True
    assert res["fixed_lag_0d"]["delta_r2_time"] > 0.70
    assert res["fixed_lag_0d"]["delta_r2_hydro"] < 0.05
    ci_lo, ci_hi = res["block_boot_ci95_vel_time_lag0"]
    assert ci_lo < -14.0 and ci_hi < -14.0


def test_http_range_file_rejects_200_ok_and_truncated_206(monkeypatch):
    monkeypatch.setattr("kz_insar.streaming.time.sleep", lambda _: None)
    # Mock initial 0-0 probe succeeding with 206 and size=20
    probe_resp = MagicMock()
    probe_resp.status_code = 206
    probe_resp.headers = {"Content-Range": "bytes 0-0/20"}
    probe_resp.url = "https://example.test/file.h5"

    sess = MagicMock()
    sess.get.return_value = probe_resp
    rf = HTTPRangeFile("https://example.test/file.h5", session=sess, block_size=10, max_blocks=4)

    # 1. Server ignores Range and returns 200 OK -> must raise RuntimeError!
    bad_200 = MagicMock()
    bad_200.status_code = 200
    bad_200.content = b"0123456789abcdefghij"
    rf._data_session = MagicMock()
    rf._data_session.get.return_value = bad_200
    with pytest.raises(RuntimeError, match="200 OK"):
        rf._get_block(0)

    # 2. Server returns truncated 206 block -> must raise RuntimeError!
    bad_trunc = MagicMock()
    bad_trunc.status_code = 206
    bad_trunc.headers = {"Content-Range": "bytes 0-9/20"}
    bad_trunc.content = b"01234"  # only 5 bytes instead of 10
    rf._data_session.get.return_value = bad_trunc
    with pytest.raises(RuntimeError, match="Truncated 206"):
        rf._get_block(0)

    # 3. Valid 206 block succeeds
    good_206 = MagicMock()
    good_206.status_code = 206
    good_206.headers = {"Content-Range": "bytes 0-9/20"}
    good_206.content = b"0123456789"
    rf._data_session.get.return_value = good_206
    assert rf.read(10) == b"0123456789"


def test_robust_zscore_preserves_nans():
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    arr[0, 0] = np.nan
    z = robust_zscore_scene(arr, np.ones((10, 10), dtype=bool))
    assert np.isnan(z[0, 0])
    assert np.isfinite(z[5, 5])


def test_hst_small_n_bootstrap_rejects_ill_conditioned_draws():
    # Short 16-epoch seasonal series (like Karatomar) should not explode velocity CI to ±500 mm/yr
    rng = np.random.default_rng(7)
    base = np.datetime64("2025-04-16")
    offsets = np.linspace(0, 540, 16).astype(int)
    dates = [str(base + np.timedelta64(int(d), "D")).replace("-", "") for d in offsets]
    t_yr = offsets / 365.25
    water = 19.0 + 3.0 * np.sin(2 * np.pi * t_yr)
    disp = 1.5 * np.sin(2 * np.pi * t_yr) + rng.normal(0.0, 1.0, size=16)

    res = fit_hst_model(dates, disp, dates, water, n_boot=300, block_len=4)
    assert res["hst_ok"] is True
    ci_lo, ci_hi = res["block_boot_ci95_vel_time_lag0"]
    assert ci_lo is not None and ci_hi is not None
    assert abs(ci_lo) < 50.0 and abs(ci_hi) < 50.0
