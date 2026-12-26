"""Offline unit tests for Stage 7 SBAS length control, causal geometry, and partitioning."""

import io
import json
import numpy as np
import pandas as pd
import pytest

import dam_stage7_sbas as s7
import dam_stage7_kaggle as k7


def _synthetic_profile(length_m: float, peak_val: float = 35.0, peak_at_frac: float = 0.5):
    centers = np.arange(37.5, length_m - 37.5 + 0.01, 5.0)
    peak_c = centers[int(len(centers) * peak_at_frac)]
    vel = np.where(np.abs(centers - peak_c) <= 2.5, peak_val, 5.0)
    diff = vel * 0.4
    curv = vel * 0.3
    comb = (vel + diff + curv) / 3.0
    return pd.DataFrame(
        {
            "center": centers,
            "left": np.zeros(len(centers)),
            "middle": vel,
            "right": np.zeros(len(centers)),
            "min_pixels": np.full(len(centers), 4),
            "velocity": vel,
            "differential": diff,
            "curvature": curv,
            "combined": comb,
            "wet": np.full(len(centers), np.nan),
            "random": np.full(len(centers), 0.5),
        }
    )


def test_profile_fixed_M_enforces_exact_6_nonoverlapping_centers():
    for length_m in (235.0, 400.0, 650.0):
        f = _synthetic_profile(length_m)
        res = s7.profile_fixed_M(f, m_target=6, width=25.0)
        assert res["fixed_m_ok"] is True
        assert res["m_used"] == 6
        cs = np.array(res["fixed_m_centers"])
        assert len(cs) == 6
        assert np.all(np.diff(cs) >= 25.0 - 1e-9)

    # Very short profile (< 6 non-overlapping 25 m centers) cleanly flags fixed_m_ok=False
    f_short = _synthetic_profile(160.0)
    res_short = s7.profile_fixed_M(f_short, m_target=6, width=25.0)
    assert res_short["fixed_m_ok"] is False
    assert res_short["m_used"] == 0


def test_causal_look_geometry_uses_only_first_date():
    accessed = []

    class _FakeDA:
        def __init__(self, dates):
            self._dates = dates

        def isel(self, date):
            accessed.append(list(date))
            return [self._dates[i] for i in date]

    class _FakeStack:
        def __init__(self, mapping):
            self.mapping = mapping

        def keys(self):
            return list(self.mapping.keys())

        def __getitem__(self, k):
            return self.mapping[k]

    full = _FakeStack({"B1": _FakeDA(["2020-01-01", "2020-01-13", "2020-06-01"])})
    ref_slice = s7.extract_reference_geometry_slice(full, _FakeStack)
    assert accessed == [[0]]
    assert ref_slice["B1"] == ["2020-01-01"]


def test_checkpoint_validation_rejects_future_date_and_bad_signature():
    def _pack(row, dates):
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            result=json.dumps(row),
            dates=np.array(dates, dtype="datetime64[D]"),
            pair_los=np.zeros((3, 2)),
            pair_coh=np.ones((3, 2)),
            edges=np.array([[0, 1], [1, 2], [2, 3]]),
        )
        return buf.getvalue()

    good_row = {"signature": "sig1", "site": "S7_0001", "tag": "30", "cutoff": "2021-05-01", "status": "ok"}
    good_dates = ["2021-01-01", "2021-02-01", "2021-03-01", "2021-04-20"]
    assert k7.valid_checkpoint(_pack(good_row, good_dates), "sig1", "S7_0001_30.npz", "cohort")

    # Future date must be rejected
    bad_dates = ["2021-01-01", "2021-02-01", "2021-03-01", "2021-05-02"]
    assert not k7.valid_checkpoint(_pack(good_row, bad_dates), "sig1", "S7_0001_30.npz", "cohort")

    # Bad signature must be rejected
    assert not k7.valid_checkpoint(_pack(good_row, good_dates), "sig2", "S7_0001_30.npz", "cohort")


def test_partitioning_covers_all_sites_exactly_once():
    sites = [f"S7_{i:04d}" for i in range(137)]
    for n_parts in (8, 4):
        seen = []
        for p in range(1, n_parts + 1):
            seen.extend(k7.partition_list(sites, n_parts, str(p)))
        assert sorted(seen) == sorted(sites)
        assert len(seen) == len(set(seen))


def test_sample_grid_uses_rasterio_affine_order():
    import dam_stage7_geometry as g7

    # rasterio Affine(a, b, c, d, e, f): pixel (row=0, col=0) center at (105, 995)
    arr = np.arange(12, dtype=float).reshape(3, 4)
    t6 = [10.0, 0.0, 100.0, 0.0, -10.0, 1000.0]
    vals = g7._sample_grid(arr, t6, np.array([105.0, 125.0, 135.0]), np.array([995.0, 985.0, 975.0]))
    np.testing.assert_allclose(vals, [0.0, 6.0, 11.0])


def test_save_checkpoint_sanitizes_nan_to_null(tmp_path):
    row = {
        "signature": "sig1",
        "site": "S7_0001",
        "tag": "30",
        "cutoff": "2021-05-01",
        "status": "ok",
        "c_fixed_M": float("nan"),
        "wet_fixed_M": float("inf"),
        "combined": 12.5,
    }
    k7.save_checkpoint(
        tmp_path,
        row,
        "cohort",
        dates=np.array(["2021-01-01", "2021-02-01", "2021-03-01", "2021-04-20"], dtype="datetime64[D]"),
        pair_los=np.zeros((3, 2)),
        pair_coh=np.ones((3, 2)),
        edges=np.array([[0, 1], [1, 2], [2, 3]]),
    )
    out = tmp_path / "S7_0001_30.npz"
    assert out.exists()
    with np.load(out, allow_pickle=False) as a:
        parsed = json.loads(str(a["result"]))
        assert parsed["c_fixed_M"] is None
        assert parsed["wet_fixed_M"] is None
        assert parsed["combined"] == 12.5
