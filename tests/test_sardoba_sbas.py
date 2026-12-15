"""Regression checks for the burst inversion and Sardoba event analysis."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_sbas_2d import _ols_velocity_mmyr, decompose_2d_up_ew, invert_sbas
from run_stage1_sardoba_geomechanics import BREACH_DATE, fit_hst_station
from sardoba_west_bank import BANK_CSV, adjacent_cells, measure_west, opening, west_transects


def test_sbas_finite_edges_match_individual_least_squares():
    rng = np.random.default_rng(151)
    n = 7
    edges = [(a, b) for a in range(n) for b in range(a+1, min(a+4, n))]
    obs = rng.normal(size=(len(edges), 1, 100))
    obs[rng.random(obs.shape) < .25] = np.nan
    obs[:, 0, 0] = 1
    # Many observations, but the first three dates have no link to the others.
    obs[:, 0, 1] = [np.nan if i < 3 <= j else 1.0 for i, j in edges]
    disp, counts = invert_sbas(obs, edges, n, np.ones((1, 100), bool))
    assert not np.isfinite(disp[:, 0, 1]).any()
    for k, z in enumerate(obs[:, 0].T):
        finite = np.isfinite(z)
        assert counts[0, k] == finite.sum()
        a = np.array([np.eye(n)[j] - np.eye(n)[i] for i, j in edges])[finite, 1:]
        sol, _, rank, _ = np.linalg.lstsq(a, z[finite], rcond=None)
        if rank < n-1:
            assert np.isnan(disp[:, 0, k]).all()
        else:
            np.testing.assert_allclose(disp[:, 0, k], np.r_[0, sol], atol=1e-6)
    v, _ = _ols_velocity_mmyr(disp, [f"2019-01-0{i+1}" for i in range(n)])
    assert np.isnan(v[0, 1])


def test_hst_cannot_use_may_drawdown_in_april():
    dates = pd.date_range(end="2020-04-29", periods=55, freq="12D")
    optical = (dates - pd.Timedelta(days=10)).strftime("%Y-%m-%d").tolist()
    t = np.arange(len(dates))
    levels = 252 + np.sin(t/6)
    def fit(last):
        return fit_hst_station(dates, np.log1p(t) + levels, optical + ["2020-05-24"],
                               np.r_[levels, last], n_boot=5)
    before, after = fit(260), fit(210)
    assert before == after
    assert before["last_optical_date"] == "2020-04-19"
    assert before["n_held_levels"] == 1


def test_bank_independent_of_post_event_water():
    y = np.arange(3000, -1800, -10)
    assert opening(pd.read_csv(BANK_CSV)) == [-85, 135]
    # Diagonal southern limb mimics the real turn in the western bank.
    x = np.arange(-200, 1400, 10)
    data = np.tile(np.where(x[None,:] >= np.maximum(-y[:,None]-300, 0), .6, -.5), (6,1,1))
    before = west_transects(x, y, data, 0)
    data[3:, abs(y) <= 100, :] = .5
    after = west_transects(x, y, data, 0)
    pd.testing.assert_frame_equal(before.iloc[:, :5], after.iloc[:, :5])
    assert opening(before) is None
    assert opening(after) == [-105, 105]


def test_bank_differential_uses_pre_event_dates_only():
    dates = pd.date_range(end="2020-05-02", periods=15, freq="12D")
    x = np.arange(-75, 0, 10)
    y = np.arange(-1200, 2310, 10)
    bank = pd.DataFrame(dict(distance_m=y, north_m=y, east_m=0., normal_e=-1., normal_n=0.))
    for k in pd.read_csv(BANK_CSV, nrows=0).columns[5:]:
        bank[k] = -0.1
    u = -np.arange(len(dates))[:, None, None] * (y[None, :, None] > 0) * np.ones(len(x))
    u[-1] = 1e4
    ds = xr.Dataset(dict(disp_up_mm=(("date", "y", "x"), u),
                         coh_asc=(("y", "x"), np.ones(u.shape[1:])*.65),
                         coh_desc=(("y", "x"), np.ones(u.shape[1:])*.45)),
                    coords=dict(x=x, y=y, date=dates))
    _, paired, result = measure_west(ds, bank, BREACH_DATE)
    assert len(paired) == 14 and paired.filter(like="north_minus_south").shape[1] == 9
    assert len(result["adjacent_cells"]) == 30
    assert paired["north_up_mm_coh0.4_offset40_boundary0"].iloc[-1] < -12
    for test in result["comparisons"]:
        if test["min_coherence"] == .4:
            assert test["target_difference_mm"] == -11
            assert test["target_trend_mmyr"] == -365.25 / 12.
            assert test["target_trend_ci95_mmyr"] == [test["target_trend_mmyr"]] * 2
        else:
            assert test["target_difference_mm"] is None


def test_no_desc_interpolation_over_breach(tmp_path):
    def orbit(dates, az):
        grid = np.ones((2, 2))
        return xr.Dataset({
            "disp_los_mm": (("date", "y", "x"), np.arange(len(dates))[:, None, None]*grid),
            **{k: (("y", "x"), grid*v) for k, v in dict(
                mean_coh=.6, vel_los_mmyr=1, incidence_deg=35, look_az_deg=az, ele_m=250).items()}
        }, coords=dict(date=dates, y=[4465250,4465262], x=[450800,450816]),
            attrs=dict(vel_end_date="2020-04-30", downsample_m=40))

    asc = orbit(["2020-04-17", "2020-04-29", "2020-05-11"], 90)
    desc = orbit(["2020-04-17", "2020-04-26", "2020-05-08", "2020-05-20"], -90)
    ds = decompose_2d_up_ew(asc, desc, {"epsg": 32642}, "sardoba_breach_2020", tmp_path)
    assert list(ds.date.values) == ["2020-04-17", "2020-05-11"]
    assert (tmp_path / "sardoba_breach_2020_sbas_2d_40m.nc").exists()


def test_adjacent_cells_sign_coverage_and_boundary():
    t = np.arange(12.0)
    along = np.arange(-300, 301, 10)
    values = t[:, None] * np.where(along < 0, -50., -42.)
    valid = np.ones_like(along, bool)
    valid[(along >= -50) & (along < 0)] = False
    for mask, expected in [(valid, None), (np.ones_like(valid), 72.)]:
        tests, series = adjacent_cells(values, along, np.full_like(along, 40),
                                       np.ones(len(along)), mask, t)
        c = next(z for z in tests if z["boundary_m"] == 0)
        assert c["change_mm"] == expected
        if expected is not None:
            assert c["south_pixels"] == c["north_pixels"] == 15
            assert c["trend_mmyr"] == 8
            assert c["south_mmyr"] == -50 and c["north_mmyr"] == -42
            np.testing.assert_allclose(series["north_up_mm_coh0.4_offset40_boundary0"], -42*t)
        else:
            assert c["abs_change_rank"] is None
