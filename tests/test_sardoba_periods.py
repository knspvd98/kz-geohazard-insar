"""Regression tests for disjoint Sardoba networks and frozen peak locations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_periods import compare_periods, follow_peaks, quality_flags
from sardoba_replay import solve


def test_late_fit_excludes_early_and_straddling_pairs():
    dates = np.arange('2017-01', '2019-01', dtype='datetime64[M]').astype('datetime64[D]')
    edges = np.array([(i, j) for i in range(24) for j in (i+1, i+2) if j < 24])
    ix = np.arange(600)
    values = np.diff(edges, axis=1) * np.where(ix >= 580, -2., 0.)
    data = dict(orbit='DESC', dates=dates, pairs=edges, cache='test', source='test',
                xy=np.column_stack([ix, ix % 23]), resolved=np.ones(len(dates), bool),
                bg=ix < 550, ref=(ix >= 550) & (ix < 580),
                los=values, coh=np.full(values.shape, .55))
    data['los'][edges[:, 0] < 12] = np.nan
    data['coh'][edges[:, 0] < 12] = 0.
    late, disp, coh, info = solve(data, '2018-12-31', start='2018-01-01')
    np.testing.assert_equal(late, dates[12:])
    assert info['pairs'] == 21
    np.testing.assert_allclose(coh, .55)
    np.testing.assert_allclose(disp[:, -1], -2*np.arange(12), atol=1e-5)


def test_early_peak_not_replaced_by_late_neighbor():
    early = pd.DataFrame(dict(component='Up', length_m=150, width_m=40,
                              s_m=[5050, 5075, 5100], score_mm=[25., 15., 10.],
                              rank_abs=[1, 2, 3], rate_mmyr=[9., 6., 4.],
                              rank_rate=[1, 2, 3], n_supported=3))
    late = early.assign(score_mm=[np.nan, 40., 10.], rank_abs=[np.nan, 1, 2],
                        rate_mmyr=[np.nan, 7., 3.], rank_rate=[np.nan, 1, 2], n_supported=2)
    paired = compare_periods(early, late)
    peaks = follow_peaks(early, paired)
    assert peaks.s_m.tolist() == [5050]
    assert peaks.score_mm_late.isna().all()
    assert paired.paired_n.eq(2).all()
    assert paired.loc[paired.s_m == 5075, 'paired_rate_rank_early'].item() == 1


def test_quality_flags_use_period_dates_and_bracketing_desc():
    dates = np.datetime64('2017-12-01')+np.array([0, 31, 37, 43, 49, 55, 65, 91])
    asc = dict(dates=dates, resolved=np.array([0, 1, 1, 0, 1, 1, 1, 1], bool))
    desc = dict(dates=dates, resolved=np.array([1, 1, 1, 1, 1, 0, 1, 1], bool))
    flags, spans = quality_flags(asc, desc, dates[1:], dates[[1, 3, 5, 7]], dates[1:])
    np.testing.assert_array_equal(spans, [0, 12, 0, 12, 0, 36, 0])
    np.testing.assert_array_equal(flags['Up'], [1, 1, 0, 0, 0, 0, 1])


def test_common_pixels_use_both_periods_without_aligning_dates():
    from sardoba_periods import common_pixels

    early = np.zeros((12, 6))
    late = np.ones((14, 6))
    early[7, 1] = np.nan
    late[-1, 2] = np.nan
    a = (np.arange(12), early, np.array([.4, .5, .5, .38, .6, .6]))
    b = (np.arange(12, 26), late, np.array([.5, .6, .6, .8, .39, np.nan]))
    np.testing.assert_array_equal(common_pixels(a, b), [True, False, False, False, False, False])
