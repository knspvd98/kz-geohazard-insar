import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_localization import measure, zones
from sardoba_water_pairs import match_dates, compare


def test_localization_uses_equal_halves_and_common_support():
    along, side = np.meshgrid(np.arange(4805, 8900, 10), np.arange(17, 115, 5))
    along, side = along.ravel(), side.ravel()
    dates = np.arange('2018-01-01', '2018-01-13', dtype='datetime64[D]')
    centers = np.array([5100, 5150, 7600, 8650])
    # A linear differential signal confined to the first near half at G2.
    vals = np.arange(12)[:, None]*((along >= 5100) & (side < 35))
    good = ~((along >= 7750) & (side < 40))
    table, tracks = measure(dates, vals, np.ones(len(side)), (along, side, good), centers, {})
    assert len(table) == 36
    primary = table[(table.width_m == 40) & (table.length_m == 150)].set_index('s_m')
    assert primary.loc[5100, 'score_mm'] == 4.5
    assert primary.loc[5100, 'rank_abs'] == 1
    assert np.isfinite(primary.loc[7600, 'score_mm'])
    assert np.isnan(primary.loc[7600, 'rank_common'])
    assert np.isnan(primary.loc[8650, 'score_mm'])
    assert tracks[tracks.site == 'G2'].near_mm.iloc[-1] == 5.5


def test_zone_breaks_at_unsupported_center_and_nonoverlap():
    f = pd.DataFrame(dict(s_m=np.arange(100)*25, length_m=100, score_mm=0., rank_abs=6.))
    f.loc[[0, 1, 3, 11, 12], 'rank_abs'] = [2, 1, 3, 4, 5]
    f.loc[[0, 1, 3, 11, 12], 'score_mm'] = [9, -10, 8, 7, 6]
    f.loc[2, 'score_mm'] = np.nan
    result = zones(f)
    assert [row['peak_m'] for row in result] == [25, 75, 275]
    assert [row['n_selected'] for row in result] == [2, 1, 2]


def test_unique_water_matches_and_held_out_error():
    dates = pd.to_datetime(['2017-02-01','2017-02-04','2017-04-01'])
    water = pd.DataFrame(dict(date=pd.to_datetime(['2017-02-03','2017-03-31']),
                              valid_cov_frac=[1., 1.]))
    assert match_dates(dates, water).date.tolist() == list(dates[1:])
    assert compare(match_dates(dates, water).assign(water_level_m=1, localization_mm=0))['status'] == 'insufficient_dates'
    h = np.random.default_rng(123).normal(size=40)
    table = pd.DataFrame(dict(date=pd.date_range('2016-01-01', periods=40, freq='MS'),
                              water_level_m=h, localization_mm=2*h))
    result = compare(table)
    assert result['base_rmse_mm'] > 1
    assert result['water_rmse_mm'] < 1e-10
