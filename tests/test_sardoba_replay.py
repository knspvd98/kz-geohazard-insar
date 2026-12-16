import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sardoba_replay import cache_blocks, decompose, profile, solve


def test_cutoff_excludes_future_pairs_and_future_coherence():
    dates = np.arange('2016-01', '2017-04', dtype='datetime64[M]').astype('datetime64[D]')
    pairs = np.array([(i, i+k) for i in range(len(dates)) for k in (1, 2) if i+k < len(dates)])
    ix = np.arange(600)
    slope = np.where(ix >= 580, -3., 0.)
    data = dict(orbit='ASC', dates=dates, pairs=pairs, cache='test', source='test',
                xy=np.column_stack([ix, ix % 19]), resolved=np.ones(len(dates), bool),
                bg=ix < 550, ref=(ix >= 550) & (ix < 580),
                los=np.diff(pairs, axis=1)*slope, coh=np.full((len(pairs), len(ix)), .55))
    t, baseline, coh, info = solve(data, '2016-12-31')
    assert len(t) == 12 and info['pairs'] == 21
    np.testing.assert_allclose(baseline[:, -1], -3*np.arange(12), atol=1e-5)
    later = pairs[:, 1] >= 12
    data['los'][later] = np.nan
    data['coh'][later] = 0
    _, changed, quality, _ = solve(data, '2016-12-31')
    np.testing.assert_equal(baseline, changed)
    np.testing.assert_equal(coh, quality)


def test_up_uses_only_bracketed_dates_and_removes_east():
    a = np.arange('2019-01-01', '2019-01-16', dtype='datetime64[D]')
    d = a[1::2]
    def orbit(sign):
        return dict(shore=np.array([True]), xy=np.array([[1., 2.]]),
                    vertical=np.array([.8]), east=np.array([.6*sign]))
    def obs(t, sign):
        return t, (t-a[0]).astype(float)[:, None]*(.8*4+.6*sign*3), np.ones(1), {}
    dates, up, _, span = decompose(orbit(1), orbit(-1), obs(a, 1), obs(d, -1))
    np.testing.assert_equal(dates, a[1:-1])
    np.testing.assert_allclose(up[:, 0], 4*np.arange(13))
    assert span == 2


def test_curvature_center_and_missing_support():
    x = np.arange(0, 1001, 10)
    bank = pd.DataFrame(dict(s_m=x, east_m=0., north_m=x, normal_e=-1., normal_n=0., dry=1))
    times = np.arange('2018-01-01', '2018-01-13', dtype='datetime64[D]')
    y = x[:-1]+5
    xy = np.column_stack([np.full(len(y), -40.), y])
    centers = np.arange(150, 851, 25)
    values = -np.arange(len(times))[:, None]*((y >= 425) & (y < 575))
    frame, _, _ = profile(times, values, np.ones(len(y)), xy, bank, centers)
    assert frame.loc[frame.s_m == 500, 'curvature'].item() == pytest.approx(18/2.25)
    assert np.isnan(frame.curvature.iloc[0])


def test_cache_rejects_gaps_and_duplicates(tmp_path):
    folder = tmp_path/'a'
    folder.mkdir()
    (folder/'pairs_0002_0005.npz').touch()
    with pytest.raises(ValueError):
        cache_blocks(tmp_path, 5)
    (folder/'pairs_0000_0002.npz').touch()
    assert len(cache_blocks(tmp_path, 5)) == 2
    (tmp_path/'b').mkdir()
    (tmp_path/'b'/'pairs_0000_0005.npz').touch()
    with pytest.raises(ValueError):
        cache_blocks(tmp_path, 5)


def test_buffered_land_excludes_mixed_edges():
    from sardoba_land import land_runs, on_land
    xs = np.arange(5, 100, 10)
    ys = xs[::-1]
    bank = pd.DataFrame(dict(east_m=[45, 45], north_m=[5, 95]))
    ndwi = np.full((3, 10, 10), -1.)
    ndwi[:2, 4, 4] = 1
    runs = land_runs(xs, ys, ndwi, bank)
    points = np.array([[45, 55], [35, 55], [25, 55], [29, 55], [30, 55], [25, 500]])
    assert on_land(points, runs).tolist() == [False, False, True, True, False, False]
