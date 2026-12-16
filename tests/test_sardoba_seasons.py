import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_seasons import rates, refit, scan


def test_separate_origins_and_inadequate_span():
    blocks = []
    for i in range(5):
        t = np.arange(6)*(12 if i == 2 else 24)
        dates = np.datetime64('2015-06-01') + (365*i+t).astype('timedelta64[D]')
        blocks.append((dates, (i*1000+t*(i+1)/365.25)[:, None]))
    with pytest.raises(ValueError, match='Insufficient'):
        rates(blocks)
    result = rates(blocks, allow_short=True)
    np.testing.assert_allclose(result[:, 0], [1, 2, np.nan, 4, 5, 1.5, 4.5, 3])


@pytest.mark.parametrize('method', ['mean', 'median', 'equal50'])
def test_support_and_direction(method):
    along = np.tile(np.repeat(np.arange(0, 450, 50), 3), 4)
    side = np.repeat([15, 35, 75, 95], 27)
    v = np.where((along >= 150) & (along < 300), np.where(side < 55, -9., -2.), 0.)
    mask = np.ones(len(v), bool)
    for count in (3, 2):
        near, far, support = scan(v[None, :], along, side, mask, np.arange(150, 301, 25),
                                  method=method)
        assert support[3] == count
        if count == 3:
            assert near[0, 3]-far[0, 3] == 7.
        else:
            assert np.isnan(near[0, 3]) and np.isnan(far[0, 3])
        mask[0] = False


def test_network_excludes_spring_before_fit():
    dates = np.array(['2015-05-25', '2015-06-06', '2015-06-18', '2016-03-30',
                      '2016-04-11'], dtype='datetime64[D]')
    p = dict(ASC_dates=dates, ASC_pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [1, 3]]),
             ASC_los=np.array([[100], [3], [2], [-80], [99]]))
    p['2015_ASC_dates'] = dates[1:4]
    t, v, audit = refit(p, 'ASC', 2015, 'adjacent')
    np.testing.assert_array_equal(t, dates[1:4])
    np.testing.assert_allclose(v[:, 0], [0, 3, 5])
    assert audit['pairs'] == 2
    p['ASC_pairs'] = p['ASC_pairs'][[0, 1, 3, 4]]
    p['ASC_los'] = p['ASC_los'][[0, 1, 3, 4]]
    with pytest.raises(ValueError, match='Disconnected'):
        refit(p, 'ASC', 2015, 'adjacent')
