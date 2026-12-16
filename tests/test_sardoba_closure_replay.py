import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_closure_replay import solve_network, subsets
from sardoba_shore_pairs import intervals


def test_replay_preserves_within_period_pairs_and_anchor():
    edges = np.array([(i, j) for i in range(8) for j in range(i+1, min(8, i+4))])
    cross = (edges[:, 0] < 4) & (edges[:, 1] >= 4)
    original = np.column_stack([np.arange(8)**2, (np.arange(8)>=4)*7.])
    values = original[edges[:, 1]]-original[edges[:, 0]]
    choices = list(subsets(cross))
    assert len(choices) == 63
    for chosen, mask in choices:
        assert np.array_equal(cross.nonzero()[0][mask[cross]], chosen)
        assert mask[~cross].all()
        actual = solve_network(edges, values, 8, mask)
        np.testing.assert_allclose(actual, original, atol=1e-10)
    with pytest.raises(ValueError, match='Disconnected'):
        solve_network(edges, values, 8, ~cross)


def test_season_blocks_never_cross_spring_or_the_2017_cutoff():
    blocks = list(intervals())
    assert len(blocks) == 5
    assert blocks[2][2] == '2017-12-31'
    for label, start, stop in blocks:
        days = np.arange(start, np.datetime64(stop)+np.timedelta64(1,'D'), dtype='datetime64[D]')
        assert len(days) > 180
        assert not np.isin(days.astype('datetime64[M]').astype(int)%12+1, [4,5]).any()
        assert start == label+'-06-01'
