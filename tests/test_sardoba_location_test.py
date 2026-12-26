import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_location_test import GRID, path_median, profiles, repeat_score, shift_test
from sardoba_settlement_test import degree, demean, diagnostics, fit


def test_indirect_paths_outvote_bad_edge():
    pairs = np.array([[0,1], [1,2], [2,3], [0,2], [1,3], [0,3]])
    values = np.array([[3., 2.], [5., 7.], [6., -1.], [8., 0.]])
    obs = values[pairs[:,1]]-values[pairs[:,0]]
    obs[1] += 40
    recovered, counts = path_median(pairs, obs, len(values))
    np.testing.assert_allclose(recovered, values-values[0])
    assert counts == [3, 3, 3]
    with pytest.raises(ValueError, match='No short path'):
        path_median(pairs[:1], obs[:1], 3)


def test_shift_ties_and_signs(tmp_path):
    flat = np.ones(len(GRID))
    assert np.all(repeat_score(flat, -flat) == 0)
    shift_test({'flat': [flat]}, flat, tmp_path)
    table = pd.read_csv(tmp_path/'shifts.csv')
    assert (table.fraction == 1).all()


def test_spatial_aggregation_matches_six_cell_definition():
    along = np.tile(np.repeat(np.arange(4750,5200,50), 3), 4)
    side = np.repeat([20,40,80,100], 27)
    cell = (along-4750)//150
    values = np.array([[-2, -1, -9, -3, -6, -4.]])
    v = values[:, 2*cell+(side>=75)]
    rows = {(k,m): a for k,m,a in profiles(v,along,side,np.ones(len(side),bool),150,40)}
    check = diagnostics(values)
    assert rows['center','contrast'][0, GRID==4975].item() == check[0,-2]
    assert rows['boundary','contrast'][0, GRID==5050].item() == check[0,-1]


def test_drainage_and_separate_origins():
    u = degree(np.array([0, .197, .848, 10]))
    np.testing.assert_allclose(u, [0, .5, .9, 1], atol=.001)
    years = np.repeat([2015,2016], 2)
    x = demean(u[:,None], years)
    y = demean(-5*u[:,None]+np.repeat([12,56], 2)[:,None], years)
    error, coef = fit(x, y)
    assert error < 1e-20
    np.testing.assert_allclose(coef, 5)


def test_local_load_conserves_water_and_matches_single_node():
    from sardoba_local_load import basis_at_levels

    # Two 10 m beds fall in one 20 m cell with center at (10, 10).
    basis, volume = basis_at_levels(np.array([[110., 10.]]), np.array([1., 2.]),
                                   np.array([5., 15.]), np.array([5., 5.]),
                                   [1., 1.5, 3.], 20, 50)
    np.testing.assert_allclose(volume, [0, 50, 300])
    np.testing.assert_allclose(basis[:,0], [[0,0,0], [.5,0,.5], [3,0,3]])
