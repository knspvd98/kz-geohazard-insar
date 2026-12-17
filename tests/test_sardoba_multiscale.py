import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_multiscale import inspection, profiles, quality, window


def test_cutoff_quality_ignores_future_measurements():
    archive = {'shore': np.ones(3,dtype=bool)}
    for orbit in ('ASC','DESC'):
        archive[f'{orbit}_dates'] = np.array(['2016-01-01','2016-12-30','2017-01-01'],dtype='datetime64[D]')
        archive[f'{orbit}_edges'] = np.array([[0,1],[1,2],[0,2]])
        archive[f'{orbit}_coh'] = np.array([[.4,.9,.2],[.9,.9,.9],[.9,.9,.9]])
        archive[f'{orbit}_los'] = np.zeros((3,3))
    cutoff = np.datetime64('2016-12-31')
    _, before = quality(archive,cutoff)
    archive['ASC_los'][1:] = np.nan
    archive['DESC_coh'][1:] = 0
    np.testing.assert_allclose(quality(archive,cutoff)[1],before)
    np.testing.assert_allclose(before,[.4,.9,.2])


def test_inspection_union_counts_overlaps_and_preserves_gap():
    scores = pd.Series(9.,index=np.arange(0,1000,10))
    scores.loc[400:600] = np.nan
    _, _, _, _, bins, costs, total = inspection(scores,10)
    assert total==790
    assert np.isnan(costs[bins==500]).all()
    assert np.nanmax(costs)==total
    assert costs[bins==0][0]==80


def test_window_requires_pixels_in_both_halves():
    values = np.arange(5.)[:,None]
    average,count = window(np.array([0,1,2,19,20]),values,np.array([0]),np.array([20]))
    assert count[0]==4
    assert np.isnan(average[0,0])


def test_signed_gradients_on_linear_profile():
    x = np.repeat(np.arange(0,2000,5),3)
    side = np.tile([25,45,95],len(x)//3)
    rates = np.column_stack((x*.01,x*.02,x*.03))
    result = profiles(x,side,rates,np.array([1000]),0,0)
    np.testing.assert_allclose(result.gradient,1)
    np.testing.assert_allclose(result.curvature,0,atol=1e-10)
    assert (result.los_agreement==1).all()
