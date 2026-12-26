import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_unloading import (EVENT, displacement, los_vector, response_basis,
                               spatial_filter, step_weights)
from sardoba_closure import CYCLE_MM, audit, triangles


def test_unloading_fft_agrees_with_direct_point_loads():
    load = dict(east=np.array([0, 160]), north=np.array([0, 40]), volume=np.array([10., 2.]))
    receivers = np.array([[0, 0], [-80, 0], [0, -200], [320, 40], [40, 600]])
    result = displacement(response_basis(load, receivers, 40))
    expected = np.zeros_like(result)
    for x, y, volume in zip(load['east'], load['north'], load['volume']):
        delta = receivers - [x, y]
        d = np.linalg.norm(delta, axis=1)
        factor = volume*9810*1000 / (np.pi*15e9*np.maximum(50, d))
        expected[:, 2] += (1-.25**2)*factor
        i = d > 0
        expected[i, :2] += (1.25*.5/2)*delta[i]*(factor[i]/d[i])[:, None]
    np.testing.assert_allclose(result, expected, atol=1e-14)
    assert result[1, 0] < 0 < result[3, 0]
    assert result[2, 1] < 0 < result[4, 1]


def test_native_look_direction_and_elastic_scaling():
    np.testing.assert_allclose(los_vector([0, 90, 90, 90], [0, 0, 90, 270]),
                               [[0,0,1], [0,-1,0], [-1,0,0], [1,0,0]], atol=1e-12)
    a = np.ones(3)
    np.testing.assert_allclose(displacement(a, 30)*2, displacement(a, 15))
    assert displacement(a, nu=.49999)[0] < .001*displacement(a)[0]


def test_background_and_date_steps_remove_nuisance_terms():
    xy = np.array([[0,0],[100,0],[0,100],[40,50],[60,70]])
    f = spatial_filter(xy, np.zeros(5), np.arange(5) < 3,
                       csr_matrix([[0,0,0,1,-1]]), 'plane')
    np.testing.assert_allclose(f(xy@np.array([2,3])+np.array([1,1,1,6,1])), [5])
    t = np.arange(-82, 90, 12)
    for split in (True, False):
        w = step_weights(EVENT+t, EVENT, 90, split=split)
        y = 30+2*t+(t >= 0)*(7+split*.5*t)
        np.testing.assert_allclose(w@y, 7)


def test_loop_flags_pixel_error_but_not_reference_offset_or_consistent_motion():
    edges = np.array([[0,1],[0,2],[1,2]])
    np.testing.assert_array_equal(triangles(edges), [[0,2,1]])
    dates = EVENT+np.array([-18,-6,6])
    x = np.arange(20)
    regions = dict(shore=x>=17, reference=x<16, regular=x==16)
    los = np.stack([x+5, 3*x+20, 2*x-10]).astype(float)
    los[0, 17:] += CYCLE_MM
    los[1, 18] = np.nan
    coh = np.full(los.shape, .7)
    coh[0, 19] = .2
    rows, counts = audit('ASC', dates, edges, los, coh, regions)
    assert rows[0][6:8] == [1, 1]
    np.testing.assert_array_equal(counts[1, 1, 16:], [0, 1, 0, 0])
