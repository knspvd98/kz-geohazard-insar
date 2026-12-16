import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sardoba_background import SITE, export


def test_background_keeps_native_los_at_shore_reference_and_grid(tmp_path):
    x = np.arange(449000, 451100, 16)
    y = np.arange(4465600, 4460800, -12)
    ids = np.arange(len(y)*len(x)).reshape(len(y), len(x))
    for k, orbit in enumerate(['ASC', 'DESC']):
        ds = xr.Dataset(coords=dict(x=x, y=y, date=['2020-04-24', '2020-05-06']),
                        attrs=dict(site=SITE, orbit=orbit, epsg=32642,
                                   inversion='finite-connected-v1', source_sha256='fixture'))
        ds['disp_los_mm'] = (('date', 'y', 'x'), np.stack([ids, ids+k+1]))
        ds['trend_resolved'] = ('date', [1, 0])
        for name in ['mean_coh', 'connected', 'incidence_deg', 'look_az_deg', 'ele_m']:
            ds[name] = (('y', 'x'), np.ones_like(ids))
        ds.to_netcdf(tmp_path/f'{SITE}_{orbit}_sbas_16m.nc')
    dest = tmp_path/'sample.npz'
    export(tmp_path, dest)
    with np.load(dest, allow_pickle=False) as result:
        assert (result['shore'] & ~result['regular']).any()
        assert (result['reference'] & ~result['regular']).any()
        assert result['regular'].sum() == ids[::8, ::6].size
        rows = (y[0]-result['xy'][:, 1])//12
        cols = (result['xy'][:, 0]-x[0])//16
        np.testing.assert_array_equal(result['ASC_mm'][0], ids[rows, cols])
        np.testing.assert_array_equal(result['DESC_mm'][1], ids[rows, cols]+2)
        np.testing.assert_array_equal(result['ASC_resolved'], [True, False])
