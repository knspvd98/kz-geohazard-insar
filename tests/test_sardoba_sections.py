from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sardoba_sections import SITE, BANDS, measure, run


def test_bands_and_shared_support():
    along, side = np.meshgrid(np.arange(4905, 5300, 10), np.arange(25, 106, 20))
    along, side = along.ravel(), side.ravel()
    days = np.arange(14)
    dates = np.datetime64('2017-01-01') + days
    rise = days[:, None] * np.where(along < 5100, -2., 1.)
    data = np.stack([rise, -rise])
    good = days != 0
    f, _ = measure(dates, data, along, side, np.array([5100]), good)
    assert len(f) == len(BANDS) and f.shared.all()
    np.testing.assert_allclose(f.up_contrast_mm, 33.)
    np.testing.assert_allclose(f.east_contrast_mm_filtered, -30.)
    data[0, 0, side == 105] = np.nan
    f, _ = measure(dates, data, along, side, np.array([5100]), good)
    assert not f.shared.any() and f.up_shared_rank.isna().all()
    assert f[f.low_m == 95].east_contrast_mm.isna().all()
    assert f[f.low_m == 35].up_contrast_mm.item() == 33.


def test_sections_exclude_post_breach_and_use_both_grids(tmp_path):
    from sardoba_scan import PROJECT, BREACH_LONLAT
    x0, y0 = PROJECT(*BREACH_LONLAT)
    x, y = x0+np.arange(-220, 100, 16), y0+np.arange(500, -500, -12)
    dates = np.arange('2019-12', '2020-06', dtype='datetime64[D]')[::10]
    flags = np.ones(len(dates), dtype='i1')
    flags[2] = 0
    spans = np.full(len(dates), 12)
    spans[1] = 84
    one = np.ones((len(y), len(x)))
    disp = np.arange(len(dates))[:, None, None]*one
    disp[dates >= np.datetime64('2020-05-01')] = 1e5
    ds = xr.Dataset(dict(coh_asc=(('y','x'), one), coh_desc=(('y','x'), one),
                         disp_up_mm=(('date','y','x'), disp), disp_ew_mm=(('date','y','x'), -disp),
                         trend_resolved=('date', flags), desc_span_days=('date', spans)),
                    coords=dict(x=x, y=y, date=dates.astype(str)),
                    attrs=dict(site=SITE, epsg=32642, inversion='finite-connected-v1'))
    ds.to_netcdf(tmp_path/'test.nc')
    xr.Dataset(coords=dict(x=x+1, y=y-1), attrs=dict(ds.attrs, orbit='DESC')).to_netcdf(
        tmp_path/f'{SITE}_DESC_sbas_16m.nc')
    run(tmp_path/'test.nc', tmp_path)
    f = pd.read_csv(tmp_path/'sites.csv')
    assert np.isclose(f[f.site == 'G2'].up_mmyr.max(), 36.525)
    assert f[f.site == 'C8650'].up_mmyr.isna().all()
    series = pd.read_csv(tmp_path/'series.csv')
    assert series.date.max() < '2020-05-01'
    assert series.loc[~series.filtered_in, 'date'].nunique() == 2


def test_track_uses_one_based_segments_and_skips_empty(tmp_path):
    import h5py
    from sardoba_altimetry import read_track

    with h5py.File(tmp_path/'track.h5', 'w') as f:
        geo = f.create_group('geolocation')
        geo['reference_photon_lat'] = [40.2, 40.31, 40.32, 40.33, 40.6]
        geo['ph_index_beg'] = [1, 3, 0, 6, 8]
        geo['segment_ph_cnt'] = [2, 3, 0, 2, 1]
        photons = f.create_group('heights')
        for key in ('lon_ph', 'lat_ph', 'h_ph', 'signal_conf_ph'):
            photons[key] = np.arange(8)
        for values in read_track(f):
            np.testing.assert_equal(values, np.arange(2, 7))
