"""Export reference-relative orbit LOS before plane removal, without rerunning SBAS."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from scipy.spatial import cKDTree

from sardoba_land import LAND
from sardoba_localization import coordinates
from sardoba_replay import BANK, CONFIG, SITE


def sample_grid(x, y, bank, land, ref_xy, radius):
    """Retain shore and reference pixels plus a regular 96 m grid without filtering on motion."""
    xx, yy = np.meshgrid(x, y)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    shore = np.isfinite(cKDTree(bank[['east_m', 'north_m']].values).query(
        xy, distance_upper_bound=140)[0])
    _, _, dry = coordinates(dict(xy=xy, shore=shore), bank, land)
    shore[shore] = dry
    reference = np.linalg.norm(xy-ref_xy, axis=1) <= radius
    grid = np.zeros(xx.shape, dtype=bool)
    grid[::8, ::6] = True
    index = np.flatnonzero(grid.ravel() | shore | reference)
    return index, dict(xy=xy[index], shore=shore[index], reference=reference[index],
                       regular=grid.ravel()[index])


def export(folder, dest):
    cfg = json.loads(CONFIG.read_text())['sites'][SITE]
    ref = Transformer.from_crs(4326, 32642, always_xy=True).transform(*cfg['ref_lonlat'])
    for orbit in ('ASC', 'DESC'):
        with xr.open_dataset(folder/f'{SITE}_{orbit}_sbas_16m.nc') as ds:
            if any(ds.attrs.get(k) != v for k, v in dict(
                    site=SITE, orbit=orbit, epsg=32642, inversion='finite-connected-v1').items()):
                raise ValueError(f'Unexpected {orbit} solution')
            if orbit == 'ASC':
                x, y = ds.x.values, ds.y.values
                if not (np.allclose(abs(np.diff(x)), 16) and np.allclose(abs(np.diff(y)), 12)):
                    raise ValueError('Expected 16 by 12 m pixels')
                index, archive = sample_grid(x, y, pd.read_csv(BANK), pd.read_csv(LAND),
                                             ref, cfg['ref_radius_m'])
                if not archive['shore'].any() or not archive['reference'].any():
                    raise ValueError('Missing shore or reference')
            elif not (np.array_equal(x, ds.x.values) and np.array_equal(y, ds.y.values)):
                raise ValueError('Orbit grids differ')
            prefix = orbit + '_'
            dates = ds.date.values.astype('datetime64[D]')
            if not np.all(np.diff(dates).astype(int) > 0):
                raise ValueError(f'Dates out of order in {orbit}')
            archive[prefix+'dates'] = dates
            archive[prefix+'resolved'] = ds.trend_resolved.values == 1
            archive[prefix+'source'] = str(ds.attrs['source_sha256'])
            for key in ['mean_coh', 'connected', 'incidence_deg', 'look_az_deg', 'ele_m']:
                archive[prefix+key] = ds[key].transpose('y', 'x').values.ravel()[index]
            values = ds.disp_los_mm.transpose('date', 'y', 'x').values
            archive[prefix+'mm'] = values.reshape(len(dates), -1)[:, index].copy()
            del values
            print(orbit, len(dates), 'dates,', len(index), 'pixels,',
                  archive['shore'].sum(), 'shore pixels')
    np.savez_compressed(dest, **archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working/sardoba_background.npz'))
    args = parser.parse_args()
    paths = [p.parent for p in args.input.rglob(f'{SITE}_ASC_sbas_16m.nc')
             if p.parent.parent.name == 'sardoba_connected']
    if len(paths) != 1:
        parser.error(f'Expected one connected Sardoba input, got {paths}')
    export(paths[0], args.out)
