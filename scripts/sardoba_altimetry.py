"""Check the 2020 bank reference against two 2019 ICESat-2 crossings.

Input is the native NSIDC ATL03_20190216045253_07600202_007_01.h5 granule.
Use relative heights since the reference waterline and laser pass differ in time.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from sardoba_scan import BANK, PROJECT

GRANULE = 'ATL03_20190216045253_07600202_007_01.h5'
CROSSINGS = {'gt1l': (8600, 9100), 'gt2l': (11900, 13100)}


def crossing(bank, beam, lon, lat, height, confidence):
    xy = bank[['east_m', 'north_m']].values
    normals = bank[['normal_e', 'normal_n']].values
    pts = np.column_stack(PROJECT(lon, lat))
    dist, j = cKDTree(xy).query(pts)
    delta = pts-xy[j]
    side = (delta*normals[j]).sum(axis=1)
    along = bank.s_m.values[j]+delta[:, 0]*normals[j, 1]-delta[:, 1]*normals[j, 0]
    lo, hi = CROSSINGS[beam]
    # Medium or high confidence on land or inland water.
    take = ((dist < 200) & (along >= lo) & (along <= hi)
            & np.isin(confidence[:, [0, 4]], [3, 4]).any(axis=1))
    points = pd.DataFrame(dict(s_m=along[take], offset_m=side[take], h_m=height[take]))
    water = points.loc[points.offset_m.between(-175, -60), 'h_m']
    if len(water) < 10:
        raise ValueError(f'Insufficient water reference for {beam}')
    points['relative_m'] = points.h_m-water.median()
    points['bin_start_m'] = np.floor(points.offset_m/10)*10
    bins = points.groupby('bin_start_m').agg(n=('h_m', 'size'), height=('h_m', 'median'),
                                            s_m=('s_m', 'median'), relative_m=('relative_m', 'median'))
    return bins.reset_index().assign(beam=beam, date='2019-02-16', granule=GRANULE)


def read_track(group):
    # ATL03 segment starts use one-based photon indices. Read only the Sardoba latitude band.
    geo, photons = group['geolocation'], group['heights']
    lat = geo['reference_photon_lat'][:]
    valid = (lat > 40.269) & (lat < 40.391)
    start = geo['ph_index_beg'][:][valid]-1
    stop = start+geo['segment_ph_cnt'][:][valid]
    if not (start >= 0).any():
        raise ValueError('No photons near Sardoba')
    rows = slice(int(start[start >= 0].min()), int(stop.max()))
    return [photons[key][rows] for key in ('lon_ph', 'lat_ph', 'h_ph', 'signal_conf_ph')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('granule', type=Path)
    parser.add_argument('--out', type=Path, default=Path('Sardoba_ATL03_sections.csv'))
    args = parser.parse_args()
    if args.granule.name != GRANULE:
        parser.error(f'Expected {GRANULE}')
    bank = pd.read_csv(BANK)
    with h5py.File(args.granule) as f:
        tables = [crossing(bank, beam, *read_track(f[beam])) for beam in CROSSINGS]
    pd.concat(tables).to_csv(args.out, index=False, float_format='%.4f')
