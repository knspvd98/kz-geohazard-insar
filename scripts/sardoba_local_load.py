"""Forward pre-event elastic load test for the two Sardoba spatial contrasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sardoba_seasons import vertical
from sardoba_settlement_test import cells, diagnostics
from sardoba_unloading import green, displacement, MODULI, POISSON


def basis_at_levels(xy, bed, east, north, levels, step, cutoff):
    """Aggregate 10 m water volumes and evaluate geometric kernels at receiver pixels."""
    grid = np.c_[east, north]
    origin = np.min(grid, axis=0)-5
    nodes, cell = np.unique(np.floor((grid-origin)/step).astype(int), axis=0, return_inverse=True)
    cell = cell.ravel()
    source = origin+(nodes+.5)*step
    water = np.stack([np.bincount(cell, weights=100*np.maximum(0, h-bed),
                                  minlength=len(source)) for h in levels])
    basis = np.empty((len(levels), len(xy), 3))
    for first in range(0, len(xy), 16):
        idx = slice(first, first+16)
        delta = xy[idx, None, :]-source
        for k, kernel in enumerate(green(delta[:, :, 0], delta[:, :, 1], cutoff)):
            basis[:, idx, k] = water@kernel.T
    return basis, water.sum(axis=1)


def analyze(p, basin, water, out):
    out.mkdir(parents=True, exist_ok=True)
    df = water.sort_values('date').query("date < '2020-05-01'")
    wd = df.date.values.astype('datetime64[D]').astype(int)
    if np.any(np.diff(wd) <= 0):
        raise ValueError('Expected unique water dates')
    keep = ((p['along_m'] >= 4750) & (p['along_m'] < 5200)
            & (p['side_m'] >= 15) & (p['side_m'] < 115))
    # Both native look azimuths have a positive cosine in this scene (80 and 280 degrees).
    # Verify the sign using the background geometry before applying this to another site.
    local = {key: p[key][keep] for key in ('along_m','side_m','xy','ASC_east','DESC_east',
                                           'ASC_vertical','DESC_vertical')}
    for y in range(2015, 2020):
        key = f'{y}_Up_coh'
        local[key] = p[key][keep]
    views = {}
    for orb in ('ASC','DESC'):
        e, u = (local[orb+'_'+k].astype(float) for k in ('east','vertical'))
        views[orb] = np.c_[e, -np.sqrt(1-e**2-u**2), u]
    dates = np.unique(np.concatenate([p[f'{y}_{c}_dates'] for y in (2018,2019)
                                      for c in ('ASC','DESC')]))
    day = dates.astype(int)
    if day.min() < wd.min() or day.max() > wd.max():
        raise ValueError('No optical level coverage')
    levels = np.interp(day, wd, df.water_level_m)
    results = []
    for step, cutoff in [(20,50), (40,50), (20,20)]:
        basis, vol = basis_at_levels(local['xy'], basin['bed'], basin['east'], basin['north'],
                                     levels, step, cutoff)
        if (step, cutoff) == (20,50):
            pd.DataFrame(dict(date=dates, level=levels, grid_km3=vol/1e9,
                              optical_km3=np.interp(day,wd,df.volume_km3))).to_csv(
                                  out/'load_history.csv', index=False)
        # Displacements scale exactly with 1/E. Compute a unit-modulus prediction once.
        for nu in POISSON:
            motion = -displacement(basis, 1., nu)
            for year in (2018,2019):
                native = []
                for c in ('ASC','DESC'):
                    t = p[f'{year}_{c}_dates']
                    los = (motion[np.searchsorted(dates,t)]*views[c]).sum(2)
                    native.append((t, los))
                times, local[f'{year}_Up_mm'] = vertical(local, *native)
                np.testing.assert_array_equal(times,p[f'{year}_Up_dates'])
                x = times.astype(float)/365.25
                x -= x.mean()
                pred = diagnostics(cells(local,year))
                obs = diagnostics(cells(p,year))
                for i, site in [(-2,'center'),(-1,'boundary')]:
                    observed = x@obs[:,i]/(x@x)
                    model = x@pred[:,i]/(x@x)
                    for modulus in MODULI:
                        results.append([step,cutoff,nu,modulus,year,site,observed,model/modulus,
                                        np.ptp(pred[:,i])/modulus])
    pd.DataFrame(results, columns='step cutoff nu E_GPa block site observed predicted range_mm'.split()
                 ).to_csv(out/'elastic.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('basin', type=Path)
    parser.add_argument('water', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as src, np.load(args.basin, allow_pickle=False) as basin:
        analyze(dict(src), basin, pd.read_csv(args.water, parse_dates=['date']), args.out)
