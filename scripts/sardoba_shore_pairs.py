"""Export native land pairs and five SBAS fits with no April/May or inter-block edges."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sardoba_localization import BANK, LAND, coordinates
from sardoba_periods import quality_flags
from sardoba_replay import SITE, decompose, load_orbit, solve


def intervals():
    # Keep the retrospective early/late split. Jan-Mar 2018 is a short partial block.
    for year in range(2015, 2020):
        stop = '2017-12-31' if year == 2017 else f'{year+1}-03-31'
        yield str(year), f'{year}-06-01', stop


def export(folder, dest):
    bank = pd.read_csv(BANK)
    land = pd.read_csv(LAND)
    cache = folder.parent.parent/'sardoba_pair_cache'
    asc, desc = [load_orbit(folder, cache, key, bank, shore_radius=140) for key in ('ASC','DESC')]
    out = {}
    indices = {}
    for orbit in (asc, desc):
        key = orbit['orbit']
        along, side, valid = coordinates(orbit, bank, land)
        idx = np.flatnonzero(orbit['shore'])[valid]
        if not len(idx):
            raise ValueError('No supported land pixels')
        indices[key] = idx
        if key == 'ASC':
            out.update(xy=orbit['xy'][idx], along_m=along[valid], side_m=side[valid])
        elif not np.array_equal(out['xy'], orbit['xy'][idx]):
            raise ValueError('Native shore grids differ')
        for name in ('dates','resolved','pairs','cache','source'):
            out[f'{key}_{name}'] = np.asarray(orbit[name], dtype=str) if name in ('cache','source') else orbit[name]
        for name in ('vertical','east'):
            out[f'{key}_{name}'] = orbit[name][idx]
        for name in ('los','coh'):
            out[f'{key}_{name}'] = orbit[name][:,idx]

    _, _, up_valid = coordinates(asc, bank, land, desc)
    if not np.array_equal(np.flatnonzero(asc['shore'])[up_valid], indices['ASC']):
        raise ValueError('Up and native ground samples differ')
    for label, start, end in intervals():
        a, d = [solve(orbit, end, start=start) for orbit in (asc, desc)]
        times, up, quality, _ = decompose(asc, desc, a, d)
        flags, span = quality_flags(asc, desc, a[0], d[0], times)
        out[label+'_desc_span_days'] = span
        for key, fit in [('ASC', a), ('DESC', d), ('Up', (times, up, quality))]:
            use = up_valid if key == 'Up' else indices[key]
            prefix = label+'_'+key
            out[prefix+'_dates'] = fit[0]
            out[prefix+'_mm'] = fit[1][:, use].astype('f4')
            out[prefix+'_coh'] = fit[2][use]
            out[prefix+'_keep'] = flags[key]
            print(prefix, fit[0][0], fit[0][-1], len(fit[0]), 'dates')
    np.savez_compressed(dest, **out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working/sardoba_shore_pairs.npz'))
    args = parser.parse_args()
    paths = [p.parent for p in args.input.rglob(f'{SITE}_ASC_sbas_16m.nc')
             if p.parent.parent.name == 'sardoba_connected' and
             (p.parent.parent.parent/'sardoba_pair_cache').is_dir()]
    if len(paths) != 1:
        parser.error(f'Expected one connected dataset with pair cache, found {paths}')
    export(paths[0], args.out)
