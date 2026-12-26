"""Check reference-relative loop misclosure on cached LOS pairs, before SBAS inversion."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from sardoba_background import BANK, CONFIG, LAND, SITE, sample_grid
from sardoba_replay import cache_blocks, mean_coh
from sardoba_unloading import EVENT, ORBITS

CYCLE_MM = 1000*299792458/(2*5.405e9)


def triangles(edges):
    """Return indices of AB, BC and AC oriented in chronological order."""
    lookup = {tuple(pair): k for k, pair in enumerate(edges)}
    if len(lookup) != len(edges) or not np.all(edges[:, 0] < edges[:, 1]):
        raise ValueError('Expected unique forward pairs')
    outgoing = {}
    for a, b in edges:
        outgoing.setdefault(a, []).append(b)
    return np.array([(i, lookup[b, c], lookup[a, c])
                     for (a, b), i in lookup.items()
                     for c in outgoing.get(b, []) if (a, c) in lookup], dtype=int).reshape(-1, 3)


def closure(los, indices, reference):
    i, j, k = indices
    loop = los[i].astype(float)+los[j]-los[k]
    anchor = loop[reference & np.isfinite(loop)]
    if len(anchor) < 15:
        raise ValueError('Insufficient reference support for loop')
    return loop-np.median(anchor)


def audit(orbit, dates, edges, los, coh, regions):
    loops = triangles(edges)
    if not len(loops):
        raise ValueError(f'{orbit} contains no closed triangles')
    reference = regions['reference'] & (mean_coh(coh) >= .45)
    shore = regions['shore']
    outer = regions['regular'] & ~shore & ~regions['reference']
    rows = []
    counts = np.zeros((2, 2, los.shape[1]), dtype=np.int32)
    for tri in loops:
        i, j, k = tri
        a, b = edges[i]
        c = edges[j, 1]
        cross = bool(dates[a] < EVENT <= dates[c])
        mis = closure(los, tri, reference)
        min_coh = np.min(coh[tri], axis=0)
        keep = np.isfinite(mis) & (min_coh >= .4)
        flagged = keep & (abs(mis) >= CYCLE_MM/2)
        counts[int(cross), 0] += keep
        counts[int(cross), 1] += flagged
        for label, group in [('shore', shore), ('grid', outer)]:
            samples = abs(mis[keep & group])
            rows.append([orbit, str(dates[a]), str(dates[b]), str(dates[c]), cross, label,
                         len(samples), (flagged & group).sum(),
                         np.percentile(samples, 95) if len(samples) else np.nan])
    if not counts[1, 0, shore].any():
        raise ValueError(f'No supported {orbit} triangle spanning the breach')
    return rows, counts


def read_pairs(cache, ds, index):
    n = int(ds.attrs['n_pairs'])
    edges = np.empty((n, 2), int)
    los = np.empty((n, len(index)), dtype='f4')
    coh = np.empty_like(los)
    for path, (a, b) in cache_blocks(cache, n):
        with np.load(path, allow_pickle=False) as block:
            if any(not np.array_equal(block[k], ds[k].values) for k in ['x','y']):
                raise ValueError(f'Grid mismatch in {path}')
            pairs = block['pairs']
            if pairs.shape != (b-a, 2) or pairs.dtype.kind not in 'iu':
                raise ValueError(f'Invalid pair indices in {path}')
            edges[a:b] = pairs
            for name, dest in [('los', los), ('coh', coh)]:
                v = block[name]
                if v.shape != (b-a, ds.sizes['y'], ds.sizes['x']):
                    raise ValueError(f'Bad {name} array in {path}')
                dest[a:b] = v.reshape(b-a, -1)[:, index]
                del v
        print(f'{ds.attrs["orbit"]}: {b}/{n} cached pairs', flush=True)
    if edges.min() < 0 or edges.max() >= ds.sizes['date']:
        raise ValueError('Pair indices outside the orbit time axis')
    expected = ds.mean_coh.transpose('y', 'x').values.ravel()[index]
    np.testing.assert_allclose(mean_coh(coh), expected, atol=1e-6, rtol=0, equal_nan=True)
    return edges, los, coh


def export(folder, out):

    cfg = json.loads(CONFIG.read_text())['sites'][SITE]
    ref = Transformer.from_crs(4326, 32642, always_xy=True).transform(*cfg['ref_lonlat'])
    cache = folder.parent.parent/'sardoba_pair_cache'
    rows = []
    for orb in ORBITS:
        with xr.open_dataset(folder/f'{SITE}_{orb}_sbas_16m.nc') as ds:
            if (ds.attrs.get('orbit') != orb or ds.attrs.get('site') != SITE or
                    ds.attrs.get('epsg') != 32642 or ds.attrs.get('inversion') != 'finite-connected-v1'):
                raise ValueError('Incompatible orbit file')
            if orb == 'ASC':
                x, y = ds.x.values, ds.y.values
                index, result = sample_grid(x, y, pd.read_csv(BANK), pd.read_csv(LAND),
                                            ref, cfg['ref_radius_m'])
            elif not (np.array_equal(x, ds.x.values) and np.array_equal(y, ds.y.values)):
                raise ValueError('ASC and DESC grids differ')
            dates = ds.date.values.astype('datetime64[D]')
            if not np.all(np.diff(dates).astype(int) > 0):
                raise ValueError('Invalid date order')
            edges, los, coh = read_pairs(cache, ds, index)
            records, counts = audit(orb, dates, edges, los, coh, result)
            rows.extend(records)
            # Retain individual edges for alternative inversion and bridge diagnostics.
            use = (dates[edges[:, 0]] >= np.datetime64('2019-10-01'))
            result.update({orb+'_dates': dates, orb+'_edges': edges[use], orb+'_los_mm': los[use],
                           orb+'_coh': coh[use], orb+'_counts': counts,
                           orb+'_source': str(ds.attrs['source_sha256'])})
    table = pd.DataFrame(rows, columns='orbit a b c crosses_event region n flagged p95_abs_mm'.split())
    summary = table.groupby(['orbit','crosses_event','region'])[['n','flagged']].sum()
    print(summary.assign(fraction=summary.flagged/summary.n))
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out/'loops.csv', index=False)
    np.savez_compressed(out/'pairs.npz', **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working/sardoba_closure'))
    args = parser.parse_args()
    paths = [p.parent for p in args.input.rglob(f'{SITE}_ASC_sbas_16m.nc')
             if p.parent.parent.name == 'sardoba_connected' and
             (p.parent.parent.parent/'sardoba_pair_cache').is_dir()]
    if len(paths) != 1:
        parser.error(f'Expected one connected dataset with pair cache, found {paths}')
    export(paths[0], args.out)
