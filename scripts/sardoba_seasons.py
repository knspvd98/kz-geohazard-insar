"""Check separate pre-breach shore networks and scan three-cell contrast rates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

BANK = Path(__file__).resolve().parents[1]/'aoi'/'sardoba_ah_bank.csv'
YEARS = tuple(range(2015, 2020))
LABELS = [str(y) for y in YEARS] + ['early', 'late', 'pooled']
TARGET = 4975
G2_GRID = 5100  # nearest 25 m grid point to the west-bank G2 northing crossing


def rates(blocks, *, allow_short=False):
    """Fit a separate intercept per block. Never regress across seasonal gaps."""
    slopes, weights = [], []
    for dates, values in blocks:
        t = dates.astype('datetime64[D]').astype(float)/365.25
        if not np.isfinite(values).all():
            raise ValueError('Incomplete pixel series')
        if len(t) < 5 or np.ptp(t) < .25:
            if allow_short:
                weights.append(0.)
                slopes.append(np.full(values.shape[1], np.nan))
                continue
            raise ValueError('Insufficient seasonal support')
        t -= t.mean()
        weights.append(t@t)
        slopes.append(t@values/weights[-1])
    combined = []
    for group in (slice(0, 3), slice(3, 5), slice(0, 5)):
        w = np.asarray(weights[group])
        use = w > 0
        if not use.any():
            raise ValueError('No supported blocks in period')
        combined.append(np.average(np.asarray(slopes[group])[use], weights=w[use], axis=0))
    return np.array(slopes+combined)


def scan(vel, along, side, mask, centers, length=150, width=40, shift=0, method='mean'):
    """Compare the mean of the flanks with the middle cell, separately in four strips."""
    if length <= 0 or length % 50 or method not in ('mean', 'equal50', 'median'):
        raise ValueError('Invalid cell length or aggregation')
    n = length//50
    pieces = []
    minimum = np.full(len(centers), len(along), dtype=int)
    bounds = centers[:, None]+np.arange(-3*length//2, 3*length//2+1, 50)
    for start in (15+shift, 115-width+shift):
        for lo in (start, start+width/2):
            idx = np.flatnonzero(mask & (side >= lo) & (side < lo+width/2))
            idx = idx[np.argsort(along[idx])]
            stops = np.searchsorted(along[idx], bounds)
            counts = np.diff(stops)
            minimum = np.minimum(minimum, counts.min(axis=1))
            edges = stops[:, ::n]
            v = vel[:, idx]
            if method == 'median':
                cell = np.full((len(v), len(centers), 3), np.nan)
                for i in np.flatnonzero(minimum >= 3):
                    for k in range(3):
                        cell[:, i, k] = np.median(v[:, edges[i, k]:edges[i, k+1]], axis=1)
            else:
                sums = np.column_stack([np.zeros(len(v)), np.cumsum(v, axis=1, dtype=float)])
                with np.errstate(invalid='ignore'):
                    if method == 'equal50':
                        means = np.diff(sums[:, stops], axis=2)/counts
                        cell = means.reshape(len(v), len(centers), 3, n).mean(axis=-1)
                    else:
                        cell = np.diff(sums[:, edges], axis=2)/np.diff(edges)
            pieces.append(.5*(cell[:, :, 0]+cell[:, :, 2])-cell[:, :, 1])
    # Both cell boundaries must be in the original two-cell scan.
    valid = ((minimum >= 3) & (centers >= centers[0]+length/2)
             & (centers <= centers[-1]-length/2))
    near, far = np.mean(pieces[:2], axis=0), np.mean(pieces[2:], axis=0)
    near[:, ~valid] = far[:, ~valid] = np.nan
    return near, far, minimum


def geometry(bank, xy, sigma):
    """Perturb the waterline, retaining the original chainage labels and dry samples."""
    line = bank[['east_m', 'north_m']].values
    if sigma:
        line = gaussian_filter1d(line, sigma/10, axis=0, mode='nearest')
        dx, dy = np.gradient(line, axis=0).T
        ne, nn = -dy/np.hypot(dx, dy), dx/np.hypot(dx, dy)
    else:
        ne, nn = bank.normal_e.values, bank.normal_n.values
    distance, j = cKDTree(line).query(xy)
    dx, dy = (xy-line[j]).T
    along = bank.s_m.values[j]+dx*nn[j]-dy*ne[j]
    side = dx*ne[j]+dy*nn[j]
    return along, side, (distance <= 120) & (bank.dry.values[j] == 1)


def refit(p, orbit, year, mode):
    """Replay cached native pairs without a background ramp or reference adjustment."""
    dates, pairs = p[orbit+'_dates'], p[orbit+'_pairs']
    start = np.datetime64(f'{year}-06-01')
    end = np.datetime64('2017-12-31' if year == 2017 else f'{year+1}-03-31')
    in_block = (dates >= start) & (dates <= end)
    key = f'{year}_{orbit}'
    if not np.array_equal(dates[in_block], p[key+'_dates']):
        raise ValueError(f'Unexpected dates in {key}')
    if mode == 'jul_feb':
        months = dates.astype('datetime64[M]').astype(int)%12+1
        in_block &= (months >= 7) | (months <= 2)
    keep = in_block[pairs].all(axis=1)
    consecutive = pairs[:, 1]-pairs[:, 0] == 1
    if mode == 'adjacent':
        keep &= consecutive
    elif mode == 'short':
        keep &= consecutive | (np.diff(dates[pairs], axis=1).ravel() <= np.timedelta64(24, 'D'))
    elif mode not in ('all', 'jul_feb'):
        raise ValueError('Unknown network')
    t = dates[in_block]
    edges = (np.cumsum(in_block)-1)[pairs[keep]]
    design = np.eye(len(t))[edges[:, 1], 1:]-np.eye(len(t))[edges[:, 0], 1:]
    if np.linalg.matrix_rank(design) != len(t)-1:
        raise ValueError(f'Disconnected {key} network')
    raw = np.linalg.pinv(design)@p[orbit+'_los'][keep]
    audit = dict(network=mode, year=year, orbit=orbit, pairs=len(edges), dates=len(t),
                 first=t[0], last=t[-1], rank=len(t)-1)
    if mode == 'all':
        # The shore export lacks the external reference and background. The fitted
        # and unreferenced solutions can differ by one affine plane per epoch.
        xy = p['xy']
        plane = np.column_stack([np.ones(len(xy)), (xy-xy.mean(axis=0))/1000])
        delta = raw-p[key+'_mm'][1:]
        error = delta.T-plane@np.linalg.lstsq(plane, delta.T, rcond=None)[0]
        audit['max_nonplanar_mm'] = np.max(abs(error))
        if not audit['max_nonplanar_mm'] < .001:
            raise ValueError(f'Unexpected nonplanar error in {key}')
        np.testing.assert_allclose(p[orbit+'_coh'][keep].mean(0, dtype=float),
                                   p[key+'_coh'], atol=1e-6)
    return t, np.vstack([np.zeros(raw.shape[1]), raw]), audit


def vertical(p, a, d):
    ta, va = a
    td, vd = d
    use = (ta >= td[0]) & (ta <= td[-1])
    t = ta[use]
    left, right = np.searchsorted(td, t, side='right')-1, np.searchsorted(td, t)
    w = ((t-td[left]).astype(float)/np.maximum((td[right]-td[left]).astype(float), 1))[:, None]
    desc = vd[left]*(1-w)+vd[right]*w
    ae, de = p['ASC_east'], p['DESC_east']
    det = p['ASC_vertical']*de-ae*p['DESC_vertical']
    if not np.all(abs(det) > .1):
        raise ValueError('Invalid LOS geometry')
    return t, (de*(va[use]-va[use][0])-ae*(desc-desc[0]))/det


def analyze(src, bank_path, out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(src, allow_pickle=False) as archive:
        p = dict(archive)
    bank = pd.read_csv(bank_path)
    centers = np.arange(150, bank.s_m.iloc[-1]-149, 25)
    s, r, dry = geometry(bank, p['xy'], 0)
    np.testing.assert_allclose([s, r], [p['along_m'], p['side_m']], atol=1e-5)
    coherence = np.array([p[f'{y}_Up_coh'] for y in YEARS])
    mask = dry & (coherence.min(axis=0) >= .40)
    frames, checks, networks, cells = [], [], [], []

    def record(name, component, v, use=mask, along=s, side=r, **kwargs):
        near, far, minimum = scan(v, along, side, use, centers, **kwargs)
        for label, a, b in zip(LABELS, near, far):
            frame = pd.DataFrame(dict(case=name, component=component, period=label,
                                      s_m=centers, near=a, far=b, rate_mmyr=a-b,
                                      min_pixels=minimum))
            frame['rank_abs'] = frame.rate_mmyr.abs().rank(method='min', ascending=False)
            frame['supported'] = frame.rate_mmyr.count()
            if name == 'primary':
                frames.append(frame)
            checks.append(frame[frame.s_m.isin([TARGET, G2_GRID])])

    for component in ('ASC', 'DESC', 'Up'):
        for filtered in (False, True):
            blocks = []
            for year in YEARS:
                key = f'{year}_{component}'
                use = p[key+'_keep'] if filtered else slice(None)
                blocks.append((p[key+'_dates'][use], p[key+'_mm'][use]))
            v = rates(blocks, allow_short=filtered)
            record('resolved' if filtered else 'primary', component, v)
            if component == 'Up' and not filtered:
                up = v
                for start in (TARGET-225, TARGET-75, TARGET+75):
                    halves = []
                    for lo in (15, 35, 75, 95):
                        use = (mask & (s >= start) & (s < start+150)
                               & (r >= lo) & (r < lo+20))
                        if not use.any():
                            raise ValueError('Missing target strip')
                        halves.append(v[:, use].mean(axis=1))
                    near, far = np.mean(halves[:2], axis=0), np.mean(halves[2:], axis=0)
                    cells.append(pd.DataFrame(dict(start_m=start, end_m=start+150, period=LABELS,
                                                   near_up=near, far_up=far, difference=near-far)))

    for mode in ('all', 'short', 'adjacent', 'jul_feb'):
        blocks = []
        for y in YEARS:
            a, d = [refit(p, orb, y, mode) for orb in ('ASC', 'DESC')]
            networks.extend([a[2], d[2]])
            blocks.append(vertical(p, a[:2], d[:2]))
            if mode == 'all':
                t, val = vertical(p, *[(p[f'{y}_{c}_dates'], p[f'{y}_{c}_mm'])
                                       for c in ('ASC', 'DESC')])
                np.testing.assert_array_equal(t, p[f'{y}_Up_dates'])
                np.testing.assert_allclose(val, p[f'{y}_Up_mm'], atol=.001)
                np.testing.assert_allclose(np.minimum(p[f'{y}_ASC_coh'], p[f'{y}_DESC_coh']),
                                           p[f'{y}_Up_coh'])
        record('raw_'+mode, 'Up', rates(blocks))

    for length in (100, 150, 200):
        for width in (30, 40, 50):
            record(f'cell_{length}x{width}', 'Up', up, length=length, width=width)
    for shift in (-10, -5, 5):
        record(f'shift_{shift}', 'Up', up, shift=shift)
    for method in ('median', 'equal50'):
        record(method, 'Up', up, method=method)
    for threshold in (0, .35, .42, .45):
        record(f'coh_{threshold}', 'Up', up, dry & (coherence.min(axis=0) >= threshold))
    for label, group in [('early', coherence[:3]), ('late', coherence[3:])]:
        record(label+'_mask', 'Up', up, dry & (group.min(axis=0) >= .4))
    for sigma in (10, 20, 30, 40, 50, 60, 75, 100):
        along, side, valid = geometry(bank, p['xy'], sigma)
        record(f'smooth_{sigma}', 'Up', up, mask & valid, along, side)
    for name, table in [('profiles', pd.concat(frames)), ('sensitivity', pd.concat(checks)),
                        ('cells', pd.concat(cells)), ('networks', pd.DataFrame(networks))]:
        table.to_csv(out/f'{name}.csv', index=False, float_format='%.9g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--bank', type=Path, default=BANK)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.archive, args.bank, args.out)
