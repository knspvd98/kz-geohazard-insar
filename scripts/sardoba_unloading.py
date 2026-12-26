"""Sardoba unloading: project a gridded loss of water into native Sentinel-1 LOS.

Inputs are the background NPZ, matched ZIP, and a UTM 42N load NPZ with columns
east, north (metres) and volume (positive cubic metres removed per cell).
"""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

BANK = Path(__file__).resolve().parents[1] / 'aoi' / 'sardoba_ah_bank.csv'
EVENT = np.datetime64('2020-05-01')
ORBITS = ('ASC', 'DESC')
WINDOWS = (48, 72, 90, 120, 180)
MODULI = (5, 10, 15, 20, 30, 45, 60, 90, 120)
POISSON = (.15, .20, .25, .30, .35, .40, .45)


def green(dx, dy, cutoff=50.):
    """Geometric factors for positive unloading. Direction is source to receiver."""
    distance = np.hypot(dx, dy)
    inv = 1 / np.maximum(distance, cutoff)
    radial = np.divide(inv, distance, out=np.zeros_like(inv), where=distance > 0)
    return dx * radial, dy * radial, inv


def response_basis(load, xy, step):
    """Sum V/r terms on a zero-padded grid. Padding keeps every queried lag unaliased."""
    sources = np.column_stack((load['east'], load['north']))
    volumes = np.asarray(load['volume'], dtype=float)
    if (len(sources) == 0 or not np.isfinite(sources).all() or step <= 0 or
            volumes.shape != (len(sources),) or not np.isfinite(volumes).all() or
            (volumes < 0).any() or volumes.sum() <= 0):
        raise ValueError('Expected finite, positive water removal on a regular grid')
    origin = sources.min(axis=0)
    loc = (sources-origin)/step
    cells = np.rint(loc).astype(int)
    if not np.allclose(loc, cells, atol=1e-6, rtol=0):
        raise ValueError('Load coordinates do not match the specified cell size')
    pos = (np.asarray(xy)-origin)/step
    lag = np.ceil(np.maximum(cells.max(0)-pos.min(0), pos.max(0))).astype(int)+2
    shape = tuple(next_fast_len(2*int(n)+1) for n in lag)
    mass = np.zeros(shape)
    np.add.at(mass, tuple(cells.T), volumes)
    spectrum = rfft2(mass)
    x, y = [np.fft.fftfreq(n)*n*step for n in shape]
    result = []
    for kernel in green(x[:, None], y[None, :]):
        field = irfft2(spectrum*rfft2(kernel), s=shape)
        result.append(map_coordinates(field, pos.T, mode='grid-wrap', order=1))
    return np.column_stack(result)


def displacement(basis, modulus=15., nu=.25):
    """Boussinesq surface solution in mm, E in GPa, no fitted scale or offset."""
    if not (modulus > 0 and -1 < nu < .5):
        raise ValueError('Invalid isotropic elastic constants')
    h = (1+nu)*(1-2*nu)/2
    return basis * np.array([h, h, 1-nu**2]) * (9810e3/(np.pi*modulus*1e9))


def los_vector(incidence, azimuth):
    """Look azimuth clockwise from north, satellite to ground. LOS positive toward satellite."""
    i, a = np.deg2rad(np.asarray([incidence, azimuth], dtype=float))
    return np.stack([-np.sin(i)*np.sin(a), -np.sin(i)*np.cos(a), np.cos(i)], axis=-1)


def step_weights(dates, date, days, keep=None, split=False):
    t = (dates-date).astype('timedelta64[D]').astype(float)/days
    use = abs(t) <= 1
    if keep is not None:
        use &= keep
    u = t[use]
    post = u >= 0
    if min(sum(post), sum(~post)) < max(3, days//15):
        return None
    design = np.column_stack([np.ones(len(u)), post, u, u*post])[:, :4 if split else 3]
    w = np.zeros(len(t))
    w[use] = np.linalg.pinv(design)[1]
    return w


def observations(background, matched):
    with np.load(background, allow_pickle=False) as src:
        b = dict(src)
    with ZipFile(matched) as z:
        nets = pd.read_csv(z.open('networks.csv'))
        with np.load(BytesIO(z.read('pixels.npz')), allow_pickle=False) as px:
            if not np.array_equal(px['Up_xy'], b['xy'][b['shore']]):
                raise ValueError('Shore coordinates differ')
            for orb in ORBITS:
                src = nets[(nets.period == 'full') & (nets.orbit == orb)].source.item()
                if (src != str(b[orb+'_source']) or
                        not np.array_equal(px[orb+'_full_dates'], b[orb+'_dates'])):
                    raise ValueError('Incompatible orbit data for '+orb)
            b['along'] = px['Up_along_m']
            b['side'] = px['Up_side_m']
    return b


def averages(groups, size):
    n = np.array([len(g) for g in groups])
    if (n == 0).any():
        raise ValueError('Empty spatial group')
    return csr_matrix((np.repeat(1/n, n), np.concatenate(groups), np.r_[0, n.cumsum()]),
                      shape=(len(groups), size))


def geometry(b, load, bank):
    """Reproduce the buffered shore vs inland comparison from the background experiment."""
    xy, r, s = b['xy'], b['side'], b['along']
    good = np.ones(len(xy), bool)
    for orb in ORBITS:
        good &= (b[orb+'_mean_coh'] >= .45) & np.isfinite(b[orb+'_mm']).all(axis=0)
    shore_idx = np.flatnonzero(b['shore'])
    centers = np.arange(75, 27300, 150)
    bins = []
    for offset in (15, 75):
        use = (r >= offset) & (r < offset+40)
        bins.append([shore_idx[use & (s >= k-75) & (s < k+75)] for k in centers])
    supported = np.array([min(len(l), len(h)) >= 15 for l, h in zip(*bins)])
    supported &= abs(centers-5110.76) > 375
    axis = centers[supported]
    shore = sum(averages([v for v, valid in zip(groups, supported) if valid], len(xy))
                for groups in bins)*.5
    if not good[shore.indices].all():
        raise ValueError('Invalid pixels in the fixed shore sample')
    normals = bank[['normal_e', 'normal_n']].values
    line = bank[['east_m', 'north_m']].values
    near = cKDTree(line).query(xy)[1]
    side = ((xy-line[near])*normals[near]).sum(1)
    source = np.column_stack((load['east'], load['north']))
    dry = cKDTree(source).query(xy)[0] > 200
    eligible = good & b['regular'] & ~b['shore'] & (side > 200) & dry
    normal = np.column_stack([np.interp(axis, bank.s_m, col) for col in normals.T])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    ids = np.flatnonzero(eligible)
    tree = cKDTree(xy[ids])
    controls = {}
    for distance in (500, 1000, 2000):
        groups = tree.query_ball_point(shore@xy+distance*normal, 220)
        if min(map(len, groups)) < 8:
            raise ValueError(f'Insufficient inland controls at {distance} m')
        controls[distance] = averages([ids[g] for g in groups], len(xy))
    tr = Transformer.from_crs(4326, 32642, always_xy=True)
    outside = ((xy < tr.transform(68.412, 40.272)) | (xy > tr.transform(68.514, 40.390))).any(1)
    bg = outside & good & b['regular']
    sector = np.select([normal[:, 0] < -.8, normal[:, 0] > .8, normal[:, 1] > .8],
                       ['west', 'east', 'north'], default='oblique')
    return axis, sector, shore, controls, bg


def spatial_filter(xy, elevation, bg, contrast, kind):
    """Apply the same linear background fit to the measurements and predictions."""
    if kind == 'native':
        return lambda v: contrast @ v
    x, y = ((xy-xy.mean(0))/1000).T
    terms = [np.ones(len(x)), x, y]
    if kind == 'height':
        terms.append((elevation-np.mean(elevation[bg]))/10)
    elif kind == 'quadratic':
        terms.extend([x*x, x*y, y*y])
    elif kind != 'plane':
        raise ValueError(kind)
    design = np.column_stack(terms)
    if np.linalg.matrix_rank(design[bg]) != len(terms):
        raise ValueError('Background fit is rank deficient')
    transfer = (contrast@design) @ np.linalg.pinv(design[bg])
    return lambda v: contrast@v - transfer@v[bg]


def rmse(v):
    return np.sqrt(np.mean(np.square(v)))


def parameter_scan(observed, vertical, radial):
    """Compare fixed physical parameters and transfer each orbit's best fit to the other."""
    grid = []
    preds = []
    for nu in POISSON:
        for modulus in MODULI:
            h, _, u = displacement(np.ones(3), modulus, nu)
            pred = u*vertical + h*radial
            preds.append(pred)
            grid.append([modulus, nu, rmse(pred-observed), *[rmse(e) for e in pred-observed],
                         *np.median(pred, axis=1)])
    table = pd.DataFrame(grid, columns=['E_GPa','nu','joint_rmse','ASC_rmse','DESC_rmse',
                                        'ASC_median','DESC_median'])
    scores = []
    for train, test in [(0, 1), (1, 0)]:
        i = table[ORBITS[train]+'_rmse'].idxmin()
        scores.append([ORBITS[train], ORBITS[test], *grid[i][:2],
                       rmse(preds[i][test]-observed[test]), rmse(observed[test])])
    return table, pd.DataFrame(scores, columns=['train','test','E_GPa','nu','test_rmse','null_rmse'])


def increment_screen(b, orb, contrast, bg, shore):
    """Inspect native increments for large excursions. SBAS epochs cannot test closure."""
    dates = b[orb+'_dates']
    mm = b[orb+'_mm']
    xy = b['xy']
    design = np.column_stack([np.ones(len(xy)), (xy-xy.mean(0))/1000])
    fit = np.linalg.pinv(design[bg])
    cycle_mm = 1000*299792458/(2*5.405e9)
    rows = []
    for i, (start, end) in enumerate(zip(dates[:-1], dates[1:])):
        if start < np.datetime64('2018-01-01') or (end-start).astype(int) != 12:
            continue
        change = mm[i+1].astype(float)-mm[i]
        residual = change-design@(fit@change[bg])
        v = residual[shore]
        # A large jump may originate in several processes, including true displacement.
        rows.append([orb, str(start), str(end), start < EVENT <= end,
                     np.median(contrast@residual), np.percentile(abs(v), 95),
                     np.mean(abs(v) >= .5*cycle_mm), np.mean(abs(v) >= .9*cycle_mm)])
    return rows


def run(b, load, bank, step, out):
    xy = b['xy']
    axis, sector, shore, ctrl, bg = geometry(b, load, bank)
    basis = response_basis(load, xy, step)
    enu = displacement(basis)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/'surface.npz', xy=xy, enu_mm=enu, background=bg,
                        shore=b['shore'], regular=b['regular'])
    profile = pd.DataFrame(dict(s_m=axis, sector=sector, east_m=(shore@xy)[:, 0],
                                north_m=(shore@xy)[:, 1]))
    for k, name in enumerate(['east', 'north', 'up']):
        profile[name+'_shore_mm'] = (shore@enu)[:, k]
        profile[name+'_contrast_mm'] = ((shore-ctrl[1000])@enu)[:, k]
    summary, controls, projections, increments = [], [], [], []
    for orb in ORBITS:
        increments.extend(increment_screen(b, orb, shore-ctrl[1000], bg, b['shore']))
        dates = b[orb+'_dates']
        los = los_vector(b[orb+'_incidence_deg'], b[orb+'_look_az_deg'])
        observed = b[orb+'_mm'].T
        vertical = basis[:, 2]*los[:, 2]
        horizontal = (basis[:, :2]*los[:, :2]).sum(1)
        forward = enu*los
        for dist, kind in [(k, 'plane') for k in ctrl]+[(1000, k) for k in
                                                        ('native', 'height', 'quadratic')]:
            transform = spatial_filter(xy, b[orb+'_ele_m'], bg, shore-ctrl[dist], kind)
            series = transform(observed)
            fields = transform(forward)
            predicted = fields.sum(1)
            if not np.isfinite(series).all():
                raise ValueError('Non-finite LOS series')
            for days in WINDOWS:
                weights = step_weights(dates, EVENT, days)
                if weights is None:
                    raise ValueError(f'Insufficient {orb} dates for {days} days')
                measured = series@weights
                summary.append([orb, dist, kind, days, len(axis), np.median(measured),
                                np.median(predicted), np.median(fields[:, 2]), rmse(measured),
                                rmse(measured-fields[:, 2]), rmse(measured-predicted),
                                np.corrcoef(measured, predicted)[0, 1],
                                np.count_nonzero(measured*predicted > 0)])
                if dist != 1000 or kind != 'plane':
                    continue
                times = np.arange(np.datetime64('2018-01-01'), EVENT-np.timedelta64(days, 'D'),
                                  np.timedelta64(12, 'D'))
                for date in [*times, EVENT]:
                    w = step_weights(dates, date, days)
                    if w is not None:
                        val = series@w
                        controls.append([orb, days, str(date), np.median(val),
                                         rmse(val), rmse(val-predicted)])
                if days == 90:
                    projections.append((measured, transform(vertical), transform(horizontal)))
                    profile[orb+'_observed'] = measured
                    profile[orb+'_model'] = predicted
                    for k, name in enumerate(['east', 'north', 'up']):
                        profile[orb+'_'+name] = fields[:, k]
    jumps = pd.DataFrame(increments, columns='orbit start end crosses_event contrast_mm '
                         'p95_abs_shore_mm fraction_half_cycle fraction_90pct_cycle'.split())
    scan, transfer = parameter_scan(*map(np.stack, zip(*projections)))
    results = pd.DataFrame(summary, columns='orbit inland_m correction days n obs_mm model_mm '
                           'vertical_only_mm null_rmse vertical_rmse model_rmse corr sign_agree'.split())
    tests = pd.DataFrame(controls, columns='orbit days date median_mm null_rmse model_rmse'.split())
    for name, data in [('profiles', profile), ('sensitivity', results), ('parameters', scan),
                       ('transfer', transfer), ('controls', tests), ('increments', jumps)]:
        data.to_csv(out/(name+'.csv'), index=False, float_format='%.7f')
    print(results.query("inland_m==1000 and days==90").round(3).to_string(index=False))
    print(scan.nsmallest(1, 'joint_rmse').round(3).to_string(index=False))
    print(transfer.round(3).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', type=Path, required=True)
    parser.add_argument('--matched', type=Path, required=True)
    parser.add_argument('--load', type=Path, required=True)
    parser.add_argument('--step', type=float, default=40)
    parser.add_argument('--bank', type=Path, default=BANK)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.load, allow_pickle=False) as load:
        run(observations(args.background, args.matched), load, pd.read_csv(args.bank),
            args.step, args.out)
