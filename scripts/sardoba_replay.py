"""Re-invert cached Sardoba pairs through each cutoff, conditional on upstream processing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from run_sbas_2d import invert_sbas
from sardoba_scan import BANK, PROJECT, contrasts
from sardoba_land import LAND, on_land

SITE = "sardoba_breach_2020"
CUTOFFS = ["2016-12-31", "2017-12-31", "2018-12-31", "2019-12-31", "2020-04-30"]
CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'burst_sites.json'


def cache_blocks(root, count):
    matches = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(folder.glob("pairs_*.npz"))
        if not files:
            continue
        spans = [tuple(map(int, p.stem.split('_')[1:])) for p in files]
        if spans[-1][1] == count and [a for a, b in spans] == [0]+[b for a, b in spans[:-1]]:
            matches.append(list(zip(files, spans)))
    if len(matches) != 1:
        raise ValueError(f"Expected one complete cache with {count} pairs, found {len(matches)}")
    return matches[0]


def load_orbit(folder, root, orbit, bank, *, shore_radius=110):
    # The original NPZ format has indices but no dates. Verify against the matching
    # orbit NetCDF via grid, pair count and full-stack coherence on retained pixels.
    path = folder / f"{SITE}_{orbit}_sbas_16m.nc"
    with xr.open_dataset(path) as ds:
        if (ds.attrs.get("site") != SITE or ds.attrs.get("orbit") != orbit
                or ds.attrs.get("inversion") != "finite-connected-v1" or ds.attrs["epsg"] != 32642):
            raise ValueError(f"Incompatible orbit file {path}")
        dates = ds.date.values.astype('datetime64[D]')
        if np.isnat(dates).any() or not (np.diff(dates).astype(int) > 0).all():
            raise ValueError("Invalid date axis")
        count = int(ds.attrs["n_pairs"])
        x, y = ds.x.values, ds.y.values
        grid = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
        tree = cKDTree(bank[['east_m', 'north_m']].values)
        dist, _ = tree.query(grid, distance_upper_bound=shore_radius)
        cfg = json.loads(CONFIG.read_text())['sites'][SITE]
        ref = np.linalg.norm(grid-PROJECT(*cfg['ref_lonlat']), axis=1) <= cfg['ref_radius_m']
        lo, hi = PROJECT(68.412, 40.272), PROJECT(68.514, 40.390)
        outside = ((grid < lo) | (grid > hi)).any(axis=1)
        # Deterministic spatial sample chosen before any coherence filtering.
        bg = np.zeros(len(grid), bool)
        candidates = np.flatnonzero(outside)
        bg[candidates[::max(1, len(candidates)//50000)]] = True
        idx = np.flatnonzero((dist <= shore_radius) | ref | bg)
        def field(name):
            return ds[name].transpose('y', 'x').values.ravel()[idx]
        inc, az = np.deg2rad(field('incidence_deg')), np.deg2rad(field('look_az_deg'))
        expected = field('mean_coh')
        data = dict(dates=dates, xy=grid[idx], ref=ref[idx], bg=bg[idx],
                    shore=dist[idx] <= shore_radius, resolved=ds.trend_resolved.values == 1,
                    vertical=np.cos(inc), east=-np.sin(inc)*np.sin(az),
                    source=ds.attrs.get('source_sha256'), orbit=orbit)
    pairs = np.empty((count, 2), int)
    los = np.empty((count, len(idx)), 'f4')
    coh = np.empty_like(los)
    blocks = cache_blocks(root, count)
    for file, (a, b) in blocks:
        with np.load(file, allow_pickle=False) as block:
            if not np.array_equal(x, block['x']) or not np.array_equal(y, block['y']):
                raise ValueError(f"Wrong grid in {file}")
            edges = block['pairs']
            if edges.shape != (b-a, 2) or edges.dtype.kind not in "iu":
                raise ValueError(f"Bad edges in {file}")
            pairs[a:b] = edges
            for key, dest in [('los', los), ('coh', coh)]:
                array = block[key]
                if array.shape != (b-a, len(y), len(x)):
                    raise ValueError(f"Wrong shape in {file}")
                dest[a:b] = array.reshape(b-a, -1)[:, idx]
                del array
        print(f"{orbit} read {b}/{count} pairs")
    if (pairs.min() < 0 or pairs.max() >= len(dates) or not (pairs[:, 0] < pairs[:, 1]).all()
            or len(np.unique(pairs, axis=0)) != count):
        raise ValueError("Invalid acquisition indices")
    np.testing.assert_allclose(mean_coh(coh), expected, atol=1e-6, rtol=0, equal_nan=True)
    return dict(data, pairs=pairs, los=los, coh=coh, cache=blocks[0][0].parent.name)


def mean_coh(c):
    n = np.isfinite(c).sum(axis=0)
    return np.divide(np.nansum(c, axis=0, dtype=float), n, out=np.full(len(n), np.nan), where=n > 0)


def solve(data, cutoff, *, start=None):
    """Solve only edges whose two acquisitions are inside the inclusive interval."""
    keep = data['dates'] <= np.datetime64(cutoff)
    if start is not None:
        keep &= data['dates'] >= np.datetime64(start)
    dates = data['dates'][keep]
    select = keep[data['pairs']].all(axis=1)
    # The cache numbers acquisitions from the first date of the entire stack.
    pairs = (np.cumsum(keep)-1)[data['pairs'][select]]
    if len(dates) < 10 or len(pairs) < len(dates)-1:
        raise ValueError(f"Insufficient network at {cutoff}")
    coh = mean_coh(data['coh'][select])
    ref = data['ref'] & (coh >= .45)
    if ref.sum() < 15:
        raise ValueError(f"Insufficient reference pixels at {cutoff}")
    obs = data['los'][select].copy()
    anchor = np.nanmedian(obs[:, ref], axis=1)
    if not np.isfinite(anchor).all():
        raise ValueError("Unreferenced pair")
    obs -= anchor[:, None]
    cube, _ = invert_sbas(obs[:, None, :], pairs, len(dates), (coh >= .22)[None, :])
    disp = cube[:, 0]
    connected = np.isfinite(disp).all(axis=0)
    ref &= connected
    bg = data['bg'] & connected & (coh >= .45)
    if ref.sum() < 15 or bg.sum() < 500:
        raise ValueError(f"Insufficient connected reference or background at {cutoff}")
    xy = data['xy']
    design = np.column_stack([np.ones(len(xy)), (xy-xy.mean(axis=0))/1000])
    G = design[bg]
    for row in disp:
        z = row[bg]
        coef = np.linalg.lstsq(G, z, rcond=None)[0]
        res = z-G@coef
        dev = abs(res-np.median(res))
        mad = np.median(dev)*1.4826
        good = dev <= 3*mad
        if mad > 1e-3 and good.sum() >= 150:
            coef = np.linalg.lstsq(G[good], z[good], rcond=None)[0]
        row -= design@coef
        row -= np.median(row[ref])
    qc = dict(cutoff=cutoff, orbit=data['orbit'], first=str(dates[0]), last=str(dates[-1]),
              dates=len(dates), pairs=len(pairs), ref=int(ref.sum()), background=int(bg.sum()),
              unresolved=int((~data['resolved'][keep]).sum()), cache=data['cache'], source=data['source'])
    return dates, disp, coh, qc


def decompose(asc, desc, a, d):
    ta, va, ca, _ = a
    td, vd, cd, _ = d
    keep = (ta >= td[0]) & (ta <= td[-1])
    times = ta[keep]
    if len(times) < 10:
        raise ValueError("Too few common dates")
    left = np.searchsorted(td, times, side="right")-1
    right = np.searchsorted(td, times)
    span = (td[right]-td[left]).astype(float)
    weight = ((times-td[left]).astype(float)/np.maximum(span, 1))[:, None]
    i = np.flatnonzero(asc['shore'])
    dist, j = cKDTree(desc['xy']).query(asc['xy'][i])
    av, ae = asc['vertical'][i], asc['east'][i]
    dv, de = desc['vertical'][j], desc['east'][j]
    det = av*de-ae*dv
    usable = (dist <= 20) & (abs(det) > .1)
    det = np.where(usable, det, np.nan)
    los_a = va[keep][:, i]
    los_d = (1-weight)*vd[left][:, j]+weight*vd[right][:, j]
    up = (de*(los_a-los_a[0])-ae*(los_d-los_d[0]))/det
    return times, up, np.minimum(ca[i], cd[j]), int(span.max())


def profile(times, values, coherence, xy, bank, centers):
    dist, j = cKDTree(bank[['east_m', 'north_m']].values).query(xy)
    delta = xy-bank[['east_m', 'north_m']].values[j]
    ne, nn = bank.normal_e.values[j], bank.normal_n.values[j]
    side = delta[:, 0]*ne+delta[:, 1]*nn
    along = bank.s_m.values[j]+delta[:, 0]*nn-delta[:, 1]*ne
    good = ((dist <= 85) & (side >= 15) & (side < 65) & (bank.dry.values[j] == 1)
            & (coherence >= .4) & np.isfinite(values).all(axis=0))
    valid, diff = contrasts(values[:, good], along[good], centers)
    if not valid.any():
        raise ValueError("No supported windows")
    series = np.full((len(times), len(centers)), np.nan)
    series[:, valid] = diff
    # Two 150 m contrasts 150 m apart share the same middle cell.
    curvature = np.full_like(series, np.nan)
    curvature[:, 3:-3] = (series[:, 6:]-series[:, :-6])/1.5**2
    t = (times-times[0]).astype(float)/365.25
    t -= t.mean()
    frame = pd.DataFrame(dict(s_m=centers))
    for key, matrix in [('contrast', series), ('curvature', curvature)]:
        change = np.median(matrix[-3:], axis=0)-np.median(matrix[:3], axis=0)
        slope = t@matrix/(t@t)
        frame[key] = change
        frame[key+'_rate'] = slope
        frame[key+'_rank'] = frame[key].abs().rank(method='min', ascending=False)
    return frame, series, curvature


def evaluate(asc, desc, bank, out):
    import matplotlib.pyplot as plt
    centers = np.arange(150, bank.s_m.iloc[-1]-149, 25)
    # Freeze the three centers from the original A-H scan, without peak searching.
    sites = {'G2': 5100, 'C7600': 7600, 'C8650': 8650}
    profiles, qc, series = [], [], []
    masks = pd.read_csv(LAND)
    dry = {k: on_land(o['xy'][o['shore']], masks) for k, o in [('ASC', asc), ('DESC', desc)]}
    _, idx = cKDTree(desc['xy']).query(asc['xy'][asc['shore']])
    dry['Up'] = dry['ASC'] & on_land(desc['xy'][idx], masks)
    for end in CUTOFFS:
        a, d = solve(asc, end), solve(desc, end)
        times, up, coh, span = decompose(asc, desc, a, d)
        qc.extend([a[3], d[3]])
        for key, data, result in [('ASC', asc, a), ('DESC', desc, d), ('Up', asc, None)]:
            shore = data['shore']
            if result is None:
                dates, values, quality = times, up, coh
            else:
                dates, values, quality = result[0], result[1][:, shore], result[2][shore]
            for label in ("transect", "land_3x3"):
                masked = quality if label == "transect" else np.where(dry[key], quality, np.nan)
                frame, delta, curve = profile(dates, values, masked, data['xy'][shore], bank, centers)
                frame['site'] = frame.s_m.map({s: name for name, s in sites.items()})
                frame['n_contrast'] = frame.contrast.count()
                frame['n_curvature'] = frame.curvature.count()
                profiles.append(frame.assign(mask=label, cutoff=end, component=key, last=str(dates[-1]),
                                             n_dates=len(dates), max_desc_span_days=span if key == 'Up' else None))
                for name, center in sites.items():
                    k = np.flatnonzero(centers == center).item()
                    series.append(pd.DataFrame(dict(mask=label, cutoff=end, component=key, site=name,
                                                    date=dates, contrast=delta[:, k], curvature=curve[:, k])))
        print(f"{end} ASC {len(a[0])}, DESC {len(d[0])}, Up {len(times)} dates")
    all_rows = pd.concat(profiles, ignore_index=True)
    selected = all_rows.dropna(subset=['site'])
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in [('profiles', all_rows), ('sites', selected), ('networks', pd.DataFrame(qc)),
                        ('series', pd.concat(series, ignore_index=True))]:
        frame.to_csv(out/f'{name}.csv', index=False, float_format='%.6f')
    (out/'method.txt').write_text(
        "Separate SBAS fits on cached pairs with both dates through the cutoff. "
        "Full-stack upstream processing and the 2020 shoreline remain shared. "
        "G2 and comparison centers were selected retrospectively. No prospective validation.\n"
        "transect uses the original dry transect flags. land_3x3 also requires a dry Sentinel-2 "
        "neighborhood at each radar pixel center, on both grids for Up.\n"
        "Native LOS by orbit, Up on ASC dates bracketed by DESC. All include unresolved epochs. "
        "Fixed 40 m offset, minimum mean coherence 0.40, 25 m center spacing. "
        "Contrast = forward minus preceding 150 m cell (mm). Curvature = "
        "(forward - 2*central + preceding) / 1.5^2 (mm per (100 m)^2). "
        "Changes use last minus first three-date medians. Rates are OLS per year. "
        "Ranks use absolute changes among supported overlapping centers. Missing values indicate no support.\n")
    selected = selected[selected['mask'] == 'land_3x3']
    print(selected[selected.component == 'Up'].round(2).to_string(index=False))
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey='row')
    for col, key in enumerate(['ASC', 'DESC', 'Up']):
        axes[0, col].set_title(key if key == 'Up' else key+' LOS')
        for site, color in zip(sites, ['#9e3929', '#215b77', '#428368']):
            part = selected[(selected.component == key) & (selected.site == site)]
            for ax, metric in zip(axes[:, col], ['contrast', 'curvature']):
                ax.plot(part.cutoff.str[:4], part[metric], 'o-', label=site, color=color)
        for ax in axes[:, col]:
            ax.axhline(0, lw=.6, color='gray')
            ax.grid(axis='y', alpha=.2)
    axes[0, 0].set_ylabel("Contrast change (mm)")
    axes[1, 0].set_ylabel("Curvature change (mm / (100 m)²)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Sardoba  |  Separate SBAS fits through each cutoff  |  2020 ends in April')
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orbit-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    bank = pd.read_csv(BANK)
    asc, desc = [load_orbit(args.orbit_dir, args.cache, orbit, bank) for orbit in ('ASC', 'DESC')]
    if asc['cache'] == desc['cache']:
        raise ValueError("Both orbits mapped to the same cache")
    evaluate(asc, desc, bank, args.out_dir)


if __name__ == '__main__':
    main()
