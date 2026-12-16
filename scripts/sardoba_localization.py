"""Retrospective near-minus-far contrasts from cutoff-specific cached SBAS inversions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from sardoba_land import LAND, on_land
from sardoba_replay import CUTOFFS, decompose, load_orbit, solve
from sardoba_scan import BANK, contrasts
from sardoba_sections import SITES, statistics

LENGTHS = (100, 150, 200)
WIDTHS = (30, 40, 50)
PRIMARY = (150, 40)


def coordinates(orbit, bank, runs, other=None):
    points = orbit['xy'][orbit['shore']]
    xy = bank[['east_m', 'north_m']].values
    dist, j = cKDTree(xy).query(points)
    diff = points-xy[j]
    ne, nn = bank.normal_e.values[j], bank.normal_n.values[j]
    side = diff[:, 0]*ne + diff[:, 1]*nn
    along = bank.s_m.values[j] + diff[:, 0]*nn - diff[:, 1]*ne
    valid = ((bank.dry.values[j] == 1) & on_land(points, runs) & (dist <= 120)
             & (along >= 0) & (along <= bank.s_m.iloc[-1]))
    if other is not None:
        distance, k = cKDTree(other['xy']).query(points)
        valid &= (distance <= 20) & on_land(other['xy'][k], runs)
    return along, side, valid


def zones(frame):
    """Merge top 5% absolute scores with overlapping support, never across a data gap."""
    supported = frame.score_mm.notna().to_numpy()
    indices = np.flatnonzero(frame.rank_abs <= np.ceil(supported.sum()*.05))
    length = frame.length_m.iloc[0]
    groups = []
    for i in indices:
        if groups:
            j = groups[-1][-1]
            if frame.s_m.iloc[i]-frame.s_m.iloc[j] < 2*length and supported[j:i+1].all():
                groups[-1].append(i)
                continue
        groups.append([i])
    rows = []
    for group in groups:
        peak = frame.iloc[group].score_mm.abs().to_numpy().argmax()
        row = frame.iloc[group[peak]]
        rows.append(dict(first_m=frame.s_m.iloc[group[0]], last_m=frame.s_m.iloc[group[-1]],
                         n_selected=len(group), peak_m=row.s_m, peak_mm=row.score_mm,
                         rank_abs=row.rank_abs))
    return sorted(rows, key=lambda r: r['rank_abs'])


def measure(dates, values, coh, geometry, centers, meta, *, primary_out=None):
    along, side, valid = geometry
    good = valid & (coh >= .40) & np.isfinite(values).all(axis=0)
    tables, series = [], []
    for width in WIDTHS:
        # Equal weight to the two halves of each strip, even if pixel counts differ.
        bands = []
        for start in (15, 115-width):
            for low in (start, start+width/2):
                use = good & (side >= low) & (side < low+width/2)
                bands.append((values[:, use], along[use]))
        for length in LENGTHS:
            frame = pd.DataFrame(dict(s_m=centers, length_m=length, width_m=width, **meta))
            changes, rates, curves = [], [], []
            for v, x in bands:
                support, delta = contrasts(v, x, centers, length)
                matrix = np.full((len(dates), len(centers)), np.nan)
                matrix[:, support] = delta
                change, rate = statistics(dates, matrix)
                changes.append(change)
                rates.append(rate)
                curves.append(matrix)
            # Keep endpoint medians per half-strip before averaging, as in the original scan.
            frame['near_mm'] = np.mean(changes[:2], axis=0)
            frame['far_mm'] = np.mean(changes[2:], axis=0)
            frame['score_mm'] = frame.near_mm-frame.far_mm
            frame['rate_mmyr'] = np.mean(rates[:2], axis=0)-np.mean(rates[2:], axis=0)
            frame['rank_abs'] = frame.score_mm.abs().rank(method='min', ascending=False)
            frame['rank_rate'] = frame.rate_mmyr.abs().rank(method='min', ascending=False)
            frame['n_supported'] = frame.score_mm.count()
            tables.append(frame)
            if (length, width) == PRIMARY:
                if primary_out is not None:
                    primary_out['halves'] = np.stack(curves).astype('f4')
                for center, site in SITES.items():
                    k = np.flatnonzero(centers == center).item()
                    series.append(pd.DataFrame(dict(date=dates, site=site, s_m=center,
                        near_mm=(curves[0][:, k]+curves[1][:, k])/2,
                        far_mm=(curves[2][:, k]+curves[3][:, k])/2, **meta)))
    table = pd.concat(tables, ignore_index=True)
    common = table.groupby('s_m').score_mm.transform('count') == len(tables)
    table['rank_common'] = table.score_mm.abs().where(common).groupby(
        [table.length_m, table.width_m]).rank(method='min', ascending=False)
    table['n_common'] = int(common.sum()//len(tables))
    return table, pd.concat(series, ignore_index=True)


def evaluate(asc, desc, bank, out):
    import matplotlib.pyplot as plt

    centers = np.arange(150, bank.s_m.iloc[-1]-149, 25)
    runs = pd.read_csv(LAND)
    geom = dict(ASC=coordinates(asc, bank, runs), DESC=coordinates(desc, bank, runs),
                Up=coordinates(asc, bank, runs, desc))
    frames, tracks, groups, networks = [], [], [], []
    for cutoff in CUTOFFS:
        a, d = solve(asc, cutoff), solve(desc, cutoff)
        networks.extend([a[3], d[3]])
        times, up, quality, max_span = decompose(asc, desc, a, d)
        for key, data, result in [('ASC', asc, a), ('DESC', desc, d), ('Up', asc, None)]:
            if result is None:
                dates, v, coh = times, up, quality
            else:
                idx = data['shore']
                dates, v, coh = result[0], result[1][:, idx], result[2][idx]
            meta = dict(cutoff=cutoff, component=key, n_dates=len(dates), last=str(dates[-1]),
                        max_desc_span_days=max_span if key == 'Up' else np.nan)
            table, series = measure(dates, v, coh, geom[key], centers, meta)
            frames.append(table)
            tracks.append(series)
            for (length, width), part in table.groupby(['length_m', 'width_m']):
                for i, item in enumerate(zones(part), 1):
                    groups.append(dict(**meta, length_m=length, width_m=width, zone_rank=i, **item))
            print(cutoff, key, 'centers common to all geometries:', table.n_common.iloc[0])
    profiles = pd.concat(frames, ignore_index=True)
    primary = profiles[(profiles.length_m == 150) & (profiles.width_m == 40)]
    if not primary.score_mm.notna().any():
        raise ValueError('No supported primary windows')
    site_table = profiles[profiles.s_m.isin(SITES)].copy()
    site_table.insert(0, 'site', site_table.s_m.map(SITES))
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in [('sites', site_table), ('series', pd.concat(tracks, ignore_index=True)),
                        ('zones', pd.DataFrame(groups)), ('networks', pd.DataFrame(networks))]:
        frame.to_csv(out/f'{name}.csv', index=False, float_format='%.6f')
    profiles.to_csv(out/'profiles.csv.gz', index=False, float_format='%.6f')
    (out/'method.txt').write_text(
        "Exploratory, retrospective analysis. Full-stack upstream processing and 2020 shoreline shared. "
        "Native ASC and DESC LOS and derived Up are not independent replications. "
        "Minimum mean coherence 0.4, buffered land, >=3 pixels per 50 m segment per half-strip. "
        "Near [15,15+w), far [115-w,115) m. Equal weights for halves. Each half uses the "
        "last minus first three-date medians of following minus preceding cell displacement. "
        "score_mm = near_mm - far_mm. Series averages halves before endpoint selection. "
        "Rate from OLS. Primary cell length 150 m and strip width 40 m. Ranks by absolute value. "
        "Common ranks use centers supported in all nine geometries within one cutoff and component. "
        "Zones join the top ceil(5% of supported centers), merging overlapping windows transitively "
        "within continuous coverage. Bounds are selected centers, not physical damage limits. "
        "G2+50 is 5150 m from A. Blank entries indicate missing support or inapplicable fields.\n")
    g2 = site_table[(site_table.site == 'G2') & (site_table.length_m == 150) & (site_table.width_m == 40)]
    print(g2[['cutoff','component','score_mm','rank_abs','n_supported','rank_common','n_common']].round(2).to_string(index=False))
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, layout='constrained')
    for ax, component in zip(axes, ['ASC', 'DESC', 'Up']):
        for cutoff, color in zip(CUTOFFS, ['#557ea1','#21877a','#b28226','#90436a','#272f42']):
            part = primary[(primary.component == component) & (primary.cutoff == cutoff)]
            ax.plot(part.s_m/1000, part.score_mm, label=cutoff[:4], color=color, lw=.95)
        ax.axvline(5.1, color='#c53325', ls='--')
        ax.axhline(0, color='grey', lw=.5)
        ax.set_ylabel(component+' (mm)')
    axes[0].legend(ncol=5, frameon=False)
    axes[0].set_title('Near minus far settlement contrast   |   G2 dashed   |   2020 through April')
    axes[-1].set_xlabel('Distance from A along 2020 shoreline (km)')
    fig.savefig(out/'localization.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orbit-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    bank = pd.read_csv(BANK)
    # Include all 115 m plus a margin for matching DESC to ASC.
    asc, desc = [load_orbit(args.orbit_dir, args.cache, k, bank, shore_radius=140)
                 for k in ('ASC', 'DESC')]
    evaluate(asc, desc, bank, args.out_dir)
