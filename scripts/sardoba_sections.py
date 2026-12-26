"""Across-bank deformation from the saved connected 2D solution, before the breach."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from sardoba_land import LAND, on_land
from sardoba_scan import BANK, BREACH_DATE, contrasts

SITE = 'sardoba_breach_2020'
SITES = {5100: 'G2', 5150: 'G2+50', 7600: 'C7600', 8650: 'C8650'}
BANDS = [(15, 65)] + [(start, start+20) for start in range(15, 115, 20)]


def geometry(ds, desc, bank, runs):
    xy = bank[['east_m', 'north_m']].values
    grid = np.column_stack([a.ravel() for a in np.meshgrid(ds.x.values, ds.y.values)])
    dist, j = cKDTree(xy).query(grid, distance_upper_bound=120)
    idx = np.flatnonzero(np.isfinite(dist))
    j = j[idx]
    points = grid[idx]
    diff = points-xy[j]
    ne, nn = bank.normal_e.values[j], bank.normal_n.values[j]
    side = diff[:, 0]*ne + diff[:, 1]*nn
    along = bank.s_m.values[j] + diff[:, 0]*nn - diff[:, 1]*ne
    # Check both native pixel centers before using the resampled DESC component.
    native = np.column_stack([desc.indexes[k].get_indexer(points[:, i], method='nearest',
                                                          tolerance=20.) for i, k in enumerate(('x', 'y'))])
    other = np.column_stack([desc.x.values[native[:, 0]], desc.y.values[native[:, 1]]])
    good = ((native >= 0).all(axis=1) & (np.linalg.norm(points-other, axis=1) <= 20)
            & on_land(points, runs) & on_land(other, runs) & (bank.dry.values[j] == 1)
            & (side >= 15) & (side < 115) & (along >= 0) & (along <= bank.s_m.iloc[-1]))
    for key in ['coh_asc', 'coh_desc']:
        good &= ds[key].transpose('y', 'x').values.ravel()[idx] >= .4
    return idx[good], along[good], side[good]


def statistics(dates, series):
    if len(dates) < 10:
        raise ValueError("Too few pre-event epochs")
    t = (dates-dates[0]).astype(float)/365.25
    t -= t.mean()
    return (np.median(series[-3:], axis=0)-np.median(series[:3], axis=0),
            (t @ series)/(t @ t))


def measure(dates, data, along, side, centers, restricted):
    """Use the same spatial support for both components and both epoch selections."""
    if restricted.sum() < 10:
        raise ValueError("Fewer than ten resolved epochs with DESC span <=24 days")
    common = np.isfinite(data).all(axis=(0, 1))
    profiles, records = [], []
    for low, high in BANDS:
        use = common & (side >= low) & (side < high)
        pos = np.argsort(along[use])
        s = along[use][pos]
        # Section at a 25 m step: a 100 m alongshore mean, not independent pixels.
        edges = np.searchsorted(s, centers[:, None]+[-50, 0, 50])
        supported = (np.diff(edges, axis=1) >= 3).all(axis=1)
        i, _, j = edges[supported].T
        frame = pd.DataFrame(dict(s_m=centers, low_m=low, high_m=high,
                                  n_pixels=edges[:, 2]-edges[:, 0], supported=supported))
        for key, values in zip(['up', 'east'], data):
            v = values[:, use][:, pos]
            sums = np.c_[np.zeros(len(dates)), np.cumsum(v, axis=1, dtype=float)]
            mean = (sums[:, j]-sums[:, i])/(j-i)
            valid, delta = contrasts(v, s, centers)
            frame['contrast_supported'] = valid
            for suffix, mask in [('', np.ones(len(dates), bool)), ('_filtered', restricted)]:
                for label, accepted, matrix in [('', supported, mean), ('_contrast', valid, delta)]:
                    change, trend = statistics(dates[mask], matrix[mask])
                    frame.loc[accepted, key+label+'_mm'+suffix] = change
                    frame.loc[accepted, key+label+'_mmyr'+suffix] = trend
            for center, name in SITES.items():
                if center in centers[valid]:
                    values_at_site = delta[:, np.searchsorted(centers[valid], center)]
                    records.append(pd.DataFrame(dict(site=name, s_m=center, low_m=low, high_m=high,
                                                     date=dates, component=key, filtered_in=restricted,
                                                     contrast_mm=values_at_site)))
        profiles.append(frame)
    result = pd.concat(profiles, ignore_index=True)
    if not records:
        raise ValueError("No supported site contrasts")
    # Only rank narrower strips over a shared set of centers across all bands.
    result['shared'] = result.groupby('s_m').contrast_supported.transform('all')
    for key in ['up', 'east']:
        change = result[key+'_contrast_mm'].abs()
        result[key+'_rank'] = change.groupby([result.low_m, result.high_m]).rank('min', ascending=False)
        result[key+'_shared_rank'] = change.where(result.shared).groupby(
            [result.low_m, result.high_m]).rank('min', ascending=False)
    return result, pd.concat(records, ignore_index=True)


def run(nc, out):
    import matplotlib.pyplot as plt

    bank = pd.read_csv(BANK)
    with xr.open_dataset(nc) as ds, xr.open_dataset(nc.with_name(f'{SITE}_DESC_sbas_16m.nc')) as desc:
        for source in (ds, desc):
            if (source.attrs.get('site') != SITE or source.attrs.get('epsg') != 32642
                    or source.attrs.get('inversion') != 'finite-connected-v1'):
                raise ValueError("Expected connected Sardoba product, EPSG:32642")
        if desc.attrs.get('orbit') != 'DESC':
            raise ValueError("Wrong DESC grid")
        idx, along, side = geometry(ds, desc, bank, pd.read_csv(LAND))
        dates = ds.date.values.astype('datetime64[D]')
        if np.isnat(dates).any() or not (np.diff(dates).astype(int) > 0).all():
            raise ValueError("Expected increasing acquisition dates")
        dates = dates[dates < np.datetime64(BREACH_DATE)]
        pre = ds.isel(date=slice(len(dates)))
        span = pre.desc_span_days.values
        filtered = (pre.trend_resolved.values == 1) & (span <= 24) & (span >= 0)
        data = np.empty((2, len(dates), len(idx)), dtype='f4')
        for i, key in enumerate(['disp_up_mm', 'disp_ew_mm']):
            data[i] = pre[key].transpose('date', 'y', 'x').values.reshape(len(dates), -1)[:, idx]
    centers = np.arange(150, bank.s_m.iloc[-1]-149, 25)
    table, series = measure(dates, data, along, side, centers, filtered)
    rows = table[table.s_m.isin(SITES)].copy()
    rows.insert(0, 'site', rows.s_m.map(SITES))
    counts = table.groupby(['low_m', 'high_m'])[['supported', 'contrast_supported', 'shared']].sum()
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out/'coverage.csv')
    for name, df in [('profiles', table), ('sites', rows), ('series', series)]:
        df.to_csv(out/f'{name}.csv', index=False, float_format='%.6f')
    (out/'method.txt').write_text(
        f"Connected 2D inversion, {len(dates)} pre-event dates through {dates[-1]}. "
        f"Filtered subset: {filtered.sum()} resolved dates with DESC span <=24 days. "
        "Both selections share the full inversion and the same pixels. East positive, Up positive. "
        "Distance inland from the Feb-Apr 2020 Sentinel-2 waterline, not surveyed crest coordinates. "
        "Both orbit centers require 3x3 land support, minimum coherence 0.4. "
        "Section mean over 100 m along bank. Contrast = following minus preceding 150 m mean. "
        "At least 3 pixels in every 50 m slice. Median last three minus first three dates, OLS rates. "
        "Absolute ranks among valid centers per band, shared ranks on their intersection. "
        "G2+50 denotes a shift from tested center 5100 m. Missing values indicate insufficient support.\n")
    print(counts)
    print(rows[['site','low_m','high_m','up_contrast_mm','east_contrast_mm','up_shared_rank']].round(2))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey='row')
    for col, key in enumerate(['up', 'east']):
        for site, color in zip(SITES.values(), ['#ac3a26', '#d9842c', '#276497', '#24816c']):
            f = rows[(rows.site == site) & (rows.high_m-rows.low_m == 20)]
            for ax, metric in zip(axes[:, col], [key+'_mmyr', key+'_contrast_mm']):
                ax.plot(f.low_m+10, f[metric], 'o-', color=color, label=site)
        axes[0, col].set_title(key.capitalize())
        axes[1, col].set_xlabel('Distance inland from waterline (m)')
        for ax in axes[:, col]:
            ax.axhline(0, color='gray', lw=.6)
            ax.grid(axis='y', alpha=.2)
    axes[0, 0].set_ylabel('Local rate (mm/yr)')
    axes[1, 0].set_ylabel('Adjacent-cell contrast change (mm)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out/'sections.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nc', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args()
    run(args.nc, args.out_dir)
