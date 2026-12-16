"""Compare fixed locations in two disjoint Sardoba pair networks.

This is a retrospective persistence test. Both intervals inherit upstream stack
processing, and site selection and the 2020 waterline use later information.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sardoba_localization import BANK, LAND, PRIMARY, coordinates, measure, zones
from sardoba_replay import SITE, decompose, load_orbit, solve

PERIODS = [('early', '2015-01-01', '2017-12-31'), ('late', '2018-01-01', '2020-04-30')]
CENTERS = [5050, 5100, 5150, 7600, 8650, 17450, 24750]
INDEX = ['component', 'length_m', 'width_m', 's_m']


def quality_flags(asc, desc, a_dates, d_dates, times):
    """Flag unresolved fits and long interpolation spans without changing the networks."""
    a = asc['resolved'][np.searchsorted(asc['dates'], a_dates)]
    d = desc['resolved'][np.searchsorted(desc['dates'], d_dates)]
    left = np.searchsorted(d_dates, times, side='right')-1
    right = np.searchsorted(d_dates, times)
    span_days = (d_dates[right]-d_dates[left]).astype(int)
    up = a[np.searchsorted(a_dates, times)] & d[left] & d[right] & (span_days <= 24)
    return {'ASC': a, 'DESC': d, 'Up': up}, span_days


def compare_periods(early, late):
    """Keep the early ranking intact. Match later scores at exactly the same centers."""
    columns = ['score_mm', 'rank_abs', 'rate_mmyr', 'rank_rate', 'n_supported']
    left, right = [frame[INDEX+columns] for frame in (early, late)]
    paired = left.merge(right, on=INDEX, how='outer', suffixes=('_early', '_late'), validate='1:1')
    shared = paired[['rate_mmyr_early', 'rate_mmyr_late']].notna().all(axis=1)
    group = [paired[k] for k in INDEX[:-1]]
    paired['paired_n'] = shared.groupby(group).transform('sum')
    for period in ['early', 'late']:
        magnitude = paired[f'rate_mmyr_{period}'].abs().where(shared)
        paired[f'paired_rate_rank_{period}'] = magnitude.groupby(group).rank('min', ascending=False)
    paired['rate_difference_mmyr'] = paired.rate_mmyr_late-paired.rate_mmyr_early
    return paired


def follow_peaks(early, paired):
    """Follow every original top-5% zone peak. Never replace a missing peak with a neighbor."""
    rows = []
    for keys, part in early.groupby(INDEX[:-1]):
        for i, zone in enumerate(zones(part.sort_values('s_m')), 1):
            rows.append(dict(zip(INDEX[:-1], keys), zone_rank=i, s_m=zone['peak_m'],
                             first_m=zone['first_m'], last_m=zone['last_m']))
    if not rows:
        raise ValueError('No eligible early zones')
    return pd.DataFrame(rows).merge(paired, on=INDEX, how='left', validate='1:1')


def common_pixels(early, late):
    """Columns are fixed geometry pixels, before period-specific coherence filtering."""
    def usable(item):
        _, values, coherence = item
        return (coherence >= .40) & np.isfinite(values).all(axis=0)

    return usable(early) & usable(late)


def save_pixels(out, asc, desc, geom, periods, networks):
    """Keep native full-stack LOS separate from the two pre-event inversions."""
    pixels = {}
    for key, data in [('ASC', asc), ('DESC', desc), ('Up', asc)]:
        along, side, valid = geom[key]
        pixels[key+'_xy'] = data['xy'][data['shore']][valid]
        pixels[key+'_along_m'] = along[valid]
        pixels[key+'_side_m'] = side[valid]
        pixels[key+'_matched'] = common_pixels(periods['early'][key], periods['late'][key])[valid]
        for label, part in periods.items():
            dates, values, coh = part[key]
            prefix = f'{label}_{key}'
            pixels[prefix+'_dates'] = dates
            pixels[prefix+'_mm'] = values[:, valid].astype('f4')
            pixels[prefix+'_coh'] = coh[valid]
        if key == 'Up':
            continue
        indices = np.flatnonzero(data['shore'])[valid]
        for field in ('vertical', 'east'):
            pixels[key+'_'+field] = data[field][indices]
        dates, disp, coh, qc = solve(data, '2020-12-31', start='2015-01-01')
        if dates[-1] < np.datetime64('2020-05-01'):
            raise ValueError(f'{key} has no post-event dates')
        networks.append(dict(period='full', **qc))
        pixels[key+'_full_dates'] = dates
        pixels[key+'_full_resolved'] = data['resolved'][np.searchsorted(data['dates'], dates)]
        pixels[key+'_full_mm'] = disp[:, indices].astype('f4')
        pixels[key+'_full_coh'] = coh[indices]
        del disp
    np.savez_compressed(out/'pixels.npz', **pixels)


def run(asc, desc, bank, out, *, matched=False):
    import matplotlib.pyplot as plt

    centers = np.arange(150, bank.s_m.iloc[-1]-149, 25)
    runs = pd.read_csv(LAND)
    geom = dict(ASC=coordinates(asc, bank, runs), DESC=coordinates(desc, bank, runs),
                Up=coordinates(asc, bank, runs, desc))
    frames, networks, periods = {}, [], {}
    archive = dict(s_m=centers, bands_m=np.array([[15, 35], [35, 55], [75, 95], [95, 115]]))
    for label, start, end in PERIODS:
        a = solve(asc, end, start=start)
        d = solve(desc, end, start=start)
        times, up, quality, _ = decompose(asc, desc, a, d)
        flags, span = quality_flags(asc, desc, a[0], d[0], times)
        archive[f'{label}_desc_span_days'] = span
        networks.extend([dict(period=label, **r[3]) for r in (a, d)])
        periods[label] = {}
        for key, data, result in [('ASC', asc, a), ('DESC', desc, d), ('Up', asc, None)]:
            if result is None:
                dates, values, coh = times, up, quality
            else:
                mask = data['shore']
                dates, values, coh = result[0], result[1][:, mask], result[2][mask]
            periods[label][key] = dates, values, coh
            prefix = f'{label}_{key}'
            archive[prefix+'_dates'] = dates
            archive[prefix+'_keep'] = flags[key]

    masks = {}
    if matched:
        for key, (_, _, valid) in geom.items():
            masks[key] = valid & common_pixels(periods['early'][key], periods['late'][key])
            print(f'{key} common eligible pixels: {masks[key].sum()}')
    for label, part in periods.items():
        parts = []
        for key, (dates, values, coh) in part.items():
            along, side, valid = geom[key]
            geometry = along, side, masks.get(key, valid)
            raw = {}
            frame, _ = measure(dates, values, coh, geometry, centers, dict(component=key),
                               primary_out=raw)
            prefix = f'{label}_{key}'
            archive[prefix+'_halves'] = raw['halves']
            parts.append(frame)
            print(label, key, dates[0], dates[-1], len(dates), 'dates')
        frames[label] = pd.concat(parts, ignore_index=True)
    paired = compare_periods(frames['early'], frames['late'])
    peaks = follow_peaks(frames['early'], paired)
    primary = paired[(paired.length_m == PRIMARY[0]) & (paired.width_m == PRIMARY[1])]
    selected = primary[primary.s_m.isin(CENTERS)]
    print(selected[selected.component == 'Up'].round(2).to_string(index=False))
    out.mkdir(parents=True, exist_ok=True)
    if matched:
        if not paired.score_mm_early.notna().equals(paired.score_mm_late.notna()):
            raise RuntimeError('Matched periods have different spatial support')
        save_pixels(out, asc, desc, geom, periods, networks)
    np.savez_compressed(out/'sections.npz', **archive)
    for name, frame in [('networks.csv', pd.DataFrame(networks)), ('early_peaks.csv', peaks),
                        ('sites.csv', paired[paired.s_m.isin(CENTERS)]), ('profiles.csv.gz', paired)]:
        frame.to_csv(out/name, index=False, float_format='%.6f')
    (out/'method.txt').write_text(
        "2015 through Dec 2017 vs Jan 2018 through Apr 2020. No shared acquisitions or bridging "
        "pairs in the inversions. Upstream corrections and the 2020 shoreline are shared. "
        "Retrospective analysis, not a prospective prediction. Each window uses its own coherence "
        "and refit reference and ramp. Paired ranks use centers supported in both periods, "
        + ("using identical eligible pixels within each component (coherence >= 0.40 and "
           "finite throughout both periods). Reference and background are fitted separately. "
           "pixels.npz columns are land pixels in EPSG:32642. Each component has its own "
           "xy, along_m, side_m and matched mask. Full LOS inversions include post-event dates "
           "and are excluded from all pre-event metrics. "
           if matched else "not necessarily identical pixels. ")
        + "Positive Up is upward, LOS toward satellite. "
        "Rate is the slope of near minus far along-bank contrast in mm/year. Primary length 150 m, "
        "width 40 m. Zone peaks use absolute early changes and stay fixed in late, including gaps. "
        "NPZ arrays are [band, date, center] following minus preceding 150 m cells, mm. "
        "Bands are in bands_m order. keep flags indicate resolved dates and, for Up, bracketing "
        "resolved DESC epochs <=24 days apart. CSV results use all available dates. Missing means "
        "insufficient support. The 5050 m location was identified retrospectively.\n")
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), layout='constrained', sharex=True)
    for ax, component in zip(axes, ['ASC', 'DESC', 'Up']):
        sub = primary[primary.component == component].sort_values('s_m')
        for period, color, legend in [('early', '#286584', '2015 to 2017'),
                                      ('late', '#b34c2a', '2018 to April 2020')]:
            ax.plot(sub.s_m/1000, sub['rate_mmyr_'+period], lw=1, color=color, label=legend)
        ax.axvline(5.1, color='#343434', ls='--')
        ax.axhline(0, color='gray', lw=.6)
        ax.set_ylabel(component+' (mm/yr)')
    axes[0].legend(ncol=2, frameon=False)
    axes[0].set_title('Near minus far contrast rate   |   Disjoint pair networks   |   G2 dashed')
    axes[-1].set_xlabel('Distance from A along the 2020 shoreline (km)')
    fig.savefig(out/'periods.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--matched-pixels', action='store_true',
                        help='Use the same pixels in both periods and save land pixel series')
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = Path('/kaggle/working') / ('sardoba_matched' if args.matched_pixels else 'sardoba_periods')
    paths = [p.parent for p in args.input.rglob(f'{SITE}_ASC_sbas_16m.nc')
             if p.parent.parent.name == 'sardoba_connected' and
             (p.parent.parent.parent/'sardoba_pair_cache').is_dir()]
    if len(paths) != 1:
        parser.error(f'Expected one kz-s1-sardoba-sbas-connected-16m input, found {paths}')
    folder = paths[0]
    cache = folder.parent.parent/'sardoba_pair_cache'
    bank = pd.read_csv(BANK)
    asc, desc = [load_orbit(folder, cache, k, bank, shore_radius=140) for k in ('ASC', 'DESC')]
    run(asc, desc, bank, args.out_dir, matched=args.matched_pixels)
