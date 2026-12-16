"""Pair transverse displacement contrast with Stage 1 optical water levels."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def match_dates(dates, water, tolerance=6):
    """Closest observed optical date per epoch; never reuse either observation."""
    gaps = abs((dates.to_numpy(dtype='datetime64[D]')[:, None] -
                water.date.to_numpy(dtype='datetime64[D]')[None, :]).astype(int))
    i, j = np.where(gaps <= tolerance)
    pairs = pd.DataFrame(dict(i=i, j=j, days=gaps[i, j], coverage=water.valid_cov_frac.values[j]))
    pairs = pairs.sort_values(['days', 'coverage', 'i', 'j'], ascending=[True, False, True, True])
    pairs = pairs.drop_duplicates('i').drop_duplicates('j').sort_values('i')
    result = water.iloc[pairs.j].reset_index(drop=True).rename(columns={'date':'optical_date'})
    result['date'] = dates[pairs.i.to_numpy()]
    result['gap_days'] = pairs.days.to_numpy()
    return result


def compare(table):
    """Hold out calendar years. Diagnostic only, since adjacent years share processing."""
    t = (table.date-pd.Timestamp('2015-01-01')).dt.days.to_numpy()/365.25
    h = table.water_level_m.to_numpy()
    y = table.localization_mm.to_numpy()
    base = np.column_stack((np.ones(len(t)), t, np.sin(2*np.pi*t), np.cos(2*np.pi*t)))
    full = np.column_stack((base, h-h.mean()))
    years = table.date.dt.year.to_numpy()
    if len(y) < 15 or len(np.unique(years)) < 3:
        return dict(status='insufficient_dates', n=len(y))
    errors = []
    for design in (base, full):
        residuals = np.empty(len(t))
        for year in np.unique(years):
            train = years != year
            coef, _, rank, _ = np.linalg.lstsq(design[train], y[train], rcond=None)
            if rank < design.shape[1]:
                return dict(status='rank_deficient', n=len(y))
            residuals[~train] = y[~train]-design[~train]@coef
        errors.append(np.sqrt(np.mean(residuals**2)))
    return dict(status='ok', n=len(y), years=len(np.unique(years)),
                mm_per_m=np.linalg.lstsq(full, y, rcond=None)[0][-1],
                base_rmse_mm=errors[0], water_rmse_mm=errors[1])


def analyze(series, water):
    water = water[(water.date < '2020-05-01') & (water.valid_cov_frac >= .8)].dropna(
        subset=['water_level_m']).sort_values('date')
    series = series[(series.component == 'up') & (series.high_m-series.low_m == 20)
                    & (series.date < '2020-05-01')]
    summaries, pairs = [], []
    for site, group in series.groupby('site'):
        f = group.pivot(index='date', columns='low_m', values='contrast_mm')
        signal = ((f[15]+f[35]-f[75]-f[95])/2).dropna()
        keep = group.groupby('date').filtered_in.all()
        for subset, y in [('all', signal), ('filtered', signal[keep.reindex(signal.index)])]:
            for gap in (3, 6):
                table = match_dates(y.index, water, gap)
                table['localization_mm'] = table.date.map(y)
                tag = dict(site=site, subset=subset, tolerance_days=gap)
                pairs.append(table.assign(**tag))
                summaries.append(dict(**tag, **compare(table)))
    return pd.DataFrame(summaries), pd.concat(pairs, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sections', type=Path, required=True)
    parser.add_argument('--water', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.sections) as z:
        signals = pd.read_csv(z.open('series.csv'), parse_dates=['date'])
    summary, pairs = analyze(signals, pd.read_csv(args.water, parse_dates=['date']))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir/'water_models.csv', index=False)
    pairs.to_csv(args.out_dir/'water_pairs.csv', index=False)
    print(summary.round(3).to_string(index=False))
