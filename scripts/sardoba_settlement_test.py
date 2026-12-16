"""Transfer six local settlement histories to later seasons with a 1-D drainage model."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from sardoba_seasons import YEARS

CELLS = ['south_near','south_far','middle_near','middle_far','north_near','north_far']
ORIGIN = np.datetime64('2015-06-01')


def degree(tv):
    """Mean degree of consolidation for uniform initial excess pore pressure."""
    tv = np.asarray(tv, dtype=float)
    if np.any(tv < 0):
        raise ValueError('Negative drainage time')
    m2 = (np.pi*(np.arange(64)+.5))**2
    return np.where(tv == 0, 0., 1-np.sum(2/m2*np.exp(-tv[..., None]*m2), axis=-1))


def cells(p, y):
    s, r = p['along_m'], p['side_m']
    good = np.min([p[f'{k}_Up_coh'] for k in YEARS], axis=0) >= .4
    values = p[f'{y}_Up_mm'].astype(float)
    series = []
    for a in (4750, 4900, 5050):
        for lo in (15, 75):
            halves = []
            for b in (lo, lo+20):
                mask = good & (s >= a) & (s < a+150) & (r >= b) & (r < b+20)
                if np.histogram(s[mask], bins=a+np.arange(4)*50)[0].min() < 3:
                    raise ValueError('Insufficient spatial support')
                halves.append(values[:, mask].mean(1))
            series.append(np.mean(halves, axis=0))
    return np.column_stack(series)


def diagnostics(v):
    d = v[:, ::2]-v[:, 1::2]
    return np.column_stack([v, (d[:, 0]+d[:, 2])/2-d[:, 1], d[:, 2]-d[:, 1]])


def demean(v, years):
    return np.vstack([v[years == y]-v[years == y].mean(0) for y in np.unique(years)])


def fit(x, y):
    coef = np.column_stack([nnls(x, -row)[0] for row in y.T])
    return np.mean((y+x@coef)**2), coef


def analyze(p, water, out):
    out.mkdir(parents=True, exist_ok=True)
    dates = np.concatenate([p[f'{y}_Up_dates'] for y in YEARS])
    years = np.repeat(YEARS, [len(p[f'{y}_Up_dates']) for y in YEARS])
    obs = np.vstack([cells(p, y) for y in YEARS])
    t = (dates-ORIGIN).astype(float)/365.25
    water = water.sort_values('date').query("date < '2020-05-01'")
    wd = (water.date.values.astype('datetime64[D]')-ORIGIN).astype(float)
    h = water.water_level_m.values
    if np.any(np.diff(wd) <= 0):
        raise ValueError('Expected unique observation dates')
    day = (dates-ORIGIN).astype(int)
    daily = np.arange(int(wd[0]), int(wd[-1])+1)
    level = np.interp(daily, wd, h)
    changes = np.diff(level, prepend=level[0])
    stats, traces, candidates, parameters = [], [], [], []
    for start in (2015, 2016):
        train = (years >= start) & (years <= 2017)
        z = demean(obs[train], years[train])
        designs = [('linear', np.nan, np.nan, t[:, None])]
        if start == 2016:
            if day[years >= start].min() < daily[0] or day.max() > daily[-1]:
                raise ValueError('Water forcing would require extrapolation')
            at = np.maximum(0, day-daily[0])
            load = level[at]-level[0]
            designs.append(('linear_H', np.nan, np.nan, np.c_[t, load]))
        # Age and drainage time are common to all cells. Amplitudes vary by cell.
        for tau in (1, 2, 4, 8, 16, 32, 64):
            for age in (.25, 1, 2, 4):
                u = degree((t+age)/tau)
                designs.append(('Terzaghi', tau, age, u[:, None]))
                if start == 2016:
                    delayed = np.convolve(changes, degree(np.arange(len(daily))/(365.25*tau)))[:len(daily)]
                    designs.extend([('Terzaghi_H', tau, age, np.c_[u, load]),
                                    ('Terzaghi_delayed', tau, age, np.c_[u, delayed[at]])])
        best = {}
        independent = []
        for model, tau, age, x in designs:
            mse, coef = fit(demean(x[train], years[train]), z)
            candidates.append([start,model,tau,age,np.sqrt(mse)])
            if model == 'Terzaghi':
                cell_mse = np.mean((z+demean(x[train], years[train])@coef)**2, axis=0)
                independent.append((cell_mse, tau, age, -x@coef, coef))
            if model not in best or mse < best[model][0]:
                best[model] = (mse, tau, age, -x@coef, coef)
        # Permit separate drainage times without selecting on the two holdout blocks.
        selected = np.argmin([item[0] for item in independent], axis=0)
        fits = [independent[k] for k in selected]
        best['separate'] = (np.mean([m[0][j] for j,m in enumerate(fits)]), np.nan, np.nan,
                            np.column_stack([m[3][:,j] for j,m in enumerate(fits)]),
                            np.column_stack([m[4][:,j] for j,m in enumerate(fits)]))
        for model, (mse, tau, age, prediction, coef) in best.items():
            for j, label in enumerate(CELLS):
                pair = fits[j][1:3] if model == 'separate' else (tau, age)
                parameters.append([start, model, label, *pair, coef[0,j],
                                   coef[1,j] if len(coef)>1 else np.nan])
            for year in (2018, 2019):
                keep = years == year
                time = t[keep]-t[keep].mean()
                weights = time/(time@time)
                actual, estimated = [diagnostics(v[keep]-v[keep][0]) for v in (obs, prediction)]
                for j, label in enumerate(CELLS+['center','boundary']):
                    a, b = actual[:, j], estimated[:, j]
                    stats.append([start,model,tau,age,np.sqrt(mse),year,label,weights@a,weights@b,
                                  np.sqrt(np.mean((a-b)**2)),np.sqrt(np.mean(a*a))])
                    traces.extend((start,model,year,label,date,av,bv)
                                  for date,av,bv in zip(dates[keep],a,b))
    pd.DataFrame(parameters, columns='start model cell tau age amplitude water_mm_per_m'.split()).to_csv(
        out/'parameters.csv', index=False)
    pd.DataFrame(stats, columns='start model tau age train_rmse block cell measured predicted rmse zero_rmse'.split()).to_csv(out/'transfer.csv',index=False)
    pd.DataFrame(traces, columns='start model block cell date measured predicted'.split()).to_csv(out/'series.csv',index=False)
    pd.DataFrame(candidates, columns='start model tau age train_rmse'.split()).to_csv(out/'grid.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('water', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as archive:
        analyze(dict(archive), pd.read_csv(args.water, parse_dates=['date']), args.out)
