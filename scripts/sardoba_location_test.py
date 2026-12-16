"""Retrospective event-location shifts and an alternative native pair reconstruction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from sardoba_seasons import YEARS, rates, vertical

GRID = np.arange(150, 27181, 25)
G2 = 5110.75551  # northing crossing on the archived 2020 shoreline
RADII = (25, 75, 150, 225, 300)


def path_median(pairs, obs, n):
    """Integrate pointwise medians of direct and two-edge paths between successive dates."""
    edges = {}
    for (i, j), row in zip(pairs, obs):
        edges[i, j] = row
        edges[j, i] = -row
    increments, counts = [], []
    for i in range(n-1):
        paths = [edges[i, i+1]] if (i, i+1) in edges else []
        paths.extend(edges[i, k]+edges[k, i+1] for k in range(n)
                     if (i, k) in edges and (k, i+1) in edges)
        if not paths:
            raise ValueError('No short path for successive acquisitions')
        increments.append(np.median(paths, axis=0))
        counts.append(len(paths))
    return np.vstack([np.zeros(obs.shape[1]), np.cumsum(increments, axis=0)]), counts


def reconstruct(p, out):
    cases = {(m, c): [] for m in ('sbas', 'paths') for c in ('ASC', 'DESC', 'Up')}
    audit = []
    for y in YEARS:
        for c in ('ASC', 'DESC', 'Up'):
            key = f'{y}_{c}'
            t = p[key+'_dates']
            cases['sbas', c].append((t, p[key+'_mm']))
            if c == 'Up':
                cases['paths', c].append(vertical(p, cases['paths', 'ASC'][-1],
                                                  cases['paths', 'DESC'][-1]))
                np.testing.assert_array_equal(cases['paths', c][-1][0], t)
                continue
            dates = p[c+'_dates'][p[c+'_pairs']]
            keep = np.isin(dates, t).all(axis=1)
            pairs = np.searchsorted(t, dates[keep])
            data = p[c+'_los'][keep].astype(float)
            if not np.isfinite(data).all():
                raise ValueError('Missing pair observations')
            # Center each pair before nonlinear aggregation. No background is in the export.
            data -= np.median(data, axis=1, keepdims=True)
            values, counts = path_median(pairs, data, len(t))
            cases['paths', c].append((t, values))
            audit.extend((c, i, j, k) for i, j, k in zip(t[:-1], t[1:], counts))
    pd.DataFrame(audit, columns=['orbit','start','end','paths']).to_csv(out/'paths.csv', index=False)
    return cases


def profiles(v, along, side, good, length, width):
    halves = []
    for start in (15, 115-width):
        for lo in (start, start+width/2):
            ids = np.flatnonzero(good & (side >= lo) & (side < lo+width/2))
            ids = ids[np.argsort(along[ids])]
            stops = np.searchsorted(along[ids], GRID[:, None]+np.arange(-length, length+1, 50))
            use = (np.diff(stops) >= 3).all(1)
            a, b, c = stops[use][:, [0, length//50, -1]].T
            sums = np.c_[np.zeros(len(v)), np.cumsum(v[:, ids], axis=1, dtype=float)]
            delta = np.full((len(v), len(GRID)), np.nan)
            delta[:, use] = (sums[:, c]-sums[:, b])/(c-b)-(sums[:, b]-sums[:, a])/(b-a)
            halves.append(delta)
    near, far = np.mean(halves[:2], axis=0), np.mean(halves[2:], axis=0)
    w = length//50
    for name, data in [('near', near), ('far', far), ('contrast', near-far)]:
        triple = np.full_like(data, np.nan)
        triple[:, w:-w] = .5*(data[:, 2*w:]-data[:, :-2*w])
        yield 'boundary', name, data
        yield 'center', name, triple


def repeat_score(a, b):
    """Smaller absolute RMS-normalized rate, requiring equal signs in both periods."""
    ra, rb = [np.sqrt(np.nanmean(x*x)) for x in (a, b)]
    if min(ra, rb) <= 0:
        raise ValueError('Degenerate profile')
    score = np.minimum(abs(a)/ra, abs(b)/rb)
    score[a*b <= 0] = 0
    return score


def shift_test(scores, primary, out):
    # Translate the event label, never the data. The A-H arc is open, so no wrapping.
    j = np.argmin(abs(GRID-G2))
    anchors = G2+(GRID-GRID[j])
    distances = abs(anchors[:, None]-GRID)
    valid = (anchors >= GRID.min()+max(RADII)) & (anchors <= GRID.max()-max(RADII))
    assert valid[j]
    results = []
    for family, rows in scores.items():
        stack = np.stack(rows)
        peak = np.max(np.where(np.isfinite(stack), stack, -np.inf), axis=0)
        tests = np.vstack([np.max(np.where(distances <= radius, peak, -np.inf), axis=1)
                           for radius in RADII])
        support = valid & np.isfinite(tests[0])
        benchmark = np.array([np.nanmax(primary[distances[j] <= radius]) for radius in RADII])
        for region, eligible in [('AH', support), ('west', support & (anchors < 7700))]:
            local = tests[:, eligible]
            # Keep the same eligible event positions across all radii of this family.
            if not np.isfinite(local).all():
                raise ValueError('Missing candidate score')
            ranks = np.stack([rankdata(-row, method='max') for row in local])
            index = np.flatnonzero(np.flatnonzero(eligible) == j).item()
            for radius, row in zip(RADII, ranks):
                results.append((family, region, str(radius), row[index], len(row), row[index]/len(row)))
            # Compare the originally reported metric to the maximum over all variants.
            # Use the same rank definition, including ties, at each search radius.
            exceed = (local >= benchmark[:, None]).sum(axis=1)
            for radius, hits in zip(RADII, exceed):
                results.append((family+'_vs_primary', region, str(radius), hits,
                                local.shape[1], hits/local.shape[1]))
            best = ranks.min(axis=0)
            adjusted = int((best <= exceed.min()).sum())
            results.append((family+'_vs_primary', region, 'any', adjusted, len(best), adjusted/len(best)))
            hits = int((best <= best[index]).sum())
            results.append((family, region, 'any', hits, len(best), hits/len(best)))
            pd.DataFrame(local.T, index=anchors[eligible], columns=RADII).to_csv(
                out/f'{family}_{region}.csv', index_label='anchor_m')
    pd.DataFrame(results, columns=['family','region','radius_m','hits','anchors','fraction']).to_csv(
        out/'shifts.csv', index=False)


def run(p, out):
    out.mkdir(parents=True, exist_ok=True)
    cases = reconstruct(p, out)
    good = np.min([p[f'{y}_Up_coh'] for y in YEARS], axis=0) >= .4
    scores = {'primary': [], 'sbas': [], 'expanded': []}
    summary, winners, parts = [], [], []
    for (mode, comp), blocks in cases.items():
        all_rates = rates(blocks)
        v = all_rates[-3:]
        for geom, along, side in [
                ('bank', p['along_m'], p['side_m']),
                ('fixed', p['xy'][:, 1]-4465267.362037219+G2, 450810-p['xy'][:, 0])]:
            for kind, metric, values in profiles(all_rates, along, side, good, 150, 40):
                target = 4975 if kind == 'center' else 5050
                last = values[3:5, list(GRID).index(target)]
                parts.append([mode, comp, geom, kind, metric, *last, last[1]-last[0]])
        for length in (50, 100, 150, 200):
            for width in (30, 40, 50):
                for kind, metric, data in profiles(v, p['along_m'], p['side_m'], good, length, width):
                    a, b, pooled = data
                    score = repeat_score(a, b)
                    scores['expanded'].append(score)
                    if mode == 'sbas':
                        scores['sbas'].append(score)
                    meta = [mode, comp, kind, metric, length, width]
                    top = np.nanargmax(score)
                    winners.append(meta+[GRID[top], score[top], np.isfinite(score).sum()])
                    if (length, width, metric) != (150, 40, 'contrast'):
                        continue
                    if (mode, comp, kind) == ('sbas','Up','center'):
                        scores['primary'].append(score)
                    target = 4975 if kind == 'center' else 5050
                    k = list(GRID).index(target)
                    for label, row in zip(('early','late','pooled'), data):
                        rank = 1+(abs(row)>abs(row[k])).sum() if np.isfinite(row[k]) else np.nan
                        summary.append(meta+[label, target, row[k], rank, np.isfinite(row).sum(),
                                             GRID[np.nanargmax(abs(row))]])
    cols = ['mode','component','kind','metric','length','width']
    pd.DataFrame(summary, columns=cols+['period','target','rate','rank','n','max_abs_m']).to_csv(
        out/'rates.csv', index=False)
    pd.DataFrame(winners, columns=cols+['peak_m','score','n']).to_csv(out/'peaks.csv', index=False)
    pd.DataFrame(parts, columns=['mode','component','geometry','kind','metric','2018','2019',
                                 'change']).to_csv(out/'parts.csv', index=False)
    shift_test(scores, scores['primary'][0], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as src:
        run(dict(src), args.out)
