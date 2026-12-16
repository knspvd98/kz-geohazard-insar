"""Replay the Sardoba event on alternative connected networks of cached LOS pairs."""
import argparse
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from sardoba_closure import CYCLE_MM, closure, triangles
from sardoba_unloading import (BANK, EVENT, ORBITS, WINDOWS, geometry, observations,
                               rmse, spatial_filter, step_weights)


def solve_network(edges, values, n, weight):
    """All columns share the same complete sample and edge weights. Anchor the first date."""
    if np.any(weight < 0) or not np.all(np.isfinite(weight)):
        raise ValueError('Expected nonnegative finite weights')
    design = np.eye(n)[edges[:, 1], 1:]-np.eye(n)[edges[:, 0], 1:]
    root = np.sqrt(weight)[:, None]
    fit, _, rank, _ = np.linalg.lstsq(root*design, root*values, rcond=None)
    if rank != n-1:
        raise ValueError('Disconnected pair network')
    return np.vstack([np.zeros(values.shape[1]), fit])


def subsets(cross):
    """Leave all within-period pairs untouched. Vary only the cross-event links."""
    idx = np.flatnonzero(cross)
    for k in range(1, len(idx)+1):
        for chosen in combinations(idx, k):
            keep = ~cross
            keep[list(chosen)] = True
            yield chosen, keep


def cut_summary(loops):
    """Pool pixel-triangle observations at cuts with the same 12/24/36-day geometry."""
    rows = []
    for (orb, region), frame in loops.groupby(['orbit', 'region']):
        dates = np.unique(frame[['a','b','c']].values)
        for left, right in zip(dates[:-1], dates[1:]):
            part = frame[(frame.a <= left) & (frame.c >= right)]
            if len(part) != 8:
                continue
            ab = (pd.to_datetime(part.b)-pd.to_datetime(part.a)).dt.days
            bc = (pd.to_datetime(part.c)-pd.to_datetime(part.b)).dt.days
            if sorted(zip(ab, bc)) != sorted([(12,12)]*2+[(12,24)]*3+[(24,12)]*3):
                continue
            total = part.n.sum()
            if not total:
                continue
            rows.append([orb, region, left, right, left < str(EVENT) <= right, total,
                         part.flagged.sum(), part.flagged.sum()/total])
    df = pd.DataFrame(rows, columns='orbit region left right event n flagged rate'.split())
    df['rank'] = df.groupby(['orbit','region']).rate.rank(method='min', ascending=False)
    return df


def loop_scores(edges, dates, los, coherence, reference, outer, xy, values):
    """Score edges by mean loop error on distant controls, without observing the shore fit."""
    design = np.column_stack([np.ones(len(xy)), (xy-xy.mean(0))/1000])
    scores = [[] for _ in edges]
    rows = []
    for tri in triangles(edges):
        i, j, k = tri
        start, middle = edges[i]
        end = edges[j, 1]
        err = closure(los, tri, reference)
        mask = outer & np.isfinite(err) & (coherence[tri].min(axis=0) >= .4)
        if mask.sum() < 100:
            raise ValueError('Insufficient off-site controls')
        g = design[mask]
        delta = err[mask]-g@np.linalg.lstsq(g, err[mask], rcond=None)[0]
        score = np.median(abs(delta))
        for edge in tri:
            scores[edge].append(score)
        local = np.median(abs(values[i]+values[j]-values[k]))
        rows.append([*dates[[start,middle,end]], dates[start] < EVENT <= dates[end], score, local])
    if not all(scores):
        raise ValueError('Cannot assign a closure score to an isolated edge')
    return np.array([np.mean(v) for v in scores]), rows


def replay(b, archive, loops, load, bank, profile, out):
    for key in ['xy','shore','regular','reference']:
        if not np.array_equal(b[key], archive[key]):
            raise ValueError('Pair cache and background disagree on '+key)
    axis, _, shore, ctrl, bg = geometry(b, load, bank)
    np.testing.assert_array_equal(axis, profile.s_m)
    rows, tests, links, diagnostics, traces = [], [], [], [], {}
    cuts = cut_summary(loops)
    for orb in ORBITS:
        if (str(archive[orb+'_source']) != str(b[orb+'_source']) or
                not np.array_equal(archive[orb+'_dates'], b[orb+'_dates'])):
            raise ValueError('Source or dates differ for '+orb)
        raw = archive[orb+'_edges']
        dates = archive[orb+'_dates'][raw.min():]
        edges = raw-raw.min()
        los = archive[orb+'_los_mm']
        coh = archive[orb+'_coh']
        before, after = dates[edges.T]
        cross = (before < EVENT) & (after >= EVENT)
        if cross.sum() != 6:
            raise ValueError('Expected six pairs spanning the breach')
        ref = b['reference'] & (b[orb+'_mean_coh'] >= .45)
        transform = spatial_filter(b['xy'], b[orb+'_ele_m'], bg, shore-ctrl[1000], 'plane')
        # A fixed linear spatial difference commutes with common-weight SBAS inversion.
        values = transform(los.T.astype(float)).T
        if not np.isfinite(values).all():
            raise ValueError('Missing pair on the fixed shore/control sample')
        scores, detail = loop_scores(edges, dates, los, coh, ref, bg, b['xy'], values)
        diagnostics.extend([[orb, *row] for row in detail])
        model = profile[orb+'_model'].values
        estimators = {days: step_weights(dates, EVENT, days) for days in WINDOWS}
        if any(w is None for w in estimators.values()):
            raise ValueError('Insufficient dates for event estimation')
        traces[orb+'_dates'] = dates
        traces['s_m'] = axis
        for i in np.flatnonzero(cross):
            links.append([orb, i, before[i], after[i], scores[i], np.median(values[i])])
        for chosen, keep in subsets(cross):
            solution = solve_network(edges, values, len(dates), keep.astype(float))
            v = estimators[90]@solution
            rows.append([orb, len(chosen), ','.join(map(str, chosen)), np.median(v),
                         rmse(v), rmse(v-model), np.corrcoef(v, model)[0,1]])
        # Sensitivity tests only. No policy is selected by the sign or the model error.
        worst_two = np.flatnonzero(cross)[np.argsort(scores[cross])[-2:]]
        weights = np.ones(len(edges))
        weights[worst_two] = 0
        durations = (after-before).astype(int)
        consecutive = edges[:,1]-edges[:,0] == 1
        regular = np.median(scores[~cross])
        if regular <= 0:
            raise ValueError('Degenerate background misclosure scale')
        schemes = {'all': np.ones(len(edges)), 'omit_two': weights,
                   'background_weight': 1/(1+(scores/regular)**2),
                   'max24': ((durations <= 24) | consecutive).astype(float),
                   'consecutive': consecutive.astype(float)}
        for key, weight in schemes.items():
            sol = solve_network(edges, values, len(dates), weight)
            traces[orb+'_'+key] = sol
            for days, w in estimators.items():
                v = w@sol
                if key == 'all' and days == 90:
                    np.testing.assert_allclose(v, profile[orb+'_observed'], rtol=0, atol=.001)
                tests.append([orb, key, days, np.count_nonzero(weight), np.sum(weight[cross]>0),
                              np.median(v), np.median(model), rmse(v), rmse(v-model),
                              np.corrcoef(v,model)[0,1], np.sum(v>0)])
    out.mkdir(parents=True, exist_ok=True)
    for name, data, cols in [
        ('subsets',rows,'orbit n_links retained median_mm rmse0 rmse_model corr'),
        ('sensitivity',tests,'orbit method days pairs n_links median_mm model_mm rmse0 rmse_model corr positive'),
        ('links',links,'orbit id first last outer_error_mm raw_contrast_mm'),
        ('local_loops',diagnostics,'orbit a b c event outer_error_mm local_error_mm')]:
        pd.DataFrame(data, columns=cols.split()).to_csv(out/(name+'.csv'),index=False,float_format='%.7f')
    cuts.to_csv(out/'cuts.csv',index=False,float_format='%.7f')
    np.savez_compressed(out/'series.npz', **traces)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['background','matched','closure','load','profiles','out']:
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--bank', type=Path, default=BANK)
    args = parser.parse_args()
    with ZipFile(args.closure) as z, np.load(args.load, allow_pickle=False) as load:
        with np.load(BytesIO(z.read('pairs.npz')), allow_pickle=False) as pairs:
            replay(observations(args.background, args.matched), dict(pairs),
                   pd.read_csv(z.open('loops.csv')), load, pd.read_csv(args.bank),
                   pd.read_csv(args.profiles), args.out)
