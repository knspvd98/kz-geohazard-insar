"""Retrospective multiscale shoreline screening from Sardoba LOS pairs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from sardoba_absolute_replay import ORBITS, invert_at, prepare
from sardoba_g2_review import select_pairs, slope

DATES = ('2016-12-31', '2017-12-31', '2018-12-31', '2019-12-31', '2020-04-30')
SCALES = (50, 75, 100, 150, 200, 300, 500)
TARGETS = {'C4975': 4975, 'B5050': 5050, 'G2': 5110.76, 'C7600': 7600, 'C8650': 8650}
METHODS = ('robust_z', 'multiscale_rank', 'persistence', 'adjacent_150m')
BUDGETS = (1, 2, 5, 10, 20)
BANK = Path(__file__).resolve().parents[1] / 'aoi/sardoba_ah_bank.csv'
VARIANTS = {
    'base': (.40, 0, 0, 0, 10, 0),
    'coh35': (.35, 0, 0, 0, 10, 0),
    'coh45': (.45, 0, 0, 0, 10, 0),
    'narrow': (.40, -10, 0, 0, 10, 0),
    'wide': (.40, 10, 0, 0, 10, 0),
    'inland10': (.40, 0, 10, 0, 10, 0),
    'normal_minus10': (.40, 0, 0, -10, 10, 0),
    'normal_plus10': (.40, 0, 0, 10, 10, 0),
    'thin32m': (.40, 0, 0, 0, 10, 32),
    'grid_offset5m': (.40, 0, 0, 0, 5, 0),
    'grid_step20m': (.40, 0, 0, 0, 20, 0),
}


def quality(archive, cutoff):
    shore = np.flatnonzero(archive['shore'])
    result = np.ones(len(shore))
    for orbit in ORBITS:
        use = np.flatnonzero(select_pairs(archive[f'{orbit}_dates'], archive[f'{orbit}_edges'], cutoff))
        coh = archive[f'{orbit}_coh'][np.ix_(use, shore)]
        los = archive[f'{orbit}_los'][np.ix_(use, shore)]
        result = np.minimum(result, np.where(np.isfinite(coh + los).all(0), coh.mean(0), -1))
    return shore, result


def rotate_coordinates(along, side, angle):
    radians = np.deg2rad(angle)
    # Rotate the local tangent/normal frame at the archived shoreline projection.
    return along + side*np.sin(radians), side*np.cos(radians)


def window(x, values, lo, hi):
    ends = np.searchsorted(x, np.column_stack((lo, (lo+hi)/2, hi)))
    left, mid, right = ends.T
    valid = (mid-left >= 2) & (right-mid >= 2)
    sums = np.vstack((np.zeros(values.shape[1]), np.cumsum(values, axis=0)))
    averages = (sums[right]-sums[left])/np.maximum(right-left, 1)[:, None]
    averages[~valid] = np.nan
    return averages, right-left


def profiles(chain, side, rates, grid, width_change, inland):
    bands = ((15, 65+width_change), (15, 55+width_change), (75, 115+width_change))
    order = np.argsort(chain)
    selected = [order[(side[order] >= lo+inland) & (side[order] < hi+inland)] for lo, hi in bands]

    def avg(i, lo, hi):
        ids = selected[i]
        return window(chain[ids], rates[ids], lo, hi)

    frames = []
    for width in SCALES:
        left, nl = avg(0, grid-width, grid)
        right, nr = avg(0, grid, grid+width)
        middle, _ = avg(0, grid-width/2, grid+width/2)
        contrasts = []
        for center in (grid-width, grid, grid+width):
            near, _ = avg(1, center-width/2, center+width/2)
            far, _ = avg(2, center-width/2, center+width/2)
            contrasts.append(near[:, 0]-far[:, 0])
        diff = right-left
        curvature = []
        for center in (grid-width, grid+width):
            a, _ = avg(0, center-width/2, center+width/2)
            curvature.append(a[:,0])
        frames.append(pd.DataFrame(dict(
            center_m=grid, width_m=width, rate=middle[:,0], difference=diff[:,0],
            gradient=diff[:,0]*100/width, curvature=(sum(curvature)-2*middle[:,0])*(100/width)**2,
            near_far=contrasts[1], local_contrast=(contrasts[0]+contrasts[2])/2-contrasts[1],
            asc_difference=diff[:,1], desc_difference=diff[:,2],
            los_agreement=np.sign(diff[:,1])*np.sign(diff[:,2]),
            south_pixels=nl, north_pixels=nr)))
    return pd.concat(frames, ignore_index=True)


def percentile(series):
    valid = np.isfinite(series)
    out = np.full(len(series), np.nan)
    if valid.any():
        out[valid] = rankdata(series[valid], method='average') / valid.sum()
    return out


def score_profile(frame, previous, annual=None):
    # Use one feature per physical contrast to avoid counting gradient and difference twice.
    features = ['difference', 'curvature', 'local_contrast']
    scaled = frame.copy()
    for feature in features:
        x = frame[feature]
        by_scale = abs(x).groupby(frame.width_m)
        scaled[feature+'_rank'] = by_scale.transform(percentile)
        med = by_scale.transform('median')
        mad = abs(abs(x)-med).groupby(frame.width_m).transform('median')
        scaled[feature+'_z'] = (abs(x)-med)/(1.4826*mad.where(mad>0))
    groups = scaled.groupby('center_m')
    summary = pd.DataFrame(index=groups.size().index)
    per_scale = scaled[[f'{f}_rank' for f in features]].mean(axis=1, skipna=False)
    scaled['ensemble_rank'] = per_scale
    summary['multiscale_rank'] = per_scale.groupby(scaled.center_m).median().where(
        per_scale.groupby(scaled.center_m).count()>=3)
    per_scale_z = scaled[[f'{f}_z' for f in features]].mean(axis=1, skipna=False)
    summary['robust_z'] = per_scale_z.groupby(scaled.center_m).median().where(
        per_scale_z.groupby(scaled.center_m).count()>=3)
    evidence = ((per_scale >= .9) & (scaled.los_agreement == 1)).astype(float).where(per_scale.notna())
    evidence = evidence.groupby(scaled.center_m).mean().where(per_scale.groupby(scaled.center_m).count()>=3)
    evidence = evidence if annual is None else annual
    history = pd.concat([*previous, evidence], axis=1)
    summary['persistence'] = history.mean(axis=1).where(
        evidence.notna() & (history.count(axis=1)==history.shape[1]))
    summary['adjacent_150m'] = abs(scaled[scaled.width_m==150].set_index('center_m').difference)
    # The baseline and three detectors compete on identical positions.
    summary.loc[summary.isna().any(axis=1)] = np.nan
    return scaled, summary, evidence


def inspection(scores, step):
    grid = scores.index.to_numpy(dtype=int)
    supported = scores.notna().to_numpy()
    values = scores.to_numpy()
    order = np.lexsort((grid[supported], -values[supported]))
    candidates = grid[supported][order]
    peak = scores[(scores >= scores.shift(1).fillna(-np.inf)) &
                  (scores >= scores.shift(-1).fillna(-np.inf))]
    # Register 5 m bins so union lengths remain correct for the shifted grid.
    bins = np.arange(grid.min()-step, grid.max()+step+5, 5)
    eligible = np.zeros(len(bins), bool)
    for center in candidates:
        eligible |= (bins >= center-step/2) & (bins < center+step/2)
    covered = np.zeros(len(bins), bool)
    cost = np.full(len(bins), np.nan)
    for center in candidates:
        new = eligible & ~covered & (bins >= center-75) & (bins < center+75)
        covered |= new
        cost[new] = covered.sum()*5
    return grid, supported, candidates, peak.index.to_numpy(), bins, cost, eligible.sum()*5


def evaluate(scores, step):
    rows, selections = [], []
    for method in METHODS:
        grid, support, candidates, peaks, bins, cost, length = inspection(scores[method], step)
        for label, point in TARGETS.items():
            i = np.argmin(abs(grid-point))
            available = length > 0 and support[i]
            rank = int(np.flatnonzero(candidates == grid[i])[0]+1) if available else np.nan
            cell = np.argmin(abs(bins+2.5-point))
            peak_bins = np.searchsorted(bins,peaks)
            peak_5pct = peaks[cost[peak_bins] <= .05*length]
            distance = min(abs(peak_5pct-point), default=np.nan)
            minimal = cost[cell]
            row = dict(target=label, method=method, rank=rank, sites=len(candidates),
                       percentile=100*(1-(rank-1)/len(candidates)) if available else np.nan,
                       peak_distance_m=distance, available_m=length, minimum_m=minimal,
                       minimum_pct=100*minimal/length if length else np.nan)
            row.update({f'hit_{p}pct': bool(minimal<=length*p/100) if available else None
                        for p in BUDGETS})
            rows.append(row)
        for p in BUDGETS:
            selections.extend((method,p,int(m)) for m in bins[cost<=length*p/100])
    return rows, selections


def spatial_checks(fields):
    """Summarize rank sensitivity to background blocks and relocations of G2."""
    rng = np.random.default_rng(202012)
    bootstrap, controls, family = [], [], []
    vectors = []
    for date, scores in fields.items():
        grid = scores.index.to_numpy()
        i = np.argmin(abs(grid - TARGETS['G2']))
        for method in METHODS:
            x = scores[method].to_numpy()
            finite = np.isfinite(x)
            p = pd.Series(x).rank(ascending=False, method='max', pct=True).to_numpy()
            vectors.append(p)
            controls.extend((date, method, int(g), float(y)) for g,y in zip(grid[finite],p[finite]))
            if not finite[i]:
                continue
            for width in (250, 500, 1000):
                block = grid[finite]//width
                blocks = np.unique(block)
                ix = np.searchsorted(blocks,block)
                counts = np.bincount(ix)
                exceed = np.bincount(ix, weights=(x[finite]>=x[i]), minlength=len(counts))
                draw = rng.integers(len(counts), size=(1000,len(counts)))
                ratios = exceed[draw].sum(axis=1)/counts[draw].sum(axis=1)
                bootstrap.append((date,method,width,p[i],*np.quantile(ratios,[.025,.975])))
    # Shift the putative event position jointly across methods and dates. The score
    # fields and their gaps remain fixed, including all spatial dependence.
    matrix = np.array(vectors)
    selected = np.isfinite(matrix[:,i])
    comparable = np.isfinite(matrix[selected]).all(axis=0)
    for label, subset in [('all_dates_methods', np.flatnonzero(selected))]:
        if subset.size:
            observed = matrix[subset,i].min()
            distribution = matrix[subset][:,comparable].min(axis=0)
            family.append(dict(family=label, n_fields=len(subset), n_relocations=len(distribution),
                               raw_best_tail=observed,
                               adjusted_tail=float(np.mean(distribution<=observed))))
    return (pd.DataFrame(bootstrap,columns=['cutoff','method','block_m','upper_tail','p025','p975']),
            pd.DataFrame(controls,columns=['cutoff','method','center_m','upper_tail']), family)


def figures(out, profile, fields, metrics, selected, bank):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    last = DATES[-1]
    section = profile[profile.cutoff==last]
    matrix = section.pivot(index='width_m',columns='center_m',values='ensemble_rank')
    grid = matrix.columns.to_numpy()
    focus = metrics[(metrics.target=='G2') & (metrics.variant=='base')]
    colors = dict(zip(METHODS, ['#236994','#a0422b','#147d65','#695a86']))
    labels = dict(zip(METHODS, ['Median robust z-score','Multiscale percentile','Persistence','150 m baseline']))

    def save(fig, name):
        for ext in ('png','pdf'):
            fig.savefig(out/f'{name}.{ext}', dpi=200 if ext=='png' else None)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9,3.6), layout='constrained')
    im = ax.imshow(matrix, aspect='auto', origin='lower', extent=[grid[0]/1000,grid[-1]/1000,-.5,6.5],
                   vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
    ax.set(yticks=np.arange(7),yticklabels=SCALES,ylabel='Window width (m)',xlabel='Chainage from A (km)',
           title='Multiscale anomaly percentiles | 30 April 2020')
    ax.axvline(TARGETS['G2']/1000,color='#ffae42',lw=1)
    fig.colorbar(im,ax=ax,label='Within-scale percentile')
    save(fig,'01_multiscale_heatmap')

    fig, ax = plt.subplots(figsize=(7,3.8),layout='constrained')
    for method,data in focus.groupby('method'):
        ax.plot(data.cutoff,data.percentile,'o-',label=labels[method],color=colors[method])
    ax.set(ylabel='G2 percentile on common support', xlabel='Observation cutoff',title='G2 anomaly rank over time')
    ax.tick_params(axis='x',rotation=20)
    ax.legend(frameon=False, ncol=2)
    save(fig,'02_evolution')

    fig, axes = plt.subplots(1, 2, figsize=(11,4), layout='constrained')
    ax, curve = axes
    for method,data in focus.groupby('method'):
        ax.plot(data.cutoff,data.minimum_pct,'o-',label=labels[method],color=colors[method])
        sample = metrics[(metrics.target=='G2') & (metrics.cutoff=='2017-12-31') &
                         (metrics.method==method)].minimum_pct.to_numpy()
        budget = np.linspace(0,25,251)
        fractions = (sample[:,None] <= budget).mean(axis=0)
        curve.step(budget,fractions,where='post',color=colors[method])
    for fraction in BUDGETS:
        ax.axhline(fraction,color='.7',lw=.7,ls=':')
    ax.set(ylabel='Minimum inspected length (%)', xlabel='Observation cutoff',title='Base configuration')
    ax.tick_params(axis='x',rotation=20)
    ax.legend(frameon=False,fontsize=8)
    curve.set(xlabel='Inspection budget (% of supported length)',ylabel='Fraction of 11 configurations',
              title='G2 included | 31 December 2017',ylim=(0,1.04))
    save(fig,'03_inspection_budget')

    fig, ax = plt.subplots(figsize=(6,7),layout='constrained')
    ax.plot(bank.east_m/1000,bank.north_m/1000,color='.8',lw=1)
    ranked = fields[last]['multiscale_rank'].dropna()
    east = np.interp(ranked.index,bank.s_m,bank.east_m)/1000
    north = np.interp(ranked.index,bank.s_m,bank.north_m)/1000
    marks = ax.scatter(east,north,c=ranked,s=6,vmin=0,vmax=1,cmap='viridis')
    keep = selected[(selected.cutoff==last)&(selected.method=='multiscale_rank')&(selected.budget==5)].bin_m
    ax.scatter(np.interp(keep,bank.s_m,bank.east_m)/1000,np.interp(keep,bank.s_m,bank.north_m)/1000,
               s=8,c='#cb4929',label='First 5% of inspection length')
    g2 = TARGETS['G2']
    ax.scatter(np.interp(g2,bank.s_m,bank.east_m)/1000,np.interp(g2,bank.s_m,bank.north_m)/1000,
               s=65,marker='*',c='black',label='G2')
    ax.set(xlabel='UTM easting (km)',ylabel='UTM northing (km)',aspect='equal',
           title='Sardoba shoreline screening | 30 April 2020')
    ax.legend(frameon=False,loc='best')
    fig.colorbar(marks,ax=ax,label='Median multiscale percentile',shrink=.7)
    save(fig,'04_spatial_map')

    fig, ax = plt.subplots(figsize=(8,3.8),layout='constrained')
    for width, data in section[abs(section.center_m-g2)<=1000].groupby('width_m'):
        ax.plot((data.center_m-g2)/1000,data.difference,label=f'{width} m')
    ax.axvline(0,color='.4',ls=':')
    ax.set(xlabel='Distance from G2 (km)', ylabel='Right − left settlement rate (mm/yr)',
           title='Differential settlement near G2 | 30 April 2020')
    ax.legend(frameon=False,ncol=4)
    save(fig,'05_g2_detail')

    fig, ax = plt.subplots(figsize=(8,4),layout='constrained')
    sensitivity = metrics[(metrics.target=='G2') & (metrics.cutoff==last)]
    for i,(method,data) in enumerate(sensitivity.groupby('method')):
        ax.scatter(np.full(len(data),i),data.percentile,color=colors[method],alpha=.35)
        base = data[data.variant=='base'].percentile
        ax.scatter([i],base,color=colors[method],marker='D',s=45)
    ax.set(xticks=np.arange(len(METHODS)),xticklabels=[labels[m] for m in sorted(METHODS)],
           ylabel='G2 percentile',title='Sensitivity to coverage, spacing and window geometry')
    ax.tick_params(axis='x',rotation=15)
    save(fig,'06_robustness')

    fig, ax = plt.subplots(figsize=(8,3),layout='constrained')
    matrix = np.vstack([f.persistence.to_numpy() for f in fields.values()])
    im = ax.imshow(matrix,aspect='auto',origin='lower',interpolation='nearest',
                   extent=[grid[0]/1000,grid[-1]/1000,-.5,4.5],cmap='viridis',vmin=0,vmax=1)
    ax.axvline(g2/1000,color='#ffae42',lw=1)
    ax.set(yticks=np.arange(5),yticklabels=DATES,xlabel='Chainage from A (km)',title='Persistence across observation cutoffs')
    fig.colorbar(im,ax=ax,label='Mean fraction of concordant high-score scales')
    save(fig,'07_persistence')


def run(cache, out):
    out.mkdir(parents=True,exist_ok=True)
    metrics, selections, profile, history, fields, sensitivity_scores = [], [], [], {}, {}, []
    with np.load(cache) as raw:
        archive = {key:raw[key] for key in raw.files}
    for date in DATES:
        cutoff = np.datetime64(date)
        xy, samples, _ = prepare(archive, cutoff)
        shore, coh = quality(archive, cutoff)
        use = coh >= .35
        geometry = [(int(i), [int(i)]) for i in shore[use]]
        dates, ids, up, asc, desc = invert_at((xy,samples,geometry), cutoff, return_tracks=True)
        assert dates[-1] <= cutoff
        rates = np.column_stack([slope(dates,data,365.25) for data in (up,asc,desc)])
        chain, side = archive['along'][use], archive['side'][use]
        annual_mask = dates >= np.datetime64(date[:4]+'-01-01')
        annual_rates = np.column_stack([
            slope(dates[annual_mask],data[annual_mask],365.25) for data in (up,asc,desc)
        ])
        for name,(limit,width,inland,angle,spacing,thinning) in VARIANTS.items():
            eligible = coh[use] >= limit
            if thinning:
                eligible_ids = np.flatnonzero(eligible)
                cells = np.floor(xy[ids[eligible_ids]]/thinning).astype(int)
                _, first = np.unique(cells,axis=0,return_index=True)
                eligible[:] = False
                eligible[eligible_ids[first]] = True
            shift = 5 if name=='grid_offset5m' else 0
            grid = np.arange(0, 27300, spacing if spacing!=5 else 10)+shift
            x, y = rotate_coordinates(chain[eligible],side[eligible],angle)
            raw_profile = profiles(x,y,rates[eligible],grid,width,inland)
            annual_profile = profiles(x,y,annual_rates[eligible],grid,width,inland)
            _, _, annual_evidence = score_profile(annual_profile,[])
            detailed, scores, evidence = score_profile(raw_profile,history.get(name,[]),annual_evidence)
            history.setdefault(name,[]).append(evidence)
            rows,bins = evaluate(scores, spacing if spacing!=5 else 10)
            metrics.extend(dict(cutoff=date, variant=name, **r) for r in rows)
            sensitivity_scores.append(scores.reset_index().assign(cutoff=date,variant=name))
            if name=='base':
                fields[date] = scores
                profile.append(detailed.assign(cutoff=date))
                selections.extend((date,*item) for item in bins)
        print(f'{date} | {len(dates)} joint dates, {len(ids)} eligible pixels',flush=True)
    detailed = pd.concat(profile,ignore_index=True)
    metrics = pd.DataFrame(metrics)
    selections = pd.DataFrame(selections,columns=['cutoff','method','budget','bin_m'])
    scores = pd.concat(sensitivity_scores,ignore_index=True)
    detailed.to_csv(out/'profiles.csv',index=False)
    metrics.to_csv(out/'target_metrics.csv',index=False)
    selections.to_csv(out/'inspection_bins.csv',index=False)
    scores.to_csv(out/'shoreline_scores.csv',index=False)
    changes = []
    for before, after in zip(DATES[:-1], DATES[1:], strict=True):
        for method in METHODS:
            a,b = fields[before][method].align(fields[after][method])
            ab = pd.concat([a,b],axis=1).dropna()
            sel = selections[(selections.method==method)&(selections.budget==5)]
            s,t = (set(sel[sel.cutoff==date].bin_m) for date in (before,after))
            changes.append((before,after,method,len(ab),ab.iloc[:,0].corr(ab.iloc[:,1],method='spearman'),
                            len(s&t)/len(s|t) if s|t else np.nan))
    pd.DataFrame(changes,columns=['from','to','method','shared_centers','spearman','jaccard_5pct']).to_csv(
        out/'temporal_stability.csv',index=False)
    bootstrap, controls, family = spatial_checks(fields)
    bootstrap.to_csv(out/'bootstrap.csv',index=False)
    controls.to_csv(out/'placebo_locations.csv',index=False)
    (out/'summary.json').write_text(json.dumps(dict(cutoffs=DATES,scales_m=SCALES,
        methods=METHODS,variants=VARIANTS,targets_m=TARGETS,budgets_pct=BUDGETS,
        spatial_joint_relocation=family),indent=2))
    figures(out,detailed,fields,metrics,selections,pd.read_csv(BANK))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.cache,args.out)
