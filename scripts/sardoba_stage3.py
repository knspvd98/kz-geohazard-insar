"""Pre-breach single-look point processing and common-support comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from sardoba_g2_review import slope
from sardoba_land import on_land
from sardoba_multiscale import BANK, DATES, TARGETS, evaluate, profiles, score_profile

ROOT = BANK.parents[1]
PLAN = dict(amplitude_dispersion=.25, coherence=.65, min_dates=12, min_cell=4,
            tile=192, max_gap_days=24, max_bridge_days=36, closure_rad=1.2)
SITE = json.loads((ROOT/'configs/burst_sites.json').read_text())['sites']['sardoba_breach_2020']
G2 = TARGETS['G2']
ASSETS = ROOT/'aoi/sardoba_stage3'
LAND = pd.read_csv(ROOT/'aoi/sardoba_ah_land.csv')
BANK_FRAME = pd.read_csv(BANK)


def locate(root, orbit):
    key = 'sardoba_breach_2020_'+orbit
    found = []
    for directory, children, files in os.walk(root):
        found.extend(Path(directory)/n for n in children+files
                     if n in (key+'.zarr',key+'.zarr.tar'))
        children[:] = [n for n in children if not n.endswith('.zarr')]
    if len(found)!=1:
        raise RuntimeError(f'{orbit}: expected one {key} store under {root}; found {found}')
    return found[0]


def unpack(path, scratch):
    if path.is_dir():
        return path
    stat = path.stat()
    key = hashlib.sha256(f'{path}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()[:16]
    dest = scratch/key
    marker = dest/'.complete'
    if not marker.exists():
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        with tarfile.open(path) as archive:
            members = archive.getmembers()
            if any(not (m.isfile() or m.isdir()) for m in members):
                raise ValueError(f'Unexpected archive member type: {path}')
            required = sum(m.size for m in members)
            if shutil.disk_usage(dest).free < required+2**30:
                raise RuntimeError(f'{path}: need {required/2**30:.1f} GiB free in {dest}')
            archive.extractall(dest, members=members, filter='data')
        marker.touch()
    matches = list(dest.rglob('*.zarr'))
    if len(matches)!=1:
        raise ValueError(f'Expected one Zarr in {path}, got {matches}')
    return matches[0]


def axis_coordinates(xy, frame=BANK_FRAME):
    nodes = frame[['east_m','north_m']].to_numpy()
    _, i = cKDTree(nodes).query(xy)
    normal = frame[['normal_e','normal_n']].to_numpy()[i]
    delta = xy-nodes[i]
    side = (delta*normal).sum(1)
    along = frame.s_m.to_numpy()[i]+delta[:,0]*normal[:,1]-delta[:,1]*normal[:,0]
    return along, side, i


def temporal_paths(phase, dates, model_rate=None):
    """Unwrap short edges, use 2-hop closure and flag unresolvable temporal gaps."""
    dt = dates.astype('datetime64[D]').astype(int)
    series = np.full_like(phase,np.nan,dtype=float)
    flag = np.full(phase.shape, 1, dtype=np.uint8)
    if not len(dt):
        return series, flag
    wrap = lambda x: np.angle(np.exp(1j*x))
    series[0] = np.where(np.isfinite(phase[0]),0.,np.nan)
    flag[0] = np.where(np.isfinite(series[0]),0,1)
    for j in range(1,len(dt)):
        candidates = list(range(np.searchsorted(dt,dt[j]-PLAN['max_gap_days']),j))
        if not candidates and model_rate is None:
            continue
        if not candidates:
            candidates = [j-1]
        links = np.stack([series[i]+wrap(phase[j]-phase[i]) for i in candidates])
        used = np.isfinite(links)
        first = np.argmax(used[::-1],axis=0)
        selected = np.take_along_axis(links[::-1],first[None,:],axis=0)[0]
        disagree = np.any(used & (abs(links-selected)>PLAN['closure_rad']),axis=0)
        series[j] = np.where(disagree,np.nan,selected)
        independent = np.any(used & (flag[candidates]!=4),axis=0)
        flag[j] = np.where(disagree,2,np.where(np.isfinite(selected),
                          np.where(~independent,4,np.where(used.sum(0)>=2,0,3)),1))
        if model_rate is not None:
            if dt[j]-dt[candidates[-1]]>PLAN['max_gap_days']:
                series[j] = np.nan
                flag[j] = 1
            good = ~np.isfinite(series[j]) & np.isfinite(series[0]) & np.isfinite(phase[j])
            model = model_rate*(dt[j]-dt[0])/365.25
            series[j,good] = (model+wrap(phase[j]-phase[0]-model))[good]
            flag[j,good] = 4
    return series, flag


def overlap_links(first, second, spacing):
    if not len(first) or not len(second):
        return np.array([],int),np.array([],int)
    dist, idx = cKDTree(second).query(first,distance_upper_bound=spacing)
    tested = np.flatnonzero(np.isfinite(dist))
    ordered = tested[np.argsort(dist[tested],kind='stable')]
    _, keep = np.unique(idx[ordered],return_index=True)
    selected = ordered[np.sort(keep)]
    return selected,idx[selected]


def atomic_npz(path, **values):
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**values)
    tmp.replace(path)


def stack_report(stack, orbit):
    expected = SITE['orbits'][orbit]['bursts']
    if set(stack.keys())!=set(expected):
        raise ValueError(f'{orbit}: got {list(stack.keys())}, expected {expected}')
    records = []
    for burst in expected:
        ds = stack[burst]
        if 'VV' not in ds or ds.VV.dtype.kind!='c' or not {'BPR','radar_wavelength','date','x','y'}<=set(ds.variables):
            raise ValueError(f'{burst}: missing complex VV, dates or radar geometry')
        dates = ds.date.values.astype('datetime64[D]')
        if np.any(np.diff(dates)<=np.timedelta64(0,'D')):
            raise ValueError(f'{burst}: dates must be unique and sorted')
        epsg = ds.rio.crs.to_epsg() if ds.rio.crs else None
        if epsg not in (None,32642):
            raise ValueError(f'{burst}: unexpected EPSG {epsg}')
        if epsg is None and (not 400000 < float(ds.x.mean()) < 500000 or
                             not 4400000 < float(ds.y.mean()) < 4500000):
            raise ValueError(f'{burst}: coordinates inconsistent with project UTM zone')
        if not np.isfinite(ds.BPR.values).all():
            raise ValueError(f'{burst}: invalid perpendicular baselines')
        probe = ds.VV.isel(date=slice(0,2),y=slice(0,12),x=slice(0,12)).values
        records.append(dict(burst=burst, dates=len(dates), first=str(dates[0]), last=str(dates[-1]),
                            dx=float(np.median(abs(np.diff(ds.x)))),dy=float(np.median(abs(np.diff(ds.y)))),
                            crs=epsg,probe_finite=int(np.isfinite(probe).sum()),
                            source_attrs={k:str(v) for k,v in ds.attrs.items()}))
    return records


def fit_tile(ds, burst, mask, qc=None):
    from insardev import Batch, Stack
    from insardev.utils_geometry import phase_to_los
    import xarray as xr

    if 'VH' in ds:
        ds = ds.drop_vars('VH')
    raw = ds.VV.transpose('date','y','x').load()
    amp = abs(raw).where(np.isfinite(raw) & (abs(raw)>0))
    mean = amp.mean('date')
    dispersion = amp.std('date')/mean
    if qc is None:
        qc = {}
    n_obs = amp.count('date').values
    min_obs = max(PLAN['min_dates'],int(np.ceil(.8*raw.sizes['date'])))
    da = dispersion.values
    covered = mask & (n_obs>=min_obs)
    stable = covered & (da<=PLAN['amplitude_dispersion'])
    qc.update(in_corridor=int(mask.sum()), with_signal=int((mask & (n_obs>0)).sum()),
              sufficient_dates=int(covered.sum()), stable_amplitude=int(stable.sum()),
              stable_with_all_finite_dates=int((stable & np.isfinite(raw.values).all(axis=0)).sum()),
              finite_fit=0, coherence_at_least_050=0, accepted=0,
              max_observations=int(n_obs[mask].max(initial=0)), required_observations=min_obs,
              coherence_max=np.nan,
              dispersion_min=float(da[covered].min()) if covered.any() else np.nan)
    if not stable.any():
        return None
    # fit1d rejects an entire series containing a NaN. Its documented non-zero
    # sample handling uses zero amplitude to omit a date. Keep the original
    # missing mask for phase reconstruction and exports.
    fit_input = raw.where(np.isfinite(raw),other=0).where(xr.DataArray(stable,dims=('y','x')))
    masked = ds.assign(VV=fit_input).chunk({'date':-1,'x':64,'y':64})
    stack = Stack({burst:masked})
    # Fit stable-amplitude candidates before applying the same acceptance threshold.
    # Sub-threshold fits are counted in QC only.
    model = stack.fit1d(0.,max_dh=25,max_dv=100,step_dv=2,step_dh=8)
    result = model[burst].compute()
    model = Batch({burst:result})
    coherence = result.coherence.values
    fitted = stable & np.isfinite(coherence) & np.isfinite(result.velocity.values)
    good = fitted & (coherence>=PLAN['coherence'])
    qc.update(finite_fit=int(fitted.sum()), coherence_at_least_050=int((fitted & (coherence>=.5)).sum()),
              accepted=int(good.sum()), coherence_max=float(coherence[fitted].max()) if fitted.any() else np.nan)
    if not good.any():
        return None
    full = stack.predict(model,baseline='BPR',ref=0)[burst]['VV']
    linear = stack.predict(model,baseline=None,ref=0)[burst]['VV']
    height = (full-linear).transpose('date','y','x').values[:,good]
    # Stack phase is the conjugate of the LOS observation convention.
    phase = -np.angle(raw.values[:,good]*np.exp(1j*height))
    phase[~np.isfinite(raw.values[:,good]) | (abs(raw.values[:,good])==0)] = np.nan
    inc = ds.stage3_incidence.values[good]
    look = np.deg2rad(ds.stage3_look.values[good])
    lam = float(np.ravel(ds.radar_wavelength.values)[0])
    scale = float(phase_to_los(np.asarray(1.),lam))*1000
    rows, cols = np.where(good)
    return dict(xy=np.c_[ds.x.values[cols],ds.y.values[rows]],phase=phase,
                speed=result.velocity.values[good]*scale, scale=scale,
                dem=result.height.values[good]*(-scale/1000),
                dispersion=dispersion.values[good], coherence=result.coherence.values[good],
                rmse=result.rmse.values[good], incidence=inc, look=look)


def empty_burst(dates):
    """Represent an empty burst on the orbit's epoch axis."""
    return dict(xy=np.empty((0,2)), los=np.empty((len(dates),0)),
                previous_los=np.empty((len(dates),0)), flag=np.empty((len(dates),0),dtype=np.uint8),
                burst=np.array([],dtype=str), **{key:np.array([]) for key in
                ('speed','dem','dispersion','coherence','rmse','incidence','look','neighbor_median_mm')})


def point_burst(ds, burst, dates, cache, qc_path):
    cache.mkdir(parents=True,exist_ok=True)
    ref = np.array(Transformer.from_crs(4326,32642,always_xy=True).transform(*SITE['ref_lonlat']))
    tree = cKDTree(BANK_FRAME[['east_m','north_m']].to_numpy())
    size = PLAN['tile']
    output, tile_qc = [], []
    t0 = time.monotonic()
    for y in range(0,ds.sizes['y'],size):
        for x in range(0,ds.sizes['x'],size):
            tile = ds.isel(y=slice(y,y+size),x=slice(x,x+size))
            xx,yy = np.meshgrid(tile.x,tile.y)
            xy = np.c_[xx.ravel(),yy.ravel()]
            dist,_ = tree.query(xy)
            mask = ((dist<=750) | (np.linalg.norm(xy-ref,axis=1)<=SITE['ref_radius_m'])).reshape(xx.shape)
            if not mask.any():
                continue
            path = cache/f'{y}_{x}.npz'
            if not path.exists():
                qc = {}
                result = fit_tile(tile,burst,mask,qc)
                atomic_npz(path,qc_json=json.dumps(qc),**(result or {}))
            with np.load(path) as data:
                tile_qc.append(dict(y_index=y,x_index=x,**json.loads(data['qc_json'].item())))
                if 'xy' in data:
                    output.append({key:data[key] for key in data.files if key!='qc_json'})
        if y% (size*4)==0:
            print(f'{burst} {dates[-1]}: {min(y+size,ds.sizes["y"])}/{ds.sizes["y"]} rows, {time.monotonic()-t0:.0f}s',flush=True)
    table = pd.DataFrame(tile_qc)
    table.to_csv(qc_path,index=False)
    totals = {key:int(table[key].sum()) if key in table else 0
              for key in ('in_corridor','with_signal','sufficient_dates','stable_amplitude','stable_with_all_finite_dates','finite_fit','accepted')}
    print(f'{burst} {dates[-1]} selection: {totals}',flush=True)
    if not output:
        return empty_burst(dates)
    merged = {k:np.concatenate([r[k] for r in output],axis=1 if k=='phase' else 0)
              for k in output[0] if k!='scale'}
    phase = merged.pop('phase')
    scale = float(output[0]['scale'])
    series, flags = temporal_paths(phase,dates,merged['speed']/scale)
    merged['los'] = series*scale
    start = np.r_[0,np.arange(len(dates)-1)]
    short = (dates-dates[start])<=np.timedelta64(12,'D')
    short[0] = False
    merged['previous_los'] = np.where(short[:,None],
        np.angle(np.exp(1j*(phase-phase[start])))*scale,np.nan)
    merged['flag'] = flags
    if len(merged['xy'])>1:
        dist,nn = cKDTree(merged['xy']).query(merged['xy'],k=2)
        near = nn[:,1]
        inconsistency = abs(merged['los']-merged['los'][:,near])
        merged['neighbor_median_mm'] = np.nanmedian(inconsistency,axis=0)
        merged['neighbor_median_mm'][dist[:,1]>50] = np.nan
    else:
        merged['neighbor_median_mm'] = np.full(len(merged['xy']),np.nan)
    merged['burst'] = np.repeat(burst,len(merged['xy']))
    return merged


def point_orbit(stack, orbit, cutoff, cache, out, spacing):
    bursts = sorted(stack.keys())
    dates = np.intersect1d(*[stack[b].date.values.astype('datetime64[D]') for b in bursts])
    dates = dates[dates<=np.datetime64(cutoff)]
    incidence,look = stack.incidence(),stack.look()
    data = []
    for burst in bursts:
        dataset = stack[burst]
        subset = dataset.isel(date=np.isin(dataset.date.values.astype('datetime64[D]'),dates))
        subset = subset.assign(stage3_incidence=incidence[burst]['incidence'],
                               stage3_look=look[burst]['look'])
        data.append(point_burst(subset,burst,dates,cache/burst,out/f'{orbit}_{burst}_{cutoff}_selection.csv'))
    ref = np.array(Transformer.from_crs(4326,32642,always_xy=True).transform(*SITE['ref_lonlat']))
    left,right = overlap_links(data[0]['xy'],data[1]['xy'],min(spacing)*.75)
    xref = [np.linalg.norm(d['xy']-ref,axis=1)<=SITE['ref_radius_m'] for d in data]
    direct = [np.nanmedian(d['los'][:,mask],axis=1) if mask.any() else np.full(len(dates),np.nan)
              for d,mask in zip(data,xref,strict=True)]
    for values,d,mask in zip(direct,data,xref,strict=True):
        values[np.isfinite(d['los'][:,mask]).sum(1)<PLAN['min_cell']] = np.nan
    seam = data[1]['los'][:,right]-data[0]['los'][:,left]
    offset = np.nanmedian(seam,axis=1) if len(left) else np.full(len(dates),np.nan)
    offset[np.isfinite(seam).sum(1)<PLAN['min_cell']] = np.nan
    anchors = [np.where(np.isfinite(direct[0]),direct[0],direct[1]-offset),
               np.where(np.isfinite(direct[1]),direct[1],direct[0]+offset)]
    qc = pd.DataFrame(dict(date=dates,overlap_points=np.isfinite(seam).sum(1),seam_offset_mm=offset,
                           reference_0=anchors[0],reference_1=anchors[1]))
    qc.to_csv(out/f'{orbit}_{cutoff}_reference.csv',index=False)
    if not any(np.isfinite(a).any() for a in anchors):
        print(f'{orbit} {cutoff}: no supported phase reference; preserving selection QC and native phase differences',flush=True)
    for d,anchor in zip(data,anchors,strict=True):
        d['los'] -= anchor[:,None]
        d['flag'][~np.isfinite(anchor),:] = 1
        d['solved_speed'] = np.full(len(d['xy']),np.nan)
        for i in range(len(d['xy'])):
            keep = np.isfinite(d['los'][:,i])
            if keep.sum()>=PLAN['min_dates']:
                d['solved_speed'][i] = slope(dates[keep],d['los'][keep,i],365.25)
    drop_duplicates = np.ones(len(data[1]['xy']),bool)
    # Keep the second burst when it supplies more usable samples.
    first_keep = np.ones(len(data[0]['xy']),bool)
    prefer_right = (np.isfinite(data[1]['los'][:,right]).sum(0)>
                    np.isfinite(data[0]['los'][:,left]).sum(0))
    first_keep[left[prefer_right]] = False
    drop_duplicates[right[~prefer_right]] = False
    result = {}
    for k in data[0]:
        ax = 1 if k in ('los','flag','previous_los') else 0
        result[k] = np.concatenate([np.compress(first_keep,data[0][k],axis=ax),
                                    np.compress(drop_duplicates,data[1][k],axis=ax)],axis=ax)
    atomic_npz(out/f'{orbit}_{cutoff}_points.npz',dates=dates,**result)
    return dates,result


def aggregate(xy, dates, los, incidence, look, minimum, axis=BANK_FRAME, offsets=(0,)):
    along,side,index = axis_coordinates(xy,axis)
    dry = axis.dry.to_numpy()[index].astype(bool) & on_land(xy,LAND)
    frames = []
    # Different tracks are compared by common cells, not by nearest reflectors.
    for offset in offsets:
        take = dry & (side>=15+offset) & (side<115+offset)
        ids = np.flatnonzero(take)
        keys = np.c_[np.floor(along[ids]/25)*25+12.5,np.floor((side[ids]-15-offset)/20)*20+25]
        cells, inverse = np.unique(keys,axis=0,return_inverse=True)
        for j,(chain,off) in enumerate(cells):
            use = ids[inverse==j]
            if len(use)<minimum:
                continue
            phase = los[:,use]
            n = np.isfinite(phase).sum(1)
            series = np.divide(np.nansum(phase,axis=1),n,out=np.full(len(n),np.nan),where=n>=minimum)
            frames.append(pd.DataFrame(dict(date=dates,chain_m=chain,inland_m=off,offset_m=offset,
                los_mm=series,n=n,vertical=np.cos(incidence[use]).mean(),
                east=(-np.sin(incidence[use])*np.sin(look[use])).mean())))
    columns = ['date','chain_m','inland_m','offset_m','los_mm','n','vertical','east']
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=columns)


def components(asc, desc):
    rows = []
    keys = ['chain_m','inland_m','offset_m']
    asc = asc.dropna(subset=['los_mm'])
    desc = desc.dropna(subset=['los_mm'])
    groups = {k:d.sort_values('date') for k,d in desc.groupby(keys)}
    for key,a in asc.groupby(keys):
        if key not in groups:
            continue
        d = groups[key]
        a = a.sort_values('date')
        dates = a.date.to_numpy().astype('datetime64[D]').astype(int)
        dd = d.date.to_numpy().astype('datetime64[D]').astype(int)
        stop = np.searchsorted(dd,dates)
        lo,hi = np.clip(stop-1,0,len(dd)-1),np.clip(stop,0,len(dd)-1)
        keep = (dates>=dd[0]) & (dates<=dd[-1]) & ((dd[hi]-dd[lo])<=PLAN['max_bridge_days'])
        if not keep.any():
            continue
        av,ae = a.vertical.iloc[0],a.east.iloc[0]
        dv,de = d.vertical.iloc[0],d.east.iloc[0]
        det = av*de-ae*dv
        if abs(det)<.1:
            continue
        asc_los = a.los_mm.to_numpy()[keep]
        desc_los = np.interp(dates[keep],dd,d.los_mm)
        up = (de*asc_los-ae*desc_los)/det
        east = (av*desc_los-dv*asc_los)/det
        rows.append(a.loc[keep].assign(settlement_mm=-(up-up[0]),east_mm=east-east[0],
                    asc_eq_mm=-(asc_los-asc_los[0])/av,desc_eq_mm=-(desc_los-desc_los[0])/dv))
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(
        columns=[*asc.columns,'settlement_mm','east_mm','asc_eq_mm','desc_eq_mm'])


def los_reference(cache,out):
    from sardoba_absolute_replay import invert_sbas, prepare
    from sardoba_multiscale import quality

    results = []
    with np.load(cache) as a:
        cutoff = np.datetime64(DATES[-1])
        xy, samples, _ = prepare(a,cutoff)
        shore,q = quality(a,cutoff)
        shore = shore[q>=.4]
        design = np.c_[np.ones(len(xy)),(xy-xy.mean(0))/1000]
        for orbit, (dates, edges, los, bg, ref, vert, east) in zip(('ASC','DESC'),samples,strict=True):
            count = np.searchsorted(dates,cutoff,side='right')
            use = edges[:,1]<count
            ids = np.unique(np.r_[shore,np.flatnonzero(bg|ref)])
            observations = los[np.ix_(use,ids)].astype(float)
            observations -= np.nanmedian(observations[:,ref[ids]],axis=1,keepdims=True)
            fitted,_ = invert_sbas(observations[:,None,:],edges[use],count,np.ones((1,len(ids)),bool))
            fitted = fitted[:,0,:].astype(float)
            complete = np.isfinite(fitted).all(0)
            controls = bg[ids]&complete
            refs = ref[ids]&complete
            fitted -= (design[ids]@np.linalg.lstsq(design[ids][controls],fitted[:,controls].T,rcond=None)[0]).T
            fitted -= np.median(fitted[:,refs],axis=1,keepdims=True)
            inc = np.arccos(vert[shore])
            look = np.arcsin(np.clip(-east[shore]/np.sin(inc),-1,1))
            result = aggregate(xy[shore],dates[:count],fitted[:,np.searchsorted(ids,shore)],inc,look,2,
                               offsets=(-20,-10,0,10,20))
            target_support = np.min(abs(result.chain_m.to_numpy()[:,None]-np.array(list(TARGETS.values()))),axis=1)<=500
            results.append(result[(result.offset_m==0)|target_support].assign(orbit=orbit))
    pd.concat(results,ignore_index=True).to_csv(out,index=False,compression={'method':'gzip','mtime':0},float_format='%.4f')


def comparison(cells, reference, out, cutoff, prior=None):
    if prior is None:
        prior = []
    reference = reference[reference.date<=pd.Timestamp(cutoff)]
    merged = cells.merge(reference,on=['orbit','date','chain_m','inland_m','offset_m'],suffixes=('_ps','_sbas'))
    valid = merged.dropna(subset=['los_mm_ps','los_mm_sbas']).sort_values('date').copy()
    group = ['orbit','chain_m','inland_m','offset_m']
    for name in ('ps','sbas'):
        k = 'los_mm_'+name
        valid[k] -= valid.groupby(group)[k].transform('first')
    valid['error_mm'] = valid.los_mm_ps-valid.los_mm_sbas
    valid.to_csv(out/f'common_LOS_{cutoff}.csv.gz',index=False)
    summaries = []
    rng = np.random.default_rng(311)
    for (orb,offset),g in valid.groupby(['orbit','offset_m']):
        error = g.error_mm.to_numpy()
        block = g.groupby([g.chain_m//500,(g.date-pd.Timestamp('2015-01-01')).dt.days//90]).error_mm.agg(['sum','size'])
        draws = rng.integers(len(block),size=(500,len(block)))
        mean = block['sum'].to_numpy()[draws].sum(1)/block['size'].to_numpy()[draws].sum(1)
        summaries.append(dict(orbit=orb,offset_m=offset,samples=len(error),bias_mm=error.mean(),
            mae_mm=abs(error).mean(),rmse_mm=np.sqrt(np.mean(error**2)),
            sign_match=np.mean(np.sign(g.los_mm_ps)==np.sign(g.los_mm_sbas)),
            block_bias_lo=np.quantile(mean,.025),block_bias_hi=np.quantile(mean,.975)))
    pd.DataFrame(summaries,columns=['orbit','offset_m','samples','bias_mm','mae_mm','rmse_mm',
                                  'sign_match','block_bias_lo','block_bias_hi']).to_csv(
        out/f'comparison_{cutoff}.csv',index=False)
    asc,desc = (cells[cells.orbit==o] for o in ('ASC','DESC'))
    up = components(asc,desc)
    ref_up = components(reference[reference.orbit=='ASC'],reference[reference.orbit=='DESC'])
    both = up.merge(ref_up,on=['date','chain_m','inland_m','offset_m'],suffixes=('_ps','_sbas'))
    if not both.empty:
        both = both.sort_values('date')
        for field in ('settlement_mm','east_mm'):
            for product in ('ps','sbas'):
                name=field+'_'+product
                both[name]-=both.groupby(['chain_m','inland_m','offset_m'])[name].transform('first')
    both.to_csv(out/f'common_Up_East_{cutoff}.csv.gz',index=False)
    up.to_csv(out/f'PS_Up_East_{cutoff}.csv.gz',index=False)
    values = ['settlement_mm','asc_eq_mm','desc_eq_mm']
    small = up[(up.offset_m==0)].sort_values('date')
    def cell_rates(frame,minimum):
        return [(key,*slope(g.date.to_numpy().astype('datetime64[D]'),g[values].to_numpy(),365.25))
                for key,g in frame.groupby(['chain_m','inland_m']) if len(g)>=minimum]

    rates = cell_rates(small,PLAN['min_dates'])
    annual_rates = cell_rates(small[small.date>=pd.Timestamp(cutoff[:4]+'-01-01')],6)
    if rates:
        coords = np.array([r[0] for r in rates])
        grid = np.arange(0,27300,10)
        profile = profiles(*coords.T,np.asarray([r[1:] for r in rates]),grid,0,0)
        if annual_rates:
            annual_x,annual_y = np.asarray([r[0] for r in annual_rates]).T
            annual = profiles(annual_x,annual_y,np.asarray([r[1:] for r in annual_rates]),grid,0,0)
            _,_,annual_evidence = score_profile(annual,[])
        else:
            annual_evidence = pd.Series(np.nan,index=grid)
        detailed,scores,evidence = score_profile(profile,prior,annual_evidence)
        ranked,selected = evaluate(scores,10)
        detailed.to_csv(out/f'profiles_{cutoff}.csv',index=False)
        scores.to_csv(out/f'ranking_{cutoff}.csv')
        pd.DataFrame(ranked).to_csv(out/f'targets_{cutoff}.csv',index=False)
        selection = pd.DataFrame(selected,columns=['method','budget_pct','bin_m'])
        selection.to_csv(out/f'inspection_{cutoff}.csv',index=False)
        overlaps = []
        for method,grouped in selection[selection.budget_pct==5].groupby('method'):
            starts = grouped.bin_m.to_numpy()
            for label,a,b in [('May04',5050,5220),('May24',5070,5200)]:
                overlap = np.maximum(0,np.minimum(starts+5,b)-np.maximum(starts,a)).sum()
                overlaps.append(dict(method=method,optical_date=label,selected_m=len(starts)*5,overlap_m=overlap))
        pd.DataFrame(overlaps).to_csv(out/f'overlap_{cutoff}.csv',index=False)
        for span,qualifier in [(None,'AH'),(1000,'G2')]:
            fig,ax=plt.subplots(figsize=(10,3),layout='constrained')
            for width,g in detailed.groupby('width_m'):
                if span:
                    g=g[abs(g.center_m-G2)<=span]
                ax.plot(g.center_m/1000,g.difference,label=f'{width} m')
            ax.axvline(G2/1000,color='.35',ls=':')
            ax.set(xlabel='Chainage (km)',ylabel='Right minus left (mm/yr)',title=f'Point-based contrast | {cutoff}')
            ax.legend(ncol=4,fontsize=8)
            save(fig,out/f'profile_{qualifier}_{cutoff}')
        return evidence
    (out/f'coverage_{cutoff}.json').write_text(json.dumps(dict(status='insufficient_common_cells')))
    return None


def save(fig,path):
    for ext in ('.png','.pdf'):
        fig.savefig(path.with_suffix(ext),dpi=180)
    plt.close(fig)


def fixed_points(data, dates, axis, target_map, geometry):
    chain,side,index = axis_coordinates(data['xy'],axis)
    land = on_land(data['xy'],LAND)&axis.dry.to_numpy()[index].astype(bool)
    rows = []
    for label, target in target_map.items():
        if not np.isfinite(target):
            continue
        for offset in (-20,-10,0,10,20):
            for section,lo,hi in [('south',target-150,target),('north',target,target+150),
                                  ('center',target-75,target+75),('left',target-225,target-75),
                                  ('right',target+75,target+225)]:
                for band, low, high in [('primary',15,65),('near',15,55),('far',75,115)]:
                    select = land & (chain>=lo) & (chain<hi) & (side>=low+offset) & (side<high+offset)
                    val = data['los'][:,select]
                    reliable = np.where(data['flag'][:,select]==0,val,np.nan)
                    for field, series in [('all_connected',val),('alternate_paths',reliable),('direct_previous_pair',data['previous_los'][:,select])]:
                        n = np.isfinite(series).sum(1)
                        los = np.divide(np.nansum(series,axis=1),n,out=np.full(len(n),np.nan),
                                        where=n>=PLAN['min_cell'])
                        inc,az = data['incidence'][select],data['look'][select]
                        rows.append(pd.DataFrame(dict(date=dates,previous_date=np.r_[dates[:1],dates[:-1]],geometry=geometry,target=label,
                            chain_m=target,section=section,band=band,offset_m=offset,quality=field,
                            los_mm=los,n=n,vertical=np.mean(np.cos(inc)) if len(inc) else np.nan,
                            east=np.mean(-np.sin(inc)*np.sin(az)) if len(inc) else np.nan)))
    return pd.concat(rows,ignore_index=True)


def fixed_comparison(fixed,out,cutoff):
    keys = ['geometry','target','section','band','offset_m','quality']
    ids = fixed[keys].drop_duplicates().reset_index(drop=True).reset_index(names='key')
    values = fixed[fixed.quality!='direct_previous_pair'].merge(ids,on=keys).assign(inland_m=0)
    # Use the shared interpolation and geometry operator with a stable synthetic group key.
    values = values.drop(columns='chain_m').rename(columns={'key':'chain_m'})
    up = components(values[values.orbit=='ASC'],values[values.orbit=='DESC'])
    if not up.empty:
        up = up.drop(columns=keys).rename(columns={'chain_m':'key'}).merge(ids,on='key')
        groups = ['geometry','target','offset_m','quality','date']
        pivot = up.pivot(index=groups,columns=['section','band'],values='settlement_mm')
        delta = pivot.get(('south','primary'),np.nan)-pivot.get(('north','primary'),np.nan)
        frame = pivot.index.to_frame(index=False)
        frame['south_minus_north_mm'] = delta.to_numpy() if hasattr(delta,'to_numpy') else delta
        across = {}
        for section in ['left','center','right']:
            across[section] = pivot.get((section,'far'),np.nan)-pivot.get((section,'near'),np.nan)
        localized = (across['left']+across['right'])/2-across['center']
        frame['local_near_far_mm'] = localized.to_numpy() if hasattr(localized,'to_numpy') else localized
        frame.to_csv(out/f'fixed_contrasts_{cutoff}.csv',index=False)
        stats = []
        for labels,d in frame.groupby(groups[:-1]):
            d = d.dropna(subset=['south_minus_north_mm']).sort_values('date')
            if len(d)<2:
                continue
            latest = d[d.date>=pd.Timestamp(cutoff)-pd.Timedelta(days=90)]
            stats.append(dict(zip(groups[:-1],labels,strict=True),first=d.date.iloc[0],
                last=d.date.iloc[-1],epochs=len(d),final_mm=d.south_minus_north_mm.iloc[-1],
                rate_mmyr=slope(d.date.to_numpy().astype('datetime64[D]'),d.south_minus_north_mm.to_numpy(),365.25),
                late_epochs=len(latest),late_change_mm=latest.south_minus_north_mm.iloc[-1]-
                latest.south_minus_north_mm.iloc[0] if len(latest)>=2 else np.nan))
        pd.DataFrame(stats).to_csv(out/f'fixed_summary_{cutoff}.csv',index=False)
        subset = frame[(frame.geometry=='waterline')&(frame.target=='G2')&(frame.offset_m==0)]
        fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained')
        for quality,d in subset.groupby('quality'):
            ax.plot(d.date,d.south_minus_north_mm,label=quality.replace('_',' '))
        ax.set(xlabel='Date',ylabel='South minus north (mm)',title=f'G2 differential settlement | {cutoff}')
        if not subset.empty:
            ax.legend()
        save(fig,out/f'G2_series_{cutoff}')
    g2 = fixed[(fixed.geometry=='waterline')&(fixed.target=='G2')&(fixed.offset_m==0)&
               (fixed.band=='primary')&fixed.section.isin(['south','north'])]
    last = []
    for orbit,a,b in [('ASC','2020-04-17','2020-04-29'),('DESC','2020-04-11','2020-04-23')]:
        track = g2[g2.orbit==orbit]
        track = track[(track.quality!='direct_previous_pair') |
                      ((track.date==pd.Timestamp(b))&(track.previous_date==pd.Timestamp(a)))]
        sub = track.pivot(index=['quality','date'],columns='section',values='los_mm')
        for quality in sub.index.get_level_values(0).unique():
            d = (sub.loc[quality,'north']-sub.loc[quality,'south']).reindex(pd.to_datetime([a,b]))
            last.append(dict(orbit=orbit,start=a,end=b,quality=quality,contrast_mm=d.iloc[1] if quality=='direct_previous_pair' else d.iloc[1]-d.iloc[0]))
    pd.DataFrame(last).to_csv(out/f'G2_last_native_{cutoff}.csv',index=False)


def load_stacks(paths):
    from distributed import Client
    from insardev import Stack

    # Stack.load registers a worker plugin even for local Zarr stores.
    # It returns lazy disk-read graphs that can run on the threaded scheduler.
    with Client(processes=False, n_workers=1, threads_per_worker=3, dashboard_address=None):
        return {orbit: Stack().load(str(path)) for orbit, path in paths.items()}


def run(asc, desc, out, scratch):
    import importlib.metadata
    import subprocess
    import dask

    if importlib.metadata.version('insardev')!='2026.12.12':
        raise RuntimeError('Expected insardev 2026.12.12')
    out.mkdir(parents=True,exist_ok=True)
    revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    paths = {o: unpack(p,scratch/'zarr') for o,p in [('ASC',asc),('DESC',desc)]}
    stacks = load_stacks(paths)
    reports = {o:stack_report(s,o) for o,s in stacks.items()}
    # Geometry depends on fixed archive metadata, including its acquisition reference.
    # Complex phase and point selection are limited to the cutoff below.
    for orbit,stack in stacks.items():
        for burst in stack.keys():
            arrays = (stack.incidence()[burst]['incidence'],stack.look()[burst]['look'])
            for arr in arrays:
                sample = arr.isel(x=arr.sizes['x']//2,y=arr.sizes['y']//2).values
                if not np.isfinite(sample):
                    print(f'{orbit} {burst}: centre geometry sample is masked',flush=True)
    inventory = {o:{'path':str(p),'mtime':p.stat().st_mtime_ns,
                    'sample_sha256':hashlib.sha256(p.read_bytes() if p.is_file() and p.stat().st_size<1048576
                                                  else str(reports[o]).encode()).hexdigest()}
                 for o,p in paths.items()}
    manifest = dict(revision=revision,parameters=PLAN,stacks=reports,inputs=inventory,
        acquisition_resolution_note='Spacing is stored sample spacing. Xie et al. give approximately 5 × 20 m image resolution.',
        method='Geocoded complex point processing, short temporal graph, burst tie by exact-grid overlaps',
        limitations=['Input geocoding can depend on a reference outside the cutoff.',
                     'Short-edge integer cycles beyond the ambiguity bound can remain invisible.',
                     'SBAS reference shares original scenes. Earlier comparisons use final-cutoff SBAS.',
                     'North motion assumed zero for decomposition.'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for pattern in ('axis*.csv','geometry.*','xie_comparison.csv','sbas_g2_trace.csv','README.md'):
        for path in ASSETS.glob(pattern):
            shutil.copy2(path,out/path.name)
    reference = pd.read_csv(ASSETS/'sbas_los.csv.gz',parse_dates=['date'])
    alternate = pd.read_csv(ASSETS/'axis_optical.csv')
    axis_points = np.column_stack([np.interp(list(TARGETS.values()),BANK_FRAME.s_m,BANK_FRAME[c])
                                   for c in ('east_m','north_m')])
    targets,_,idx = axis_coordinates(axis_points,alternate)
    remapped = dict(zip(TARGETS,np.where(alternate.dry.to_numpy()[idx]>0,targets,np.nan),strict=True))
    completed, cache_cells, fixed_data = [], {}, {}
    with dask.config.set(scheduler='threads',num_workers=3):
        for cutoff in DATES[::-1]:
            cells,fixed = [],[]
            for orbit, stack in stacks.items():
                state = dict(revision=revision,parameters=PLAN,inventory=inventory[orbit],cutoff=cutoff)
                token = hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()[:20]
                spacing = (reports[orbit][0]['dx'],reports[orbit][0]['dy'])
                dates,data = point_orbit(stack,orbit,cutoff,scratch/token,out,spacing)
                cells.append(aggregate(data['xy'],dates,data['los'],data['incidence'],data['look'],
                             PLAN['min_cell'],offsets=(-20,-10,0,10,20)).assign(orbit=orbit))
                for axis,mapping,name in [(BANK_FRAME,TARGETS,'waterline'),(alternate,remapped,'optical_proxy')]:
                    fixed.append(fixed_points(data,dates,axis,mapping,name).assign(orbit=orbit))
            cache_cells[cutoff] = pd.concat(cells,ignore_index=True)
            fixed_data[cutoff] = pd.concat(fixed,ignore_index=True)
            fixed_data[cutoff].to_csv(out/f'fixed_LOS_{cutoff}.csv.gz',index=False)
            fixed_comparison(fixed_data[cutoff],out,cutoff)
            fig,ax = plt.subplots(figsize=(9,3),layout='constrained')
            for orbit,group in cache_cells[cutoff].query('offset_m==0').groupby('orbit'):
                support=group.groupby('chain_m').n.median()
                ax.scatter(support.index/1000,support,s=4,label=orbit,alpha=.6)
            ax.set(xlabel='Chainage (km)',ylabel='Median points per cell',title=f'Point coverage | {cutoff}')
            if not cache_cells[cutoff].empty:
                ax.legend()
            save(fig,out/f'coverage_{cutoff}')
            cache_cells[cutoff].to_csv(out/f'cells_{cutoff}.csv.gz',index=False)
            if cutoff==DATES[-1]:
                comparison(cache_cells[cutoff],reference,out,cutoff)
            completed.append(cutoff)
            (out/'status.json').write_text(json.dumps(dict(processed=completed,comparisons='pending'),indent=2))
            print(f'Completed both orbits through {cutoff}',flush=True)
    prior = []
    for cutoff in DATES:
        evidence = comparison(cache_cells[cutoff],reference,out,cutoff,prior)
        if evidence is not None:
            prior.append(evidence)
    supported = [cutoff for cutoff,data in cache_cells.items()
                 if set(data.loc[data.los_mm.notna(),'orbit'])=={'ASC','DESC'}]
    (out/'status.json').write_text(json.dumps(dict(processed=completed,
        both_orbits_with_referenced_cells=supported,
        comparisons='complete' if len(supported)==len(completed) else 'limited_by_point_support'),indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='task',required=True)
    ref = sub.add_parser('reference')
    ref.add_argument('cache',type=Path)
    ref.add_argument('output',type=Path)
    process = sub.add_parser('run')
    process.add_argument('--asc',type=Path)
    process.add_argument('--desc',type=Path)
    process.add_argument('--inputs',type=Path,default=Path('/kaggle/input'))
    process.add_argument('--out',type=Path,required=True)
    process.add_argument('--scratch',type=Path,default=Path('/tmp/sardoba_stage3'))
    args = parser.parse_args()
    if args.task=='reference':
        los_reference(args.cache,args.output)
    else:
        run(args.asc or locate(args.inputs,'ASC'),args.desc or locate(args.inputs,'DESC'),args.out,args.scratch)


if __name__=='__main__':
    main()
