"""Compare one parameter set against all eight published Sardoba FS targets."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.tri import LinearTriInterpolator, Triangulation
from numba import njit

from sardoba_fs_design import CASES, DATES, DEPTHS
from sardoba_fs_fig13 import SECTION, TOES, traced_arc
from sardoba_seepage import Seepage
from sardoba_slopes import WATER, bishop, circles


@njit(cache=True)
def minima(base, top, sine, cosine, arm, x, pressure, level, density,
           cohesion, friction, depth, groups):
    best = np.full(3, np.inf)
    for i in range(len(base)):
        w = density * (top[i] - base[i])
        external = np.where(x[i] <= 160, WATER * np.maximum(level-top[i], 0), 0)
        moment = np.sum(w*sine[i] + external*arm[i])
        if moment <= 0:
            continue
        strata = np.where(base[i] >= 0, 0, np.where(base[i] >= -depth, 1, 2))
        f = friction[strata]
        strength = cohesion[strata] + np.maximum(0, w + external - pressure[i])*f
        fs = 2.0
        for _ in range(60):
            m = cosine[i] + sine[i]*f/max(fs, .01)
            result = np.sum(strength/np.maximum(m, .01))/max(moment, .001)
            if abs(result-fs) < 1e-6 and m.min() > .2:
                for j in range(3):
                    if groups[i, j] and result < best[j]:
                        best[j] = result
                break
            fs = result
    return best


def surface_bank(up):
    arc = traced_arc(up)
    grid = circles(up, 160, section=SECTION, toes=TOES)
    depth = grid["base"].min(axis=1) >= arc["base"].min()-2
    end_a, end_b = arc["x"][0, [0, -1]]
    near = depth & (abs(grid["exit"]-end_a) <= 20) & (abs(grid["entry"]-end_b) <= 20)
    names = ["base", "top", "sn", "cs", "arm", "x"]
    fields = {name: np.vstack([grid[name], arc[name]]) for name in names}
    groups = np.c_[np.r_[np.ones(len(depth), bool), False], np.r_[near, False],
                   np.r_[np.zeros(len(depth), bool), True]]
    return fields, groups


def pressure_history(case, banks):
    name, k, cutoff, drained, deep = case
    print(name, flush=True)

    def multiplier(x, z):
        wall = (abs(x - 163) <= 4) & (z < 0) & (z >= -cutoff)
        return np.where(wall, .1, np.where(z < -8.5, deep, 1.))

    fem = Seepage(2.5, k, 1, section=SECTION, upstream_limit=160, toe=286,
                  conductivity_multiplier=multiplier)
    x, z = fem.nodes.T
    if drained:
        columns = np.unique(x[(x >= 240) & (x < 286)])
        fem.internal_drain = np.array([
            ids[np.argmin(abs(z[ids]))] for col in columns
            if (ids := np.flatnonzero(x == col)).size
        ])
    tri = Triangulation(x, z, fem.tri)
    head = np.maximum(0, DEPTHS[0]*(286-x)/256)
    for _ in range(12):
        head, _ = fem.step(head, DEPTHS[0], 500)
    head, spin = fem.step(head, DEPTHS[0], 1e8)
    if abs(spin[1]) > 1e-4:
        raise ValueError("Incomplete initialization")
    days = pd.date_range(DATES[0], DATES[-1])
    pool = pd.Series(DEPTHS, index=DATES).reindex(days).interpolate()
    fields = []
    for i, (day, level) in enumerate(pool.items()):
        if i:
            head, _ = fem.step(head, level, 1)
        if day in DATES:
            interp = LinearTriInterpolator(tri, head)
            pressures = []
            for bank, _ in banks:
                v = interp(bank["x"], bank["base"])
                if np.ma.getmaskarray(v).any():
                    raise ValueError("Slip outside mesh")
                pressures.append(WATER*np.maximum(0, v.data-bank["base"]))
            fields.append(pressures)
    return np.array(fields) if all(a[0].shape == a[1].shape for a in fields) else fields


def run(reference, out, *, reuse=False):
    out.mkdir(parents=True, exist_ok=True)
    banks = [surface_bank(up) for up in (True, False)]
    fill = [(10,22.5), (5,20), (5,25), (10,20), (10,25), (15,22.5), (15,27.5)]
    upper = [(5,17.5), (5,22.5), (10,22.5), (15,27.5), (20,30)]
    params = []
    for (cf,pf), (cu,pu), bulk, depth in product(fill, upper, [1.65, 1.89], [7.,10.]):
        if cu <= cf and pu <= pf:
            params.append(("weaker_upper", cf,pf,cu,pu,25.,30.,bulk,depth))
    # Stress test deliberately allows an upper foundation stronger than the fill.
    for cu, pu in [(15,27.5), (20,30), (25,30), (30,35)]:
        params.append(("strong_upper_control",10.,22.5,cu,pu,30.,35.,1.65,8.5))
    summaries, candidates = [], []
    methods = ("search", "arc_depth_and_ends", "fig13_arc")
    for case in CASES:
        if case[0] == "previous_K":
            continue
        path = out / f"pressure_{case[0]}.npz"
        if not reuse or not path.exists():
            stages = pressure_history(case, banks)
            np.savez_compressed(path, **{f"p{i}_{j}": a[j] for i,a in enumerate(stages) for j in (0,1)})
        with np.load(path) as archive:
            stages = [[archive[f"p{i}_{j}"] for j in (0,1)] for i in range(4)]
        if case[0] == "design_K_mid":
            for j, (bank,groups) in enumerate(banks):
                args = [bank[n] for n in ("base","top","sn","cs","arm","x")]
                fast = minima(*args, stages[-1][j], DEPTHS[-1], 1.65*WATER, np.array([10.]*3),
                              np.tan(np.deg2rad(np.array([22.5]*3))), 8.5, groups)
                for ix, permitted in enumerate(groups.T):
                    g = {n: bank[n][permitted] for n in bank}
                    fs,_,_ = bishop(g,None,DEPTHS[-1],10,22.5,upstream_limit=160,
                                    pressure=stages[-1][j][permitted])
                    if abs(fs-fast[ix]) > 1e-8:
                        raise ValueError("Fast and reference Bishop methods disagree")
        for family, cf,pf,cu,pu,cd,pd_,bulk,depth in params:
            values = np.zeros((4,2,3))
            for i,level in enumerate(DEPTHS):
                for j,(bank,groups) in enumerate(banks):
                    args = [bank[n] for n in ("base","top","sn","cs","arm","x")]
                    values[i,j] = minima(*args,stages[i][j],level,bulk*WATER,
                        np.array([cf,cu,cd]),np.tan(np.deg2rad(np.array([pf,pu,pd_]))),depth,groups)
            for ix, method in enumerate(methods):
                candidates.append((case[0],method,family,cf,pf,cu,pu,cd,pd_,bulk,depth,*values[:,:,ix].ravel()))
    cols = ["hydraulics","surface","family","fill_c","fill_phi","upper_c","upper_phi",
            "deep_c","deep_phi","bulk_t_m3","deep_top_m"]
    labels = [f"{day.date()}_{side}" for day in DATES for side in ("up","down")]
    frame = pd.DataFrame(candidates, columns=cols+labels)
    if not np.isfinite(frame[labels]).all().all():
        raise ValueError("One or more configurations had no admissible surface")
    published = pd.read_csv(reference, parse_dates=["date"]).set_index(["date","slope"])
    approx = np.array([published.loc[(day,side),"supplement_FS_approx"] for day in DATES for side in ("up","down")])
    text = published.published_FS.fillna(published.supplement_FS_approx)
    targets = np.array([text.loc[(day,side)] for day in DATES for side in ("up","down")])
    for label, anchor in [("text",targets),("figure",approx)]:
        error = frame[labels].to_numpy()-anchor
        frame[f"rmse_{label}"] = np.sqrt(np.mean(error**2,axis=1))
        frame[f"max_abs_{label}"] = np.abs(error).max(axis=1)
        frame[f"rmse_last_{label}"] = np.sqrt(np.mean(error[:,-2:]**2,axis=1))
    frame.to_csv(out/"cycle_candidates.csv", index=False)
    for (family,method), group in frame.groupby(["family","surface"]):
        for variant in ("text","figure"):
            for criterion in (f"rmse_{variant}",f"max_abs_{variant}",f"rmse_last_{variant}"):
                summaries.append(dict(criterion=criterion, **group.loc[group[criterion].idxmin()].to_dict()))
        error = group[labels].to_numpy()-targets
        for i, day in enumerate(DATES):
            train = np.ones(8, dtype=bool)
            train[2*i:2*i+2] = False
            best = np.argmin((error[:,train]**2).mean(axis=1))
            summaries.append(dict(criterion=f"omit_{day.date()}", **group.iloc[best].to_dict()))
    pd.DataFrame(summaries).to_csv(out/"cycle_best.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reuse-pressure", action="store_true")
    args = parser.parse_args()
    run(args.reference,args.out,reuse=args.reuse_pressure)
