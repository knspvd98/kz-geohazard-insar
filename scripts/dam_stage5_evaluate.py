"""Reveal historical labels only after forecasts have been saved."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dam_stage5 import HORIZONS, METHODS, geometry
from pyproj import Transformer
from shapely import Point

EVENTS = {
    "sardoba": ("2020-05-01", 68.4210, 40.3365, 100),
    "vorosh": ("2024-03-30", 76.809594, 43.451294, 12.5),
}
GROUP = ["source", "site", "year", "cutoff", "window", "threshold"]


def union_profile(frame, method, width, step, length):
    # Rank intervals and credit only newly covered metres. Deterministic ties by chainage.
    grid = np.arange(0, length, step) + step / 2
    order = (
        frame[["center", method]]
        .dropna()
        .sort_values([method, "center"], ascending=[False, True])
    )
    if method == "agreement":
        order = order.query("agreement>0")
    first = np.full(len(grid), np.nan)
    n = 0
    for m in order.center:
        hit = np.flatnonzero((abs(grid - m) < width / 2) & ~np.isfinite(first))
        if len(hit):
            first[hit] = n + len(hit)
            n += len(hit)
    return grid, first * step


def run(out):
    f = pd.read_csv(out / "features.csv.gz")
    f["previous"] = np.nan
    # Seasonal optical masks include multiple scenes. Use only dates after the last source scene.
    from dam_transfer import DATA

    optical = pd.read_csv(DATA / "optical.csv")
    optical["land_asof"] = optical.sources.str.findall(r"_(\d{8})T").map(
        lambda v: max(v) if v else ""
    )
    optical["land_asof"] = pd.to_datetime(
        optical.land_asof, format="%Y%m%d"
    ).dt.strftime("%Y-%m-%d")
    f = f.merge(
        optical[["site", "year", "land_asof"]],
        on=["site", "year"],
        how="left",
        validate="many_to_one",
    )
    reject = (f.source == "transfer") & (f.cutoff < f.land_asof)
    f = f[~reject].copy()
    f["previous_age"] = np.nan
    primary = f[(f.window == "season") & (f.threshold == 0.4)].copy()
    keys = ["source", "site", "year"]
    old = {(source, site, year): p for (source, site, year), p in primary.groupby(keys)}
    for (_, site, year, cutoff, _, threshold), g in f.groupby(GROUP):
        if threshold != 0.4:
            continue
        source = g.source.iloc[0]
        prev = old.get((source, site, year - 1))
        if prev is not None:
            same = str(pd.Timestamp(cutoff) - pd.DateOffset(years=1))[:10]
            b = prev[prev.cutoff <= same]
            if len(b):
                b = b[b.cutoff == b.cutoff.max()].set_index("center")
                f.loc[g.index, "previous"] = b.speed.reindex(g.center).to_numpy()
                f.loc[g.index, "previous_age"] = g.age.to_numpy() + 365
    ranks, placebos, controls = [], [], []
    cached = {}
    for cfg, g in f.groupby(GROUP):
        source, site, year, cutoff, window, th = cfg
        width, step = (25, 1) if site == "vorosh" else (150, 5)
        possible = [m for m in METHODS if m in g and g[m].notna().any()]
        common = g.dropna(subset=[m for m in possible if m != "previous"])
        length = g.axis_length.iloc[0]
        if site in EVENTS:
            date, lon, lat, rad = EVENTS[site]
            axis, epsg, *_ = geometry(site, year)
            target = axis.project(
                Point(
                    *Transformer.from_crs(4326, epsg, always_xy=True).transform(
                        lon, lat
                    )
                )
            )
            lead = (pd.Timestamp(date) - pd.Timestamp(cutoff)).days
        else:
            target = rad = lead = np.nan
        for sample, scope in [("available", g), ("common", common)]:
            for method in possible:
                grid, order = union_profile(scope, method, width, step, length)
                np.isfinite(order)
                if method == "agreement":
                    # Zero score is eligible, but produces no selection.
                    _, eligible = union_profile(
                        scope.assign(speed=scope.agreement),
                        "speed",
                        width,
                        step,
                        length,
                    )
                else:
                    eligible = order
                ok = np.isfinite(eligible)
                it = int(np.argmin(abs(grid - target))) if np.isfinite(target) else 0
                target_m = order[it] if np.isfinite(target) else np.nan
                for pct in [25 / length * 100] if site == "vorosh" else [1, 5, 10]:
                    budget = (
                        width
                        if site == "vorosh"
                        else np.floor(length * pct / 100 / step) * step
                    )
                    if site == "vorosh":
                        cand = (
                            scope[["center", method]]
                            .dropna()
                            .sort_values([method, "center"], ascending=[False, True])
                        )
                        if method == "agreement":
                            cand = cand[cand.agreement > 0]
                        center = cand.center.iloc[0] if len(cand) else np.nan
                        chosen = abs(grid - center) < 12.5
                    else:
                        chosen = order <= budget
                        remaining = int(budget / step) - chosen.sum()
                        next_batch = order[np.isfinite(order) & ~chosen]
                        if remaining > 0 and len(next_batch):
                            chosen[
                                np.flatnonzero(order == next_batch.min())[:remaining]
                            ] = True
                    if site == "vorosh" and np.isfinite(target_m):
                        target_m = max(25, target_m)
                    hits = bool(chosen[it]) if np.isfinite(target) else False
                    d = (
                        float(np.min(abs(grid[chosen] - target)))
                        if chosen.any() and np.isfinite(target)
                        else np.nan
                    )
                    zone = abs(grid - target) <= rad
                    row = dict(
                        zip(GROUP, cfg),
                        method=method,
                        sample=sample,
                        budget_pct=pct,
                        budget_m=budget,
                        selected_m=step * chosen.sum(),
                        supported_m=ok.sum() * step,
                        hit=hits,
                        lead=lead,
                        available=bool(ok[it]) if np.isfinite(target) else None,
                        required_m=target_m,
                        distance=d,
                        overlap=float(chosen[zone].mean()) if zone.any() else np.nan,
                        age=g.age.iloc[0],
                    )
                    ranks.append(row)
                    main = (
                        (site == "vorosh" or pct == 5)
                        and th == 0.4
                        and window == "season"
                        and sample == "common"
                    )
                    if main and site in EVENTS:
                        placebos.append(
                            dict(
                                row,
                                eligible_places=int(ok.sum()),
                                placebo_hits=int((chosen & ok).sum()),
                                placebo_fraction=float((chosen & ok).sum()) / ok.sum()
                                if ok.sum()
                                else np.nan,
                                same_width_places=int(
                                    (ok & (grid >= rad) & (grid <= length - rad)).sum()
                                ),
                                same_width_hits=int(
                                    (
                                        chosen
                                        & ok
                                        & (grid >= rad)
                                        & (grid <= length - rad)
                                    ).sum()
                                ),
                            )
                        )
                    if main and site not in EVENTS:
                        k = source, site, method
                        prev, prev_grid, total, calls = cached.get(
                            k,
                            (
                                np.zeros(len(grid), bool),
                                grid,
                                np.zeros(len(grid), bool),
                                0,
                            ),
                        )
                        if not np.array_equal(prev_grid, grid):
                            prev = np.isin(grid, prev_grid[prev])
                            total = np.isin(grid, prev_grid[total])
                        total |= chosen
                        controls.append(
                            dict(
                                row,
                                new_m=((~prev) & chosen).sum() * step,
                                unique_m=total.sum() * step,
                                repeat_m=(prev & chosen).sum() * step,
                                changed=bool(np.any(prev != chosen)),
                                visits=calls + 1,
                            )
                        )
                        cached[k] = (chosen, grid, total, calls + 1)
    r = pd.DataFrame(ranks)
    r.to_csv(out / "rankings.csv", index=False)
    p = pd.DataFrame(placebos)
    p.to_csv(out / "placebo.csv", index=False)
    pd.DataFrame(controls).to_csv(out / "controls.csv", index=False)
    cover = pd.read_csv(out / "coverage.csv")
    lead = []
    for site, (event, *_) in EVENTS.items():
        for source, g in cover[cover.site == site].groupby("source"):
            for h in HORIZONS:
                c = str((pd.Timestamp(event) - pd.Timedelta(h, unit="D")).date())
                q = g[g.cutoff == c]
                r[
                    (r.source == source)
                    & (r.cutoff == c)
                    & (r.window == "season")
                    & (r.threshold == 0.4)
                    & (r["sample"] == "common")
                ]
                for (_, orbit), b in q.groupby(["window", "orbit"]):
                    x = b.iloc[-1]
                    lead.append(
                        {
                            "source": source,
                            "site": site,
                            "cutoff": c,
                            "lead_days": h,
                            "orbit": orbit,
                            "window": x.window,
                            "status": x.status,
                            "last": x["last"],
                            "pairs": x.pairs,
                            "dates": x.dates,
                        }
                    )
                if q.empty:
                    lead.append(
                        {
                            "source": source,
                            "site": site,
                            "cutoff": c,
                            "lead_days": h,
                            "status": "no_replay_cutoff",
                        }
                    )
    pd.DataFrame(lead).to_csv(out / "lead_times.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    a = r.query(
        "site in ['sardoba','vorosh'] and source!='transfer' and threshold==.40 and window=='season' and sample=='common' and age<=36"
    )
    for ax, (source, b) in zip(axes, a.groupby("source")):
        for method, g in b.groupby("method"):
            g = (
                g.drop_duplicates(["cutoff", "method"])
                .query("0<lead<=380")
                .sort_values("lead")
            )
            ax.plot(g.lead, g.required_m, "o-", ms=3, label=method)
        ax.set(title=source, xlabel="Days before event", ylabel="Metres to cover event")
        ax.invert_xaxis()
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(out / "budget_lead.png", dpi=150)
    plt.close(fig)
    for site, (event, lon, lat, _) in EVENTS.items():
        axis, epsg, *_ = geometry(site, 2019 if site == "sardoba" else 2023)
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        ax.plot(*axis.xy, color="#64717a")
        ax.scatter(
            *Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat),
            label="Mapped breach",
            c="#b34622",
        )
        q = f.query(
            "site==@site and year in [2019,2023] and threshold==.40 and window=='season' and age<=36"
        )
        for source, g in q.groupby("source"):
            g = g[g.cutoff == g.cutoff.max()]
            if "agreement" in g and (g.agreement > 0).any():
                a = axis.interpolate(g.loc[g.agreement.idxmax(), "center"])
                ax.scatter(a.x, a.y, label=f"{source} {g.cutoff.iloc[0]}")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        ax.set_title(site + " | archived LOS contrast")
        fig.savefig(out / f"{site}_map.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
