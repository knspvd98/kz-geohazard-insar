"""Blockwise Voroshilov crest comparison with 10.3389/feart.2025.1638088."""

import argparse
import io
import json
import shutil
import traceback
from pathlib import Path
from zipfile import ZipFile

import dam_transfer as dt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from run_sbas_2d import run_orbit_sbas
from shapely.geometry import LineString, Point, mapping
from shardara_transfer import seasonal, stack_dates

utm = Transformer.from_crs(4326, 32643, always_xy=True)

CAT = pd.read_csv(dt.DATA / "vorosh_crest_s1a.csv")
PAPER = pd.read_csv(dt.DATA / "vorosh_paper.csv")
# Image coordinates on the original 1772 px figure 7a. Interpolate the lost reach.
AXIS = [
    (142, 474),
    (225, 416),
    (335, 390),
    (605, 340),
    (710, 310),
    (830, 293),
    (958, 271),
    (1110, 262),
    (1230, 269),
    (1360, 301),
    (1500, 356),
    (1620, 427),
    (1687, 489),
]
GPR = {
    "056": ([(605, 363), (334, 414)], 30.3),
    "042": ([(830, 321), (951, 297), (1110, 285)], 34.9),
    "063": ([(633, 431), (276, 508)], 44.5),
    "043": ([(868, 391), (950, 373), (1110, 354)], 30.6),
}


def xy(x, y):
    lon = 33 + (x - 425 - 17 * (y - 52) / 800) * 3 / 545
    lat = 4 + (488 - 35 * (x - 62) / 1658 - y) / 249.5
    return utm.transform(76.8 + lon / 3600, 43.45 + lat / 3600)


axis = LineString([xy(*p) for p in AXIS])
origin = axis.project(Point(xy(710, 310)))
reach = {k: LineString([xy(*p) for p in path]) for k, (path, _) in GPR.items()}
reach["breach"] = LineString([xy(610, 330), xy(710, 310), xy(815, 290)])
reach["west"] = LineString([xy(*p) for p in AXIS[:4]])
reach["east"] = LineString([xy(*p) for p in AXIS[5:]])
reach["crest"] = axis


def station(p):
    return axis.project(p) - origin


def geometry(out):
    from shapely import transform

    inverse = Transformer.from_crs(32643, 4326, always_xy=True)
    features = []
    for key, line in reach.items():
        props = {
            "name": key,
            "mapped_m": line.length,
            "reported_m": GPR[key][1] if key in GPR else None,
        }
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": mapping(
                    transform(line, inverse.transform, interleaved=False)
                ),
            }
        )
    points = PAPER.copy()
    for row in points.itertuples():
        p = Point(row.easting, row.northing)
        points.loc[row.Index, "s"] = station(p)
        points.loc[row.Index, "axis_distance"] = p.distance(axis)
        for k, line in reach.items():
            points.loc[row.Index, "distance_" + k] = p.distance(line)
        features.append(
            {
                "type": "Feature",
                "properties": {"name": row.orbit + str(row.point)},
                "geometry": mapping(transform(p, inverse.transform, interleaved=False)),
            }
        )
    points.to_csv(out / "paper_points.csv", index=False)
    (out / "geometry.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features})
    )


def read_baselines(stack, bid, dates):
    """Read scene attributes after run_orbit_sbas has closed its Dask client."""
    import zarr

    group = zarr.open_consolidated(str(stack), mode="r")[bid]
    by_date = {}
    for key in group.group_keys():
        if key == "transform":
            continue
        attrs = group[key].attrs
        day = str(attrs["startTime"])[:10]
        if day in by_date:
            raise ValueError(f"Duplicate acquisition {day} for {bid}")
        by_date[day] = attrs.get("BPR")
    if sorted(by_date) != dates:
        raise ValueError(f"Stack dates do not match catalog for {bid}")
    result = np.asarray([by_date[d] for d in dates], dtype=float)
    if not np.isfinite(result).all():
        print(f"{bid}: incomplete BPR metadata, skipping baseline sensitivity")
    return result


def fetch(rows, target, work):
    from run_s1_burst_insar import build_zarr_stack

    orbit = rows.orbit.iloc[0]
    bid = rows.bid.iloc[0]
    dates = rows.date.tolist()
    cfg = dt.config("vorosh")
    cfg["orbits"][orbit]["bursts"] = [bid]
    cfg["crop"] = [76.790, 43.440, 76.830, 43.470]
    stack = work / "stack.zarr"
    work.mkdir(exist_ok=True, parents=True)
    blocks = work / "pairs"
    nc = work / f"vorosh_{orbit}_sbas_8m.nc"
    if not nc.exists():
        if stack.exists():
            try:
                np.testing.assert_array_equal(
                    stack_dates(stack, bid), np.array(dates, dtype="datetime64[D]")
                )
            except (AssertionError, KeyError, OSError, ValueError):
                shutil.rmtree(stack)
        build_zarr_stack(
            {bid: rows.file.tolist()},
            dates,
            dates[len(dates) // 2],
            cfg["crop"],
            32643,
            (12.0, 4.0),
            work / "raw",
            stack,
            download_jobs=4,
        )
        np.testing.assert_array_equal(
            stack_dates(stack, bid), np.array(dates, dtype="datetime64[D]")
        )
        run_orbit_sbas(
            stack,
            cfg,
            "vorosh",
            orbit,
            work,
            max_days=48,
            max_bperp=1e6,
            max_neighbors=4,
            downsample_m=8,
            pair_batch_size=8,
            checkpoint_dir=blocks,
            source_hash="vorosh-crest-v1-" + bid,
        )
    else:
        print("Resuming from", nc, flush=True)
    bperp = read_baselines(stack, bid, dates)
    with xr.open_dataset(nc) as ds:
        if ds.attrs["unreferenced_pairs"] or ds.attrs["ref_pixels"] < 15:
            raise ValueError("Invalid reference")
        trace = np.asarray(axis.coords)
        data = seasonal(ds, trace)
        data.update(dt.extract_pairs(ds, trace, cfg, blocks))
        data.update(resolved=ds.trend_resolved.values, bid=bid, bperp=bperp)
        validate(data, rows)
        tmp = target.with_suffix(".part.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(target)
    print("Saved", target.name, flush=True)
    shutil.rmtree(work)


def validate(a, rows):
    np.testing.assert_array_equal(a["dates"], rows.date.to_numpy(dtype="datetime64[D]"))
    assert str(a["bid"]) == rows.bid.iloc[0]
    t = a["dates"].astype("datetime64[D]").astype(int)
    expected = set(
        zip(
            *np.where(
                ((t[None, :] - t[:, None]) > 0) & ((t[None, :] - t[:, None]) <= 48)
            )
        )
    )
    if set(map(tuple, a["edges"])) != expected or not np.isfinite(a["los"]).any():
        raise ValueError("Unexpected temporal network or no usable pixels")


def sample(a, orbit, year, logs, series):
    coords = a["xy"]
    v = a["los"]
    good = np.isfinite(v).all(0)
    dates = a["dates"]
    t = (dates - dates[0]).astype(float) / 365.25
    t -= t.mean()
    velocity = t @ v / (t @ t)
    objects = list(reach.items()) + [
        (f"P{r.point}", Point(r.easting, r.northing))
        for r in PAPER.query("orbit==@orbit").itertuples()
    ]
    for key, line in objects:
        dist = np.array([line.distance(Point(p)) for p in coords])
        if key in ("east", "west", "breach"):
            s = np.array([station(Point(p)) for p in coords])
            dist[np.abs(s) <= 12.5 if key != "breach" else np.abs(s) > 12.5] = np.inf
            if key == "west":
                dist[s >= 0] = np.inf
            if key == "east":
                dist[s <= 0] = np.inf
        for radius in (3, 10):
            for threshold in (0.7, 0.4):
                use = np.flatnonzero((dist <= radius) & good & (a["coh"] >= threshold))
                if key.startswith("P") and len(use):
                    use = use[[dist[use].argmin()]]
                meta = {
                    "year": year,
                    "orbit": orbit,
                    "feature": key,
                    "radius": radius,
                    "threshold": threshold,
                }
                row = dict(
                    **meta,
                    n=len(use),
                    dates=len(dates),
                    pairs=len(a["edges"]),
                    first=dates[0],
                    last=dates[-1],
                    unresolved=int((a["resolved"] == 0).sum()),
                )
                if len(use):
                    med = np.median(v[:, use], axis=1)
                    row.update(
                        rate=t @ med / (t @ t),
                        weight=t @ t,
                        distance=dist[use].min(),
                        coherence=np.median(a["coh"][use]),
                        east=np.median(a["east"][use]),
                        vertical=np.median(a["vertical"][use]),
                        x=np.median(coords[use, 0]),
                        y=np.median(coords[use, 1]),
                        pixel_median_rate=np.median(velocity[use]),
                    )
                    series.append(pd.DataFrame(dict(**meta, date=dates, los_mm=med)))
                logs.append(row)


def baseline_check(a, orbit, year, logs, series):
    """Sensitivity only. The SARscape critical baseline is not in these caches."""
    from run_sbas_2d import invert_sbas
    from sardoba_replay import mean_coh
    from scipy.sparse.csgraph import connected_components

    baseline = a["bperp"]
    if not np.isfinite(baseline).all() or np.ptp(baseline) == 0:
        return {"year": year, "orbit": orbit, "status": "no_baseline"}
    limit = 0.48 * np.ptp(baseline)
    edges = a["edges"]
    use = abs(baseline[edges[:, 1]] - baseline[edges[:, 0]]) <= limit
    network = np.zeros((len(baseline), len(baseline)))
    network[tuple(edges[use].T)] = 1
    count, groups = connected_components(network, directed=False)
    used = 0
    for group in range(count):
        mask = groups == group
        if mask.sum() < 3:
            continue
        selected = use & mask[edges].all(1)
        pairs = (np.cumsum(mask) - 1)[edges[selected]]
        coh = mean_coh(a["pair_coh"][selected])
        ref = a["ref"] & (coh >= 0.45)
        if ref.sum() < 15:
            continue
        obs = a["pair_los"][selected].copy()
        anchor = np.nanmedian(obs[:, ref], axis=1)
        if not np.isfinite(anchor).all():
            continue
        obs -= anchor[:, None]
        cube, _ = invert_sbas(
            obs[:, None, :], pairs, mask.sum(), (coh >= 0.22)[None, :]
        )
        disp = cube[:, 0]
        ref &= np.isfinite(disp).all(0)
        if ref.sum() < 15:
            continue
        disp -= np.median(disp[:, ref], axis=1)[:, None]
        sub = dict(
            a,
            dates=a["dates"][mask],
            edges=pairs,
            coh=coh[a["corridor"]],
            los=disp[:, a["corridor"]],
            resolved=a["resolved"][mask],
        )
        start = len(logs)
        sample(sub, orbit, year, logs, series)
        for row in logs[start:]:
            row["block"] = group
        used += mask.sum()
    return {
        "year": year,
        "orbit": orbit,
        "limit_m": limit,
        "pairs": int(use.sum()),
        "dates_used": used,
        "blocks": count,
        "status": "ok" if used == len(baseline) else "partial",
    }


def summarize(out, logs, series):
    df = pd.DataFrame(logs)
    df.to_csv(out / "seasons.csv", index=False)
    if not series:
        raise ValueError("No supported samples")
    obs = pd.concat(series)
    obs.to_csv(out / "los.csv", index=False)
    if (obs.year == 2024).any():
        # Both 30 March DESC at 01:05 UTC and 26 March ASC precede the breach.
        event = obs.query("year==2024").copy()
        event["pre"] = event.date <= pd.Timestamp("2024-03-30")
        groups = ["orbit", "feature", "radius", "threshold"]
        pre = event[event.pre].sort_values("date").groupby(groups).tail(1)
        post = event[~event.pre].sort_values("date").groupby(groups).head(1)
        steps = pre.merge(post, on=groups, suffixes=("_pre", "_post"))
        steps["change_mm"] = steps.los_mm_post - steps.los_mm_pre
        steps.to_csv(out / "event_step.csv", index=False)
    df.pivot_table(
        index=["orbit", "year", "radius", "threshold"], columns="feature", values="rate"
    ).to_csv(out / "gpr_comparison.csv")
    keys = ["feature", "threshold", "radius"]
    fits = []
    for (name, threshold, radius, orbit), g in df.dropna(subset=["rate"]).groupby(
        keys + ["orbit"]
    ):
        for scope, block in [("full", g), ("pre2024", g[g.year < 2024])]:
            if block.empty:
                continue
            rate = np.average(block.rate, weights=block.weight)
            row = {
                "feature": name,
                "threshold": threshold,
                "radius": radius,
                "orbit": orbit,
                "scope": scope,
                "seasons": len(block),
                "rate": rate,
            }
            if len(block) > 1:
                leave = [
                    np.average(h.rate, weights=h.weight)
                    for h in (block.drop(index=i) for i in block.index)
                ]
                row.update(leave_min=min(leave), leave_max=max(leave))
            if name.startswith("P"):
                ref = PAPER[
                    (PAPER.orbit == orbit) & (PAPER.point == int(name[1:]))
                ].iloc[0]
                row.update(
                    map_low=ref.map_low,
                    map_high=ref.map_high,
                    bin_distance=max(0, ref.map_low - rate, rate - ref.map_high),
                )
            fits.append(row)
    paper_gpr = pd.read_csv(dt.DATA / "vorosh_paper_gpr.csv", dtype={"feature": str})
    table = pd.DataFrame(fits).merge(
        paper_gpr, on=["orbit", "feature"], how="left", validate="many_to_one"
    )
    table["delta_from_map_midpoint"] = table.rate - table.median_bin_center
    table.to_csv(out / "rates.csv", index=False)
    if (df.year == 2024).any():
        print(
            "2024 block includes the event. Do not interpret its rate as a precursor."
        )
    both = df.dropna(subset=["rate"])
    join = both.query('orbit=="ASC"').merge(
        both.query('orbit=="DESC"'), on=keys + ["year"], suffixes=("_a", "_d")
    )
    det = join.vertical_a * join.east_d - join.vertical_d * join.east_a
    dist = np.hypot(join.x_a - join.x_d, join.y_a - join.y_d)
    ok = (abs(det) > 0.1) & (dist <= 12) & ~join.feature.str.startswith("P")
    join["up"] = ((join.rate_a * join.east_d - join.rate_d * join.east_a) / det).where(
        ok
    )
    join["east_rate"] = (
        (join.vertical_a * join.rate_d - join.vertical_d * join.rate_a) / det
    ).where(ok)
    join[ok].to_csv(out / "components.csv", index=False)
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    a = axs[0]
    for k, line in reach.items():
        if k not in ("west", "east"):
            a.plot(*line.xy, label=k, lw=3 if k == "breach" else 1.5)
    for o, group in PAPER.groupby("orbit"):
        a.scatter(group.easting, group.northing, label=o, s=20)
    a.set_aspect("equal", adjustable="datalim")
    a.legend(ncol=4, fontsize=8, loc="upper right")
    a.set_title("Voroshilov | digitized profiles, rupture and article points (UTM 43N)")
    for ax, o in zip(axs[1:], ["ASC", "DESC"]):
        for key in ["west", "breach", "east"]:
            g = obs.query(
                "threshold==0.4 and radius==10 and orbit==@o and feature==@key"
            )
            for j, (_, b) in enumerate(g.groupby("year")):
                ax.plot(
                    b.date,
                    b.los_mm,
                    ".-",
                    label=key if not j else None,
                    color={"west": "#146888", "breach": "#af401f", "east": "#477947"}[
                        key
                    ],
                )
        ax.set_ylabel(o + " LOS, mm")
        ax.set_title("Seasonal origins | 10 m corridor, coherence ≥ 0.40")
        if ax.lines:
            ax.legend(ncol=3)
    fig.savefig(out / "crest.png", dpi=150)
    plt.close(fig)


def local(archive, out):
    logs, series = [], []
    with ZipFile(archive) as z:
        plan = pd.read_csv(z.open("inputs/orbits.csv"))
        for row in plan.query('site=="vorosh"').itertuples():
            a = dict(np.load(io.BytesIO(z.read(row.cache))))
            end = f"{row.year}-11-30"
            keep = a["dates"] <= np.datetime64(end)
            inside = keep[a["edges"]].all(1)
            short = np.diff(a["dates"][a["edges"]], axis=1).ravel().astype(int) <= 48
            for field in ("edges", "pair_coh", "pair_los"):
                a[field] = a[field][inside & short]
            # An isolated November 2022 acquisition has no remaining short pair.
            keep &= np.isin(np.arange(len(keep)), a["edges"])
            a["edges"] = (np.cumsum(keep) - 1)[a["edges"]]
            a["resolved"] = a["resolved"][keep]
            a["dates"] = a["dates"][keep]
            a = dt.prefix(a, row.orbit, end)
            sample(a, row.orbit, row.year, logs, series)
    summarize(out, logs, series)


def checkpoint(out, archive):
    # NPZ blocks are already compressed. Keep the previous ZIP intact until publication.
    tmp = archive.with_suffix(".part.zip")
    with ZipFile(tmp, "w") as z:
        for p in out.rglob("*"):
            if p.is_file() and not p.name.endswith(".part.npz"):
                z.write(p, p.relative_to(out))
    tmp.replace(archive)


def run(out):
    root = out.parent
    archive = root / "vorosh_crest.zip"
    logs, series = [], []
    errors = {}
    checks, sensitivity = [], []
    cache = out / "blocks"
    cache.mkdir(exist_ok=True)
    for (year, orbit), rows in CAT.groupby(["year", "orbit"], sort=False):
        name = f"{year}_{orbit}"
        print("Processing", name, flush=True)
        target = cache / (name + ".npz")
        try:
            if not target.exists():
                for source in Path("/kaggle/input").rglob("vorosh_crest.zip"):
                    with ZipFile(source) as z:
                        member = "blocks/" + target.name
                        if member in z.namelist():
                            with np.load(io.BytesIO(z.read(member))) as old:
                                validate(old, rows)
                            target.write_bytes(z.read(member))
                            break
            if not target.exists():
                fetch(rows, target, Path("/tmp/vorosh-crest-v1") / name)
            with np.load(target) as f:
                a = dict(f)
            validate(a, rows)
            sample(a, orbit, year, logs, series)
            checks.append(baseline_check(a, orbit, year, sensitivity, []))
            pd.DataFrame(checks).to_csv(out / "baseline_check.csv", index=False)
            if sensitivity:
                pd.DataFrame(sensitivity).to_csv(
                    out / "baseline_blocks.csv", index=False
                )
        except Exception as exc:  # noqa: BLE001 - retain completed seasons and report each failed download or inversion
            errors[name] = "".join(traceback.format_exception(exc))
            print(errors[name], flush=True)
        (out / "errors.json").write_text(json.dumps(errors, indent=2))
        if logs:
            pd.DataFrame(logs).to_csv(out / "seasons.csv", index=False)
        checkpoint(out, archive)
        if len(errors) == 2 and not logs:
            break
    try:
        if logs:
            summarize(out, logs, series)
    finally:
        checkpoint(out, archive)
    if errors:
        print("INCOMPLETE. Check errors.json", list(errors))
    else:
        print("All 16 orbit seasons complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    geometry(args.out)

    if args.local:
        CAT.to_csv(args.out / "planned_catalog.csv", index=False)
        local(args.local, args.out)
    else:
        CAT.to_csv(args.out / "catalog.csv", index=False)
        run(args.out)
