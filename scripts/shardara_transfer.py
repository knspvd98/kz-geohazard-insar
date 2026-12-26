"""Frozen Sardoba near-far contrast transferred to Shardara. No failure labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sardoba_replay import decompose
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
BANK = pd.read_csv(ROOT / "aoi/shardara_bank.csv")
TRACE = BANK[["east_m", "north_m"]].to_numpy()
CENTERS = np.arange(150, BANK.s_m.iloc[-1] - 150, 25, dtype=int)


def geometry(xy, bank=BANK):
    trace = bank[["east_m", "north_m"]].values
    _, j = cKDTree(trace).query(xy)
    dx, dy = (xy - trace[j]).T
    nx, ny = bank.normal_e.to_numpy()[j], bank.normal_n.to_numpy()[j]
    direction = np.gradient(trace, axis=0)
    sign = np.sign(np.median(direction[j, 0] * ny - direction[j, 1] * nx))
    along = bank.s_m.to_numpy()[j] + sign * (dx * ny - dy * nx)
    side = dx * nx + dy * ny
    flags = bank[[f"dry{k}" for k in range(15, 116, 5)]].values
    dry = flags[j, np.clip(np.rint(side / 5).astype(int) - 3, 0, 20)] == 1
    return (
        along,
        side,
        dry & (side >= 15) & (side < 115) & (along >= 0) & (along <= bank.s_m.iloc[-1]),
    )


def profile(xy, times, up, coh, coarse=False, *, bank=None):
    s, r, dry = geometry(xy) if bank is None else geometry(xy, bank)
    centers = (
        CENTERS
        if bank is None
        else np.arange(150, bank.s_m.iloc[-1] - 150, 25, dtype=int)
    )
    good = dry & (coh >= 0.4) & np.isfinite(up).all(0)
    t = (times - times[0]).astype(float) / 365.25
    if len(t) < 10 or t[-1] < 0.5:
        raise ValueError("Insufficient common dates")
    t -= t.mean()
    rate = t @ up / (t @ t)
    step = 40 if coarse else 20
    bands = []
    for low in [15, 75] if coarse else [15, 35, 75, 95]:
        keep = good & (r >= low) & (r < low + step)
        order = np.flatnonzero(keep)
        order = order[np.argsort(s[order])]
        unit = 150 if coarse else 50
        breaks = np.searchsorted(
            s[order], centers[:, None] + np.arange(-150, 151, unit)
        )
        ok = (np.diff(breaks, axis=1) >= 3).all(1)
        i, j, k = breaks[ok][:, [0, 150 // unit, -1]].T
        cs = np.r_[0, np.cumsum(rate[order])]
        a = np.full(len(centers), np.nan)
        a[ok] = (cs[k] - cs[j]) / (k - j) - (cs[j] - cs[i]) / (j - i)
        bands.append(a)
    near, far = np.mean(np.split(np.array(bands), 2), axis=1)
    return pd.DataFrame(
        {"s_m": centers, "near": near, "far": far, "contrast": near - far}
    )


def sensitivity(a, out):
    """Union of inspected intervals and paired resampling of 300 m spatial blocks."""
    zones = []
    errors = []
    rng = np.random.default_rng(42)
    for year, g in a.groupby("year"):
        selected = g.loc[g.contrast_flag, "s_m"].to_numpy()
        for group in np.split(selected, np.flatnonzero(np.diff(selected) > 300) + 1):
            if group.size:
                zones.append([year, group[0] - 150, group[-1] + 150, len(group)])
        n = a[a.year == year + 1]
        shared = g.merge(n, on="s_m").dropna(subset=["contrast_x", "contrast_y"])
        if shared.empty:
            continue
        x, y = shared.contrast_x, shared.contrast_y
        loss = (
            pd.DataFrame({"pred": (x - y) ** 2, "zero": y * y, "n": 1})
            .groupby(shared.s_m // 300)
            .sum()
            .values
        )
        if len(loss) < 2:
            continue
        boot = loss[rng.integers(0, len(loss), (5000, len(loss)))].sum(1)
        diff = np.sqrt(boot[:, 0] / boot[:, 2]) - np.sqrt(boot[:, 1] / boot[:, 2])
        errors.append([year, len(loss), *np.quantile(diff, [0.025, 0.975])])
    pd.DataFrame(zones, columns=["year", "start_m", "end_m", "positions"]).to_csv(
        out / "inspection_zones.csv", index=False
    )
    pd.DataFrame(errors, columns=["year", "blocks", "delta_low", "delta_high"]).to_csv(
        out / "block_sensitivity.csv", index=False
    )


def evaluate(profiles, out):
    panels = []
    scores = []
    for year, f in sorted(profiles.items()):
        f = f.copy()
        f["year"] = year
        for col in ["contrast", "near"]:
            x = f[col].where(f.contrast.notna())
            rank = x.abs().rank(ascending=False, method="max")
            f[col + "_flag"] = (rank <= np.ceil(x.count() * 0.05)) & (x.abs() > 0)
        panels.append(f)
    a = pd.concat(panels, ignore_index=True)
    a.to_csv(out / "profiles.csv", index=False)
    sensitivity(a, out)
    counts = a.groupby("year").agg(
        valid=("contrast", "count"),
        total=("s_m", "size"),
        flags=("contrast_flag", "sum"),
    )
    counts.to_csv(out / "coverage.csv")
    print(counts)
    for year in sorted(profiles):
        if year + 1 not in profiles:
            continue
        p = a[a.year == year].set_index("s_m")
        q = a[a.year == year + 1].set_index("s_m")
        for col in ["contrast", "near"]:
            valid = p.contrast.notna() & q.contrast.notna()
            x, y = p[col][valid], q[col][valid]
            flags = p[col + "_flag"] & valid
            repeated = q[col + "_flag"] & flags & (p[col] * q[col] > 0)
            scores.append(
                {
                    "year": year,
                    "metric": col,
                    "common": len(x),
                    "issued": p[col + "_flag"].sum(),
                    "verified": flags.sum(),
                    "repeated": repeated.sum(),
                    "unconfirmed": (flags & ~repeated).sum(),
                    "rmse": np.sqrt(((x - y) ** 2).mean()),
                    "zero_rmse": np.sqrt((y * y).mean()),
                    "rank_corr": x.abs().corr(y.abs(), method="spearman")
                    if len(x) > 2
                    else np.nan,
                }
            )
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "scores.csv", index=False)
    print(scores.to_string(index=False))


def mintpy(folder, key):
    import h5py

    base = folder / "sites" / "shardara_dam" / key / "mintpy"
    with h5py.File(next(base.glob("timeseries*.h5"))) as f:
        if f.attrs["UNIT"] != "m":
            raise ValueError("Expected metres")
        _, h, w = f["timeseries"].shape
        x = float(f.attrs["X_FIRST"]) + (np.arange(w) + 0.5) * float(f.attrs["X_STEP"])
        y = float(f.attrs["Y_FIRST"]) + (np.arange(h) + 0.5) * float(f.attrs["Y_STEP"])
        xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        take = cKDTree(TRACE).query(xy)[0] < 140
        dates = pd.to_datetime(f["date"][:].astype(str), format="%Y%m%d").values.astype(
            "datetime64[D]"
        )
        los = f["timeseries"][:].reshape(len(dates), -1)[:, take] * 1000
    with h5py.File(base / "inputs/geometryGeo.h5") as f:
        inc, az = [
            np.deg2rad(f[k][:].ravel()[take])
            for k in ["incidenceAngle", "azimuthAngle"]
        ]
    with h5py.File(base / "avgSpatialCoh.h5") as f:
        coh = f[next(iter(f))][:].ravel()[take]
    return {
        "xy": xy[take],
        "shore": np.ones(take.sum(), bool),
        "vertical": np.cos(inc),
        "east": -np.sin(inc) * np.sin(az),
        "dates": dates,
        "los": los,
        "coh": coh,
    }


def local(folder, out):
    asc, desc = [mintpy(folder, k) for k in ["ASC", "DESC"]]
    np.testing.assert_allclose(asc["xy"], desc["xy"])
    profiles = {}
    for year in [2025, 2026]:

        def cut(data, year=year):
            d = data["dates"]
            use = (d >= np.datetime64(f"{year}-04-01")) & (
                d <= np.datetime64(f"{year}-11-30")
            )
            return d[use], data["los"][use], data["coh"], None

        d, u, c, _ = decompose(asc, desc, cut(asc), cut(desc))
        exact = profile(asc["xy"], d, u, c)
        exact.to_csv(out / f"original_{year}.csv", index=False)
        print(year, len(d), d[0], d[-1], "original supported", exact.contrast.count())
        profiles[year] = profile(asc["xy"], d, u, c, True)
    evaluate(profiles, out)


def stack_dates(path, burst):
    import zarr

    # Acquisition metadata lives in each nested scene, as read by Stack.load.
    group = zarr.open_consolidated(str(path), mode="r")[burst]
    if "transform" not in group:
        raise ValueError("Missing burst transform")
    dates = []
    for name in group.group_keys():
        if name == "transform":
            continue
        scene = group[name]
        if "re" not in scene or "im" not in scene:
            raise ValueError("Missing complex SLC arrays")
        dates.append(scene.attrs["startTime"])
    return np.sort(np.asarray(dates, dtype="datetime64[D]"))


def get_stack(key, orbit, year, start, stop, scratch, cfg, *, previous=None):
    import shutil

    from run_s1_burst_insar import build_zarr_stack, query_shared_bursts
    from run_sbas_2d import find_zarr_dir

    name = f"{key}_{orbit}.zarr"
    oc = cfg["orbits"][orbit]
    bid = oc["bursts"][0]
    target = scratch / str(year) / name
    building = target.with_name("building_" + name)
    local = [target, building]
    if previous is not None:
        local.extend(previous / str(year) / p.name for p in (target, building))
    external = sorted(Path("/kaggle/input").rglob(name))
    external.extend(sorted(Path("/kaggle/input").rglob(name + ".tar")))
    start_day, stop_day = np.datetime64(start), np.datetime64(stop)
    for folder in [*local, *external]:
        if not folder.exists():
            continue
        path = find_zarr_dir(folder)
        if not (path / bid).is_dir():
            continue
        try:
            times = stack_dates(path, bid)
        except (ValueError, KeyError, OSError) as exc:
            print(
                f"Skipping unreadable stack {path} ({type(exc).__name__})", flush=True
            )
            continue
        dates = times[(times >= start_day) & (times <= stop_day)]
        if (
            len(dates) < 10
            or np.isnat(times).any()
            or not (np.diff(times).astype(int) > 0).all()
        ):
            continue
        if folder in local:
            if len(times) != len(dates):
                continue
            if folder == building and not target.exists():
                building.replace(target)
                path = target
        elif dates[0] > start_day + 30 or dates[-1] < stop_day - 30:
            continue
        print("Reuse", path, len(dates), flush=True)
        return path
    bbox = cfg.get("crop", [67.897, 41.229, 68.005, 41.281])
    files, dates = query_shared_bursts(
        oc["bursts"], bbox, oc["flight_direction"], start, stop
    )
    if len(dates) < 10:
        raise ValueError(f"Insufficient {orbit} images: {len(dates)}")
    if building.is_dir():
        shutil.rmtree(building)
    build_zarr_stack(
        files,
        dates,
        dates[len(dates) // 2],
        bbox,
        cfg["epsg"],
        (12.0, 4.0),
        target.parent / orbit,
        building,
        download_jobs=4,
    )
    times = stack_dates(building, bid)
    if (
        len(times) < 10
        or np.isnat(times).any()
        or not (np.diff(times).astype(int) > 0).all()
        or times[0] < start_day
        or times[-1] > stop_day
    ):
        raise ValueError(f"Invalid downloaded stack for {bid}")
    if not target.exists():
        building.replace(target)
        return target
    return building


def seasonal(ds, trace=TRACE):
    xy = np.stack(np.meshgrid(ds.x.values, ds.y.values), axis=-1).reshape(-1, 2)
    take = cKDTree(trace).query(xy)[0] <= 140

    def field(name):
        return ds[name].values.ravel()[take]

    inc, az = np.deg2rad(field("incidence_deg")), np.deg2rad(field("look_az_deg"))
    dates = ds.date.values.astype("datetime64[D]")
    return {
        "xy": xy[take],
        "shore": np.ones(take.sum(), bool),
        "vertical": np.cos(inc),
        "east": -np.sin(inc) * np.sin(az),
        "dates": dates,
        "los": ds.disp_los_mm.values.reshape(len(dates), -1)[:, take],
        "coh": field("mean_coh"),
    }


def kaggle(out):
    import xarray as xr
    from run_sbas_2d import detrend_sbas_planar_ramp, run_orbit_sbas

    key = "shardara_dam"
    cfg = json.loads((ROOT / "configs/burst_sites.json").read_text())["sites"][key]
    scratch = Path("/tmp/shardara-transfer-v1")
    profiles = {}
    qc = []
    for year in range(2021, 2026):
        start, stop = f"{year}-06-01", f"{year + 1}-03-31"
        tracks = []
        for orbit in ("ASC", "DESC"):
            folder = scratch / str(year)
            file = folder / f"{key}_{orbit}_sbas_16m.nc"
            if not file.exists():
                stack = get_stack(key, orbit, year, start, stop, scratch, cfg)
                run_orbit_sbas(
                    stack,
                    cfg,
                    key,
                    orbit,
                    folder,
                    pair_batch_size=10,
                    date_window=(start, stop),
                )
            with xr.open_dataset(file) as ds:
                if (
                    ds.attrs["orbit"] != orbit
                    or ds.attrs["site"] != key
                    or ds.attrs["unreferenced_pairs"]
                ):
                    raise ValueError(f"Invalid orbit {file}")
                data = seasonal(detrend_sbas_planar_ramp(ds, cfg, key))
                d = data["dates"]
                if d.min() < np.datetime64(start) or d.max() > np.datetime64(stop):
                    raise ValueError("Dates outside season")
                qc.append(
                    [
                        year,
                        orbit,
                        str(d.min()),
                        str(d.max()),
                        len(d),
                        int(ds.attrs["n_pairs"]),
                        int((ds.trend_resolved.values == 0).sum()),
                    ]
                )
                tracks.append(data)

        def fit(a):
            return a["dates"], a["los"], a["coh"], None

        a, b = tracks
        d, u, c, span = decompose(a, b, fit(a), fit(b))
        dist, j = cKDTree(b["xy"]).query(a["xy"])
        c[(dist > 20) | ~geometry(b["xy"][j])[2]] = np.nan
        profiles[year] = profile(a["xy"], d, u, c)
        np.savez_compressed(
            out / f"up_{year}.npz", dates=d, xy=a["xy"], up=u, coh=c, span=span
        )
        pd.DataFrame(
            qc,
            columns=["year", "orbit", "first", "last", "dates", "pairs", "unresolved"],
        ).to_csv(out / "qc.csv", index=False)
        evaluate(profiles, out)
    if not any(
        (profiles[y].contrast.notna() & profiles[y + 1].contrast.notna()).any()
        for y in range(2021, 2025)
    ):
        raise ValueError("No paired spatial support. See coverage.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mintpy", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mintpy:
        local(args.mintpy, args.out)
    else:
        kaggle(args.out)
