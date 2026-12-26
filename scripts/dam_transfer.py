"""Seasonal InSAR transfer. Save each completed orbit before starting the next."""

import argparse
import gc
import hashlib
import os
import shutil
import subprocess
import traceback
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr
from dam_banks import ROOT, SEASONS, TAILINGS
from dam_resume import COMPATIBLE, Prefetch, restore_all
from merge_dam_transfer import PARTS, archive_path
from run_sbas_2d import run_orbit_sbas
from scipy.spatial import cKDTree
from shardara_transfer import (
    decompose,
    evaluate,
    geometry,
    get_stack,
    profile,
    seasonal,
)

DATA = ROOT / "aoi/transfer"
# a31ebc9 stores built with the same crop, burst, dates and geocoding parameters.
GEOCODED_A31EBC9 = {
    "shardara": "838fa9855d19245e",
    "karat": "e1f963dae788b2cb",
    "verkh": "9159142a51330644",
    "ssgpo": "3ef0edc180691e72",
    "aktogay": "4a6f5214819d9034",
    "vorosh": "26ca7a25aac0517f",
}

# Crop, stable reference search centre, orbit-specific bursts (ASF catalogue).
SITES = {
    "shardara": (
        32642,
        [67.897, 41.229, 68.005, 41.281],
        [67.99, 41.267],
        {"ASC": "071_150597_IW2", "DESC": "151_323019_IW3"},
    ),
    "karat": (
        32641,
        [63.022, 52.889, 63.086, 52.931],
        [63.043, 52.918],
        {"DESC": "166_355167_IW1"},
    ),
    "verkh": (
        32641,
        [62.298, 52.49, 62.38, 52.552],
        [62.351, 52.527],
        {"DESC": "166_355169_IW1"},
    ),
    "ssgpo": (
        32641,
        [63.16, 53.003, 63.30, 53.062],
        [63.222, 53.053],
        {"DESC": "166_355166_IW1"},
    ),
    "aktogay": (
        32644,
        [79.86, 46.87, 79.965, 46.938],
        [79.887, 46.882],
        {"ASC": "085_180703_IW1"},
    ),
    "vorosh": (
        32643,
        [76.783, 43.435, 76.837, 43.471],
        [76.809, 43.462],
        {"ASC": "129_275189_IW3", "DESC": "107_228496_IW1"},
    ),
}


def window(key, y):
    if key in ("karat", "verkh", "ssgpo"):
        return f"{y}-04-01", f"{y}-11-30"
    return f"{y}-06-01", f"{y + 1}-03-29" if key == "vorosh" else f"{y + 1}-03-31"


def bank_for(key, y):
    b = pd.read_csv(DATA / f"{key}.csv")
    b = b.rename(columns={f"dry{y}_{k}": f"dry{k}" for k in range(15, 116, 5)})
    return b


def config(key):
    epsg, crop, ref, bursts = SITES[key]
    return {
        "epsg": epsg,
        "crop": crop,
        "ref_lonlat": ref,
        "ref_radius_m": 500,
        "orbits": {
            o: {
                "bursts": [bid],
                "flight_direction": {"ASC": "ASCENDING", "DESC": "DESCENDING"}[o],
            }
            for o, bid in bursts.items()
        },
    }


def fingerprint(key):
    h = hashlib.sha256()
    for f in [
        Path(__file__),
        DATA / f"{key}.csv",
        *[
            ROOT / "scripts" / f"{s}.py"
            for s in [
                "dam_banks",
                "sardoba_replay",
                "shardara_transfer",
                "run_sbas_2d",
                "sbas_pairs",
                "run_s1_burst_insar",
            ]
        ],
    ]:
        h.update(f.read_bytes())
    digest = h.hexdigest()[:16]
    return COMPATIBLE.get(digest, digest)


def restore(path, archives):
    if path.exists():
        return
    for cached in Path("/kaggle/input").rglob(path.name):
        if cached.is_file() and cached.parent.name == path.parent.name:
            tmp = path.with_suffix(".partial")
            shutil.copyfile(cached, tmp)
            tmp.replace(path)
            return
    for arc in archives:
        with ZipFile(arc) as z:
            name = "/".join(path.parts[-2:])
            if name not in z.namelist():
                continue
            tmp = path.with_suffix(".partial")
            with z.open(name) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(path)
            return


def extract_pairs(ds, trace, cfg, root):
    from pyproj import Transformer
    from sardoba_replay import cache_blocks, mean_coh

    xy = np.stack(np.meshgrid(ds.x.values, ds.y.values), axis=-1).reshape(-1, 2)
    distance = cKDTree(trace).query(xy)[0]
    center = Transformer.from_crs(4326, cfg["epsg"], always_xy=True).transform(
        *cfg["ref_lonlat"]
    )
    ref = np.linalg.norm(xy - center, axis=1) <= cfg["ref_radius_m"]
    bg = np.zeros(len(xy), bool)
    eligible = np.flatnonzero((distance > 350) & ~ref)
    bg[eligible[:: max(1, len(eligible) // 9000)]] = True
    take = (distance <= 140) | bg | ref
    values = {"pairs": [], "los": [], "coh": []}
    for path, _ in cache_blocks(root, int(ds.attrs["n_pairs"])):
        with np.load(path) as block:
            for k in ["x", "y"]:
                np.testing.assert_array_equal(block[k], ds[k].values)
            values["pairs"].append(block["pairs"])
            for k in ("los", "coh"):
                values[k].append(block[k].reshape(len(block["pairs"]), -1)[:, take])
    values = {k: np.concatenate(v) for k, v in values.items()}
    np.testing.assert_allclose(
        mean_coh(values["coh"]),
        ds.mean_coh.values.ravel()[take],
        atol=1e-6,
        equal_nan=True,
    )
    return {
        "edges": values["pairs"],
        "pair_los": values["los"],
        "pair_coh": values["coh"],
        "pair_xy": xy[take],
        "bg": bg[take],
        "ref": ref[take],
        "corridor": distance[take] <= 140,
    }


def prefix(a, orbit, stop):
    from sardoba_replay import solve

    inputs = {
        "dates": a["dates"],
        "pairs": a["edges"],
        "coh": a["pair_coh"],
        "los": a["pair_los"],
        "xy": a["pair_xy"],
        "ref": a["ref"],
        "bg": a["bg"],
        "resolved": a["resolved"].astype(bool),
        "orbit": orbit,
        "cache": "seasonal",
        "source": "burst",
    }
    dates, values, coh, _ = solve(inputs, str(stop))
    return dict(a, dates=dates, los=values[:, a["corridor"]], coh=coh[a["corridor"]])


def forecast(tracks, bank, stop, folder, y, latest=None):
    # Repeat the network inversion without any edges crossing the cutoff.
    stop = np.datetime64(stop)
    origin = stop - np.timedelta64(90, "D")
    if latest is not None:
        origin = max(origin, np.datetime64(latest))
    sub = [
        measure({k: prefix(a, k, t) for k, a in tracks.items()}, bank)
        for t in (origin, stop)
    ]
    (_, xy, d, x, c, _), (_, _, dates, z, _, _) = sub
    base = np.flatnonzero(dates == d[-1])
    later = dates > origin
    if not len(base) or not later.any():
        raise ValueError("No common baseline or test dates")
    s, r, dry = geometry(xy, bank)
    valid = dry & (c >= 0.4) & np.isfinite(x).all(0)
    rows = []
    t = (d - d[-1]).astype(float)
    for band, lo in [("near", 15), ("far", 75)]:
        for left in np.arange(0, bank.s_m.iloc[-1] - 149, 150):
            use = valid & (s >= left) & (s < left + 150) & (r >= lo) & (r < lo + 40)
            if min(np.histogram(s[use], left + np.arange(4) * 50)[0]) < 3:
                continue
            rate = np.polyfit(t, x[:, use].mean(1), 1)[0]
            for j in np.flatnonzero(later):
                change = z[j, use] - z[base[0], use]
                rows.append(
                    [
                        str(origin),
                        str(d[-1]),
                        str(dates[j]),
                        band,
                        left,
                        use.sum(),
                        rate * float((dates[j] - d[-1]).astype(int)),
                        change.mean(),
                    ]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "cutoff",
            "last_train",
            "date",
            "band",
            "left_m",
            "pixels",
            "predicted_mm",
            "observed_mm",
        ],
    )
    table.to_csv(folder / f"forecast_{y}.csv", index=False)
    ok = table.dropna()
    if ok.empty:
        raise ValueError("No verifiable forecast cells")
    return {
        "horizon_days": int((stop - origin).astype(int)),
        "test_cells_dates": len(ok),
        "trend_rmse": float(np.mean((ok.predicted_mm - ok.observed_mm) ** 2) ** 0.5),
        "zero_rmse": float(np.mean(ok.observed_mm**2) ** 0.5),
    }


def track(key, year, orbit, bank, folder, archives):
    cfg = config(key)
    tag = fingerprint(key)
    saved = folder / f"{year}_{orbit}_{tag}.npz"
    restore(saved, archives)
    start, stop = window(key, year)
    if not saved.exists():
        scratch = Path("/tmp/dam-transfer") / tag / key
        target = scratch / str(year)
        target.mkdir(parents=True, exist_ok=True)
        name = "shardara_dam" if key == "shardara" else key
        nc = target / f"{name}_{orbit}_sbas_16m.nc"
        blocks = target / (orbit + "_pairs")
        if not nc.exists():
            previous = scratch.parents[1] / GEOCODED_A31EBC9[key] / key
            stack = get_stack(
                name, orbit, year, start, stop, scratch, cfg, previous=previous
            )
            run_orbit_sbas(
                stack,
                cfg,
                name,
                orbit,
                target,
                pair_batch_size=10,
                checkpoint_dir=blocks,
                source_hash=tag,
                date_window=(start, stop),
            )
        with xr.open_dataset(nc) as ds:
            if (
                ds.attrs["site"] != name
                or ds.attrs["orbit"] != orbit
                or ds.attrs["unreferenced_pairs"]
                or ds.attrs["ref_pixels"] < 15
            ):
                raise ValueError("Invalid orbit/reference")
            trace = bank[["east_m", "north_m"]].values
            data = seasonal(ds, trace)
            data.update(extract_pairs(ds, trace, cfg, blocks))
            data.update(
                pairs=int(ds.attrs["n_pairs"]),
                resolved=ds.trend_resolved.values,
                ref_pixels=int(ds.attrs["ref_pixels"]),
            )
            # Use the same background exclusion and reference checks as the forecast.
            data = prefix(data, orbit, stop)
        if not len(data["xy"]) or not np.isfinite(data["los"]).any():
            raise ValueError("Empty shore corridor")
        tmp = saved.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(saved)
        for local in [
            target / f"{name}_{orbit}.zarr",
            target / f"building_{name}_{orbit}.zarr",
            target / orbit,
        ]:
            if local.is_dir():
                shutil.rmtree(local)
        nc.unlink()
        shutil.rmtree(blocks)
    with np.load(saved, allow_pickle=False) as cache:
        data = dict(cache)
    d = data["dates"]
    if (
        len(d) < 10
        or d.min() < np.datetime64(start)
        or d.max() > np.datetime64(stop)
        or not (np.diff(d).astype(int) > 0).all()
    ):
        raise ValueError("Invalid season")
    return data


def measure(tracks, bank, east=False):
    if len(tracks) == 1:
        component, a = next(iter(tracks.items()))
        return component, a["xy"], a["dates"], a["los"], a["coh"], 0
    a, b = tracks["ASC"], tracks["DESC"]

    def fit(t):
        return t["dates"], t["los"], t["coh"], None

    if east:
        a, b = [dict(t, vertical=t["east"], east=t["vertical"]) for t in (a, b)]
    d, u, c, span = decompose(a, b, fit(a), fit(b))
    dist, j = cKDTree(b["xy"]).query(a["xy"])
    c[(dist > 20) | ~geometry(b["xy"][j], bank)[2]] = np.nan
    return ("East" if east else "Up"), a["xy"], d, u, c, span


def diagnostics(bank, xy, d, u, c, folder, y):
    s, r, dry = geometry(xy, bank)
    valid = dry & (c >= 0.4) & np.isfinite(u).all(0)
    data = []
    for label, lo in [("near", 15), ("far", 75)]:
        use = valid & (r >= lo) & (r < lo + 40)
        for left in np.arange(0, bank.s_m.iloc[-1], 50):
            ids = use & (s >= left) & (s < left + 50)
            if ids.sum() < 3:
                continue
            for date, mm in zip(d, u[:, ids].mean(1)):
                data.append([date, left, label, ids.sum(), mm])
    pd.DataFrame(
        data, columns=["date", "start_m", "band", "pixels", "relative_mm"]
    ).to_csv(folder / f"sections_{y}.csv", index=False)
    return int(valid.sum())


def archive(out):
    dest = archive_path(out)
    tmp = dest.with_suffix(".partial")
    with ZipFile(tmp, "w", compression=8) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and ".partial" not in p.name:
                z.write(
                    p, p.relative_to(out), compress_type=0 if p.suffix == ".npz" else 8
                )
    tmp.replace(dest)


def run(out, *, resume=False, fast=False, part=None):
    selected = PARTS[part] if part is not None else tuple(SITES)
    if part is not None:
        out = out.parent / f"dam_results_part{part}"
        fast = True
        print(f"Part {part} | {', '.join(selected)} | {archive_path(out)}", flush=True)
    out.mkdir(exist_ok=True, parents=True)
    archives = sorted(Path("/kaggle/input").rglob("dam_transfer.zip"))
    shutil.copytree(DATA, out / "inputs", dirs_exist_ok=True)
    (out / "revision.txt").write_bytes(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
    )
    optical = pd.read_csv(DATA / "optical.csv").set_index(["site", "year"])
    if part is not None:
        manifest = [
            (key, year, orbit, f"{key}/{year}_{orbit}_{fingerprint(key)}.npz")
            for key in SITES
            for year in SEASONS[key]
            for orbit in SITES[key][-1]
        ]
        pd.DataFrame(manifest, columns=["site", "year", "orbit", "cache"]).to_csv(
            out / "inputs/orbits.csv", index=False
        )
    # Complete two seasons per site before extending the longer records.
    jobs = [
        (i, k)
        for i in range(max(map(len, SEASONS.values())))
        for k in selected
        if i < len(SEASONS[k])
    ]
    jobs.sort(key=lambda job: not (job[1] == "shardara" and job[0] < 2))
    ready = set()
    pending = []
    if resume or fast:
        tasks = [
            (key, SEASONS[key][i], orbit) for i, key in jobs for orbit in SITES[key][-1]
        ]
        names = {
            (key, year, orbit): f"{key}/{year}_{orbit}_{fingerprint(key)}.npz"
            for key, year, orbit in tasks
        }
        expected = {name: window(key, year) for (key, year, _), name in names.items()}
        ready = restore_all(out, Path("/kaggle/input"), expected, required=resume)
        if ready:
            archive(out)
        external = {
            p.name.removesuffix(".tar") for p in Path("/kaggle/input").rglob("*.zarr*")
        }
        for (key, year, orbit), name in names.items():
            if name in ready:
                continue
            root = Path("/tmp/dam-transfer")
            local = root / fingerprint(key) / key / str(year)
            old = root / GEOCODED_A31EBC9[key] / key / str(year)
            site = "shardara_dam" if key == "shardara" else key
            stem = f"{site}_{orbit}"
            if (local / f"{stem}_sbas_16m.nc").exists():
                continue
            if any(
                (folder / f"{prefix}{stem}.zarr").exists()
                for folder in (local, old)
                for prefix in ("", "building_")
            ):
                continue
            if f"{stem}.zarr" in external:
                continue
            pending.append((key, year, orbit))
    prefetch = Prefetch(pending)
    try:
        process(out, jobs, archives, optical, prefetch, ready)
    finally:
        prefetch.close()


def process(out, jobs, archives, optical, prefetch, ready):
    status = []
    profiles = {key: {} for key in SITES}
    for i, key in jobs:
        y = SEASONS[key][i]
        print(f">>> {key} {y}", flush=True)
        folder = out / key
        folder.mkdir(exist_ok=True)
        row = {
            "site": key,
            "year": y,
            "axis": "embankment" if key in TAILINGS else "shoreline",
        }
        try:
            bank = bank_for(key, y)
            meta = optical.loc[(key, y)]
            latest = max(
                pd.to_datetime(s[11:19], format="%Y%m%d")
                for s in meta.sources.split(";")
            ).date()
            start, stop = window(key, y)
            weather = (
                pd.read_csv(DATA / f"{key}_weather.csv")
                .set_index("time")
                .loc[start:stop]
            )
            row.update(
                dry_fraction=meta.dry_fraction,
                edge_fraction=meta.water_edge_fraction,
                optical_last=str(latest),
                weather_days=len(weather.dropna()),
            )
            if len(weather.dropna()) == len(pd.date_range(start, stop)):
                row.update(
                    rain_mm=weather.precipitation_sum.sum(),
                    gust_ms=weather.wind_gusts_10m_max.max(),
                )
            tracks = {}
            for orbit in SITES[key][-1]:
                prefetch.before((key, y, orbit))
                a = track(key, y, orbit, bank, folder, archives)
                tracks[orbit] = a
                if f"{key}/{y}_{orbit}_{fingerprint(key)}.npz" not in ready:
                    archive(out)
                    print(
                        f"Saved orbit {key} {y} {orbit} to {archive_path(out).name}",
                        flush=True,
                    )
                row[orbit + "_dates"] = len(a["dates"])
                row[orbit + "_unresolved"] = int((a["resolved"] == 0).sum())
                row[orbit + "_ref"] = int(a["ref_pixels"])
                row[orbit + "_pairs"] = int(a["pairs"])
            comp, xy, d, u, c, span = measure(tracks, bank)
            row.update(
                component=comp,
                first=str(d[0]),
                last=str(d[-1]),
                n=len(d),
                desc_span=span,
            )
            row["valid_px"] = diagnostics(bank, xy, d, u, c, folder, y)
            if len(tracks) == 2:
                _, _, _, ew, _, _ = measure(tracks, bank, east=True)
                diagnostics(bank, xy, d, ew, c, folder, f"{y}_east")
            try:
                row.update(forecast(tracks, bank, stop, folder, y, latest))
            except (ValueError, RuntimeError) as e:
                row["forecast_missing"] = str(e)
            if bank.s_m.iloc[-1] < 300:
                row["status"] = "too_short_for_300m"
            else:
                f = profile(xy, d, u, c, bank=bank)
                row.update(valid=int(f.contrast.count()), centers=len(f))
                row["status"] = "ok" if row["valid"] else "no_spatial_support"
                profiles[key][y] = f
                evaluate(profiles[key], folder)
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(11, 3))
                for year, df in profiles[key].items():
                    ax.plot(df.s_m, df.contrast, label=str(year), lw=1)
                ax.axhline(0, color="gray", lw=0.6)
                ax.set(
                    xlabel="Distance along fixed axis (m)",
                    ylabel=f"{comp} contrast (mm/yr)",
                    title=key,
                )
                ax.legend(ncol=5)
                fig.savefig(folder / "profiles.png", bbox_inches="tight")
                plt.close(fig)
        except Exception as exc:  # noqa: BLE001 - preserve the other sites and log the traceback
            row.update(status="error", reason=type(exc).__name__)
            traceback.print_exc()
        status.append(row)
        print(row, flush=True)
        pd.DataFrame(status).to_csv(out / "status.csv", index=False)
        archive(out)
        gc.collect()
        if row.get("reason") == "AttributeError":
            raise RuntimeError("InSAR API error. See the traceback above.")
    print(pd.DataFrame(status)[["site", "year", "status"]].to_string(index=False))
    if any(r["status"] == "error" for r in status):
        raise RuntimeError(
            f"Incomplete seasons. Completed orbits are saved in {archive_path(out).name}."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, choices=PARTS)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--resume-fast", action="store_true")
    args = parser.parse_args()
    run(
        Path(os.environ.get("DAM_OUT", "/kaggle/working/dam_results")),
        resume=args.resume_fast,
        fast=args.fast,
        part=args.part,
    )
