"""Process the Bou Mansour holdout without passing rupture labels to ranking."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import dam_transfer as dt
import numpy as np
import pandas as pd
import xarray as xr
from dam_stage5 import solve, spatial
from run_s1_burst_insar import build_zarr_stack
from run_sbas_2d import run_orbit_sbas
from shapely import LineString
from shardara_transfer import seasonal, stack_dates

AXIS = LineString(
    [(647780, 3614680), (647850, 3614650), (647930, 3614600), (648020, 3614550)]
)
CROP = [22.562, 32.647, 22.596, 32.674]
# Reference and background are distinct from the crest and valley.
CATALOG = dt.DATA / "bou_mansour_s1.csv"
CUTOFF = "2023-08-12"


def dry_data(out):
    import concurrent.futures

    import rasterio
    import requests
    from rasterio.warp import transform_bounds

    url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

    def get(url, params):
        r = requests.get(url, params=params, timeout=40)
        r.raise_for_status()
        return r.json()

    fs = get(
        url,
        {
            "collections": "sentinel-2-l2a",
            "bbox": "22.569,32.649,22.587,32.667",
            "datetime": "2023-07-14/2023-07-15",
            "limit": 30,
        },
    )["features"]
    f = min(
        [
            i
            for i in fs
            if "T34SFB" in i["id"]
            or (
                i["bbox"][0] < 22.569
                and i["bbox"][2] > 22.587
                and i["bbox"][1] < 32.649
                and i["bbox"][3] > 32.667
            )
        ],
        key=lambda i: i["properties"]["eo:cloud_cover"],
    )
    (out / "optical_scene.txt").write_text(f["id"] + "\n")

    def fetch(k):
        p = out / f"{k}.npz"
        if not p.exists():
            info = get(
                "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
                {"href": f["assets"][k]["href"]},
            )
            with (
                rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
                rasterio.open(info["href"]) as src,
            ):
                if src.crs.to_epsg() != 32634:
                    raise ValueError("Unexpected optical projection")
                w = (
                    rasterio.windows.from_bounds(
                        *transform_bounds(
                            4326, src.crs, 22.569, 32.649, 22.587, 32.667
                        ),
                        transform=src.transform,
                    )
                    .round_offsets()
                    .round_lengths()
                )
                t = src.window_transform(w)
                a = src.read(1, window=w)
                np.savez_compressed(
                    p,
                    z=a,
                    x=t.c + (np.arange(a.shape[1]) + 0.5) * t.a,
                    y=t.f + (np.arange(a.shape[0]) + 0.5) * t.e,
                )
        return dict(np.load(p))

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        return list(pool.map(fetch, ("B03", "B08", "SCL")))


def archive(out):
    dest = out.parent / "dam_stage5_external.zip"
    tmp = dest.with_suffix(".part.zip")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file() and ".partial" not in f.name:
                z.write(f, f.name)
    tmp.replace(dest)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(CATALOG)
    sig = hashlib.sha256(CATALOG.read_bytes() + AXIS.wkb).hexdigest()
    optics = {"vorosh": dry_data(out)}
    controlled = {}
    try:
        for orbit, rows in plan.groupby("orbit"):
            bid = rows.bid.iloc[0]
            dates = rows.date.tolist()
            target = out / f"{orbit}.npz"
            if not target.exists():
                for saved in sorted(
                    Path("/kaggle/input").rglob("dam_stage5_external.zip")
                ):
                    with ZipFile(saved) as z:
                        if target.name in z.namelist():
                            data = z.read(target.name)
                            with np.load(io.BytesIO(data), allow_pickle=False) as old:
                                if str(old["signature"]) != sig:
                                    continue
                            target.write_bytes(data)
                            break
            if not target.exists():
                work = Path("/tmp/stage5-bou-mansour") / sig[:16] / orbit
                work.mkdir(parents=True, exist_ok=True)
                stack = work / "stack.zarr"
                nc = work / f"bou_mansour_{orbit}_sbas_8m.nc"
                blocks = work / "pairs"
                cfg = {
                    "crop": CROP,
                    "epsg": 32634,
                    "ref_lonlat": [22.5828, 32.6608],
                    "ref_radius_m": 350,
                    "orbits": {orbit: {"bursts": [bid]}},
                }
                if not nc.exists():
                    build_zarr_stack(
                        {bid: rows.file.tolist()},
                        dates,
                        dates[len(dates) // 2],
                        CROP,
                        32634,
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
                        "bou_mansour",
                        orbit,
                        work,
                        max_days=48,
                        max_bperp=180,
                        max_neighbors=4,
                        downsample_m=8,
                        pair_batch_size=8,
                        checkpoint_dir=blocks,
                        source_hash=sig,
                    )
                trace = np.asarray(AXIS.coords)
                with xr.open_dataset(nc) as ds:
                    data = seasonal(ds, trace)
                    data.update(dt.extract_pairs(ds, trace, cfg, blocks), signature=sig)
                    tmp = target.with_suffix(".partial.npz")
                    np.savez_compressed(tmp, **data)
                    tmp.replace(target)
                archive(out)
            with np.load(target, allow_pickle=False) as data:
                if str(data["signature"]) != sig:
                    raise ValueError("Wrong cache signature")
                np.testing.assert_array_equal(
                    data["dates"], np.array(dates, dtype="datetime64[D]")
                )
                controlled[orbit] = solve(dict(data), dates[0], CUTOFF)
        result = spatial("vorosh", 2023, controlled, AXIS, 0.4, optics)
        valid = result.dropna(subset=["speed", "agreement", "adjacent"])
        result.to_csv(out / "scores.csv", index=False)
        selection = valid.sort_values(
            ["speed", "center"], ascending=[False, True]
        ).head(1)
        status = {
            "site": "Bou Mansour",
            "cutoff": CUTOFF,
            "axis_m": AXIS.length,
            "eligible_centers": len(valid),
            "interval_m": 25,
            "picked_center_m": None if valid.empty else float(selection.center.iloc[0]),
            "method": "percentile ranks of absolute orbit speeds averaged, fixed before the pilot",
        }
        (out / "pilot.json").write_text(json.dumps(status, indent=2))
    finally:
        archive(out)
        print(out.parent / "dam_stage5_external.zip", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
