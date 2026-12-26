"""Reprocess a fixed index date per track on a private Kaggle CPU worker."""

import json
import os
from pathlib import Path
import subprocess
import sys

REV = "0ea8b9e96c4b8edf50e11c60984d1739feb4c49c"
JOBS = [
    ["vorosh:ASC", "vorosh:DESC"],
    ["shardara:ASC", "shardara:DESC"],
    ["aktogay:ASC"],
    ["karat:DESC", "verkh:DESC"],
    ["ssgpo:DESC"],
]


def index_date(site):
    return {
        "vorosh": "2024-03-30",
        "shardara": "2026-03-30",
        "aktogay": "2026-03-30",
    }.get(site, "2026-11-30")


def compute(job):
    import numpy as np
    import xarray as xr
    from dam_transfer import config, bank_for, extract_pairs
    from dam_stage7_sbas import run_causal_window_sbas
    from run_s1_burst_insar import query_shared_bursts, build_zarr_stack

    site, orbit = job.split(":")
    cfg = config(site)
    cfg["ref_radius_m"] = 250
    track = cfg["orbits"][orbit]
    t = np.datetime64(index_date(site))
    work = Path("/tmp") / f"kz_{site}_{orbit}"
    work.mkdir(exist_ok=True)
    stack = work / "stack.zarr"
    files, dates = query_shared_bursts(
        track["bursts"],
        cfg["crop"],
        track["flight_direction"],
        str(t - 544),
        str(t - 29),
    )
    bid = track["bursts"][0]
    ids = [i for i, d in enumerate(dates) if t - 544 <= np.datetime64(d) <= t - 30]
    dates = [dates[i] for i in ids]
    if not dates:
        raise ValueError("No scenes")
    build_zarr_stack(
        {bid: [files[bid][i] for i in ids]},
        dates,
        dates[0],
        cfg["crop"],
        cfg["epsg"],
        (12.0, 4.0),
        work / "raw",
        stack,
        download_jobs=3,
        keep_raw=False,
    )
    trace = bank_for(site, 2020)[["east_m", "north_m"]].to_numpy()
    for lead in (365, 30, 180):
        stop = t - lead
        start = stop - 179
        sub = work / str(lead)
        pairs = sub / "pairs"
        nc = run_causal_window_sbas(
            stack,
            cfg,
            site,
            orbit,
            sub,
            (str(start), str(stop)),
            REV,
            checkpoint_dir=pairs,
        )
        with xr.open_dataset(nc) as ds:
            a = extract_pairs(ds, trace, cfg, pairs)
            a["dates"] = ds.date.values.astype("datetime64[D]")
            np.testing.assert_array_equal(
                a["dates"],
                np.array(
                    [d for d in dates if str(start) <= d <= str(stop)],
                    dtype="datetime64[D]",
                ),
            )
        dest = Path("/kaggle/working") / f"{site}_{orbit}_{lead}.npz"
        np.savez_compressed(dest, **a, bid=bid, revision=REV, index_date=str(t))
        print("Saved", dest, flush=True)


def launch(i, folder):
    slug = f"crestguard-kz-v1-{i}"
    root = Path(folder) / slug
    root.mkdir(parents=True, exist_ok=True)
    (root / "worker.py").write_text(
        "PART=" + str(i) + "\n" + Path(__file__).read_text()
    )
    meta = dict(
        id="diasknspv/" + slug,
        title=slug,
        code_file="worker.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=False,
        enable_internet=True,
        dataset_sources=["diasknspv/earthdata-creds"],
        competition_sources=[],
        kernel_sources=[],
    )
    (root / "kernel-metadata.json").write_text(json.dumps(meta))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(root)], check=True)


if __name__ == "__main__":
    if "PART" not in globals():
        for i in sys.argv[2:]:
            launch(int(i), sys.argv[1])
    elif len(sys.argv) == 3 and sys.argv[1] == "compute":
        cred = json.loads(
            next(Path("/kaggle/input").rglob("earthdata.json")).read_text()
        )
        os.environ.update(EARTHDATA_USER=cred["user"], EARTHDATA_PASS=cred["pass"])
        compute(sys.argv[2])
    else:
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "https://github.com/knspvd98/crestguard.git",
                "/tmp/crestguard",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", "/tmp/crestguard", "checkout", "-q", REV], check=True
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--progress-bar",
                "off",
                "insardev",
                "insardev-pygmtsar",
                "insardev-toolkit",
                "rioxarray",
                "netCDF4",
                "shapely",
                "pyproj",
                "rasterio",
            ],
            check=True,
        )
        os.environ["PYTHONPATH"] = "/tmp/crestguard/scripts:/tmp/crestguard/src"
        failed = []
        for job in JOBS[globals()["PART"] - 1]:
            if subprocess.call([sys.executable, "-u", __file__, "compute", job]):
                failed.append(job)
        Path("/kaggle/working/status.json").write_text(
            json.dumps(dict(failed=failed, revision=REV))
        )
