"""One geocoded stack per site, recompute PS and SBAS separately at each horizon."""

import hashlib, inspect, io, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import numpy as np
import pandas as pd
from dam_stage6 import DATA, LEADS, LIMIT, METHODS, profile, summary, evaluate, s5

ROOT = Path("/kaggle/working")
OUT = ROOT / "stage6"
ARCHIVE = ROOT / "dam_stage6.zip"
PLAN = DATA / "plan.json"
SCRIPT = Path(__file__).resolve()
# Prior runs used the same fixed geocoding reference for completed windows.
# Keep their checkpoints when only the look-geometry lookup changed.
LEGACY_SIGNATURES = {
    "14255dd93f2f2dc28eed30fcf65f2d31c5f9fe5dcd1468b7ad4af94c9c71745b": (
        "cd385b9b544f5bb6791b3ce942945c87da12ee8168f88ec2b09575cf0f8acd7b",
        "5bbfc110e2f82fa2c765cab9761b9b1ddd4e2cef14605299f8322fbdddfba1c9",
        "ed778cb105b18cb2dffe5fc1c01edc805068bfc8b979b02da3e08868a04329e1",
    ),
}


def signature():
    h = hashlib.sha256(inspect.getsource(worker).encode())
    for f in [
        PLAN,
        *[
            SCRIPT.with_name(name + ".py")
            for name in (
                "dam_stage6",
                "dam_stage5",
                "dam_transfer",
                "run_s1_burst_insar",
                "run_sbas_2d",
                "sbas_pairs",
                "shardara_transfer",
            )
        ],
    ]:
        h.update(f.read_bytes())
    return h.hexdigest()


def valid(data, sig, key):
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            row = json.loads(str(a["result"]))
            if row["signature"] != sig or key != f"{row['site']}_{row['lead']}.npz":
                return False
            if row["status"] == "catalog_gap":
                return True
            return (
                row["status"]
                in (
                    "ok",
                    "insufficient_dry_cells",
                    "insufficient_reference",
                    "insufficient_connected_background",
                )
                and len(a["dates"]) >= 4
                and a["pair_los"].shape == a["pair_coh"].shape
                and len(a["edges"]) == len(a["pair_los"])
                and str(a["dates"].max()) <= row["cutoff"]
            )
    except (KeyError, ValueError, EOFError, BadZipFile, OSError):
        return False


def restore(keys, sig, inputs, legacy=()):
    def compatible(data, key):
        return valid(data, sig, key) or (any(valid(data, old, key) for old in legacy))

    pending = set(keys)
    old_output = OUT.parent / "stage6"
    for f in [*OUT.glob("*.npz"), *old_output.glob("*.npz"), *inputs.rglob("*.npz")]:
        if f.name in pending and compatible(f.read_bytes(), f.name):
            if f.parent != OUT:
                shutil.copyfile(f, OUT / f.name)
            pending.remove(f.name)
    for archive in [
        ARCHIVE,
        *ARCHIVE.parent.glob("dam_stage6*.zip"),
        *inputs.rglob("dam_stage6*.zip"),
    ]:
        if not archive.is_file() or not pending:
            continue
        try:
            with ZipFile(archive) as z:
                for name in z.namelist():
                    k = Path(name).name
                    if k in pending and compatible(data := z.read(name), k):
                        (OUT / k).write_bytes(data)
                        pending.remove(k)
        except BadZipFile:
            print("Invalid archive", archive)
    for k in pending:
        (OUT / k).unlink(missing_ok=True)
    return pending


def save(row, **data):
    p = OUT / f"{row['site']}_{row['lead']}.npz"
    tmp = p.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, result=json.dumps(row, allow_nan=False), **data)
    if not valid(tmp.read_bytes(), row["signature"], p.name):
        raise ValueError("checkpoint validation failed")
    tmp.replace(p)
    print(row["site"], row["lead"], row["status"], flush=True)


def worker(site, plan, sig, *, fail_fast=False):
    import xarray as xr
    from shardara_transfer import stack_dates
    from run_s1_burst_insar import build_zarr_stack
    from run_sbas_2d import run_orbit_sbas

    orbit, bid = plan["orbit"], plan["bid"]
    axis = s5.LineString(plan["axis"])
    trace = np.array(
        [axis.interpolate(t).coords[0] for t in np.arange(0, axis.length, 5)]
    )
    cfg = dict(
        crop=plan["crop"],
        epsg=plan["epsg"],
        ref_lonlat=plan["ref"],
        ref_radius_m=250,
        orbits={orbit: dict(bursts=[bid])},
    )
    work = Path("/tmp/dam_stage6") / sig[:16] / site
    work.mkdir(parents=True, exist_ok=True)
    stack = work / "stack.zarr"
    dates = sorted(plan["files"])
    todo = []
    for lead in LEADS:
        if (OUT / f"{site}_{lead}.npz").exists():
            continue
        stop = plan["windows"][str(lead)]["stop"]
        start = str(np.datetime64(stop) - np.timedelta64(179, "D"))
        ds = [d for d in dates if start <= d <= stop]
        row = dict(site=site, orbit=orbit, lead=lead, cutoff=stop, signature=sig)
        if (
            len(ds) < 4
            or np.datetime64(ds[-1]) - np.datetime64(ds[0]) < np.timedelta64(30, "D")
            or np.datetime64(stop) - np.datetime64(ds[-1]) > np.timedelta64(36, "D")
        ):
            save(dict(row, status="catalog_gap"))
            if fail_fast:
                raise ValueError(f"{site} {lead}: catalog_gap")
            continue
        todo.append((row, start, stop, ds))
    if not todo:
        return
    if not stack.exists():
        tmp = work / "building.zarr"
        if tmp.exists():
            shutil.rmtree(tmp)
        build_zarr_stack(
            {bid: [plan["files"][d] for d in dates]},
            dates,
            dates[0],
            cfg["crop"],
            cfg["epsg"],
            (12.0, 4.0),
            work / "raw",
            tmp,
            download_jobs=3,
            keep_raw=True,
        )
        np.testing.assert_array_equal(
            stack_dates(tmp, bid), np.array(dates, dtype="datetime64[D]")
        )
        tmp.rename(stack)
        shutil.rmtree(work / "raw", ignore_errors=True)
    for row, start, stop, ds in todo:
        lead = row["lead"]
        sub = work / str(lead)
        pairs = sub / "pairs"
        try:
            run_orbit_sbas(
                stack,
                cfg,
                site,
                orbit,
                sub,
                max_days=48,
                max_bperp=180,
                max_neighbors=4,
                downsample_m=8,
                pair_batch_size=8,
                checkpoint_dir=pairs,
                source_hash=sig,
                date_window=(start, stop),
                min_window_epochs=4,
            )
            with xr.open_dataset(sub / f"{site}_{orbit}_sbas_8m.nc") as dataset:
                a = s5.dt.extract_pairs(dataset, trace, cfg, pairs)
                a["dates"] = dataset.date.values.astype("datetime64[D]")
            np.testing.assert_array_equal(
                a["dates"], np.array(ds, dtype="datetime64[D]")
            )
            row.update(last=ds[-1], epochs=len(ds), pairs=len(a["edges"]))
            try:
                sol = s5.solve(a, start, stop)
                xy = sol["xy"]
                i = np.floor((xy[:, 0] - plan["origin"][0]) / 3).astype(int)
                j = np.floor((plan["origin"][1] - xy[:, 1]) / 3).astype(int)
                dry = np.zeros(len(xy), bool)
                ok = (i >= 0) & (i < 200) & (j >= 0) & (j < 200)
                dry[ok] = np.asarray(plan["dry"], bool)[j[ok], i[ok]]
                rain = plan["windows"][str(lead)]["rain"]
                f = profile(sol, axis, dry, rain=rain)
                row.update(summary(f), status="ok", rain=rain)
                a["profile"] = f.to_records(index=False)
            except ValueError as e:
                if str(e) not in (
                    "insufficient_dry_cells",
                    "insufficient_reference",
                    "insufficient_connected_background",
                ):
                    raise
                row["status"] = str(e)
            save(row, **a)
            if fail_fast and row["status"] != "ok":
                raise ValueError(f"{site} {lead}: {row['status']}")
            shutil.rmtree(sub)
        except Exception:
            if fail_fast:
                raise
            import traceback

            traceback.print_exc()
    if all((OUT / f"{site}_{lead}.npz").exists() for lead in LEADS):
        shutil.rmtree(work)


def package(keys, sig, evaluate_cohort=True):
    rows = []
    ready = []
    for k in sorted(keys):
        p = OUT / k
        if p.exists():
            with np.load(p) as a:
                rows.append(json.loads(str(a["result"])))
            ready.append(p)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    usable = scores.query("status=='ok'") if rows else scores
    metrics = (
        evaluate(usable, pd.read_csv(DATA / "labels.csv"))
        if evaluate_cohort and len(usable) and len(ready) == len(keys)
        else pd.DataFrame()
    )
    first = []
    for site, g in usable.groupby("site") if len(usable) else []:
        for method in METHODS[:-1]:
            if method not in g:
                continue
            hits = g.loc[g[method] >= LIMIT, "lead"]
            first.append(
                dict(
                    site=site,
                    method=method,
                    n_windows=len(g),
                    n_flags=len(hits),
                    earliest_days=hits.max(),
                )
            )
    pd.DataFrame(first).to_csv(OUT / "first_flags.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    state = dict(
        signature=sig,
        expected=len(keys),
        saved=len(ready),
        usable=len(usable),
        pending=sorted(keys - {p.name for p in ready}),
    )
    (OUT / "state.json").write_text(json.dumps(state, indent=2))
    tmp = ARCHIVE.with_suffix(".part")
    with ZipFile(tmp, "w") as z:
        for p in [
            *ready,
            OUT / "scores.csv",
            OUT / "first_flags.csv",
            OUT / "state.json",
            OUT / "metrics.csv",
            DATA / "protocol.md",
        ]:
            z.write(p, p.name)
    tmp.replace(ARCHIVE)
    print(f"Saved {len(ready)}/{len(keys)}, usable {len(usable)}", flush=True)


def partitions(plan):
    groups = [[], [], []]
    loads = [0, 0, 0]
    for site in sorted(plan, key=lambda s: (-len(plan[s]["files"]), s)):
        i = min(range(3), key=lambda j: (loads[j], j))
        groups[i].append(site)
        loads[i] += len(plan[site]["files"])
    return groups


def configure_output(part):
    global OUT, ARCHIVE
    if part not in {"all", "merge", "1", "2", "3"}:
        raise ValueError("STAGE6_PART must be 1, 2, 3, all or merge")
    suffix = f"_part{part}" if part in {"1", "2", "3"} else ""
    OUT = ROOT / f"stage6{suffix}"
    ARCHIVE = ROOT / f"dam_stage6{suffix}.zip"
    OUT.mkdir(exist_ok=True)


def pilot(site, plan, sig, inputs, legacy):
    global OUT, ARCHIVE
    if site not in plan:
        raise ValueError(f"Unknown pilot site: {site}")
    OUT = ROOT / f"stage6_pilot_{site}"
    ARCHIVE = ROOT / f"dam_stage6_pilot_{site}.zip"
    OUT.mkdir(exist_ok=True)
    keys = {f"{site}_{lead}.npz" for lead in LEADS}
    missing = restore(keys, sig, inputs, legacy)
    if f"{site}_365.npz" in missing:
        raise RuntimeError(
            f"{site}: attach the saved 365-day checkpoint before running"
        )
    print(f"{site} 365 restored; pending: {sorted(missing)}", flush=True)
    package(keys, sig, evaluate_cohort=False)

    def check_status(lead):
        with np.load(OUT / f"{site}_{lead}.npz", allow_pickle=False) as data:
            status = json.loads(str(data["result"]))["status"]
        if status != "ok":
            raise RuntimeError(f"{site} {lead}: {status}")

    try:
        for lead in (365, 180, 90, 30):
            if f"{site}_{lead}.npz" not in missing:
                check_status(lead)
        if missing:
            worker(site, plan[site], sig, fail_fast=True)
        for lead in (180, 90, 30):
            check_status(lead)
        print(f"{site}: 180, 90 and 30 day windows passed", flush=True)
    finally:
        package(keys, sig, evaluate_cohort=False)


def main():
    part = os.getenv("STAGE6_PART", "all")
    configure_output(part)
    plan = json.loads(PLAN.read_text())
    sig = signature()
    legacy = LEGACY_SIGNATURES.get(sig, ())
    if len(sys.argv) > 1:
        site = sys.argv[1]
        worker(site, plan[site], sig)
        return
    inputs = Path("/kaggle/input")
    if site := os.getenv("STAGE6_PILOT"):
        pilot(site, plan, sig, inputs, legacy)
        return
    all_keys = {f"{s}_{h}.npz" for s in plan for h in LEADS}
    if part == "merge":
        missing = restore(all_keys, sig, inputs, legacy)
        package(all_keys, sig)
        if missing:
            print(f"Merge incomplete: {len(missing)} windows pending", flush=True)
        return
    if part == "all":
        keys = all_keys
    else:
        sites = partitions(plan)[int(part) - 1]
        keys = {f"{s}_{h}.npz" for s in sites for h in LEADS}
    pending = restore(keys, sig, inputs, legacy)
    package(keys, sig, evaluate_cohort=part == "all")
    deadline = time.monotonic() + 3600 * float(os.environ.get("STAGE6_HOURS", "9"))

    def launch(s):
        if time.monotonic() >= deadline:
            return
        print("Starting", s, flush=True)
        r = subprocess.run([sys.executable, "-u", str(SCRIPT), s])
        if r.returncode:
            print("Retry on resume", s, flush=True)

    sites = [s for s in plan if any(f"{s}_{h}.npz" in pending for h in LEADS)]
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(launch, s) for s in sites]
        n = len(keys) - len(pending)
        while not all(f.done() for f in jobs):
            time.sleep(15)
            m = sum((OUT / k).exists() for k in keys)
            if m > n:
                package(keys, sig, evaluate_cohort=part == "all")
                n = m
        for f in jobs:
            f.result()
    package(keys, sig, evaluate_cohort=part == "all")
    print(ARCHIVE)
    print((OUT / "state.json").read_text()[:600], flush=True)
    if part != "all" and all(
        (ROOT / f"dam_stage6_part{i}.zip").exists()
        or any(inputs.rglob(f"dam_stage6_part{i}.zip"))
        for i in (1, 2, 3)
    ):
        configure_output("merge")
        missing = restore(all_keys, sig, inputs, legacy)
        package(all_keys, sig)
        if missing:
            print(f"Merge incomplete: {len(missing)} windows pending", flush=True)


if __name__ == "__main__":
    main()
