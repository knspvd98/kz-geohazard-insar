"""Resumable Kaggle orchestrator for Stage 7 (preflight, pilot, cohort, and FAR)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parent.parent
PLAN_PATH = REPO / "aoi" / "transfer" / "stage7" / "plan.json.gz"
PLAN_FALLBACK = REPO / "aoi" / "transfer" / "stage7" / "plan.json"


def _load_plan() -> dict:
    import gzip

    if PLAN_PATH.exists():
        return json.loads(gzip.decompress(PLAN_PATH.read_bytes()).decode())
    return json.loads(PLAN_FALLBACK.read_text())


def _plan_path() -> Path:
    return PLAN_PATH if PLAN_PATH.exists() else PLAN_FALLBACK
PREFLIGHT_MANIFEST = REPO / "aoi" / "transfer" / "stage7" / "preflight_manifest.json"
ROOT = Path("/kaggle/working")
COHORT_OUT = ROOT / "stage7_cohort"
FAR_OUT = ROOT / "stage7_far"
WORK_ROOT = Path("/tmp/dam_stage7")


def signature() -> str:
    h = hashlib.sha256()
    for path in (
        _plan_path(),
        SCRIPT,
        SCRIPT.with_name("dam_stage7_sbas.py"),
        SCRIPT.with_name("dam_stage6.py"),
        SCRIPT.with_name("dam_stage5.py"),
        SCRIPT.with_name("run_sbas_2d.py"),
    ):
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()


def partition_list(items: list[str], n_parts: int, part_spec: str) -> list[str]:
    ordered = sorted(items)
    if part_spec == "all":
        return ordered
    p = int(part_spec)
    if not (1 <= p <= n_parts):
        raise ValueError(f"part must be in 1..{n_parts}, got {part_spec}")
    return ordered[p - 1 :: n_parts]


# Signatures produced strictly by identical SBAS math before NaN->null JSON fix
COMPAT_SIGNATURES = {
    "1f5a0a72e7f9f81e301ab3ac11d42bc7f0f7478b419c082b0a1df953749e3d6f",
}


def valid_checkpoint(data: bytes, sig: str, expected_name: str, mode: str) -> bool:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            row = json.loads(str(a["result"]))
            if row.get("signature") != sig and row.get("signature") not in COMPAT_SIGNATURES:
                return False
            want = f"{row['site']}_{row['tag']}.npz"
            if expected_name != want:
                return False
            status = row.get("status")
            if status == "catalog_gap":
                return True
            allowed = (
                "ok",
                "insufficient_dry_cells",
                "insufficient_reference",
                "insufficient_connected_background",
            )
            if status not in allowed:
                return False
            dates = a["dates"]
            if len(dates) < 4 or str(dates.max()) > row["cutoff"]:
                return False
            if mode == "cohort":
                return (
                    a["pair_los"].shape == a["pair_coh"].shape
                    and len(a["edges"]) == len(a["pair_los"])
                )
            return len(a["edges"]) >= 3
    except (KeyError, ValueError, EOFError, BadZipFile, OSError):
        return False


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


def save_checkpoint(out_dir: Path, row: dict, mode: str, **arrays) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{row['site']}_{row['tag']}.npz"
    tmp = p.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, result=json.dumps(_sanitize_json(row), allow_nan=False), **arrays)
    if not valid_checkpoint(tmp.read_bytes(), row["signature"], p.name, mode):
        raise ValueError(f"Checkpoint validation failed for {p.name}")
    tmp.replace(p)
    print(f"[{mode}] {row['site']} {row['tag']} -> {row['status']}", flush=True)


def package_archive(out_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive_path.with_suffix(".zip.part")
    with ZipFile(tmp, "w") as z:
        for f in sorted(out_dir.glob("*.npz")):
            z.write(f, arcname=f.name)
    tmp.replace(archive_path)
    print(f"Packaged {archive_path} ({archive_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def restore_checkpoints(
    out_dir: Path, keys: list[str], sig: str, mode: str, inputs: Path
) -> set[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = set(keys)
    for f in [*out_dir.glob("*.npz"), *inputs.rglob("*.npz")]:
        if f.name in pending and valid_checkpoint(f.read_bytes(), sig, f.name, mode):
            if f.parent != out_dir:
                shutil.copyfile(f, out_dir / f.name)
            pending.remove(f.name)
    pattern = f"dam_stage7_{mode}*.zip"
    for archive in [*ROOT.glob(pattern), *inputs.rglob(pattern)]:
        if not archive.is_file() or not pending:
            continue
        try:
            with ZipFile(archive) as z:
                for name in z.namelist():
                    k = Path(name).name
                    if k in pending:
                        raw = z.read(name)
                        if valid_checkpoint(raw, sig, k, mode):
                            (out_dir / k).write_bytes(raw)
                            pending.remove(k)
        except BadZipFile:
            print(f"Skipping invalid archive: {archive}", flush=True)
    return pending


def run_preflight_mode(manifest_path: Path, out_csv: Path, part_spec: str = "all", n_parts: int = 4, max_workers: int = 2) -> None:
    manifest = json.loads(manifest_path.read_text())
    items = manifest if isinstance(manifest, list) else list(manifest.values())
    by_id = {str(it["blind_id"]): it for it in items}
    picked_ids = partition_list(list(by_id.keys()), n_parts, part_spec)
    items = [by_id[k] for k in picked_ids]
    done: dict[str, dict] = {}
    if out_csv.exists():
        for r in pd.read_csv(out_csv).to_dict(orient="records"):
            done[str(r["blind_id"])] = r
    todo = [it for it in items if str(it["blind_id"]) not in done]
    print(f"Preflight part={part_spec}/{n_parts}: total={len(items)}, already_done={len(done)}, todo={len(todo)}", flush=True)

    work_root = WORK_ROOT / "preflight"
    work_root.mkdir(parents=True, exist_ok=True)
    rows = list(done.values())

    def _job(it: dict) -> dict:
        bid = str(it["blind_id"])
        out_json = work_root / f"{bid}.json"
        cmd = [sys.executable, "-u", str(SCRIPT), "--preflight-one", bid, str(manifest_path), str(out_json)]
        proc = subprocess.run(cmd, check=False)
        if out_json.exists():
            res = json.loads(out_json.read_text())
            out_json.unlink(missing_ok=True)
            return res
        return {
            "blind_id": bid,
            "ok": False,
            "corridor_finite_frac": 0.0,
            "ref_finite_frac": 0.0,
            "bg_finite_frac": 0.0,
            "runtime_s": 0.0,
            "error": f"SubprocessExit:{proc.returncode}",
        }

    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for res in exe.map(_job, todo):
            rows.append(res)
            pd.DataFrame(rows).sort_values("blind_id").to_csv(out_csv, index=False)
            print(
                f"  preflight {res['blind_id']}: ok={res['ok']} "
                f"corr={res['corridor_finite_frac']:.2f} ref={res['ref_finite_frac']:.2f} "
                f"bg={res['bg_finite_frac']:.2f} {res['error'][:80]}",
                flush=True,
            )
    n_ok = sum(1 for r in rows if str(r["ok"]).lower() in ("true", "1"))
    print(f"Preflight complete: {n_ok}/{len(rows)} OK -> {out_csv}", flush=True)


def run_worker(mode: str, site: str, sig: str, fail_fast: bool = False) -> None:
    import xarray as xr
    from run_s1_burst_insar import build_zarr_stack
    from shardara_transfer import stack_dates
    import dam_stage5 as s5
    import dam_stage6 as s6
    from dam_stage7_sbas import (
        COHORT_LEADS,
        REF_RADIUS_M,
        apply_dry_mask,
        run_causal_window_sbas,
        summarize_profile_stage7,
    )

    plan_all = _load_plan()
    sp = plan_all[site]
    out_dir = COHORT_OUT if mode == "cohort" else FAR_OUT
    orbit, bid = sp["orbit"], sp["bid"]
    axis = s5.LineString(sp["axis"])
    trace = np.array([axis.interpolate(t).coords[0] for t in np.arange(0, axis.length, 5)])
    cfg = {
        "crop": sp["crop"],
        "epsg": sp["epsg"],
        "ref_lonlat": sp["ref"],
        "ref_radius_m": REF_RADIUS_M,
        "orbits": {orbit: {"bursts": [bid]}},
    }

    if mode == "cohort":
        files = sp["files"]
        windows = [
            (str(lead), sp["windows"][str(lead)]["stop"], sp["windows"][str(lead)].get("rain"))
            for lead in COHORT_LEADS
        ]
    else:
        files = sp.get("far_files", {})
        windows = [
            (f"far_{i + 1:02d}", stop, None)
            for i, stop in enumerate(sp.get("far_windows", []))
        ]

    dates = sorted(files)
    todo = []
    for tag, stop, rain in windows:
        if (out_dir / f"{site}_{tag}.npz").exists():
            continue
        start = str(np.datetime64(stop) - np.timedelta64(179, "D"))
        ds = [d for d in dates if start <= d <= stop]
        row = {
            "site": site,
            "orbit": orbit,
            "tag": tag,
            "cutoff": stop,
            "signature": sig,
            "mode": mode,
        }
        if (
            len(ds) < 4
            or np.datetime64(ds[-1]) - np.datetime64(ds[0]) < np.timedelta64(30, "D")
            or np.datetime64(stop) - np.datetime64(ds[-1]) > np.timedelta64(36, "D")
        ):
            save_checkpoint(out_dir, dict(row, status="catalog_gap"), mode)
            if fail_fast:
                raise ValueError(f"{site} {tag}: catalog_gap")
            continue
        todo.append((row, start, stop, rain, ds))

    if not todo:
        return

    work = WORK_ROOT / sig[:16] / site
    work.mkdir(parents=True, exist_ok=True)
    stack_dir = work / "stack.zarr"
    if not stack_dir.exists():
        tmp_dir = work / "building.zarr"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        build_zarr_stack(
            {bid: [files[d] for d in dates]},
            dates,
            dates[0],
            cfg["crop"],
            cfg["epsg"],
            (12.0, 4.0),
            work / "raw",
            tmp_dir,
            download_jobs=3,
            keep_raw=False,
        )
        np.testing.assert_array_equal(stack_dates(tmp_dir, bid), np.array(dates, dtype="datetime64[D]"))
        tmp_dir.rename(stack_dir)
        shutil.rmtree(work / "raw", ignore_errors=True)

    for row, start, stop, rain, ds in todo:
        tag = row["tag"]
        sub = work / tag
        pairs_dir = sub / "pairs"
        try:
            nc_path = run_causal_window_sbas(
                stack_dir,
                cfg,
                site,
                orbit,
                sub,
                date_window=(start, stop),
                source_hash=sig,
                checkpoint_dir=pairs_dir,
            )
            with xr.open_dataset(nc_path) as dataset:
                a = s5.dt.extract_pairs(dataset, trace, cfg, pairs_dir)
                a["dates"] = dataset.date.values.astype("datetime64[D]")
            np.testing.assert_array_equal(a["dates"], np.array(ds, dtype="datetime64[D]"))
            row.update(last=ds[-1], epochs=len(ds), pairs=len(a["edges"]))
            try:
                sol = s5.solve(a, start, stop)
                dry = apply_dry_mask(sol["xy"], sp, cell_m=3.0)
                f = s6.profile(sol, axis, dry, rain=rain)
                row.update(summarize_profile_stage7(f), status="ok")
                if rain is not None:
                    row["rain"] = float(rain)
                a["profile"] = f.to_records(index=False)
            except ValueError as e:
                if str(e) not in (
                    "insufficient_dry_cells",
                    "insufficient_reference",
                    "insufficient_connected_background",
                ):
                    raise
                row["status"] = str(e)

            if mode == "cohort":
                save_checkpoint(out_dir, row, mode, **a)
            else:
                # Compact FAR checkpoint: drop huge 2D pair arrays, keep profile/dates/edges
                compact = {
                    k: a[k]
                    for k in ("dates", "edges", "profile")
                    if k in a
                }
                save_checkpoint(out_dir, row, mode, **compact)
            if fail_fast and row["status"] != "ok":
                raise ValueError(f"{site} {tag}: {row['status']}")
        except Exception:
            if fail_fast:
                raise
            import traceback
            traceback.print_exc()
        finally:
            shutil.rmtree(sub, ignore_errors=True)

    # Always clean /tmp once all windows finish for this site
    if all((out_dir / f"{site}_{tag}.npz").exists() for tag, _, _ in windows):
        shutil.rmtree(work, ignore_errors=True)


def run_batch(mode: str, part: str, hours: float, pilot_site: str = "") -> None:
    deadline = time.time() + hours * 3600.0
    sig = signature()
    plan_all = _load_plan()
    if mode == "pilot":
        if not pilot_site or pilot_site not in plan_all:
            raise ValueError(f"Invalid STAGE7_PILOT={pilot_site!r}")
        sites = [pilot_site]
        out_dir = COHORT_OUT
        archive = ROOT / f"dam_stage7_pilot_{pilot_site}.zip"
        eff_mode = "cohort"
        expected = [f"{pilot_site}_{lead}.npz" for lead in (365, 180, 30)]
    elif mode == "cohort":
        custom = [s.strip() for s in os.environ.get("STAGE7_SITES", "").split(",") if s.strip()]
        sites = [s for s in custom if s in plan_all] if custom else partition_list(list(plan_all.keys()), 8, part)
        out_dir = COHORT_OUT
        archive = ROOT / f"dam_stage7_cohort_part{part}.zip"
        eff_mode = "cohort"
        expected = [f"{s}_{lead}.npz" for s in sites for lead in (365, 180, 30)]
    elif mode == "far":
        far_sites = [s for s, cfg in plan_all.items() if cfg.get("far_windows")]
        sites = partition_list(far_sites, 4, part)
        out_dir = FAR_OUT
        archive = ROOT / f"dam_stage7_far_part{part}.zip"
        eff_mode = "far"
        expected = [
            f"{s}_far_{i + 1:02d}.npz"
            for s in sites
            for i in range(len(plan_all[s]["far_windows"]))
        ]
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    pending = restore_checkpoints(out_dir, expected, sig, eff_mode, Path("/kaggle/input"))
    todo_sites = [s for s in sites if any(k.startswith(f"{s}_") for k in pending)]
    print(
        f"Stage 7 [{mode}] part={part} sig={sig[:12]} | "
        f"sites={len(sites)} todo_sites={len(todo_sites)} pending_windows={len(pending)}",
        flush=True,
    )

    if mode == "pilot":
        run_worker("cohort", pilot_site, sig, fail_fast=True)
        package_archive(out_dir, archive)
        return

    def _launch(site: str) -> None:
        if time.time() >= deadline:
            return
        cmd = [sys.executable, "-u", str(SCRIPT), "--worker", eff_mode, site, sig]
        subprocess.run(cmd, check=False)

    with ThreadPoolExecutor(max_workers=2) as exe:
        list(exe.map(_launch, todo_sites))
    package_archive(out_dir, archive)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3, metavar=("MODE", "SITE", "SIG"))
    ap.add_argument("--preflight-one", nargs=3, metavar=("BLIND_ID", "MANIFEST", "OUT_JSON"))
    args = ap.parse_args()
    if args.preflight_one:
        from dam_stage7_sbas import preflight_site

        bid, man_p, out_p = args.preflight_one
        items = json.loads(Path(man_p).read_text())
        sp = next(it for it in items if str(it["blind_id"]) == bid)
        res = preflight_site(bid, sp, WORK_ROOT / "preflight")
        Path(out_p).write_text(json.dumps(res))
        return
    if args.worker:
        w_mode, w_site, w_sig = args.worker
        run_worker(w_mode, w_site, w_sig, fail_fast=False)
        return

    mode = os.environ.get("STAGE7_MODE", "preflight").strip().lower()
    part = os.environ.get("STAGE7_PART", "1").strip()
    pilot = os.environ.get("STAGE7_PILOT", "").strip()
    hours = float(os.environ.get("STAGE7_HOURS", "8.5"))
    if mode == "preflight":
        out_csv = ROOT / ("preflight_report.csv" if part == "all" else f"preflight_report_part{part}.csv")
        run_preflight_mode(PREFLIGHT_MANIFEST, out_csv, part_spec=part, n_parts=4, max_workers=2)
    elif mode in ("pilot", "cohort", "far"):
        run_batch(mode, part, hours, pilot_site=pilot)
    else:
        raise ValueError(f"Unknown STAGE7_MODE={mode!r}")


if __name__ == "__main__":
    main()
