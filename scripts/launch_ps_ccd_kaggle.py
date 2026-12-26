"""Launch 3 parallel Kaggle CPU workers for Stage 13: High-Res PS-InSAR + 12d CCD.

Target dams: edenville_2020, toddbrook_2019, swar_chaung_2018.
Never writes .ipynb files into the git repository. Credentials come strictly from
private Kaggle dataset diasknspv/earthdata-creds and are never printed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import pyproj

WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
MANIFEST_PATH = WORK_ROOT / "water_dams_forensic" / "phase2" / "phase2_manifest.json"
STAGING_ROOT = Path(os.environ.get("CRESTGUARD_KAGGLE_STAGING", str(WORK_ROOT / "kaggle_jobs")))
COMMIT_SHA = "caef71451e9c00f72eb502d0cf654e8b619e241c"

SLUG_MAP = {
    "edenville_2020": "water-psccd-edenville",
    "toddbrook_2019": "water-psccd-toddbrook",
    "swar_chaung_2018": "water-psccd-swarchaung",
}

WORKER_SCRIPT_TEMPLATE = r'''"""Self-contained Kaggle subprocess worker for Stage 13 PS-InSAR + 12d CCD."""

from __future__ import annotations

import datetime as dt
import gc
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyproj
import xarray as xr

REPO = Path("/tmp/crestguard")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from run_s1_burst_insar import _merge_batch_to_da, _reference_offset, build_zarr_stack


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _crop_ds_utm(ds: xr.Dataset, save_crop_utm: list[float]) -> xr.Dataset:
    x0, y0, x1, y1 = save_crop_utm
    xs = ds["x"].values
    ys = ds["y"].values
    x_keep = (xs >= min(x0, x1)) & (xs <= max(x0, x1))
    y_keep = (ys >= min(y0, y1)) & (ys <= max(y0, y1))
    if not (x_keep.any() and y_keep.any()):
        return ds
    return ds.isel(x=np.where(x_keep)[0], y=np.where(y_keep)[0])


def _run_ps_and_ccd_for_orbit(
    zarr_dir: Path,
    site_id: str,
    orb: str,
    cfg: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    logging.getLogger("distributed").setLevel(logging.CRITICAL)
    from dask.distributed import Client
    from insardev import Stack

    epsg = int(cfg["epsg"])
    event_date = str(cfg["event_date"])
    ref_ll = list(cfg["ref_lonlat"])
    ref_radius_m = float(cfg["ref_radius_m"])
    save_crop_utm = list(cfg["save_crop_utm"])

    res_info: dict[str, Any] = {
        "ps_fullres": None,
        "ccd_8m": None,
    }

    client = Client(n_workers=2, threads_per_worker=2, memory_limit="10GB", silence_logs="CRITICAL")
    try:
        stack = Stack().load(str(zarr_dir)).chunk2d("8MB")
        burst_keys = sorted(stack.keys())
        multi_burst = len(burst_keys) > 1
        sample_ds = stack[burst_keys[0]]
        stack_dates = [str(d)[:10] for d in sample_ds["date"].values]
        assert stack_dates[-1] < event_date, f"Future leak: {stack_dates[-1]} >= {event_date}"
        print(
            f"  [PS+CCD {site_id} {orb}] Loaded {len(burst_keys)} burst(s): {burst_keys} "
            f"| {len(stack_dates)} dates ({stack_dates[0]}..{stack_dates[-1]})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 1) High-Resolution PS-InSAR (NO 96m Goldstein filter, NO unwrapping)
        # ------------------------------------------------------------------
        t_ps = time.perf_counter()
        if multi_burst:
            stack = stack.align(ref=0).chunk2d("8MB")

        print("  Computing PS stability index (psfunction)...", flush=True)
        psf = stack.psfunction().compute()
        psf_da = _merge_batch_to_da(psf, None, multi_burst)

        ps_thresh = 0.55
        n_ps = 0
        for cand in (1.5, 1.2, 1.0, 0.85, 0.70, 0.55):
            n_cand = int(np.sum(np.isfinite(psf_da.values) & (psf_da.values > cand)))
            if n_cand >= 5000:
                ps_thresh = cand
                n_ps = n_cand
                break
        if n_ps == 0:
            for cand in (1.5, 1.2, 1.0, 0.85, 0.70, 0.55):
                n_cand = int(np.sum(np.isfinite(psf_da.values) & (psf_da.values > cand)))
                if n_cand >= 200:
                    ps_thresh = cand
                    n_ps = n_cand
                    break

        ele_probe = _merge_batch_to_da(stack.transform()[["ele"]], "ele", multi_burst).values
        ele_std = float(np.nanstd(ele_probe)) if np.isfinite(ele_probe).any() else 0.0
        covars = ("northing", "easting", "ele") if ele_std >= 25.0 else ("northing", "easting")
        print(
            f"  Atmospheric detrending ({'+'.join(covars)}, ele_std={ele_std:.1f} m) "
            f"using PS > {ps_thresh} (n={n_ps:,} px)...",
            flush=True,
        )
        trend = stack.where(psf > ps_thresh).trend2d(*covars).compute()

        nan_dates_fixed = 0
        for bk in list(trend.keys()):
            tds = trend[bk]
            changed = False
            for vname in list(tds.data_vars):
                arr_v = tds[vname].values
                if np.issubdtype(arr_v.dtype, np.floating) and np.isnan(arr_v).any():
                    nan_dates_fixed += int(np.isnan(arr_v).sum())
                    tds = tds.assign({vname: tds[vname].fillna(0.0)})
                    changed = True
            if changed:
                trend[bk] = tds
        if nan_dates_fixed > 0:
            print(f"  Filled {nan_dates_fixed} unresolved trend2d NaN entries with 0.0.", flush=True)

        stack = stack.detrend(trend).chunk2d("8MB")

        print("  Running per-pixel complex phase fit1d (max_dh=25, max_dv=100, step_dh=8, step_dv=1)...", flush=True)
        model = stack.fit1d(0.0, max_dh=25.0, max_dv=100.0, step_dh=8.0, step_dv=1.0).compute()

        vel_raw_da = _merge_batch_to_da(
            model[["velocity"]].displacement_los(stack.transform()).multiply(1000.0), "velocity", multi_burst
        ).astype(np.float32)
        coh_da = _merge_batch_to_da(model[["coherence"]], "coherence", multi_burst).astype(np.float32)
        rmse_da = _merge_batch_to_da(model[["rmse"]], "rmse", multi_burst).astype(np.float32)
        dem_err_da = _merge_batch_to_da(
            model[["height"]].displacement_los(stack.transform()).multiply(-1.0), "height", multi_burst
        ).astype(np.float32)
        inc_deg_da = (_merge_batch_to_da(stack.incidence(), "incidence", multi_burst) * (180.0 / np.pi)).astype(np.float32)
        look_deg_da = _merge_batch_to_da(stack.look(), "look", multi_burst).astype(np.float32)
        psf_merged = psf_da.reindex_like(vel_raw_da, method="nearest").astype(np.float32)

        ref_offset, ref_npx = _reference_offset(
            vel_raw_da, coh_da, ref_ll, ref_radius_m, epsg=epsg, coh_min=0.50
        )
        vel_rel_da = (vel_raw_da - ref_offset).astype(np.float32)
        print(f"  PS ref anchor: offset={ref_offset:+.2f} mm/yr ({ref_npx} px)", flush=True)

        ps_ds = xr.Dataset(
            {
                "vel_los_mmyr": vel_rel_da,
                "coherence": coh_da,
                "rmse_rad": rmse_da,
                "ps_index": psf_merged,
                "dem_err_m": dem_err_da,
                "incidence_deg": inc_deg_da,
                "look_az_deg": look_deg_da,
            }
        )
        ps_ds = _crop_ds_utm(ps_ds, save_crop_utm).load()
        ps_ds.attrs.update(
            {
                "site": site_id,
                "orbit": orb,
                "epsg": epsg,
                "event_date": event_date,
                "n_dates": len(stack_dates),
                "date_start": stack_dates[0],
                "date_end": stack_dates[-1],
                "ref_offset_mmyr": float(ref_offset),
                "ref_pixels": int(ref_npx),
                "ps_thresh_trend2d": float(ps_thresh),
                "trend2d_covars": "+".join(covars),
                "trend2d_nan_filled": int(nan_dates_fixed),
                "bursts": ",".join(burst_keys),
            }
        )
        nc_out = out_dir / f"{site_id}_{orb}_ps_fullres.nc"
        enc = {k: {"zlib": True, "complevel": 4} for k in ps_ds.data_vars}
        ps_ds.to_netcdf(nc_out, encoding=enc)

        cvals = ps_ds["coherence"].values
        pvals = ps_ds["ps_index"].values
        res_info["ps_fullres"] = {
            "status": "ok",
            "nc_file": nc_out.name,
            "nc_mb": round(nc_out.stat().st_size / 1024**2, 2),
            "shape": [int(ps_ds.sizes["y"]), int(ps_ds.sizes["x"])],
            "n_dates": len(stack_dates),
            "date_start": stack_dates[0],
            "date_end": stack_dates[-1],
            "ref_offset_mmyr": round(float(ref_offset), 3),
            "ref_pixels": int(ref_npx),
            "ps_thresh_trend2d": float(ps_thresh),
            "trend2d_covars": "+".join(covars),
            "trend2d_nan_filled": int(nan_dates_fixed),
            "n_coh_ge_050": int(np.sum(np.isfinite(cvals) & (cvals >= 0.50))),
            "n_psi_ge_120": int(np.sum(np.isfinite(pvals) & (pvals >= 1.20))),
            "runtime_s": round(time.perf_counter() - t_ps, 1),
        }
        print(
            f"  Saved {nc_out.name} ({res_info['ps_fullres']['nc_mb']} MB, shape={res_info['ps_fullres']['shape']}, "
            f"coh>=0.50: {res_info['ps_fullres']['n_coh_ge_050']:,})",
            flush=True,
        )
        del model, ps_ds, vel_raw_da, vel_rel_da, coh_da, rmse_da, dem_err_da, inc_deg_da, look_deg_da, psf, psf_da, psf_merged
        gc.collect()

        # ------------------------------------------------------------------
        # 2) 12-day Sequential CCD (NO Goldstein filter) on 8 m grid
        # ------------------------------------------------------------------
        t_ccd = time.perf_counter()
        parsed_dates = [dt.date.fromisoformat(d) for d in stack_dates]
        seq_pairs: list[tuple[int, int]] = []
        ref_dates_list: list[str] = []
        rep_dates_list: list[str] = []
        dt_days_list: list[int] = []
        for i in range(len(stack_dates) - 1):
            delta = (parsed_dates[i + 1] - parsed_dates[i]).days
            if 0 < delta <= 24:
                assert stack_dates[i + 1] < event_date, f"CCD future leak: {stack_dates[i + 1]} >= {event_date}"
                seq_pairs.append((i, i + 1))
                ref_dates_list.append(stack_dates[i])
                rep_dates_list.append(stack_dates[i + 1])
                dt_days_list.append(int(delta))

        print(f"  [CCD {site_id} {orb}] {len(seq_pairs)} consecutive pairs (dt<=24d), batch=12...", flush=True)
        x0, y0, x1, y1 = save_crop_utm
        coh_chunks: list[np.ndarray] = []
        x_utm_out: np.ndarray | None = None
        y_utm_out: np.ndarray | None = None

        for b0 in range(0, len(seq_pairs), 12):
            batch = seq_pairs[b0 : b0 + 12]
            t_b = time.perf_counter()
            _, corr = stack.pairs(batch).interferogram(16).angle().downsample(8).compute()
            if multi_burst:
                corr = corr.dissolve().compute()
            coh_da_b = corr.to_dataset()["VV"].transpose("pair", "y", "x").compute()

            xs = coh_da_b["x"].values
            ys = coh_da_b["y"].values
            x_keep = (xs >= min(x0, x1)) & (xs <= max(x0, x1))
            y_keep = (ys >= min(y0, y1)) & (ys <= max(y0, y1))
            coh_crop = coh_da_b.isel(x=np.where(x_keep)[0], y=np.where(y_keep)[0])
            if x_utm_out is None:
                x_utm_out = np.asarray(coh_crop["x"].values, dtype=np.float64)
                y_utm_out = np.asarray(coh_crop["y"].values, dtype=np.float64)
            coh_chunks.append(np.asarray(coh_crop.values, dtype=np.float32))
            print(
                f"    Batch {b0 // 12 + 1}/{(len(seq_pairs) + 11) // 12}: {len(batch)} pairs "
                f"done in {time.perf_counter() - t_b:.1f}s (crop {coh_chunks[-1].shape[1]}x{coh_chunks[-1].shape[2]})",
                flush=True,
            )
            del corr, coh_da_b, coh_crop
            gc.collect()

        coh_seq = np.concatenate(coh_chunks, axis=0).astype(np.float32)
        del coh_chunks
        assert coh_seq.shape[0] == len(seq_pairs), "CCD pair count mismatch"

        npz_out = out_dir / f"{site_id}_{orb}_ccd_8m.npz"
        np.savez_compressed(
            npz_out,
            coh_seq=coh_seq,
            ref_dates=np.array(ref_dates_list, dtype="U10"),
            rep_dates=np.array(rep_dates_list, dtype="U10"),
            dt_days=np.array(dt_days_list, dtype=np.int16),
            x_utm=x_utm_out,
            y_utm=y_utm_out,
        )
        res_info["ccd_8m"] = {
            "status": "ok",
            "npz_file": npz_out.name,
            "npz_mb": round(npz_out.stat().st_size / 1024**2, 2),
            "shape": list(coh_seq.shape),
            "n_pairs": len(seq_pairs),
            "first_ref_date": ref_dates_list[0] if ref_dates_list else None,
            "last_rep_date": rep_dates_list[-1] if rep_dates_list else None,
            "dt_days_min": int(min(dt_days_list)) if dt_days_list else None,
            "dt_days_max": int(max(dt_days_list)) if dt_days_list else None,
            "global_coh_med": round(float(np.nanmedian(coh_seq)), 4),
            "runtime_s": round(time.perf_counter() - t_ccd, 1),
        }
        print(
            f"  Saved {npz_out.name} ({res_info['ccd_8m']['npz_mb']} MB, shape={res_info['ccd_8m']['shape']}, "
            f"global_coh_med={res_info['ccd_8m']['global_coh_med']})",
            flush=True,
        )
        del coh_seq, stack
        gc.collect()
    finally:
        try:
            client.close()
        except Exception:
            pass

    return res_info


def main() -> None:
    cfg = json.loads(Path("/tmp/ps_ccd_cfg.json").read_text())
    site_id = cfg["id"]
    epsg = int(cfg["epsg"])
    build_crop_ll = list(cfg["build_crop_ll"])

    out_dir = Path("/kaggle/working/out")
    work_root = Path(f"/tmp/work_{site_id}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "site": site_id,
        "name": cfg["name"],
        "event_date": cfg["event_date"],
        "commit_sha": cfg["commit_sha"],
        "epsg": epsg,
        "build_crop_ll": build_crop_ll,
        "save_crop_utm": list(cfg["save_crop_utm"]),
        "orbits": {},
        "t_start_unix": time.time(),
    }

    for orb in ("ASC", "DESC"):
        if orb not in cfg["orbits"]:
            continue
        op = cfg["orbits"][orb]
        bid = op["bid"]
        dates = list(op["dates"])
        file_ids = list(op["file_ids"])
        assert dates[-1] < cfg["event_date"], f"Future leak: {dates[-1]} >= {cfg['event_date']}"

        orb_work = work_root / orb
        raw_dir = orb_work / "raw"
        zarr_dir = orb_work / "stack.zarr"
        orb_summary: dict[str, Any] = {
            "bid": bid,
            "path": op["path"],
            "n_dates_planned": len(dates),
            "first_date": dates[0],
            "last_date": dates[-1],
        }

        t_orb = time.perf_counter()
        try:
            print(f"\n=== [{site_id} {orb}] Building tight Zarr stack ({bid}, {len(dates)} dates) ===", flush=True)
            build_zarr_stack(
                {bid: file_ids},
                dates,
                dates[0],
                build_crop_ll,
                epsg,
                (12.0, 4.0),
                raw_dir,
                zarr_dir,
                download_jobs=2,
                keep_raw=False,
            )
            shutil.rmtree(raw_dir, ignore_errors=True)

            res_info = _run_ps_and_ccd_for_orbit(zarr_dir, site_id, orb, cfg, out_dir)
            orb_summary.update(res_info)
        except Exception as e:
            traceback.print_exc()
            orb_summary["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        finally:
            orb_summary["total_runtime_s"] = round(time.perf_counter() - t_orb, 1)
            shutil.rmtree(zarr_dir, ignore_errors=True)
            shutil.rmtree(orb_work, ignore_errors=True)
            gc.collect()

        summary["orbits"][orb] = orb_summary

    summary["t_end_unix"] = time.time()
    summary["total_runtime_s"] = round(summary["t_end_unix"] - summary["t_start_unix"], 1)
    summary_path = out_dir / f"{site_id}_ps_ccd_summary.json"
    summary_path.write_text(json.dumps(_sanitize_json(summary), indent=2, allow_nan=False))

    zip_path = Path(f"/kaggle/working/{site_id}_ps_ccd.zip")
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(out_dir)))
    print(f"\nDONE: {zip_path} ({zip_path.stat().st_size / 1024**2:.2f} MB) in {summary['total_runtime_s']}s", flush=True)
    shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
'''


def _compute_tight_crops(site_cfg: dict) -> tuple[list[float], list[float]]:
    epsg = int(site_cfg["epsg"])
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_ll = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    pts = list(site_cfg["crest_lonlat"]) + [site_cfg["ref_lonlat"]]
    xs, ys = zip(*[to_utm.transform(float(lo), float(la)) for lo, la in pts])
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, so = to_ll.transform(x0 - 2200.0, y0 - 2200.0)
    e, no = to_ll.transform(x1 + 2200.0, y1 + 2200.0)
    build_crop_ll = [round(v, 5) for v in (w, so, e, no)]
    save_crop_utm = [round(v, 1) for v in (x0 - 1200.0, y0 - 1200.0, x1 + 1200.0, y1 + 1200.0)]
    return build_crop_ll, save_crop_utm


def build_and_push(site_id: str, site_cfg: dict, commit_sha: str, dry_run: bool = False) -> None:
    slug = SLUG_MAP[site_id]
    job_dir = STAGING_ROOT / slug
    job_dir.mkdir(parents=True, exist_ok=True)

    build_crop_ll, save_crop_utm = _compute_tight_crops(site_cfg)
    payload_cfg = dict(
        site_cfg,
        commit_sha=commit_sha,
        build_crop_ll=build_crop_ll,
        save_crop_utm=save_crop_utm,
    )
    cfg_json_str = json.dumps(payload_cfg)

    cell_code = (
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "\n"
        f"COMMIT_SHA = {commit_sha!r}\n"
        f"CFG_JSON = {cfg_json_str!r}\n"
        f"WORKER_SCRIPT = {WORKER_SCRIPT_TEMPLATE!r}\n"
        "\n"
        "cred_files = sorted(Path('/kaggle/input').rglob('earthdata.json'))\n"
        "if not cred_files:\n"
        "    raise FileNotFoundError('earthdata.json not found in /kaggle/input')\n"
        "creds = json.loads(cred_files[0].read_text())\n"
        "os.environ['EARTHDATA_USER'] = creds['user']\n"
        "os.environ['EARTHDATA_PASS'] = creds['pass']\n"
        "os.environ.setdefault('JOBLIB_TEMP_FOLDER', '/tmp')\n"
        "\n"
        "repo = Path('/tmp/crestguard')\n"
        "if not repo.exists():\n"
        "    subprocess.run(['git', 'clone', '-q', 'https://github.com/knspvd98/crestguard.git', str(repo)], check=True)\n"
        "subprocess.run(['git', '-C', str(repo), 'fetch', '-q', 'origin'], check=True)\n"
        "subprocess.run(['git', '-C', str(repo), 'checkout', '-q', COMMIT_SHA], check=True)\n"
        "\n"
        "subprocess.run([\n"
        "    sys.executable, '-m', 'pip', 'install', '-q', '--progress-bar', 'off',\n"
        "    'insardev', 'insardev-pygmtsar', 'insardev-toolkit', 'rioxarray', 'netCDF4',\n"
        "    'shapely', 'pyproj', 'rasterio'\n"
        "], check=True)\n"
        "\n"
        "Path('/tmp/ps_ccd_cfg.json').write_text(CFG_JSON)\n"
        "Path('/tmp/run_ps_ccd_worker.py').write_text(WORKER_SCRIPT)\n"
        "\n"
        "env = os.environ.copy()\n"
        "env['PYTHONPATH'] = f\"{repo / 'scripts'}:{repo / 'src'}\"\n"
        "subprocess.run([sys.executable, '-u', '/tmp/run_ps_ccd_worker.py'], env=env, check=True)\n"
    )

    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"id": f"{slug}-run"},
                "outputs": [],
                "source": cell_code.splitlines(keepends=True),
            }
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    meta = {
        "id": f"diasknspv/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": ["diasknspv/earthdata-creds"],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }
    (job_dir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=2))
    (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))

    if dry_run:
        print(f"[DRY RUN] {site_id} -> diasknspv/{slug} | build={build_crop_ll} | save={save_crop_utm}")
        return
    print(f"Pushing diasknspv/{slug} for {site_id} (sha={commit_sha[:7]})...", flush=True)
    subprocess.run(
        ["/Library/Frameworks/Python.framework/Versions/3.12/bin/kaggle", "kernels", "push", "-p", str(job_dir)],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="", help="Comma-separated subset (default: all 3)")
    ap.add_argument("--stagger-s", type=int, default=15)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text())
    sites = (
        [s.strip() for s in args.sites.split(",") if s.strip()]
        if args.sites
        else list(SLUG_MAP.keys())
    )
    for idx, s in enumerate(sites):
        build_and_push(s, manifest["sites"][s], COMMIT_SHA, dry_run=args.dry_run)
        if not args.dry_run and idx < len(sites) - 1:
            time.sleep(args.stagger_s)


if __name__ == "__main__":
    main()
