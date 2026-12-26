"""Stage 10 — Pure 2D Area-Based Tailings Dam SBAS Pipeline (Kaggle orchestrator).

Reuses frozen Stage 6/7 SBAS core modules read-only (ZERO edits to frozen scripts).
For each blind site in aoi/transfer/stage10_tsf2d/plan.json.gz:
  - Downloads and geocodes ONE ~550-day Sentinel-1 burst Zarr stack covering
    [cutoff_365 - 179d, cutoff_7] (strictly causal: zero dates > cutoff_7).
  - Runs 4 strictly causal 180-day SBAS inversions (365, 180, 30, 7) on a 12 m grid,
    slicing epochs BEFORE psfunction, trend2d, pair formation, unwrapping, and inversion.
  - Uses dates[0]-only look geometry (via dam_stage7_sbas.run_causal_window_sbas).
  - Removes residual per-date planar ramp fitted strictly on the outer background ring
    (+500 m to +1,800 m outside roi_tsf, fallback to verified ref_lonlat anchor).
  - Fits pixel-wise linear velocity [mm/yr] and quadratic acceleration [mm/yr^2].
  - Saves compact atomic .npz checkpoints ({site}_{tag}.npz, allow_pickle=False).

Environment variables:
  STAGE10_MODE   : "preflight" or "cohort" (default: "preflight")
  STAGE10_PART   : "i/N", "i" (default N=5), or "all" (default: "1/5")
  STAGE10_HOURS  : soft runtime budget in hours (default: "8.5")
  STAGE10_SITES  : optional comma-separated blind_id override
  STAGE10_ORBIT  : "primary" (default) or "second"
  STAGE10_GRID_M : SBAS output grid spacing in meters (default: "12")
"""

from __future__ import annotations

import argparse
import gzip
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
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parent.parent
PLAN_PATH = REPO / "aoi" / "transfer" / "stage10_tsf2d" / "plan.json.gz"
ROOT = Path("/kaggle/working")
COHORT_OUT = ROOT / "stage10_2d"
WORK_ROOT = Path("/tmp/stage10_2d")
LEADS = ("365", "180", "30", "7")


def _load_plan() -> dict[str, dict[str, Any]]:
    return json.loads(gzip.decompress(PLAN_PATH.read_bytes()).decode("utf-8"))


def _get_orbit_plan(sp: dict[str, Any], orbit_sel: str = "primary") -> dict[str, Any] | None:
    if orbit_sel == "second":
        return sp.get("second_orbit")
    return sp


def signature() -> str:
    h = hashlib.sha256()
    for path in (
        PLAN_PATH,
        SCRIPT,
        SCRIPT.with_name("dam_stage7_sbas.py"),
        SCRIPT.with_name("run_sbas_2d.py"),
        SCRIPT.with_name("sbas_pairs.py"),
    ):
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()


def parse_part_spec(part_spec: str, default_n: int = 5) -> tuple[str, int, str]:
    """Parse '2/5', '2', or 'all' -> (label, n_parts, idx_str)."""
    s = str(part_spec).strip().lower()
    if s == "all":
        return "all", default_n, "all"
    if "/" in s:
        p_s, n_s = s.split("/", 1)
        p, n = int(p_s), int(n_s)
        if not (1 <= p <= n):
            raise ValueError(f"Invalid part spec: {part_spec!r}")
        return f"{p}of{n}", n, str(p)
    p = int(s)
    if not (1 <= p <= default_n):
        raise ValueError(f"Part must be in 1..{default_n}, got {part_spec!r}")
    return str(p), default_n, str(p)


def partition_list(items: list[str], n_parts: int, part_idx: str) -> list[str]:
    ordered = sorted(items)
    if part_idx == "all":
        return ordered
    p = int(part_idx)
    if not (1 <= p <= n_parts):
        raise ValueError(f"part must be in 1..{n_parts}, got {part_idx}")
    return ordered[p - 1 :: n_parts]


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to strict JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


def fit_quadratic_accel_2d(
    disp_mm: np.ndarray, dates_str: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pixel-wise OLS fit: disp(t) = a0 + a1*t + 0.5*a2*t^2.

    Time t is in years centered at the window mean so a1 is the window-mean linear
    velocity [mm/yr] and a2 is constant quadratic acceleration [mm/yr^2].
    Handles pixels with all-finite time series via a single BLAS matmul, and pixels
    with partial NaNs via masked least squares fallback (requiring >= 4 valid epochs).
    """
    arr = np.asarray(disp_mm, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (T, Y, X), got shape {arr.shape}")
    n_t, ny, nx = arr.shape
    if n_t != len(dates_str):
        raise ValueError(f"Epoch mismatch: {n_t} vs {len(dates_str)}")
    if n_t < 3:
        nan_out = np.full((ny, nx), np.nan, dtype=np.float32)
        return nan_out, nan_out.copy()

    t0 = np.datetime64(dates_str[0], "D")
    t_days = np.array([(np.datetime64(d, "D") - t0).astype(float) for d in dates_str], dtype=np.float64)
    if np.any(np.diff(t_days) <= 0):
        raise ValueError("Dates must be strictly increasing")
    t_yr = (t_days - t_days.mean()) / 365.25
    # Design matrix: [1, t, 0.5 * t^2]
    X = np.column_stack([np.ones(n_t), t_yr, 0.5 * (t_yr ** 2)])
    pinv_X = np.linalg.pinv(X)  # (3, T)

    flat = arr.reshape(n_t, ny * nx)
    fin_mask = np.isfinite(flat)
    n_fin = fin_mask.sum(axis=0)

    vel = np.full(ny * nx, np.nan, dtype=np.float64)
    acc = np.full(ny * nx, np.nan, dtype=np.float64)

    # Fast vectorized path for completely finite pixels
    full_idx = n_fin == n_t
    if np.any(full_idx):
        coef = pinv_X @ flat[:, full_idx]  # (3, N_full)
        vel[full_idx] = coef[1]
        acc[full_idx] = coef[2]

    # Exact fallback for partially finite pixels (requires >= 4 finite epochs for quadratic)
    part_idx = np.flatnonzero((n_fin < n_t) & (n_fin >= 4))
    for k in part_idx:
        ok = fin_mask[:, k]
        c, *_ = np.linalg.lstsq(X[ok], flat[ok, k], rcond=None)
        vel[k] = c[1]
        acc[k] = c[2]

    return vel.reshape(ny, nx).astype(np.float32), acc.reshape(ny, nx).astype(np.float32)


def compute_local_spatial_contrast_2d(
    field_2d: np.ndarray,
    coh_2d: np.ndarray,
    roi_mask: np.ndarray,
    x_utm: np.ndarray,
    y_utm: np.ndarray,
    patch_m: float = 48.0,
    inner_m: float = 160.0,
    outer_m: float = 320.0,
    coh_min: float = 0.45,
    min_patch_pixels: int = 12,
    min_annulus_pixels: int = 20,
) -> dict[str, Any]:
    """2D local spatial contrast: non-overlapping patch_m x patch_m patch vs [inner_m, outer_m] annulus.

    Returns the peak signed & absolute contrast (patch median minus surrounding annulus median)
    across all ROI patches with >= min_patch_pixels coherent finite pixels.
    A uniform constant or pure linear plane yields ~0 contrast; a localized hotspot stands out.
    """
    f = np.asarray(field_2d, dtype=np.float64)
    c = np.asarray(coh_2d, dtype=np.float64)
    rm = np.asarray(roi_mask, dtype=bool)
    xs = np.asarray(x_utm, dtype=np.float64)
    ys = np.asarray(y_utm, dtype=np.float64)

    valid = np.isfinite(f) & np.isfinite(c) & (c >= coh_min)
    roi_valid = valid & rm
    if not np.any(roi_valid):
        return {
            "d_local_abs_max": float("nan"),
            "d_local_pos_max": float("nan"),
            "d_local_neg_min": float("nan"),
            "n_patches": 0,
            "peak_x_utm": float("nan"),
            "peak_y_utm": float("nan"),
            "peak_patch_med": float("nan"),
            "peak_annulus_med": float("nan"),
        }

    xx, yy = np.meshgrid(xs, ys)
    x_min, x_max = float(xx[roi_valid].min()), float(xx[roi_valid].max())
    y_min, y_max = float(yy[roi_valid].min()), float(yy[roi_valid].max())
    half = patch_m / 2.0

    best_abs = -1.0
    best_signed = float("nan")
    pos_max = -np.inf
    neg_min = np.inf
    best_info = (float("nan"), float("nan"), float("nan"), float("nan"))
    n_patches = 0

    y_edges = np.arange(y_min, y_max + 1e-6, patch_m)
    x_edges = np.arange(x_min, x_max + 1e-6, patch_m)
    for y0 in y_edges:
        y_ctr = y0 + half
        iy = np.where(np.abs(ys - y_ctr) <= outer_m)[0]
        if len(iy) == 0:
            continue
        sub_y = ys[iy][:, None]
        for x0 in x_edges:
            x_ctr = x0 + half
            ix = np.where(np.abs(xs - x_ctr) <= outer_m)[0]
            if len(ix) == 0:
                continue
            sub_x = xs[ix][None, :]
            sub_f = f[np.ix_(iy, ix)]
            sub_v = valid[np.ix_(iy, ix)]
            sub_rm = rm[np.ix_(iy, ix)]

            in_patch = (
                (sub_x >= x0)
                & (sub_x < x0 + patch_m)
                & (sub_y >= y0)
                & (sub_y < y0 + patch_m)
                & sub_v
                & sub_rm
            )
            if int(in_patch.sum()) < min_patch_pixels:
                continue

            dist = np.hypot(sub_x - x_ctr, sub_y - y_ctr)
            in_ann = (dist >= inner_m) & (dist <= outer_m) & sub_v
            if int(in_ann.sum()) < min_annulus_pixels:
                continue

            p_med = float(np.median(sub_f[in_patch]))
            a_med = float(np.median(sub_f[in_ann]))
            diff = p_med - a_med
            n_patches += 1
            if diff > pos_max:
                pos_max = diff
            if diff < neg_min:
                neg_min = diff
            if abs(diff) > best_abs:
                best_abs = abs(diff)
                best_signed = diff
                sub_xx, sub_yy = np.broadcast_arrays(sub_x, sub_y)
                best_info = (float(np.mean(sub_xx[in_patch])), float(np.mean(sub_yy[in_patch])), p_med, a_med)

    if n_patches == 0:
        return {
            "d_local_abs_max": float("nan"),
            "d_local_pos_max": float("nan"),
            "d_local_neg_min": float("nan"),
            "n_patches": 0,
            "peak_x_utm": float("nan"),
            "peak_y_utm": float("nan"),
            "peak_patch_med": float("nan"),
            "peak_annulus_med": float("nan"),
        }

    return {
        "d_local_abs_max": float(best_abs),
        "d_local_pos_max": float(pos_max),
        "d_local_neg_min": float(neg_min),
        "d_local_signed_at_peak": float(best_signed),
        "n_patches": int(n_patches),
        "peak_x_utm": best_info[0],
        "peak_y_utm": best_info[1],
        "peak_patch_med": best_info[2],
        "peak_annulus_med": best_info[3],
    }


def _rasterize_polygon_mask(
    geom_utm: Any, x_utm: np.ndarray, y_utm: np.ndarray
) -> np.ndarray:
    """Boolean mask (H, W) of pixel centers inside shapely polygon/multipolygon."""
    from shapely import contains_xy

    xx, yy = np.meshgrid(x_utm, y_utm)
    return contains_xy(geom_utm, xx, yy)


def _detrend_and_reanchor_ring(
    disp_mm: np.ndarray,
    mean_coh: np.ndarray,
    connected: np.ndarray,
    x_utm: np.ndarray,
    y_utm: np.ndarray,
    dates_str: list[str],
    roi_mask: np.ndarray,
    ring_mask: np.ndarray,
    ref_point_utm: tuple[float, float],
    ref_radius_m: float,
    coh_min: float = 0.45,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove per-date robust 2D plane using outer background ring, then re-anchor."""
    xx, yy = np.meshgrid(x_utm, y_utm)
    valid_bg = np.isfinite(mean_coh) & (mean_coh >= coh_min) & connected.astype(bool) & (~roi_mask)

    bg_ring = valid_bg & ring_mask
    if int(bg_ring.sum()) >= 150:
        ramp_mask = bg_ring
        ramp_mode = "ref_ring"
    elif int(valid_bg.sum()) >= 200:
        ramp_mask = valid_bg
        ramp_mode = "outside_roi"
    else:
        ramp_mask = np.zeros_like(valid_bg)
        ramp_mode = "skipped"

    out = disp_mm.astype(np.float64, copy=True)
    ramp_n = int(ramp_mask.sum())
    if ramp_n >= 150:
        iy_bg, ix_bg = np.where(ramp_mask)
        step = max(1, len(iy_bg) // 25_000)
        iy_s, ix_s = iy_bg[::step], ix_bg[::step]
        x_c = float(np.mean(x_utm))
        y_c = float(np.mean(y_utm))
        xn = (xx - x_c) / 1000.0
        yn = (yy - y_c) / 1000.0
        G = np.column_stack([np.ones(len(iy_s)), xn[iy_s, ix_s], yn[iy_s, ix_s]])
        for t in range(out.shape[0]):
            z = out[t, iy_s, ix_s]
            ok = np.isfinite(z)
            if int(ok.sum()) < 100:
                continue
            coef, *_ = np.linalg.lstsq(G[ok], z[ok], rcond=None)
            res = z[ok] - G[ok] @ coef
            med_res = float(np.median(res))
            mad = float(np.median(np.abs(res - med_res))) * 1.4826
            if mad > 1e-3:
                inliers = np.abs(res - med_res) <= 3.0 * mad
                if int(inliers.sum()) >= 80:
                    coef, *_ = np.linalg.lstsq(G[ok][inliers], z[ok][inliers], rcond=None)
            plane = coef[0] + coef[1] * xn + coef[2] * yn
            out[t] -= plane

    # Anchor reference offset: prefer coherent outer ring; fallback to verified ref_lonlat circle
    rx, ry = ref_point_utm
    circ_mask = ((xx - rx) ** 2 + (yy - ry) ** 2) <= (max(ref_radius_m, 120.0) ** 2)
    circ_good = circ_mask & np.isfinite(mean_coh) & (mean_coh >= coh_min) & connected.astype(bool)
    if int(bg_ring.sum()) >= 50:
        ref_mask = bg_ring
        ref_mode = "ref_ring"
    elif int(circ_good.sum()) >= 10:
        ref_mask = circ_good
        ref_mode = "ref_lonlat_anchor"
    else:
        ref_mask = circ_mask & np.isfinite(mean_coh) & connected.astype(bool)
        ref_mode = "ref_lonlat_any_coh"

    n_ref = int(ref_mask.sum())
    ref_offset_mmyr = float("nan")
    if n_ref >= 1:
        ref_ts = np.nanmedian(out[:, ref_mask], axis=1)
        out -= ref_ts[:, None, None]
        # Store velocity of the reference series before subtraction (rate in mm/yr)
        t0 = np.datetime64(dates_str[0], "D")
        t_yr = np.array([(np.datetime64(d, "D") - t0).astype(float) / 365.25 for d in dates_str])
        tc = t_yr - t_yr.mean()
        fin = np.isfinite(ref_ts)
        if int(fin.sum()) >= 2 and float(np.sum(tc[fin] ** 2)) > 0:
            ref_offset_mmyr = float(np.sum(tc[fin] * (ref_ts[fin] - ref_ts[fin].mean())) / np.sum(tc[fin] ** 2))

    return out.astype(np.float32), {
        "ramp_mode": ramp_mode,
        "ramp_n_pixels": ramp_n,
        "ref_mode": ref_mode,
        "n_ref_pixels": n_ref,
        "ref_offset_mmyr": ref_offset_mmyr,
    }


def valid_checkpoint(data: bytes, sig: str, expected_name: str) -> bool:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            meta = json.loads(str(a["meta"]))
            if meta.get("signature") != sig:
                return False
            want = f"{meta['site']}_{meta['tag']}.npz"
            if expected_name != want:
                return False
            status = meta.get("status")
            if status == "catalog_gap":
                return True
            if status != "ok":
                return False
            dates = a["dates"]
            max_date = max(str(d)[:10] for d in dates) if len(dates) else ""
            if len(dates) < 4 or max_date > str(meta["cutoff"])[:10]:
                return False
            v = a["vel_2d"]
            acc = a["accel_2d"]
            coh = a["coh_2d"]
            xs = a["x_utm"]
            ys = a["y_utm"]
            return (
                v.shape == acc.shape == coh.shape == (len(ys), len(xs))
                and v.ndim == 2
                and v.size > 0
            )
    except (KeyError, ValueError, EOFError, BadZipFile, OSError):
        return False


def save_checkpoint(out_dir: Path, meta: dict[str, Any], **arrays: Any) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{meta['site']}_{meta['tag']}.npz"
    tmp = p.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(sanitize_json(meta), allow_nan=False),
            **arrays,
        )
    raw = tmp.read_bytes()
    if not valid_checkpoint(raw, meta["signature"], p.name):
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Checkpoint validation failed for {p.name}")
    tmp.replace(p)
    print(
        f"[stage10_2d] {meta['site']} {meta['tag']} -> {meta['status']} "
        f"(n={meta.get('n_dates')}, coh_med={meta.get('coh_med_roi')}, {meta.get('elapsed_s')}s)",
        flush=True,
    )


def restore_checkpoints(
    out_dir: Path, keys: list[str], sig: str, inputs: Path
) -> set[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = set(keys)
    for f in [*out_dir.glob("*.npz"), *inputs.rglob("*.npz")]:
        if f.name in pending and valid_checkpoint(f.read_bytes(), sig, f.name):
            if f.parent != out_dir:
                shutil.copyfile(f, out_dir / f.name)
            pending.remove(f.name)
    for archive in [*ROOT.glob("dam_stage10_2d*.zip"), *inputs.rglob("dam_stage10_2d*.zip")]:
        if not archive.is_file() or not pending:
            continue
        try:
            with ZipFile(archive) as z:
                for name in z.namelist():
                    k = Path(name).name
                    if k in pending:
                        raw = z.read(name)
                        if valid_checkpoint(raw, sig, k):
                            (out_dir / k).write_bytes(raw)
                            pending.remove(k)
        except BadZipFile:
            print(f"Skipping invalid archive: {archive}", flush=True)
    return pending


def package_cohort_archive(out_dir: Path, archive_path: Path, sig: str, sites: list[str]) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    tmp = archive_path.with_suffix(".zip.part")
    with ZipFile(tmp, "w") as z:
        for f in sorted(out_dir.glob("*.npz")):
            z.write(f, arcname=f.name)
            with np.load(f, allow_pickle=False) as a:
                manifest_rows.append(json.loads(str(a["meta"])))
        manifest = {
            "signature": sig,
            "sites_assigned": sites,
            "n_checkpoints": len(manifest_rows),
            "rows": manifest_rows,
        }
        manifest_bytes = json.dumps(sanitize_json(manifest), indent=2, allow_nan=False).encode("utf-8")
        (out_dir / "manifest.json").write_bytes(manifest_bytes)
        z.writestr("manifest.json", manifest_bytes)
    tmp.replace(archive_path)
    print(f"Packaged {archive_path} ({archive_path.stat().st_size / 1e6:.2f} MB, {len(manifest_rows)} npz)", flush=True)


def preflight_one_site(
    site: str, sp: dict[str, Any], work_root: Path, orbit_sel: str = "primary"
) -> dict[str, Any]:
    """Run 1-scene build_zarr_stack per site and verify Transform done + 0 overlap errors."""
    import xarray as xr
    from run_s1_burst_insar import build_zarr_stack

    op = _get_orbit_plan(sp, orbit_sel)
    if op is None:
        return {
            "blind_id": site,
            "orbit_sel": orbit_sel,
            "ok": False,
            "n_bursts": 0,
            "finite_frac": 0.0,
            "runtime_s": 0.0,
            "error": "NoSecondOrbit",
        }

    bids = list(op["bids"])
    first_date = op["dates"][0]
    burst_files = {bid: [op["burst_files"][bid][first_date]] for bid in bids}
    epsg = int(sp["epsg"])
    crop = list(sp["crop"])

    work = work_root / site
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    zarr_dir = work / "one_scene.zarr"
    t0 = time.perf_counter()
    try:
        build_zarr_stack(
            burst_files,
            [first_date],
            first_date,
            crop,
            epsg,
            (12.0, 4.0),
            work / "raw",
            zarr_dir,
            download_jobs=1,
            keep_raw=False,
        )
        burst_fracs: dict[str, float] = {}
        for bid in bids:
            bdir = zarr_dir / bid
            if not bdir.exists():
                raise FileNotFoundError(f"Missing burst zarr dir: {bdir}")
            with xr.open_zarr(str(bdir)) as ds:
                var_name = next((c for c in ("data", "slc", "amp", "phase") if c in ds.data_vars), None)
                if var_name is None:
                    var_name = next((vn for vn, da in ds.data_vars.items() if da.ndim >= 2), None)
                if var_name is None:
                    raise KeyError(f"No 2D var in {list(ds.data_vars)}")
                da = ds[var_name]
                if "date" in da.dims:
                    da = da.isel(date=0)
                arr = da.values
                fin = np.isfinite(arr)
                if np.iscomplexobj(arr):
                    fin &= np.abs(arr) > 0
                else:
                    fin &= arr != 0
                burst_fracs[bid] = round(float(fin.mean()), 4)
        min_frac = min(burst_fracs.values()) if burst_fracs else 0.0
        return {
            "blind_id": site,
            "orbit_sel": orbit_sel,
            "orbit": op["orbit"],
            "path": int(op["path"]),
            "bids": bids,
            "n_bursts": len(bids),
            "first_date": first_date,
            "ok": bool(min_frac >= 0.50),
            "finite_frac": float(min_frac),
            "burst_fracs": burst_fracs,
            "runtime_s": round(time.perf_counter() - t0, 1),
            "error": "",
        }
    except Exception as e:
        return {
            "blind_id": site,
            "orbit_sel": orbit_sel,
            "orbit": op.get("orbit"),
            "path": op.get("path"),
            "bids": bids,
            "n_bursts": len(bids),
            "first_date": first_date,
            "ok": False,
            "finite_frac": 0.0,
            "burst_fracs": {},
            "runtime_s": round(time.perf_counter() - t0, 1),
            "error": f"{type(e).__name__}: {str(e)[:300]}",
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_preflight_mode(part_spec: str, orbit_sel: str = "primary", max_workers: int = 2) -> None:
    label, n_parts, p_idx = parse_part_spec(part_spec, default_n=4)
    plan_all = _load_plan()
    custom = [s.strip() for s in os.environ.get("STAGE10_SITES", "").split(",") if s.strip()]
    all_ids = [s for s in custom if s in plan_all] if custom else sorted(plan_all.keys())
    if orbit_sel == "second":
        all_ids = [s for s in all_ids if plan_all[s].get("dual_orbit_ok")]
    picked = partition_list(all_ids, n_parts, p_idx)

    work_root = WORK_ROOT / "preflight"
    work_root.mkdir(parents=True, exist_ok=True)
    out_json = ROOT / f"stage10_2d_preflight_part{label}.json"
    archive = ROOT / f"stage10_2d_preflight_part{label}.zip"
    print(f"Stage 10 2D preflight part={part_spec} orbit={orbit_sel}: {len(picked)} sites -> {picked}", flush=True)

    def _job(bid: str) -> dict[str, Any]:
        res_file = work_root / f"{bid}.json"
        cmd = [sys.executable, "-u", str(SCRIPT), "--preflight-one", bid, orbit_sel, str(res_file)]
        proc = subprocess.run(cmd, check=False)
        if res_file.exists():
            res = json.loads(res_file.read_text())
            res_file.unlink(missing_ok=True)
            return res
        return {
            "blind_id": bid,
            "orbit_sel": orbit_sel,
            "ok": False,
            "finite_frac": 0.0,
            "runtime_s": 0.0,
            "error": f"SubprocessExit:{proc.returncode}",
        }

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for res in exe.map(_job, picked):
            results.append(res)
            payload = {
                "part": part_spec,
                "orbit_sel": orbit_sel,
                "n_total": len(picked),
                "n_done": len(results),
                "n_ok": sum(1 for r in results if r.get("ok")),
                "results": sorted(results, key=lambda r: r["blind_id"]),
            }
            out_json.write_text(json.dumps(sanitize_json(payload), indent=2, allow_nan=False))
            print(
                f"  preflight {res['blind_id']}: ok={res.get('ok')} "
                f"bursts={res.get('n_bursts')} fin={res.get('finite_frac')} "
                f"t={res.get('runtime_s')}s {res.get('error', '')[:80]}",
                flush=True,
            )

    with ZipFile(archive, "w") as z:
        z.write(out_json, arcname=out_json.name)
    print(f"Preflight complete: {sum(1 for r in results if r.get('ok'))}/{len(results)} OK -> {archive}", flush=True)


def run_worker(site: str, sig: str, orbit_sel: str = "primary", grid_m: int = 12) -> None:
    import pyproj
    import xarray as xr
    from shapely.geometry import Polygon, shape
    from shapely.ops import transform as shapely_transform

    from dam_stage7_sbas import run_causal_window_sbas
    from run_s1_burst_insar import build_zarr_stack
    from shardara_transfer import stack_dates

    plan_all = _load_plan()
    sp = plan_all[site]
    op = _get_orbit_plan(sp, orbit_sel)
    if op is None:
        print(f"[{site}] no {orbit_sel} orbit plan; skipping.", flush=True)
        return

    bids = list(op["bids"])
    orbit = str(op["orbit"])
    path_num = int(op["path"])
    dates = sorted(op["dates"])
    cutoff_7 = str(sp["cutoff_7"])
    if dates and dates[-1] > cutoff_7:
        raise ValueError(f"{site}: future leak in plan dates: {dates[-1]} > {cutoff_7}")

    epsg = int(sp["epsg"])
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    roi_utm = Polygon(sp["roi_tsf_utm"])
    ring_utm = shapely_transform(to_utm, shape(sp["ref_ring_ll"]))
    ref_x, ref_y = to_utm(float(sp["ref_lonlat"][0]), float(sp["ref_lonlat"][1]))
    ref_radius_m = float(sp.get("ref_radius_m") or 120.0)

    site_cfg = {
        "crop": list(sp["crop"]),
        "epsg": epsg,
        "ref_lonlat": list(sp["ref_lonlat"]),
        "ref_radius_m": max(ref_radius_m, 120.0),
        "orbits": {orbit: {"bursts": bids}},
    }

    todo: list[tuple[dict[str, Any], str, str, list[str]]] = []
    for tag in LEADS:
        if (COHORT_OUT / f"{site}_{tag}.npz").exists():
            continue
        w = sp["windows"][tag]
        start, stop = str(w["start"]), str(w["stop"])
        ds_dates = [d for d in dates if start <= d <= stop]
        meta = {
            "site": site,
            "tag": tag,
            "orbit": orbit,
            "orbit_sel": orbit_sel,
            "path": path_num,
            "bids": bids,
            "start": start,
            "cutoff": stop,
            "grid_m": int(grid_m),
            "signature": sig,
        }
        if (
            len(ds_dates) < 4
            or np.datetime64(ds_dates[-1]) - np.datetime64(ds_dates[0]) < np.timedelta64(30, "D")
            or np.datetime64(stop) - np.datetime64(ds_dates[-1]) > np.timedelta64(42, "D")
        ):
            save_checkpoint(COHORT_OUT, dict(meta, status="catalog_gap", n_dates=len(ds_dates)))
            continue
        todo.append((meta, start, stop, ds_dates))

    if not todo:
        return

    work = WORK_ROOT / sig[:12] / site
    work.mkdir(parents=True, exist_ok=True)
    stack_dir = work / "stack.zarr"
    try:
        if not stack_dir.exists():
            tmp_dir = work / "building.zarr"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            burst_files = {bid: [op["burst_files"][bid][d] for d in dates] for bid in bids}
            build_zarr_stack(
                burst_files,
                dates,
                dates[0],
                site_cfg["crop"],
                epsg,
                (12.0, 4.0),
                work / "raw",
                tmp_dir,
                download_jobs=3,
                keep_raw=False,
            )
            for bid in bids:
                np.testing.assert_array_equal(
                    stack_dates(tmp_dir, bid), np.array(dates, dtype="datetime64[D]")
                )
            tmp_dir.rename(stack_dir)
            shutil.rmtree(work / "raw", ignore_errors=True)

        for meta, start, stop, ds_dates in todo:
            tag = meta["tag"]
            sub = work / f"w_{tag}"
            t_w = time.perf_counter()
            try:
                nc_path = run_causal_window_sbas(
                    stack_dir,
                    site_cfg,
                    site,
                    orbit,
                    sub,
                    date_window=(start, stop),
                    source_hash=sig,
                    max_days=48,
                    max_bperp=180.0,
                    max_neighbors=4,
                    ifg_wavelength=24,
                    goldstein_wavelength=96,
                    downsample_m=int(grid_m),
                    pair_batch_size=8,
                    checkpoint_dir=sub / "pairs",
                    min_window_epochs=4,
                )
                with xr.open_dataset(nc_path) as ds:
                    disp_raw = np.asarray(ds["disp_los_mm"].values, dtype=np.float32)
                    coh_2d = np.asarray(ds["mean_coh"].values, dtype=np.float32)
                    connected = np.asarray(ds["connected"].values, dtype=np.uint8)
                    x_utm = np.asarray(ds["x"].values, dtype=np.float64)
                    y_utm = np.asarray(ds["y"].values, dtype=np.float64)
                    actual_dates = [str(d)[:10] for d in ds["date"].values]
                    n_pairs = int(ds.attrs.get("n_pairs", 0))

                if actual_dates[-1] > stop:
                    raise ValueError(f"{site} {tag}: future leak {actual_dates[-1]} > {stop}")
                np.testing.assert_array_equal(
                    np.array(actual_dates, dtype="datetime64[D]"),
                    np.array(ds_dates, dtype="datetime64[D]"),
                )

                roi_mask = _rasterize_polygon_mask(roi_utm, x_utm, y_utm)
                ring_mask = _rasterize_polygon_mask(ring_utm, x_utm, y_utm)

                disp_clean, ref_info = _detrend_and_reanchor_ring(
                    disp_raw,
                    coh_2d,
                    connected,
                    x_utm,
                    y_utm,
                    actual_dates,
                    roi_mask,
                    ring_mask,
                    (ref_x, ref_y),
                    ref_radius_m,
                    coh_min=0.45,
                )
                vel_2d, accel_2d = fit_quadratic_accel_2d(disp_clean, actual_dates)

                roi_coh = coh_2d[roi_mask]
                roi_fin = np.isfinite(roi_coh)
                coh_med_roi = float(np.median(roi_coh[roi_fin])) if np.any(roi_fin) else float("nan")
                frac_045_roi = float((roi_coh[roi_fin] >= 0.45).mean()) if np.any(roi_fin) else 0.0

                meta_done = dict(
                    meta,
                    status="ok",
                    max_date=actual_dates[-1],
                    n_dates=len(actual_dates),
                    n_pairs=n_pairs,
                    coh_med_roi=round(coh_med_roi, 4) if np.isfinite(coh_med_roi) else None,
                    frac_coh_ge_045_roi=round(frac_045_roi, 4),
                    n_roi_pixels=int(roi_mask.sum()),
                    elapsed_s=round(time.perf_counter() - t_w, 1),
                    **ref_info,
                )
                save_checkpoint(
                    COHORT_OUT,
                    meta_done,
                    vel_2d=vel_2d,
                    accel_2d=accel_2d,
                    coh_2d=coh_2d,
                    x_utm=x_utm,
                    y_utm=y_utm,
                    dates=np.array(actual_dates, dtype="U10"),
                )
            except Exception:
                import traceback
                traceback.print_exc()
            finally:
                shutil.rmtree(sub, ignore_errors=True)
    finally:
        # Clean /tmp immediately after all 4 windows finish (or fail)
        shutil.rmtree(work, ignore_errors=True)


def run_cohort_mode(part_spec: str, hours: float, orbit_sel: str = "primary", grid_m: int = 12) -> None:
    deadline = time.time() + hours * 3600.0
    label, n_parts, p_idx = parse_part_spec(part_spec, default_n=5)
    sig = signature()
    plan_all = _load_plan()
    custom = [s.strip() for s in os.environ.get("STAGE10_SITES", "").split(",") if s.strip()]
    all_ids = [s for s in custom if s in plan_all] if custom else sorted(plan_all.keys())
    if orbit_sel == "second":
        all_ids = [s for s in all_ids if plan_all[s].get("dual_orbit_ok")]
    sites = all_ids if custom else partition_list(all_ids, n_parts, p_idx)

    expected = [f"{s}_{lead}.npz" for s in sites for lead in LEADS]
    pending = restore_checkpoints(COHORT_OUT, expected, sig, Path("/kaggle/input"))
    todo_sites = [s for s in sites if any(k.startswith(f"{s}_") for k in pending)]
    print(
        f"Stage 10 2D [cohort] part={part_spec} orbit={orbit_sel} grid={grid_m}m sig={sig[:12]} | "
        f"sites={len(sites)} todo_sites={len(todo_sites)} pending={len(pending)}",
        flush=True,
    )

    def _launch(site: str) -> None:
        if time.time() >= deadline:
            return
        cmd = [sys.executable, "-u", str(SCRIPT), "--worker", site, sig, orbit_sel, str(grid_m)]
        subprocess.run(cmd, check=False)

    with ThreadPoolExecutor(max_workers=2) as exe:
        list(exe.map(_launch, todo_sites))

    archive = ROOT / f"dam_stage10_2d_part{label}.zip"
    package_cohort_archive(COHORT_OUT, archive, sig, sites)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4, metavar=("SITE", "SIG", "ORBIT_SEL", "GRID_M"))
    ap.add_argument("--preflight-one", nargs=3, metavar=("BLIND_ID", "ORBIT_SEL", "OUT_JSON"))
    args = ap.parse_args()

    if args.preflight_one:
        bid, orbit_sel, out_p = args.preflight_one
        plan_all = _load_plan()
        res = preflight_one_site(bid, plan_all[bid], WORK_ROOT / "preflight", orbit_sel=orbit_sel)
        Path(out_p).write_text(json.dumps(sanitize_json(res), allow_nan=False))
        return

    if args.worker:
        site, sig, orbit_sel, grid_m = args.worker
        run_worker(site, sig, orbit_sel=orbit_sel, grid_m=int(grid_m))
        return

    mode = os.environ.get("STAGE10_MODE", "preflight").strip().lower()
    part = os.environ.get("STAGE10_PART", "1/5").strip()
    hours = float(os.environ.get("STAGE10_HOURS", "8.5"))
    orbit_sel = os.environ.get("STAGE10_ORBIT", "primary").strip().lower()
    grid_m = int(os.environ.get("STAGE10_GRID_M", "12"))

    if mode == "preflight":
        run_preflight_mode(part, orbit_sel=orbit_sel, max_workers=2)
    elif mode == "cohort":
        run_cohort_mode(part, hours, orbit_sel=orbit_sel, grid_m=grid_m)
    else:
        raise ValueError(f"Unknown STAGE10_MODE={mode!r}")


if __name__ == "__main__":
    main()
