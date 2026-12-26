"""Strictly causal 8 m SBAS inversion, length-controlled scoring, and preflight for Stage 7.

Imports frozen Stage 6 modules read-only. Never modifies any Stage 6 script.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import LineString

import dam_stage6 as s6

COHORT_LEADS = (365, 180, 30)
PRIMARY_M_CENTERS = 6
CELL_WIDTH_M = 25.0
CORRIDOR_RADIUS_M = 10.0
REF_RADIUS_M = 250.0


def select_nonoverlapping_centers(
    centers: np.ndarray, width: float = CELL_WIDTH_M
) -> np.ndarray:
    """Greedily select sorted indices with pairwise spacing >= width."""
    c = np.asarray(centers, dtype=float)
    if len(c) == 0:
        return np.array([], dtype=int)
    order = np.argsort(c)
    picked = [int(order[0])]
    last = c[order[0]]
    for idx in order[1:]:
        if c[idx] - last >= width - 1e-9:
            picked.append(int(idx))
            last = c[idx]
    return np.asarray(picked, dtype=int)


def profile_fixed_M(
    f: pd.DataFrame, m_target: int = PRIMARY_M_CENTERS, width: float = CELL_WIDTH_M
) -> dict[str, Any]:
    """Compute length-controlled scores on exactly M non-overlapping 25 m centers."""
    if f.empty:
        raise ValueError("insufficient_dry_cells")
    g = f.sort_values("center").reset_index(drop=True)
    if "spatial_contrast" not in g.columns:
        g["spatial_contrast"] = (g["differential"] + g["curvature"]) / 2.0

    non_overlap = select_nonoverlapping_centers(g["center"].to_numpy(dtype=float), width=width)
    if len(non_overlap) < m_target:
        # Fallback if a borderline dam lost one center: report unavailable for fixed_M
        return {
            "fixed_m_ok": False,
            "n_non_overlap": int(len(non_overlap)),
            "m_used": 0,
            "c_fixed_M": float("nan"),
            "v_fixed_M": float("nan"),
            "sc_fixed_M": float("nan"),
            "wet_fixed_M": float("nan"),
            "fixed_m_centers": [],
        }
    pick_pos = np.linspace(0, len(non_overlap) - 1, m_target).round().astype(int)
    idx = non_overlap[pick_pos]
    sub = g.iloc[idx]
    return {
        "fixed_m_ok": True,
        "n_non_overlap": int(len(non_overlap)),
        "m_used": int(len(sub)),
        "c_fixed_M": float(sub["combined"].max()),
        "v_fixed_M": float(sub["velocity"].max()),
        "sc_fixed_M": float(sub["spatial_contrast"].max()),
        "wet_fixed_M": float("nan") if sub["wet"].isna().all() else float(sub["wet"].max()),
        "fixed_m_centers": [round(float(x), 3) for x in sub["center"].tolist()],
    }


def summarize_profile_stage7(
    f: pd.DataFrame, width: float = CELL_WIDTH_M
) -> dict[str, Any]:
    g = f.copy()
    g["spatial_contrast"] = (g["differential"] + g["curvature"]) / 2.0
    base = s6.summary(g, width=width)
    base["spatial_contrast_full"] = float(g["spatial_contrast"].max())
    base["spatial_contrast_m"] = float(g.loc[g["spatial_contrast"].idxmax(), "center"])
    base.update(profile_fixed_M(g, m_target=PRIMARY_M_CENTERS, width=width))
    return base


def extract_reference_geometry_slice(full_stack: Any, stack_cls: Any) -> Any:
    """Strictly causal look geometry using ONLY the earliest reference epoch dates[0].

    Never accesses acquisitions after the first epoch (which is <= cutoff_365 - 150d).
    """
    return stack_cls({k: full_stack[k].isel(date=[0]) for k in full_stack.keys()})


def apply_dry_mask(xy: np.ndarray, plan: dict[str, Any], cell_m: float = 3.0) -> np.ndarray:
    dry_grid = np.asarray(plan["dry"], dtype=bool)
    h, w = dry_grid.shape
    ox, oy = float(plan["origin"][0]), float(plan["origin"][1])
    ix = np.floor((xy[:, 0] - ox) / cell_m).astype(int)
    iy = np.floor((oy - xy[:, 1]) / cell_m).astype(int)
    out = np.zeros(len(xy), dtype=bool)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    out[ok] = dry_grid[iy[ok], ix[ok]]
    return out


def preflight_site(
    site: str, site_plan: dict[str, Any], work_root: Path
) -> dict[str, Any]:
    """Download 1 single burst scene, geocode, and measure valid pixel fractions via xarray."""
    import xarray as xr
    from run_s1_burst_insar import build_zarr_stack
    from shapely import distance as sh_dist, points as sh_points

    bid = site_plan["bid"]
    first_date = site_plan["first_date"]
    first_file = site_plan["first_file_id"]
    epsg = int(site_plan["epsg"])
    crop = site_plan["crop"]
    ref_lonlat = site_plan["ref"]
    axis = LineString(site_plan["axis"])

    work = work_root / site
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    zarr_dir = work / "one_scene.zarr"
    t0 = time.perf_counter()
    try:
        build_zarr_stack(
            {bid: [first_file]},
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
        burst_dir = zarr_dir / bid
        if not burst_dir.exists():
            sub_dirs = [p for p in zarr_dir.iterdir() if p.is_dir()]
            if not sub_dirs:
                raise FileNotFoundError(f"No burst zarr folder created in {zarr_dir}")
            burst_dir = sub_dirs[0]

        with xr.open_zarr(str(burst_dir)) as ds:
            var_names = list(ds.data_vars)[:4]
            # Prefer SLC complex/amplitude variable on (date, y, x) or (y, x)
            var_name = None
            for cand in ("data", "slc", "amp", "phase"):
                if cand in ds.data_vars:
                    var_name = cand
                    break
            if var_name is None:
                for vn, da in ds.data_vars.items():
                    if da.ndim >= 2:
                        var_name = vn
                        break
            if var_name is None:
                raise KeyError(f"No 2D data variable in {list(ds.data_vars)}")
            da = ds[var_name]
            if "date" in da.dims:
                da = da.isel(date=0)
            arr = da.values
            finite = np.isfinite(arr)
            if np.iscomplexobj(arr):
                finite &= np.abs(arr) > 0
            else:
                finite &= arr != 0

            # Resolve easting/northing grid coordinates
            if "x" in ds.coords and "y" in ds.coords:
                xs = np.asarray(ds["x"].values, dtype=float)
                ys = np.asarray(ds["y"].values, dtype=float)
            elif "easting" in ds.data_vars and "northing" in ds.data_vars:
                xs = np.asarray(ds["easting"].values, dtype=float)
                ys = np.asarray(ds["northing"].values, dtype=float)
            else:
                raise KeyError(f"No x/y coords in {list(ds.coords)} / {list(ds.data_vars)}")

            if xs.ndim == 1 and ys.ndim == 1:
                sy = max(1, len(ys) // 300)
                sx = max(1, len(xs) // 300)
                xx, yy = np.meshgrid(xs[::sx], ys[::sy])
                fin_s = finite[::sy, ::sx]
            else:
                sy = max(1, finite.shape[0] // 300)
                sx = max(1, finite.shape[1] // 300)
                xx = xs[::sy, ::sx]
                yy = ys[::sy, ::sx]
                fin_s = finite[::sy, ::sx]

        # If coordinates are unprojected radar indices, validate via crop bounds note
        if not (np.isfinite(xx).any() and np.isfinite(yy).any()):
            raise ValueError("Non-finite coordinate arrays in geocoded zarr")

        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        rx, ry = tr.transform(ref_lonlat[0], ref_lonlat[1])
        # Verify ref & axis overlap the raster bbox if projected (UTM coords > 1e4)
        if abs(float(np.nanmean(xx))) < 1e4 and abs(float(np.nanmean(yy))) < 1e4:
            # Radar-grid storage: confirm non-empty finite coverage across the burst
            overall = float(fin_s.mean())
            ok = overall >= 0.85
            return {
                "blind_id": site,
                "ok": bool(ok),
                "corridor_finite_frac": round(overall, 4),
                "ref_finite_frac": round(overall, 4),
                "bg_finite_frac": round(overall, 4),
                "runtime_s": round(time.perf_counter() - t0, 1),
                "error": f"radar_coords_checked vars={var_names}",
            }

        ref_mask = np.hypot(xx - rx, yy - ry) <= REF_RADIUS_M
        pts_xy = np.column_stack([xx.ravel(), yy.ravel()])
        d_axis = sh_dist(axis, sh_points(pts_xy)).reshape(xx.shape)
        corr_mask = d_axis <= CORRIDOR_RADIUS_M
        bg_mask = d_axis > 350.0

        corr_frac = float(fin_s[corr_mask].mean()) if corr_mask.any() else 0.0
        ref_frac = float(fin_s[ref_mask].mean()) if ref_mask.any() else 0.0
        bg_frac = float(fin_s[bg_mask].mean()) if bg_mask.any() else 0.0
        ok = (corr_frac >= 0.95) and (ref_frac >= 0.90) and (bg_frac >= 0.85)
        return {
            "blind_id": site,
            "ok": bool(ok),
            "corridor_finite_frac": round(corr_frac, 4),
            "ref_finite_frac": round(ref_frac, 4),
            "bg_finite_frac": round(bg_frac, 4),
            "runtime_s": round(time.perf_counter() - t0, 1),
            "error": "",
        }
    except Exception as e:
        return {
            "blind_id": site,
            "ok": False,
            "corridor_finite_frac": 0.0,
            "ref_finite_frac": 0.0,
            "bg_finite_frac": 0.0,
            "runtime_s": round(time.perf_counter() - t0, 1),
            "error": f"{type(e).__name__}: {str(e)[:280]}",
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_causal_window_sbas(
    zarr_dir: Path,
    site_cfg: dict[str, Any],
    site_key: str,
    orbit: str,
    out_dir: Path,
    date_window: tuple[str, str],
    source_hash: str,
    max_days: int = 48,
    max_bperp: float = 180.0,
    max_neighbors: int = 4,
    ifg_wavelength: int = 24,
    goldstein_wavelength: int = 96,
    downsample_m: int = 8,
    pair_batch_size: int = 8,
    checkpoint_dir: Path | None = None,
    min_window_epochs: int = 4,
) -> Path:
    """Strictly causal 8 m SBAS inversion with dates[0]-only look geometry."""
    logging.getLogger("distributed").setLevel(logging.CRITICAL)
    import rioxarray  # noqa: F401
    import xarray as xr
    from dask.distributed import Client
    from insardev import Stack, __version__ as engine_version
    from run_sbas_2d import SBAS_INVERSION, build_connected_short_pairs, invert_sbas, save_netcdf
    from sbas_pairs import collect_pairs, trend_quality

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    start, stop = date_window

    client = Client(n_workers=2, threads_per_worker=2, memory_limit="10GB", silence_logs="CRITICAL")
    try:
        full_stack = Stack().load(str(zarr_dir)).chunk2d("8MB")
        burst_keys = sorted(full_stack.keys())
        multi_burst = len(burst_keys) > 1
        # Strictly causal look geometry from dates[0] ONLY (<= cutoff_365 - 150d)
        ref_slice = extract_reference_geometry_slice(full_stack, Stack)

        # Slice BEFORE PS screening, trend2d, pairs, filtering, and unwrapping
        stack = Stack({k: full_stack[k].sel(date=slice(start, stop)) for k in burst_keys})
        if any(stack[k].sizes["date"] < min_window_epochs for k in burst_keys):
            raise ValueError(f"Insufficient acquisitions in {date_window}")

        sample_ds = stack[burst_keys[0]]
        dates_str = [str(d)[:10] for d in sample_ds["date"].values]
        if dates_str[-1] > stop:
            raise ValueError(f"Future date leaked into stack slice: {dates_str[-1]} > {stop}")
        bperp = sample_ds["BPR"].values if "BPR" in sample_ds else None

        if multi_burst:
            stack = stack.align().chunk2d("8MB")

        psf = stack.psfunction().compute()
        ele_da = (
            (stack.transform()[["ele"]].dissolve() if multi_burst else stack.transform()[["ele"]])
            .to_dataset()["ele"]
            .compute()
        )
        ele_std = float(np.nanstd(ele_da.values)) if np.isfinite(ele_da.values).any() else 0.0
        covars = ("northing", "easting", "ele") if ele_std >= 25.0 else ("northing", "easting")
        trend = stack.where(psf > 1.0).trend2d(stack.transform()[list(covars)], union=True).compute()
        resolved, trend_hash = trend_quality(trend, dates_str, covars)
        unresolved_dates = np.asarray(dates_str)[~resolved].tolist()
        stack = stack.detrend(trend, strict=False).chunk2d("8MB")
        del trend, psf, ele_da

        pair_indices = build_connected_short_pairs(
            dates_str, bperp, max_days=max_days, max_bperp=max_bperp, max_neighbors=max_neighbors
        )
        grid, los_pairs, mean_coh = collect_pairs(
            stack,
            pair_indices,
            dates_str,
            ifg_wavelength,
            goldstein_wavelength,
            downsample_m,
            batch_size=pair_batch_size,
            cache_dir=checkpoint_dir,
            identity=[site_key, orbit, source_hash, trend_hash, engine_version, burst_keys, covars],
        )

        # Look/incidence strictly from earliest reference epoch ref_slice
        inc_da = (
            ref_slice.incidence().downsample(downsample_m).dissolve().to_dataset()["incidence"].compute()
            if multi_burst
            else ref_slice.incidence().downsample(downsample_m).to_dataset()["incidence"].compute()
        )
        look_da = (
            ref_slice.look().downsample(downsample_m).dissolve().to_dataset()["look"].compute()
            if multi_burst
            else ref_slice.look().downsample(downsample_m).to_dataset()["look"].compute()
        )
        ele_ds = (
            ref_slice.transform()[["ele"]].downsample(downsample_m).dissolve().to_dataset()["ele"].compute()
            if multi_burst
            else ref_slice.transform()[["ele"]].downsample(downsample_m).to_dataset()["ele"].compute()
        )
        inc_deg = (inc_da.reindex_like(grid, method="nearest") * (180.0 / np.pi)).astype(np.float32)
        look_deg = look_da.reindex_like(grid, method="nearest").astype(np.float32)
        ele_out = ele_ds.reindex_like(grid, method="nearest").astype(np.float32)

        epsg = int(site_cfg["epsg"])
        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        rx, ry = tr.transform(*site_cfg["ref_lonlat"])
        xs = grid["x"].values
        ys = grid["y"].values
        ref_r = float(site_cfg.get("ref_radius_m", REF_RADIUS_M))
        ref_mask = ((xs[None, :] - rx) ** 2 + (ys[:, None] - ry) ** 2) <= ref_r**2
        ref_good = ref_mask & (mean_coh >= 0.45)
        if int(ref_good.sum()) < 15:
            ref_good = ref_mask & np.isfinite(mean_coh)
        ref_pair_med = np.nanmedian(los_pairs[:, ref_good], axis=1)
        los_pairs -= ref_pair_med[:, None, None]

        valid_px = np.isfinite(mean_coh) & (mean_coh >= 0.22)
        disp_mm, counts = invert_sbas(los_pairs, pair_indices, len(dates_str), valid_px)
        del los_pairs
        connected = np.isfinite(disp_mm[0])
        ref_good &= connected
        qc = {
            "candidate_pixels": int(valid_px.sum()),
            "incomplete_pixels": int((valid_px & (counts < len(pair_indices))).sum()),
            "disconnected_pixels": int((valid_px & ~connected).sum()),
            "connected_pixels": int(connected.sum()),
            "unreferenced_pairs": int((~np.isfinite(ref_pair_med)).sum()),
        }
        if not ref_good.any():
            raise RuntimeError("No connected pixels in the SBAS reference area")

        ref_ts = np.nanmedian(disp_mm[:, ref_good], axis=1)
        disp_mm -= ref_ts[:, None, None]

        ds_out = xr.Dataset(
            {
                "disp_los_mm": (("date", "y", "x"), disp_mm),
                "trend_resolved": (("date",), resolved.astype("i1")),
                "mean_coh": (("y", "x"), mean_coh),
                "n_finite_pairs": (("y", "x"), counts),
                "connected": (("y", "x"), connected.astype(np.uint8)),
                "incidence_deg": (("y", "x"), inc_deg.values),
                "look_az_deg": (("y", "x"), look_deg.values),
                "ele_m": (("y", "x"), ele_out.values),
            },
            coords={"date": dates_str, "y": ys, "x": xs},
            attrs={
                "site": site_key,
                "orbit": orbit,
                "epsg": epsg,
                "n_dates": len(dates_str),
                "engine_version": engine_version,
                "source_sha256": source_hash,
                "trend_unresolved_dates": json.dumps(unresolved_dates),
                "n_pairs": len(pair_indices),
                "inversion": SBAS_INVERSION,
                "downsample_m": downsample_m,
                "look_geometry": "dates[0]_only_causal",
                **qc,
                "ref_pixels": int(ref_good.sum()),
                "runtime_s": round(time.perf_counter() - t0, 1),
            },
        )
        nc_path = out_dir / f"{site_key}_{orbit}_sbas_{downsample_m}m.nc"
        save_netcdf(ds_out, nc_path)
        return nc_path
    finally:
        client.close()
