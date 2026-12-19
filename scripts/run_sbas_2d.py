#!/usr/bin/env python3
"""
Short-baseline (SBAS) InSAR and 2D (Vertical / East-West) decomposition
on pre-geocoded Sentinel-1 burst Zarr stacks (InSAR.dev).

Designed to run directly on saved Kaggle Datasets (no re-downloading):
  1. Loads ASC and/or DESC Zarr stacks, applies ESD burst alignment and
     joint-burst planar atmospheric detrending (union=True).
  2. Builds a connected short-baseline interferogram network (default <=60 d,
     <=180 m, k=3 nearest neighbors per date, bridging any >60 d gaps).
  3. Computes Goldstein-filtered 16 m interferograms + coherence and 2D phase
     unwrapping across merged bursts (union=True).
  4. Anchors every unwrapped pair to the site's stable reference zone and
     solves the full nonlinear per-date LOS displacement time series by
     least squares (handling nonlinear consolidation and post-breach steps).
  5. When both ASC and DESC are provided, decomposes LOS velocity and
     time series into 2D Vertical (Up) and East-West (EW) components using
     exact per-pixel incidence and look-azimuth geometry.
  6. Exports compact NetCDF/GeoTIFFs, JSON summary, and diagnostic figures
     (including the full 28.5 km A->H crest profile and B-C breach zoom
     for Sardoba).
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import xarray as xr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


# Sardoba 28.5 km dam crest centerline waypoints (A -> H, WGS84 lon, lat)
SARDOBA_WAYPOINTS: list[tuple[str, float, float]] = [
    ("A", 68.4383, 40.2950),
    ("A1", 68.4383, 40.3142),
    ("B", 68.4210, 40.3335),
    ("C", 68.4216, 40.3599),
    ("D", 68.4576, 40.3602),
    ("D1", 68.4755, 40.3670),
    ("D2", 68.4820, 40.3802),
    ("E", 68.4920, 40.3802),
    ("F", 68.5035, 40.3800),
    ("G", 68.5038, 40.3155),
    ("G0", 68.4982, 40.3110),
    ("H", 68.4982, 40.2760),
]


def find_zarr_dir(root: Path, hint: str = "") -> Path:
    """Locate a .zarr directory (or unpack a .zarr.tar archive to /tmp) inside a Kaggle Dataset."""
    import tarfile

    if root.is_dir() and root.name.endswith(".zarr"):
        return root
    if root.is_file() and root.name.endswith(".zarr.tar"):
        unpack_root = Path("/tmp/sbas_zarr_unpack")
        unpack_root.mkdir(parents=True, exist_ok=True)
        target = unpack_root / root.name[:-4]
        if not target.exists():
            print(f"Extracting {root.name} -> {target} ...")
            with tarfile.open(root, "r") as tf:
                tf.extractall(unpack_root)
        return target

    cands = sorted(p for p in root.rglob("*.zarr") if p.is_dir())
    if hint:
        matched = [p for p in cands if hint.lower() in p.name.lower()]
        if matched:
            return matched[0]
    if cands:
        return cands[0]

    tar_cands = sorted(p for p in root.rglob("*.zarr.tar") if p.is_file())
    if hint:
        matched_t = [p for p in tar_cands if hint.lower() in p.name.lower()]
        if matched_t:
            return find_zarr_dir(matched_t[0], hint=hint)
    if tar_cands:
        return find_zarr_dir(tar_cands[0], hint=hint)

    raise FileNotFoundError(f"No .zarr directory or .zarr.tar found under {root}")


def build_connected_short_pairs(
    dates_str: list[str],
    bperp: np.ndarray | None,
    max_days: int = 60,
    max_bperp: float = 180.0,
    max_neighbors: int = 3,
) -> list[list[int]]:
    """Build a compact, 100%-connected short-baseline index pair list [[i, j], ...]."""
    n = len(dates_str)
    dt_days = np.array([np.datetime64(d, "D") for d in dates_str])
    pairs_set: set[tuple[int, int]] = set()

    for i in range(n):
        cands: list[tuple[int, int]] = []
        for j in range(i + 1, n):
            dd = int((dt_days[j] - dt_days[i]).astype(int))
            if dd > max_days:
                break
            if bperp is not None and np.isfinite(bperp[i]) and np.isfinite(bperp[j]):
                if abs(float(bperp[j] - bperp[i])) > max_bperp:
                    continue
            cands.append((dd, j))
        for _, j in cands[:max_neighbors]:
            pairs_set.add((i, j))

    # Ensure every date is connected (bridge any acquisition gap > max_days)
    def _components(edge_set: set[tuple[int, int]]) -> tuple[int, np.ndarray]:
        if not edge_set:
            return n, np.arange(n)
        rows, cols = zip(*edge_set)
        mat = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        return connected_components(mat, directed=False)

    n_comp, labels = _components(pairs_set)
    while n_comp > 1:
        best_edge = None
        best_dt = 10**9
        for i in range(n):
            for j in range(i + 1, n):
                if labels[i] == labels[j]:
                    continue
                dd = int((dt_days[j] - dt_days[i]).astype(int))
                if dd < best_dt:
                    best_dt = dd
                    best_edge = (i, j)
        if best_edge is None:
            break
        pairs_set.add(best_edge)
        # Add one redundant bridge neighbor if available for closure robustness
        i0, j0 = best_edge
        if j0 + 1 < n and labels[j0 + 1] == labels[j0]:
            pairs_set.add((i0, j0 + 1))
        n_comp, labels = _components(pairs_set)

    return [[i, j] for (i, j) in sorted(pairs_set)]


def save_netcdf(ds, path):
    """Only publish a complete file. A stopped write cannot poison an orbit cache."""
    tmp = path.with_suffix(".partial.nc")
    try:
        enc = {k: {"zlib": True, "complevel": 1, "shuffle": True} for k in ds.data_vars}
        ds.to_netcdf(tmp, engine="netcdf4", encoding=enc)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


SBAS_INVERSION = "finite-connected-v1"


def invert_sbas(los_pairs, pairs, n_dates, candidates):
    """Fit finite edges only. Require every epoch to be connected to the first."""
    from scipy.linalg.lapack import dpbtrf, dpbtrs

    edges = np.asarray(pairs, dtype=int)
    if edges.shape != (len(los_pairs), 2) or n_dates < 2 or not len(edges):
        raise ValueError("Expected one pair of date indices per interferogram")
    i, j = edges.T
    if (edges.min() < 0 or edges.max() >= n_dates or (i == j).any()
            or len(np.unique(np.sort(edges, axis=1), axis=0)) != len(edges)):
        raise ValueError("Invalid or repeated SBAS edges")
    design = (np.eye(n_dates)[j] - np.eye(n_dates)[i])[:, 1:]
    if np.linalg.matrix_rank(design) < n_dates - 1:
        raise ValueError("Disconnected SBAS network")
    complete_inverse = np.linalg.pinv(design).astype(np.float32)
    incidence = csr_matrix(design.T)
    degree = abs(incidence)
    # A.T W A is the graph Laplacian anchored at date 0. Its bandwidth
    # is small for short-baseline pairs, even for a six-year series.
    lo, hi = np.sort(edges, axis=1).T
    active = lo > 0
    offset = (hi - lo)[active]
    col = lo[active] - 1
    bands = int(offset.max(initial=0)) + 1
    block = min(16384, max(1, 4_000_000 // (n_dates * bands)))
    disp = np.full((n_dates, *candidates.shape), np.nan, np.float32)
    counts = np.zeros(candidates.shape, dtype=np.int32)
    iy, ix = np.where(candidates)
    for start in range(0, len(iy), block):
        y, x = iy[start:start + block], ix[start:start + block]
        obs = los_pairs[:, y, x]
        finite = np.isfinite(obs)
        n = finite.sum(axis=0)
        counts[y, x] = n
        full = n == len(edges)
        if full.any():
            disp[1:, y[full], x[full]] = complete_inverse @ obs[:, full]
            disp[0, y[full], x[full]] = 0
        partial = (~full) & (n >= n_dates - 1)
        if not partial.any():
            continue
        valid = finite[:, partial]
        # Missing edges contribute to neither side of the normal equations.
        rhs = incidence @ np.where(valid, obs[:, partial], 0.0)
        lap = np.zeros((bands, n_dates - 1, valid.shape[1]), order="F")
        lap[0] = degree @ valid
        lap[offset, col] = -valid[active].astype(float)
        for k, (row, pixel) in enumerate(zip(y[partial], x[partial])):
            factor, info = dpbtrf(lap[:, :, k], lower=1, overwrite_ab=1)
            # A disconnected component gives a zero pivot (up to roundoff).
            if info < 0:
                raise ValueError(f"SBAS Cholesky failed: {info}")
            if info > 0 or factor[0].min() < 1e-6:
                continue
            sol, info = dpbtrs(factor, rhs[:, k:k + 1], lower=1)
            if info != 0:
                raise ValueError(f"SBAS solve failed: {info}")
            disp[0, row, pixel] = 0
            disp[1:, row, pixel] = sol[:, 0]
    return disp, counts


def _ols_velocity_mmyr(disp_mm: np.ndarray, dates_str: list[str], end_date: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute linear velocity [mm/yr] and cumulative displacement [mm] up to end_date."""
    t_days = np.array([(np.datetime64(d, "D") - np.datetime64(dates_str[0], "D")).astype(float) for d in dates_str])
    if len(t_days) < 2 or (np.diff(t_days) <= 0).any():
        raise ValueError("At least two distinct, chronologically ordered acquisitions are required")
    t_yr = t_days / 365.25
    if end_date:
        keep = np.array([d <= end_date for d in dates_str], dtype=bool)
        if int(keep.sum()) < 2:
            raise ValueError(f"Insufficient acquisitions through {end_date}")
        t_yr = t_yr[keep]
        sub = disp_mm[:len(t_yr)]
    else:
        sub = disp_mm

    t_c = t_yr - t_yr.mean()
    denom = float(np.sum(t_c**2))
    # disp_mm shape: (T, Y, X)
    # The inversion rejects disconnected pixels for the whole time series.
    vel = np.einsum("t,tyx->yx", t_c, sub) / denom
    cum = sub[-1] - sub[0]
    return vel.astype(np.float32), cum.astype(np.float32)


def run_orbit_sbas(
    zarr_dir: Path,
    site_cfg: dict[str, Any],
    site_key: str,
    orbit: str,
    out_dir: Path,
    max_days: int = 60,
    max_bperp: float = 180.0,
    max_neighbors: int = 3,
    ifg_wavelength: int = 24,
    goldstein_wavelength: int = 96,
    downsample_m: int = 16,
    vel_end_date: str | None = None,
    pair_batch_size: int = 0,
    checkpoint_dir: Path | None = None,
    resume_dir: Path | None = None,
    source_hash: str | None = None,
    date_window: tuple[str, str] | None = None,
    min_window_epochs: int = 10,
) -> dict[str, Any]:
    """Run full 16 m SBAS inversion on one geocoded Zarr stack."""
    logging.getLogger("distributed").setLevel(logging.CRITICAL)
    import rioxarray  # noqa: F401
    from dask.distributed import Client
    from insardev import Stack, __version__ as engine_version
    from sbas_pairs import collect_pairs, trend_quality

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    client = Client(n_workers=2, threads_per_worker=2, memory_limit="10GB", silence_logs="CRITICAL")
    try:
        stack = Stack().load(str(zarr_dir)).chunk2d("8MB")
        full_stack = stack
        if date_window is not None:
            # Select before PS screening, atmospheric fitting and pair formation.
            start, stop = date_window
            stack = Stack({k: stack[k].sel(date=slice(start, stop)) for k in stack.keys()})
            if any(stack[k].sizes["date"] < min_window_epochs for k in stack.keys()):
                raise ValueError(f"Insufficient acquisitions in {date_window}")
        burst_keys = sorted(stack.keys())
        multi_burst = len(burst_keys) > 1
        sample_ds = stack[burst_keys[0]]
        dates_str = [str(d)[:10] for d in sample_ds["date"].values]
        for key in burst_keys[1:]:
            if [str(d)[:10] for d in stack[key].date.values] != dates_str:
                raise ValueError(f"Burst {key} dates differ from {burst_keys[0]}. Cannot pair by index.")
        bperp = sample_ds["BPR"].values if "BPR" in sample_ds else None

        print(
            f"\n[SBAS {site_key} {orbit}] Loaded {len(burst_keys)} burst(s) | "
            f"{len(dates_str)} dates ({dates_str[0]}..{dates_str[-1]})"
        )

        if multi_burst:
            print("  ESD burst-to-burst phase alignment...")
            stack = stack.align().chunk2d("8MB")

        print("  PS stability & joint-burst atmospheric detrending (union=True)...")
        psf = stack.psfunction().compute()
        ele_da = (stack.transform()[["ele"]].dissolve() if multi_burst else stack.transform()[["ele"]]).to_dataset()["ele"].compute()
        ele_std = float(np.nanstd(ele_da.values)) if np.isfinite(ele_da.values).any() else 0.0
        covars = ("northing", "easting", "ele") if ele_std >= 25.0 else ("northing", "easting")
        trend = stack.where(psf > 1.0).trend2d(stack.transform()[list(covars)], union=True).compute()
        resolved, trend_hash = trend_quality(trend, dates_str, covars)
        unresolved_dates = np.asarray(dates_str)[~resolved].tolist()
        print(f"  trend2d unresolved: {len(unresolved_dates)}/{len(dates_str)}. "
              "Keeping those dates without a complex ramp correction.")
        # Keep the original NaN diagnostics. The real-valued post-SBAS plane
        # is still fitted independently on the stable background for each date.
        stack = stack.detrend(trend, strict=False).chunk2d("8MB")
        del trend, psf, ele_da

        pair_indices = build_connected_short_pairs(
            dates_str, bperp, max_days=max_days, max_bperp=max_bperp, max_neighbors=max_neighbors
        )
        print(
            f"  Short-baseline network: {len(pair_indices)} pairs "
            f"(max_days={max_days}, max_bperp={max_bperp}m, k={max_neighbors})"
        )

        t_ifg = time.perf_counter()
        print(
            f"  Forming Goldstein-filtered interferograms "
            f"(ifg={ifg_wavelength}m, goldstein={goldstein_wavelength}m, grid={downsample_m}m)..."
        )
        grid, los_pairs, mean_coh = collect_pairs(
            stack, pair_indices, dates_str, ifg_wavelength, goldstein_wavelength, downsample_m,
            batch_size=pair_batch_size, cache_dir=checkpoint_dir, resume_dir=resume_dir,
            identity=[site_key, orbit, source_hash, trend_hash, engine_version, burst_keys, covars],
        )
        print(f"  Interferograms and unwrapping done in {time.perf_counter()-t_ifg:.1f}s")

        # The static look geometry needs the geocoding reference (BPR=0).
        # It is independent of the acquisitions used for inversion.
        geometry_stack = stack
        if date_window is not None and any(
            "BPR" in stack[key] and not np.any(stack[key]["BPR"].values == 0)
            for key in burst_keys
        ):
            geometry_stack = full_stack
        inc_da = (
            geometry_stack.incidence().downsample(downsample_m).dissolve().to_dataset()["incidence"].compute()
            if multi_burst
            else geometry_stack.incidence().downsample(downsample_m).to_dataset()["incidence"].compute()
        )
        look_da = (
            geometry_stack.look().downsample(downsample_m).dissolve().to_dataset()["look"].compute()
            if multi_burst
            else geometry_stack.look().downsample(downsample_m).to_dataset()["look"].compute()
        )
        ele_ds = (
            stack.transform()[["ele"]].downsample(downsample_m).dissolve().to_dataset()["ele"].compute()
            if multi_burst
            else stack.transform()[["ele"]].downsample(downsample_m).to_dataset()["ele"].compute()
        )
        inc_deg = (inc_da.reindex_like(grid, method="nearest") * (180.0 / np.pi)).astype(np.float32)
        look_deg = look_da.reindex_like(grid, method="nearest").astype(np.float32)
        ele_16m = ele_ds.reindex_like(grid, method="nearest").astype(np.float32)

        # Anchor every unwrapped pair to median of stable reference area
        epsg = int(site_cfg["epsg"])
        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        rx, ry = tr.transform(*site_cfg["ref_lonlat"])
        xs = grid["x"].values
        ys = grid["y"].values
        ref_r = float(site_cfg.get("ref_radius_m", 600.0))
        ref_mask = ((xs[None, :] - rx) ** 2 + (ys[:, None] - ry) ** 2) <= ref_r**2

        ref_good = ref_mask & (mean_coh >= 0.45)
        if int(ref_good.sum()) < 15:
            ref_good = ref_mask & np.isfinite(mean_coh)
        ref_pair_med = np.nanmedian(los_pairs[:, ref_good], axis=1)
        los_pairs -= ref_pair_med[:, None, None]
        print(f"  Anchored {los_pairs.shape[0]} unwrapped pairs on {int(ref_good.sum())} reference pixels.")

        # SBAS least-squares inversion: solve disp(t) for all dates (t0 = 0)
        n_pairs = len(pair_indices)
        n_dates = len(dates_str)
        valid_px = np.isfinite(mean_coh) & (mean_coh >= 0.22)
        disp_mm, counts = invert_sbas(los_pairs, pair_indices, n_dates, valid_px)
        del los_pairs
        connected = np.isfinite(disp_mm[0])
        ref_good &= connected
        qc = {
            "candidate_pixels": int(valid_px.sum()),
            "incomplete_pixels": int((valid_px & (counts < n_pairs)).sum()),
            "disconnected_pixels": int((valid_px & ~connected).sum()),
            "connected_pixels": int(connected.sum()),
            "unreferenced_pairs": int((~np.isfinite(ref_pair_med)).sum()),
        }
        print(f"  SBAS finite-edge QC: {json.dumps(qc)}")
        if not ref_good.any():
            raise RuntimeError("No connected pixels in the SBAS reference area")

        # Re-anchor per-date series to reference village median
        ref_ts = np.nanmedian(disp_mm[:, ref_good], axis=1)
        disp_mm -= ref_ts[:, None, None]

        # Compute velocity up to vel_end_date (for Sardoba: pre-breach <= 2020-04-30)
        vel_los, cum_los = _ols_velocity_mmyr(disp_mm, dates_str, end_date=vel_end_date)

        # Save compact NetCDF
        ds_out = xr.Dataset(
            {
                "disp_los_mm": (("date", "y", "x"), disp_mm),
                "trend_resolved": (("date",), resolved.astype("i1")),
                "vel_los_mmyr": (("y", "x"), vel_los),
                "cum_los_mm": (("y", "x"), cum_los),
                "mean_coh": (("y", "x"), mean_coh),
                "n_finite_pairs": (("y", "x"), counts),
                "connected": (("y", "x"), connected.astype(np.uint8)),
                "incidence_deg": (("y", "x"), inc_deg.values),
                "look_az_deg": (("y", "x"), look_deg.values),
                "ele_m": (("y", "x"), ele_16m.values),
            },
            coords={"date": dates_str, "y": ys, "x": xs},
            attrs={
                "site": site_key,
                "orbit": orbit,
                "epsg": epsg,
                "n_dates": n_dates,
                "engine_version": engine_version,
                "source_sha256": source_hash or "unhashed",
                "trend_unresolved_dates": json.dumps(unresolved_dates),
                "n_pairs": n_pairs,
                "inversion": SBAS_INVERSION, "downsample_m": downsample_m,
                "max_days": max_days, "max_bperp": max_bperp, "max_neighbors": max_neighbors,
                **qc,
                "vel_end_date": vel_end_date or dates_str[-1],
                "ref_pixels": int(ref_good.sum()),
                "runtime_s": round(time.perf_counter() - t0, 1),
            },
        )
        nc_path = out_dir / f"{site_key}_{orbit}_sbas_{downsample_m}m.nc"
        save_netcdf(ds_out, nc_path)

        vel_tif = out_dir / f"{site_key}_{orbit}_sbas_vel_los.tif"
        ds_out["vel_los_mmyr"].rio.write_crs(f"EPSG:{epsg}").rio.to_raster(vel_tif, compress="DEFLATE")

        print(
            f"  Saved {nc_path.name} ({nc_path.stat().st_size / 1024**2:.1f} MB) | "
            f"mean_coh p50={float(np.nanmedian(mean_coh)):.3f} | "
            f"valid px={connected.sum():,} | runtime={time.perf_counter() - t0:.1f}s"
        )
        return {"nc_path": nc_path, "ds": ds_out}
    finally:
        client.close()
        gc.collect()


def detrend_sbas_planar_ramp(
    ds: xr.Dataset,
    site_cfg: dict[str, Any],
    site_key: str,
    coh_min: float = 0.45,
) -> xr.Dataset:
    """Remove per-date 2D linear orbital/tropospheric ramps fitted on stable background pixels."""
    epsg = int(site_cfg["epsg"])
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)

    xs = ds["x"].values
    ys = ds["y"].values
    xx, yy = np.meshgrid(xs, ys)
    mean_coh = ds["mean_coh"].values
    bg_mask = np.isfinite(mean_coh) & (mean_coh >= coh_min)
    if "connected" in ds:
        bg_mask &= ds["connected"].values.astype(bool)

    # Exclude reservoir/dam/pit interior so real deformation never enters the ramp fit
    if site_key == "sardoba_breach_2020":
        x0, y0 = tr.transform(68.412, 40.272)
        x1, y1 = tr.transform(68.514, 40.390)
        inside = (xx >= min(x0, x1)) & (xx <= max(x0, x1)) & (yy >= min(y0, y1)) & (yy <= max(y0, y1))
        bg_mask = bg_mask & (~inside)

    if int(bg_mask.sum()) < 500:
        print("  WARNING: too few background pixels for planar ramp removal; skipping.")
        return ds

    # Subsample up to 25,000 background pixels for fast 2-pass robust plane fitting
    iy_bg, ix_bg = np.where(bg_mask)
    step = max(1, len(iy_bg) // 25_000)
    iy_s = iy_bg[::step]
    ix_s = ix_bg[::step]

    x_ref = float(np.mean(xs))
    y_ref = float(np.mean(ys))
    xn = (xx - x_ref) / 1000.0
    yn = (yy - y_ref) / 1000.0
    G = np.column_stack([np.ones(len(iy_s)), xn[iy_s, ix_s], yn[iy_s, ix_s]])

    rx, ry = tr.transform(*site_cfg["ref_lonlat"])
    ref_r = float(site_cfg.get("ref_radius_m", 600.0))
    ref_mask = (((xx - rx) ** 2 + (yy - ry) ** 2) <= ref_r**2) & np.isfinite(mean_coh) & (mean_coh >= 0.40)

    disp = ds["disp_los_mm"].values.copy()
    ramp_applied = np.zeros(disp.shape[0], dtype="i1")
    for t_idx in range(disp.shape[0]):
        z = disp[t_idx, iy_s, ix_s]
        ok = np.isfinite(z)
        if int(ok.sum()) < 200:
            continue
        coef, *_ = np.linalg.lstsq(G[ok], z[ok], rcond=None)
        res = z[ok] - G[ok] @ coef
        mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
        if mad > 1e-3:
            inliers = np.abs(res - np.median(res)) <= 3.0 * mad
            if int(inliers.sum()) >= 150:
                coef, *_ = np.linalg.lstsq(G[ok][inliers], z[ok][inliers], rcond=None)
        ramp_applied[t_idx] = 1
        plane = coef[0] + coef[1] * xn + coef[2] * yn
        disp[t_idx] = disp[t_idx] - plane.astype(np.float32)

    if int(ref_mask.sum()) >= 10:
        ref_ts = np.nanmedian(disp[:, ref_mask], axis=1)
        disp -= ref_ts[:, None, None]

    dates_str = [str(d)[:10] for d in ds["date"].values]
    vel_end = ds.attrs.get("vel_end_date")
    vel_los, cum_los = _ols_velocity_mmyr(disp, dates_str, end_date=vel_end)

    ds_clean = ds.copy()
    ds_clean["ramp_applied"] = (("date",), ramp_applied)
    ds_clean["disp_los_mm"] = (("date", "y", "x"), disp.astype(np.float32))
    ds_clean["vel_los_mmyr"] = (("y", "x"), vel_los)
    ds_clean["cum_los_mm"] = (("y", "x"), cum_los)
    print(f"  Removed per-date 2D planar ramp using {len(iy_s):,} background pixels.")
    return ds_clean


def decompose_2d_up_ew(
    ds_asc: xr.Dataset,
    ds_desc: xr.Dataset,
    site_cfg: dict[str, Any],
    site_key: str,
    out_dir: Path,
    coh_min: float = 0.35,
) -> xr.Dataset:
    """Decompose ASC + DESC SBAS LOS velocity and time series into 2D Up and East-West."""
    import rioxarray  # noqa: F401

    epsg = int(site_cfg["epsg"])
    # Align DESC spatial grid (y, x) onto ASC 16 m grid without touching string date coordinate
    desc_al = ds_desc.reindex(y=ds_asc["y"], x=ds_asc["x"], method="nearest", tolerance=20.0)

    v_a = ds_asc["vel_los_mmyr"].values
    v_d = desc_al["vel_los_mmyr"].values
    th_a = np.deg2rad(ds_asc["incidence_deg"].values)
    th_d = np.deg2rad(desc_al["incidence_deg"].values)
    az_a = np.deg2rad(ds_asc["look_az_deg"].values)
    az_d = np.deg2rad(desc_al["look_az_deg"].values)

    # Unit LOS vectors (target -> satellite, +LOS = uplift):
    # u_U = +cos(theta), u_E = -sin(theta) * sin(look_azimuth_sat_to_target)
    a11 = np.cos(th_a)
    a12 = -np.sin(th_a) * np.sin(az_a)
    a21 = np.cos(th_d)
    a22 = -np.sin(th_d) * np.sin(az_d)

    det = a11 * a22 - a12 * a21
    ok = (
        np.isfinite(v_a)
        & np.isfinite(v_d)
        & np.isfinite(det)
        & (np.abs(det) > 0.1)
        & (ds_asc["mean_coh"].values >= coh_min)
        & (desc_al["mean_coh"].values >= coh_min)
    )

    v_up = np.full_like(v_a, np.nan, dtype=np.float32)
    v_ew = np.full_like(v_a, np.nan, dtype=np.float32)
    v_up[ok] = ((a22[ok] * v_a[ok] - a12[ok] * v_d[ok]) / det[ok]).astype(np.float32)
    v_ew[ok] = ((-a21[ok] * v_a[ok] + a11[ok] * v_d[ok]) / det[ok]).astype(np.float32)

    # Interpolate DESC time series onto ASC dates to get 2D Up(t) and EW(t)
    dates_a = [str(d)[:10] for d in ds_asc["date"].values]
    dates_d = [str(d)[:10] for d in ds_desc["date"].values]
    t_a = np.array([np.datetime64(d, "D").astype(float) for d in dates_a])
    t_d = np.array([np.datetime64(d, "D").astype(float) for d in dates_d])
    t_min = max(t_a[0], t_d[0])
    t_max = min(t_a[-1], t_d[-1])
    keep_a = (t_a >= t_min) & (t_a <= t_max)
    left = np.searchsorted(t_d, t_a, side="right").clip(min=1) - 1
    right = np.searchsorted(t_d, t_a).clip(max=len(t_d)-1)
    if site_key == "sardoba_breach_2020":
        # Avoid interpolating a post-breach displacement into April or vice versa.
        event = np.datetime64("2020-05-01", "D").astype(float)
        keep_a &= (t_d[left] >= event) == (t_d[right] >= event)
    if not keep_a.any():
        raise ValueError("No overlapping dates suitable for 2D decomposition")
    common_dates = [d for d, k in zip(dates_a, keep_a) if k]
    t_c = t_a[keep_a]

    # Search dates once, then stream one epoch at a time. Avoid allocating
    # full extra (date, pixel) copies of both orbits and both components.
    left, right = left[keep_a], right[keep_a]
    asc_idx = np.flatnonzero(keep_a)
    asc = ds_asc["disp_los_mm"].values
    desc = desc_al["disp_los_mm"].values
    disp_up = np.full((len(t_c), *ok.shape), np.nan, dtype=np.float32)
    disp_ew = np.full_like(disp_up, np.nan)
    determinant = np.where(ok, det, np.nan)
    for k, (i, lo, hi) in enumerate(zip(asc_idx, left, right)):
        if lo == hi:
            interpolated = desc[lo]
        else:
            w = (t_c[k] - t_d[lo]) / (t_d[hi] - t_d[lo])
            interpolated = ((1-w)*desc[lo] + w*desc[hi]).astype("f4")
        if k == 0:
            initial = interpolated
        da = asc[i] - asc[asc_idx[0]]
        dd = interpolated - initial
        disp_up[k] = (a22 * da - a12 * dd) / determinant
        disp_ew[k] = (-a21 * da + a11 * dd) / determinant

    ds_2d = xr.Dataset(
        {
            "vel_up_mmyr": (("y", "x"), v_up),
            "vel_ew_mmyr": (("y", "x"), v_ew),
            "vel_asc_mmyr": (("y", "x"), v_a.astype(np.float32)),
            "vel_desc_mmyr": (("y", "x"), v_d.astype(np.float32)),
            "coh_asc": (("y", "x"), ds_asc["mean_coh"].values.astype(np.float32)),
            "coh_desc": (("y", "x"), desc_al["mean_coh"].values.astype(np.float32)),
            "ele_m": (("y", "x"), ds_asc["ele_m"].values.astype(np.float32)),
            "disp_up_mm": (("date", "y", "x"), disp_up),
            "disp_ew_mm": (("date", "y", "x"), disp_ew),
        },
        coords={"date": common_dates, "y": ds_asc["y"].values, "x": ds_asc["x"].values},
        attrs={"site": site_key, "epsg": epsg, "coh_min": coh_min, "valid_2d_pixels": int(ok.sum()),
               "inversion": ds_asc.attrs.get("inversion", "unknown"),
               "vel_end_asc": ds_asc.attrs["vel_end_date"], "vel_end_desc": ds_desc.attrs["vel_end_date"]},
    )

    for key in ("trend_resolved", "ramp_applied"):
        if key in ds_asc and key in ds_desc:
            a = ds_asc[key].values[asc_idx]
            d = ds_desc[key].values
            ds_2d[key] = ("date", (a & d[left] & d[right]).astype("i1"))
    ds_2d["desc_span_days"] = ("date", (t_d[right] - t_d[left]).astype("i4"))
    spacing = int(ds_asc.attrs.get("downsample_m", 16))
    ds_2d.attrs["downsample_m"] = spacing
    nc_2d = out_dir / f"{site_key}_sbas_2d_{spacing}m.nc"
    save_netcdf(ds_2d, nc_2d)

    ds_2d["vel_up_mmyr"].rio.write_crs(f"EPSG:{epsg}").rio.to_raster(
        out_dir / f"{site_key}_sbas_vel_up.tif", compress="DEFLATE"
    )
    ds_2d["vel_ew_mmyr"].rio.write_crs(f"EPSG:{epsg}").rio.to_raster(
        out_dir / f"{site_key}_sbas_vel_ew.tif", compress="DEFLATE"
    )
    print(f"\n[2D {site_key}] Decomposed {int(ok.sum()):,} pixels -> {nc_2d.name} ({nc_2d.stat().st_size / 1024**2:.1f} MB)")
    return ds_2d


def _sample_polyline_profile(
    ds_2d: xr.Dataset,
    waypoints: list[tuple[str, float, float]],
    epsg: int,
    step_m: float = 200.0,
    search_radius_m: float = 120.0,
) -> dict[str, Any]:
    """Sample 2D Up/EW velocity, elevation, and time series along a dam centerline."""
    # Exact Sardoba dam crest centerline waypoints aligned to the 16 m coherence ridge
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    pts_utm = [(lbl, *tr.transform(lon, lat)) for lbl, lon, lat in waypoints]

    xs = ds_2d["x"].values
    ys = ds_2d["y"].values
    v_up = ds_2d["vel_up_mmyr"].values
    v_ew = ds_2d["vel_ew_mmyr"].values
    coh_ok = (ds_2d["coh_asc"].values >= 0.40) & (ds_2d["coh_desc"].values >= 0.40)
    ele = ds_2d["ele_m"].values
    d_up = ds_2d["disp_up_mm"].values
    d_ew = ds_2d["disp_ew_mm"].values

    chain_km: list[float] = []
    up_med: list[float] = []
    up_std: list[float] = []
    ew_med: list[float] = []
    ew_std: list[float] = []
    ele_med: list[float] = []
    x_list: list[float] = []
    y_list: list[float] = []
    label_km: dict[str, float] = {}
    label_ts: dict[str, dict[str, Any]] = {}

    cum_m = 0.0
    for seg_idx in range(len(pts_utm) - 1):
        lbl0, x0, y0 = pts_utm[seg_idx]
        lbl1, x1, y1 = pts_utm[seg_idx + 1]
        if seg_idx == 0:
            label_km[lbl0] = 0.0
        seg_len = float(np.hypot(x1 - x0, y1 - y0))
        n_steps = max(1, int(round(seg_len / step_m)))
        for k in range(n_steps + (1 if seg_idx == len(pts_utm) - 2 else 0)):
            frac = k / n_steps
            px = x0 + frac * (x1 - x0)
            py = y0 + frac * (y1 - y0)
            dist_m = cum_m + frac * seg_len

            ix_sub = np.where(np.abs(xs - px) <= search_radius_m)[0]
            iy_sub = np.where(np.abs(ys - py) <= search_radius_m)[0]
            if len(ix_sub) and len(iy_sub):
                sub_x = xs[ix_sub][None, :]
                sub_y = ys[iy_sub][:, None]
                r2 = (sub_x - px) ** 2 + (sub_y - py) ** 2
                m = (r2 <= search_radius_m**2) & coh_ok[np.ix_(iy_sub, ix_sub)]
                vu = v_up[np.ix_(iy_sub, ix_sub)][m]
                ve = v_ew[np.ix_(iy_sub, ix_sub)][m]
                el = ele[np.ix_(iy_sub, ix_sub)][m]
                vu = vu[np.isfinite(vu)]
                ve = ve[np.isfinite(ve)]
                el = el[np.isfinite(el)]
            else:
                vu = ve = el = np.array([])

            chain_km.append(dist_m / 1000.0)
            x_list.append(px)
            y_list.append(py)
            up_med.append(float(np.median(vu)) if len(vu) >= 3 else np.nan)
            up_std.append(float(np.std(vu)) if len(vu) >= 3 else np.nan)
            ew_med.append(float(np.median(ve)) if len(ve) >= 3 else np.nan)
            ew_std.append(float(np.std(ve)) if len(ve) >= 3 else np.nan)
            ele_med.append(float(np.median(el)) if len(el) >= 3 else np.nan)

        cum_m += seg_len
        label_km[lbl1] = cum_m / 1000.0

    # Extract per-date time series at key named landmarks (A..H + G2 breach)
    key_pts = [(lbl, x, y) for lbl, x, y in pts_utm if len(lbl) == 1]
    bx, by = tr.transform(68.4210, 40.3365)
    key_pts.append(("G2_Breach", bx, by))
    for lbl, px, py in key_pts:
        ix_sub = np.where(np.abs(xs - px) <= 150.0)[0]
        iy_sub = np.where(np.abs(ys - py) <= 150.0)[0]
        if len(ix_sub) and len(iy_sub):
            sub_u = d_up[:, iy_sub, :][:, :, ix_sub].reshape(d_up.shape[0], -1)
            sub_e = d_ew[:, iy_sub, :][:, :, ix_sub].reshape(d_ew.shape[0], -1)
            sub_vu = v_up[np.ix_(iy_sub, ix_sub)]
            sub_ve = v_ew[np.ix_(iy_sub, ix_sub)]
            label_ts[lbl] = {
                "vel_up_mmyr": round(float(np.nanmedian(sub_vu)), 2) if np.isfinite(sub_vu).any() else None,
                "vel_ew_mmyr": round(float(np.nanmedian(sub_ve)), 2) if np.isfinite(sub_ve).any() else None,
                "disp_up_mm": [None if not np.isfinite(v) else round(float(v), 2) for v in np.nanmedian(sub_u, axis=1)],
                "disp_ew_mm": [None if not np.isfinite(v) else round(float(v), 2) for v in np.nanmedian(sub_e, axis=1)],
            }

    return {
        "chain_km": np.array(chain_km),
        "x": np.array(x_list),
        "y": np.array(y_list),
        "up_med": np.array(up_med),
        "up_std": np.array(up_std),
        "ew_med": np.array(ew_med),
        "ew_std": np.array(ew_std),
        "ele_med": np.array(ele_med),
        "label_km": label_km,
        "label_ts": label_ts,
    }


def make_sbas_2d_figures(
    ds_2d: xr.Dataset,
    site_cfg: dict[str, Any],
    site_key: str,
    out_dir: Path,
) -> dict[str, Any]:
    """Generate clean 2D maps, along-crest A->H profile, and 2015-2020 time-series figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    epsg = int(site_cfg["epsg"])
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)

    xs = ds_2d["x"].values
    ys = ds_2d["y"].values
    flip = ys[0] > ys[-1]
    ys_p = ys[::-1] if flip else ys
    extent = [float(xs[0]), float(xs[-1]), float(ys_p[0]), float(ys_p[-1])]

    def _orient(arr: np.ndarray) -> np.ndarray:
        return arr[::-1, :] if flip else arr

    v_asc = _orient(np.where(ds_2d["coh_asc"].values >= 0.35, ds_2d["vel_asc_mmyr"].values, np.nan))
    v_desc = _orient(np.where(ds_2d["coh_desc"].values >= 0.35, ds_2d["vel_desc_mmyr"].values, np.nan))
    v_up = _orient(ds_2d["vel_up_mmyr"].values)
    v_ew = _orient(ds_2d["vel_ew_mmyr"].values)

    # 1. 4-panel 2D velocity map
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5), dpi=180)
    panels = [
        (axes[0, 0], v_asc, "Ascending LOS velocity [mm/yr]", 60.0),
        (axes[0, 1], v_desc, "Descending LOS velocity [mm/yr]", 60.0),
        (axes[1, 0], v_up, "2D Vertical velocity (Up) [mm/yr]", 70.0),
        (axes[1, 1], v_ew, "2D East-West velocity (+East) [mm/yr]", 25.0),
    ]
    rx, ry = tr.transform(*site_cfg["ref_lonlat"])
    bx_by = tr.transform(*site_cfg["breach_lonlat"]) if site_cfg.get("breach_lonlat") else None

    for ax, img, title, vlim in panels:
        im = ax.imshow(img, origin="lower", extent=extent, cmap="RdBu", vmin=-vlim, vmax=vlim, interpolation="nearest")
        ax.scatter([rx], [ry], marker="s", s=34, facecolors="none", edgecolors="black", lw=1.3, label="Ref")
        if bx_by:
            ax.scatter([bx_by[0]], [bx_by[1]], marker="*", s=115, c="yellow", edgecolors="black", lw=0.8, label="Breach")
        ax.set_title(title, fontsize=10.5)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
        plt.colorbar(im, ax=ax, shrink=0.82, label="mm/yr")
    axes[1, 0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    fig.suptitle(f"{site_cfg['title']} | {ds_2d.attrs['downsample_m']} m SBAS 2D Deformation", fontsize=12.5, y=0.995)
    plt.tight_layout()
    map_png = out_dir / f"{site_key}_sbas_2d_maps.png"
    fig.savefig(map_png, bbox_inches="tight")
    plt.close(fig)

    summary: dict[str, Any] = {"map_png": map_png.name}

    # 2. Sardoba-specific A->H along-crest profile & G1-G5 breach zoom + 2015-2020 time series
    if site_key == "sardoba_breach_2020":
        prof = _sample_polyline_profile(ds_2d, SARDOBA_WAYPOINTS, epsg=epsg, step_m=200.0, search_radius_m=80.0)
        b_km = prof["label_km"]["B"]
        c_km = prof["label_km"]["C"]

        fig, axes = plt.subplots(3, 1, figsize=(13.0, 10.5), dpi=180)
        # Panel A: Full A->H vertical velocity
        ax = axes[0]
        ax.errorbar(
            prof["chain_km"], prof["up_med"], yerr=prof["up_std"],
            fmt="-o", ms=3.0, lw=1.1, elinewidth=0.7, capsize=1.5, color="#1f4e79", ecolor="#7fa1c3",
            label="Vertical velocity (Up)"
        )
        ax.axvspan(b_km + 0.15, b_km + 0.55, color="#ff9966", alpha=0.35, label="May 1, 2020 breach (~260 m)")
        ax.axhline(0, color="#555", lw=0.7, ls="--")
        for lbl in ["A", "B", "C", "D", "E", "F", "G", "H"]:
            if lbl in prof["label_km"]:
                ax.axvline(prof["label_km"][lbl], color="#999", lw=0.6, ls=":")
                ax.text(prof["label_km"][lbl], 5.0, lbl, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel("Vertical velocity [mm/yr]")
        ax.set_title("Sardoba Dam Crest 2D Vertical Velocity Profile (A -> H, 2015-2020 pre-breach)", fontsize=11)
        ax.set_ylim(-85, 15)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=8.5)

        # Panel B: Zoom on Western Breach Wall B->C
        ax = axes[1]
        m_bc = (prof["chain_km"] >= b_km - 0.3) & (prof["chain_km"] <= c_km + 0.2)
        ax.errorbar(
            prof["chain_km"][m_bc], prof["up_med"][m_bc], yerr=prof["up_std"][m_bc],
            fmt="-o", ms=4.5, lw=1.3, elinewidth=0.9, capsize=2.0, color="#8b1e3f", ecolor="#c97a90",
            label="Vertical velocity along B-C"
        )
        ax.axvspan(b_km + 0.15, b_km + 0.55, color="#ff9966", alpha=0.35, label="Breach zone (G2-G3)")
        ax.set_ylabel("Vertical velocity [mm/yr]")
        ax.set_title("Zoom on Western Embankment Breach Section (B -> C)", fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.5)

        # Panel C: Full A->H East-West velocity
        ax = axes[2]
        ax.errorbar(
            prof["chain_km"], prof["ew_med"], yerr=prof["ew_std"],
            fmt="-o", ms=2.8, lw=1.0, elinewidth=0.7, capsize=1.5, color="#2e6f40", ecolor="#88b896",
            label="East-West velocity (+East)"
        )
        ax.axhline(0, color="#555", lw=0.7, ls="--")
        ax.set_xlabel("Distance along dam crest [km]")
        ax.set_ylabel("East-West velocity [mm/yr]")
        ax.set_ylim(-25, 25)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)

        plt.tight_layout()
        prof_png = out_dir / "sardoba_crest_profile_AH_and_BC.png"
        fig.savefig(prof_png, bbox_inches="tight")
        plt.close(fig)
        summary["profile_png"] = prof_png.name

        # 3. Nonlinear 2015-2020 time series at A, B, G2_Breach, C, D, E, F, G, H
        dates_dt = pd.to_datetime(ds_2d["date"].values)
        order = ["A", "B", "G2_Breach", "C", "D", "E", "F", "G", "H"]
        fig, axes = plt.subplots(3, 3, figsize=(14.5, 9.5), dpi=170, sharex=True, sharey=True)
        for ax, lbl in zip(axes.ravel(), order):
            rec = prof["label_ts"].get(lbl)
            if rec:
                ax.plot(dates_dt, rec["disp_up_mm"], "-o", ms=2.2, lw=1.1, color="#8b1e3f", label="Vertical")
                ax.plot(dates_dt, rec["disp_ew_mm"], "-s", ms=1.8, lw=0.9, color="#1f6f78", label="East-West")
                vu = rec["vel_up_mmyr"]
                ve = rec["vel_ew_mmyr"]
                ax.set_title(f"{lbl} | Up={vu} | EW={ve} mm/yr", fontsize=9.5)
            else:
                ax.set_title(f"{lbl} (no data)", fontsize=9.5)
            ax.axvline(pd.Timestamp("2020-05-01"), color="black", ls="--", lw=1.0)
            ax.axhline(0, color="#888", lw=0.6)
            ax.grid(alpha=0.25)
        axes[0, 0].legend(loc="lower left", fontsize=8)
        for ax in axes[-1, :]:
            ax.tick_params(axis="x", rotation=30, labelsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel("Cumulative disp. [mm]", fontsize=9)
        fig.suptitle("Sardoba 2D Nonlinear Displacement Time Series (2015-2020, dashed = May 1, 2020 breach)", fontsize=12)
        plt.tight_layout()
        ts_png = out_dir / "sardoba_timeseries_AH_and_G2.png"
        fig.savefig(ts_png, bbox_inches="tight")
        plt.close(fig)
        summary["timeseries_png"] = ts_png.name
        summary["landmarks"] = {
            k: {"vel_up_mmyr": v["vel_up_mmyr"], "vel_ew_mmyr": v["vel_ew_mmyr"]}
            for k, v in prof["label_ts"].items()
        }

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="16 m SBAS and 2D Up/EW processor for saved Zarr stacks")
    ap.add_argument("--site", required=True, help="Site key in configs/burst_sites.json")
    ap.add_argument("--asc-dir", default=None, help="Directory containing ASC .zarr stack")
    ap.add_argument("--desc-dir", default=None, help="Directory containing DESC .zarr stack")
    ap.add_argument("--config", default=None, help="Path to configs/burst_sites.json")
    ap.add_argument("--out-dir", default="/kaggle/working/sbas_2d_outputs", help="Output directory")
    ap.add_argument("--max-days", type=int, default=60, help="Max temporal baseline in days")
    ap.add_argument("--max-bperp", type=float, default=180.0, help="Max perpendicular baseline in meters")
    ap.add_argument("--max-neighbors", type=int, default=3, help="Max short-baseline neighbors per date")
    ap.add_argument("--downsample-m", type=int, default=16, help="Output SBAS grid spacing in meters")
    ap.add_argument("--vel-end-date", default=None, help="Optional cutoff YYYY-MM-DD for linear rate (e.g. 2020-04-30)")
    ap.add_argument("--coh-min", type=float, default=0.35, help="Minimum mean coherence for 2D output")
    ap.add_argument("--pair-batch-size", type=int, default=0, help="Pairs per IFG and unwrap block (0: whole orbit)")
    ap.add_argument("--checkpoint-dir", type=Path, help="Stage Zarr locally and cache unwrapped LOS blocks here")
    ap.add_argument("--resume-dir", type=Path, help="Optional read-only checkpoint directory from a prior run")
    args = ap.parse_args()
    if args.pair_batch_size < 0 or (args.checkpoint_dir and not args.pair_batch_size):
        ap.error("Use a positive --pair-batch-size for checkpoints")
    if args.resume_dir and not args.checkpoint_dir:
        ap.error("--resume-dir requires --checkpoint-dir")
    from sbas_pairs import local_stack

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config) if args.config else repo_root / "configs" / "burst_sites.json"
    cfg = json.loads(cfg_path.read_text())
    site_cfg = cfg["sites"][args.site]
    out_dir = Path(args.out_dir) / args.site
    out_dir.mkdir(parents=True, exist_ok=True)

    vel_end = args.vel_end_date
    if vel_end is None and args.site == "sardoba_breach_2020":
        vel_end = "2020-04-30"

    ds_by_orbit: dict[str, xr.Dataset] = {}
    for orbit, raw_dir in [("ASC", args.asc_dir), ("DESC", args.desc_dir)]:
        if not raw_dir:
            continue
        cached_nc = out_dir / f"{args.site}_{orbit}_sbas_{args.downsample_m}m.nc"
        if Path(raw_dir).suffix == ".nc":
            cached_nc = Path(raw_dir)
            if not cached_nc.is_file():
                raise FileNotFoundError(cached_nc)
        if cached_nc.exists():
            print(f"Found cached {orbit} SBAS NetCDF: {cached_nc} (skipping SBAS recompute)")
            ds_raw = xr.open_dataset(cached_nc)
            expected = {"site": args.site, "orbit": orbit, "downsample_m": args.downsample_m,
                        "inversion": SBAS_INVERSION, "max_days": args.max_days,
                        "max_bperp": args.max_bperp, "max_neighbors": args.max_neighbors}
            if any(ds_raw.attrs.get(k) != v for k, v in expected.items()):
                raise SystemExit(f"Incompatible SBAS cache {cached_nc}. Use a fresh --out-dir.")
            if ds_raw.attrs["vel_end_date"] != (vel_end or str(ds_raw.date.values[-1])[:10]):
                raise SystemExit(f"Different velocity period in {cached_nc}. Use a fresh --out-dir.")
        else:
            zarr_path = find_zarr_dir(Path(raw_dir), hint=orbit)
            print(f"Found {orbit} Zarr: {zarr_path}")
            with local_stack(zarr_path, args.checkpoint_dir is not None) as (source, fingerprint):
                res = run_orbit_sbas(
                    zarr_dir=source, site_cfg=site_cfg, site_key=args.site, orbit=orbit, out_dir=out_dir,
                    max_days=args.max_days, max_bperp=args.max_bperp, max_neighbors=args.max_neighbors,
                    downsample_m=args.downsample_m, vel_end_date=vel_end,
                    pair_batch_size=args.pair_batch_size, checkpoint_dir=args.checkpoint_dir,
                    resume_dir=args.resume_dir, source_hash=fingerprint,
                )
            ds_raw = res["ds"]
            del res
        ds_by_orbit[orbit] = detrend_sbas_planar_ramp(ds_raw, site_cfg, args.site)
        del ds_raw

    summary: dict[str, Any] = {"site": args.site, "vel_end_date": vel_end, "orbits": list(ds_by_orbit.keys())}
    summary["inversion"] = SBAS_INVERSION
    summary["orbit_qc"] = {
        orbit: {k: int(ds.attrs[k]) for k in ("n_pairs", "candidate_pixels", "incomplete_pixels",
                                              "disconnected_pixels", "connected_pixels", "unreferenced_pairs")}
        for orbit, ds in ds_by_orbit.items()
    }
    for orbit, ds in ds_by_orbit.items():
        summary["orbit_qc"][orbit]["unresolved_dates"] = json.loads(ds.attrs.get("trend_unresolved_dates", "null"))
    if "ASC" in ds_by_orbit and "DESC" in ds_by_orbit:
        ds_2d = decompose_2d_up_ew(
            ds_by_orbit["ASC"], ds_by_orbit["DESC"], site_cfg, args.site, out_dir, coh_min=args.coh_min
        )
        fig_summary = make_sbas_2d_figures(ds_2d, site_cfg, args.site, out_dir)
        summary.update(fig_summary)

    (out_dir / f"{args.site}_sbas_2d_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SBAS 2D SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
