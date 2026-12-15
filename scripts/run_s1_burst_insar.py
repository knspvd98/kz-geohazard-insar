#!/usr/bin/env python3
"""
Full-resolution Sentinel-1 burst PS/DS-InSAR pipeline using InSAR.dev.

Designed for bounded scratch space (e.g. Kaggle /tmp + /kaggle/working):
  1. Queries ASF DAAC for exact Sentinel-1 VV BURST granules covering the site.
  2. Downloads and geocodes one burst ID at a time in scratch space (--work-dir),
     cropping directly to the site bbox into a compact Zarr v3 stack, then
     immediately deletes the raw burst files to keep /tmp usage bounded.
  3. Runs ESD burst-to-burst alignment (when >1 burst), PS stability indexing,
     PS-masked elevation+planar atmospheric detrending, and complex-domain rate +
     DEM error estimation (fit1d, plus optional fit1d_network PS/DS arc network).
  4. Exports a merged, reference-anchored NetCDF summary, GeoTIFF rasters,
     metadata JSON, and a quick-look diagnostic PNG.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import xarray as xr


def _disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total / (1024**2)


def _earthdata_creds() -> tuple[str | None, str | None]:
    user = os.environ.get("EARTHDATA_USER") or os.environ.get("EARTHDATA_USERNAME")
    pwd = os.environ.get("EARTHDATA_PASS") or os.environ.get("EARTHDATA_PASSWORD")
    if user and pwd:
        return user, pwd
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        sc = UserSecretsClient()
        user = sc.get_secret("EARTHDATA_USER")
        pwd = sc.get_secret("EARTHDATA_PASS")
        if user and pwd:
            return user, pwd
    except Exception:
        pass
    return None, None


def query_shared_bursts(
    burst_ids: list[str],
    bbox_wgs84: list[float],
    flight_direction: str,
    start: str,
    end: str,
    max_dates: int | None = None,
) -> tuple[dict[str, list[str]], list[str]]:
    """Query ASF for all requested burst IDs and intersect on common dates."""
    from insardev_toolkit.ASF import asf_search

    w, s, e, n = bbox_wgs84
    wkt = f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"
    results = asf_search.search(
        start=start,
        end=end,
        intersectsWith=wkt,
        flightDirection=flight_direction,
        platform="SENTINEL-1",
        processingLevel="BURST",
        polarization="VV",
        beamMode="IW",
    )

    by_burst_date: dict[str, dict[str, str]] = {bid: {} for bid in burst_ids}
    for r in results:
        props = r.geojson()["properties"]
        fbid = (props.get("burst") or {}).get("fullBurstID")
        if fbid not in by_burst_date:
            continue
        date_str = str(props.get("startTime", ""))[:10]
        fid = props.get("fileID")
        if not date_str or not fid:
            continue
        # Keep first granule per calendar date to avoid duplicate frames
        by_burst_date[fbid].setdefault(date_str, fid)

    for bid in burst_ids:
        print(f"  Catalog [{bid}]: {len(by_burst_date[bid])} unique dates in {start}..{end}")

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_burst_date.values())))
    if not common_dates:
        raise RuntimeError(f"No common acquisition dates across bursts {burst_ids} in {start}..{end}")

    if max_dates is not None and len(common_dates) > max_dates:
        # Keep the latest contiguous window (avoids aliasing from sparse decimation)
        common_dates = common_dates[-max_dates:]
        print(f"  Trimmed to latest {len(common_dates)} contiguous dates: {common_dates[0]}..{common_dates[-1]}")

    selected = {bid: [by_burst_date[bid][d] for d in common_dates] for bid in burst_ids}
    return selected, common_dates


def build_zarr_stack(
    burst_files: dict[str, list[str]],
    common_dates: list[str],
    ref_date: str,
    bbox_wgs84: list[float],
    epsg: int,
    resolution: tuple[float, float],
    work_dir: Path,
    zarr_dir: Path,
    download_jobs: int = 8,
    transform_jobs: int | None = None,
    transform_scheduler: str = "sequential",
    keep_raw: bool = False,
) -> None:
    """Download and geocode one burst ID at a time into a single Zarr v3 store."""
    from insardev_pygmtsar import S1
    from insardev_toolkit import ASF, Tiles

    user, pwd = _earthdata_creds()
    if user:
        print(f"  Earthdata login active ({user[:3]}***)")
        asf = ASF(username=user, password=pwd)
    else:
        print("  No Earthdata credentials found; using InSAR.dev cache proxy")
        asf = ASF()

    dem_dir = work_dir / "dem"
    dem_dir.mkdir(parents=True, exist_ok=True)
    dem_path = str(dem_dir / "dem.vrt")
    zarr_dir.parent.mkdir(parents=True, exist_ok=True)

    for idx, (bid, file_ids) in enumerate(burst_files.items()):
        burst_zarr_dir = zarr_dir / bid
        if (burst_zarr_dir / "zarr.json").exists():
            try:
                existing_dates = len(xr.open_zarr(str(burst_zarr_dir)).coords["date"])
            except Exception:
                existing_dates = 0
            if existing_dates >= max(1, len(file_ids) - 10):
                print(
                    f"\n[Burst {idx + 1}/{len(burst_files)}] {bid}: already in {zarr_dir} "
                    f"({existing_dates} dates), skipping."
                )
                continue
            shutil.rmtree(burst_zarr_dir, ignore_errors=True)

        t0 = time.perf_counter()
        raw_dir = work_dir / f"raw_{bid}"
        raw_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n[Burst {idx + 1}/{len(burst_files)}] {bid}: "
            f"downloading {len(file_ids)} scenes ({common_dates[0]}..{common_dates[-1]}) "
            f"| free /tmp: {_disk_free_gb(work_dir):.1f} GB"
        )
        asf.download(str(raw_dir), file_ids, n_jobs=download_jobs, skip_exist=True)
        # Retry pass for any bursts that timed out during ASF on-the-fly extraction
        s1_probe = S1(str(raw_dir))
        n_got = len(s1_probe.df) if getattr(s1_probe, "df", None) is not None else 0
        if n_got < len(file_ids):
            print(f"  Retry pass: {len(file_ids) - n_got} missing scene(s), re-fetching with skip_exist=True...")
            asf.download(str(raw_dir), file_ids, n_jobs=max(2, download_jobs // 2), skip_exist=True)
        print(f"  Raw burst disk size: {_dir_size_mb(raw_dir):.1f} MB ({time.perf_counter() - t0:.1f}s)")

        s1_scan = S1(str(raw_dir))
        print(f"  Preparing Copernicus GLO-30 DEM -> {dem_path}")
        Tiles().download_dem(s1_scan, provider="GLO", filename=dem_path, skip_exist=True)

        s1 = S1(str(raw_dir), DEM=dem_path)
        t1 = time.perf_counter()
        append_flag = zarr_dir.exists() and any(zarr_dir.iterdir())
        print(
            f"  Geocoding {bid} -> {zarr_dir} (ref={ref_date}, epsg={epsg}, "
            f"res={resolution}, scheduler={transform_scheduler}, append={append_flag})"
        )
        s1.transform(
            str(zarr_dir),
            ref=ref_date,
            epsg=epsg,
            resolution=resolution,
            remove_topo_phase=True,
            remove_tidal_phase=True,
            bbox=bbox_wgs84,
            overwrite=True,
            append=append_flag,
            n_jobs=transform_jobs,
            scheduler=transform_scheduler,
        )
        print(
            f"  Transform done in {time.perf_counter() - t1:.1f}s "
            f"| Zarr size: {_dir_size_mb(zarr_dir):.1f} MB"
        )

        del s1, s1_scan, s1_probe
        gc.collect()
        if not keep_raw:
            shutil.rmtree(raw_dir, ignore_errors=True)
            print(f"  Cleaned {raw_dir} | free /tmp: {_disk_free_gb(work_dir):.1f} GB")


def _merge_batch_to_da(batch_obj: Any, var_name: str | None, multi_burst: bool) -> xr.DataArray:
    obj = batch_obj.dissolve() if multi_burst else batch_obj
    ds = obj.to_dataset()
    if isinstance(ds, xr.DataArray):
        da = ds
    else:
        key = var_name if (var_name and var_name in ds.data_vars) else list(ds.data_vars)[0]
        da = ds[key]
    if hasattr(da, "compute"):
        da = da.compute()
    return da


def _reference_offset(
    vel_da: xr.DataArray,
    coh_da: xr.DataArray,
    ref_lonlat: list[float],
    ref_radius_m: float,
    epsg: int,
    coh_min: float = 0.50,
) -> tuple[float, int]:
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    rx, ry = tr.transform(ref_lonlat[0], ref_lonlat[1])
    xs = vel_da["x"].values
    ys = vel_da["y"].values
    dist2 = (xs[None, :] - rx) ** 2 + (ys[:, None] - ry) ** 2
    mask = (dist2 <= ref_radius_m**2) & np.isfinite(vel_da.values) & (coh_da.values >= coh_min)
    n_px = int(mask.sum())
    if n_px < 15:
        mask = (dist2 <= (ref_radius_m * 2.0) ** 2) & np.isfinite(vel_da.values) & (coh_da.values >= 0.35)
        n_px = int(mask.sum())
    if n_px == 0:
        return 0.0, 0
    return float(np.nanmedian(vel_da.values[mask])), n_px


def run_insar_analysis(
    zarr_dir: Path,
    site_cfg: dict[str, Any],
    orbit_cfg: dict[str, Any],
    site_key: str,
    orbit: str,
    out_dir: Path,
    ref_date: str | None = None,
    step_dv: float = 1.0,
    run_network: bool = False,
    extract_dam_ts: bool = True,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Load geocoded Zarr stack, align bursts, detrend atmosphere, fit velocity & export."""
    logging.getLogger("distributed").setLevel(logging.CRITICAL)
    import rioxarray  # noqa: F401 - registers .rio accessor on xarray objects
    from dask.distributed import Client
    from insardev import Stack

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    client = Client(n_workers=2, threads_per_worker=2, memory_limit="10GB", silence_logs="CRITICAL")
    try:
        stack = Stack().load(str(zarr_dir)).chunk2d("8MB")
        burst_keys = sorted(stack.keys())
        multi_burst = len(burst_keys) > 1
        sample_ds = stack[burst_keys[0]]
        stack_dates = [str(d)[:10] for d in sample_ds["date"].values]
        print(
            f"\n[Analyze] Loaded {len(burst_keys)} burst(s): {burst_keys} "
            f"| {len(stack_dates)} dates ({stack_dates[0]}..{stack_dates[-1]})"
        )

        if multi_burst:
            align_ref_idx = stack_dates.index(ref_date) if (ref_date and ref_date in stack_dates) else 0
            print(
                f"  Running ESD burst-to-burst phase alignment "
                f"(ref idx={align_ref_idx}, date={stack_dates[align_ref_idx]})..."
            )
            stack = stack.align(ref=align_ref_idx).chunk2d("8MB")

        print("  Computing PS stability index (psfunction)...")
        psf = stack.psfunction().compute()
        psf_da = _merge_batch_to_da(psf, None, multi_burst)

        # Pick adaptive PS threshold so trend2d has dense stable scatterers across every burst
        ps_thresh = 1.0
        for cand in (1.5, 1.2, 1.0, 0.85):
            n_ps = int(np.sum(np.isfinite(psf_da.values) & (psf_da.values > cand)))
            if n_ps >= 5000:
                ps_thresh = cand
                break

        # Include elevation covariate only where relief is significant (avoids flat-plain collinearity)
        ele_probe = _merge_batch_to_da(stack.transform()[["ele"]], "ele", multi_burst).values
        ele_std = float(np.nanstd(ele_probe)) if np.isfinite(ele_probe).any() else 0.0
        covars = ("northing", "easting", "ele") if ele_std >= 25.0 else ("northing", "easting")
        print(
            f"  Atmospheric detrending ({'+'.join(covars)}, ele_std={ele_std:.1f} m) "
            f"using PS > {ps_thresh} (n={n_ps:,} px)..."
        )
        trend = stack.where(psf > ps_thresh).trend2d(*covars).compute()

        # Replace any unresolved NaN date in trend with 0 so no acquisition date is wiped out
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
            print(f"  Filled {nan_dates_fixed} unresolved trend2d NaN entries with 0.0 to preserve all dates.")

        stack = stack.detrend(trend).chunk2d("8MB")

        max_dv = float(orbit_cfg.get("max_dv_mmyr", 100.0))
        print(f"  Running per-pixel complex phase fit1d (max_dv=±{max_dv} mm/yr, step_dv={step_dv})...")
        t_fit = time.perf_counter()
        model = stack.fit1d(
            0.0, max_dh=25.0, max_dv=max_dv, step_dh=8.0, step_dv=step_dv
        ).compute()
        print(f"  fit1d finished in {time.perf_counter() - t_fit:.1f}s")

        vel_raw_b = model[["velocity"]].displacement_los(stack.transform()).multiply(1000.0)
        dem_err_b = model[["height"]].displacement_los(stack.transform()).multiply(-1.0)
        inc_b = stack.incidence()
        look_b = stack.look()
        ele_b = stack.transform()[["ele"]]

        vel_raw_da = _merge_batch_to_da(vel_raw_b, "velocity", multi_burst).astype(np.float32)
        coh_da = _merge_batch_to_da(model[["coherence"]], "coherence", multi_burst).astype(np.float32)
        rmse_da = _merge_batch_to_da(model[["rmse"]], "rmse", multi_burst).astype(np.float32)
        dem_err_da = _merge_batch_to_da(dem_err_b, "height", multi_burst).astype(np.float32)
        inc_deg_da = (_merge_batch_to_da(inc_b, "incidence", multi_burst) * (180.0 / np.pi)).astype(np.float32)
        look_deg_da = _merge_batch_to_da(look_b, "look", multi_burst).astype(np.float32)
        ele_da = _merge_batch_to_da(ele_b, "ele", multi_burst).astype(np.float32)
        psf_merged = psf_da.reindex_like(vel_raw_da, method="nearest").astype(np.float32)

        epsg = int(site_cfg["epsg"])
        ref_offset, ref_npx = _reference_offset(
            vel_raw_da,
            coh_da,
            site_cfg["ref_lonlat"],
            float(site_cfg.get("ref_radius_m", 600.0)),
            epsg=epsg,
        )
        vel_rel_da = (vel_raw_da - ref_offset).astype(np.float32)
        print(
            f"  Reference anchor ({site_cfg['ref_lonlat']}): offset={ref_offset:+.2f} mm/yr "
            f"({ref_npx} coherent pixels)"
        )

        out_vars: dict[str, xr.DataArray] = {
            "vel_los_mmyr": vel_rel_da,
            "vel_los_raw_mmyr": vel_raw_da,
            "coherence": coh_da,
            "rmse_rad": rmse_da,
            "dem_err_m": dem_err_da,
            "ps_index": psf_merged,
            "incidence_deg": inc_deg_da,
            "look_az_deg": look_deg_da,
            "ele_m": ele_da,
        }

        net_summary = None
        if run_network:
            t_net = time.perf_counter()
            print(f"  Running PS/DS arc-network fit1d_network (max_dv=±{max_dv} mm/yr, step_dv={step_dv})...")
            try:
                model_net = stack.chunk2d("8MB").fit1d_network(
                    threshold=0.5, max_dh=25.0, max_dv=max_dv, step_dh=8.0, step_dv=step_dv
                ).compute()
                v_net_b = model_net[["velocity"]].displacement_los(stack.transform()).multiply(1000.0)
                v_net_raw = _merge_batch_to_da(v_net_b, "velocity", multi_burst).reindex_like(
                    vel_raw_da, method="nearest"
                ).astype(np.float32)
                c_net = _merge_batch_to_da(model_net[["coherence"]], "coherence", multi_burst).reindex_like(
                    vel_raw_da, method="nearest"
                ).astype(np.float32)
                net_off, net_ref_n = _reference_offset(
                    v_net_raw, c_net, site_cfg["ref_lonlat"], float(site_cfg.get("ref_radius_m", 600.0)), epsg
                )
                out_vars["vel_net_mmyr"] = (v_net_raw - net_off).astype(np.float32)
                out_vars["coh_net"] = c_net
                net_valid = int(np.isfinite(v_net_raw.values).sum())
                net_summary = {
                    "runtime_s": round(time.perf_counter() - t_net, 1),
                    "valid_pixels": net_valid,
                    "ref_offset_mmyr": round(net_off, 3),
                    "ref_pixels": net_ref_n,
                }
                print(f"  fit1d_network solved {net_valid:,} PS/DS pixels in {net_summary['runtime_s']}s")
            except Exception as exc:
                print(f"  WARNING: fit1d_network failed ({exc}); keeping fit1d outputs.")
                net_summary = {"error": str(exc)}

        out_ds = xr.Dataset(out_vars)
        out_ds.attrs.update(
            {
                "site": site_key,
                "orbit": orbit,
                "epsg": epsg,
                "n_dates": len(stack_dates),
                "date_start": stack_dates[0],
                "date_end": stack_dates[-1],
                "ref_offset_mmyr": ref_offset,
                "ref_pixels": ref_npx,
                "bursts": ",".join(burst_keys),
            }
        )

        prefix = f"{site_key}_{orbit}"
        nc_path = out_dir / f"{prefix}_los.nc"
        try:
            enc = {k: {"zlib": True, "complevel": 4} for k in out_ds.data_vars}
            out_ds.to_netcdf(nc_path, encoding=enc)
        except Exception:
            out_ds.to_netcdf(nc_path)

        # Save GeoTIFF rasters for GIS/QGIS and downstream 2D scripts
        vel_tif = out_dir / f"{prefix}_vel_los.tif"
        coh_tif = out_dir / f"{prefix}_coh.tif"
        vel_rel_da.rio.write_crs(f"EPSG:{epsg}").rio.to_raster(vel_tif, compress="DEFLATE")
        coh_da.rio.write_crs(f"EPSG:{epsg}").rio.to_raster(coh_tif, compress="DEFLATE")

        # Optional: extract compact per-date unwrapped displacement time series on coherent pixels
        ts_path = None
        if extract_dam_ts:
            ts_path = _export_coherent_timeseries(
                stack=stack,
                model=model,
                coh_da=coh_da,
                epsg=epsg,
                ref_lonlat=site_cfg["ref_lonlat"],
                ref_radius_m=float(site_cfg.get("ref_radius_m", 600.0)),
                out_path=out_dir / f"{prefix}_coherent_ts.nc",
            )

        # Diagnostic summary stats & PNG preview
        good = np.isfinite(vel_rel_da.values) & (coh_da.values >= 0.55)
        preview_png = out_dir / f"{prefix}_preview.png"
        _save_preview_png(
            vel_da=vel_rel_da,
            coh_da=coh_da,
            site_cfg=site_cfg,
            orbit=orbit,
            n_dates=len(stack_dates),
            date_range=f"{stack_dates[0]} .. {stack_dates[-1]}",
            out_png=preview_png,
        )

        meta = {
            "site": site_key,
            "orbit": orbit,
            "epsg": epsg,
            "bursts": burst_keys,
            "n_dates": len(stack_dates),
            "dates": stack_dates,
            "grid_shape": [int(vel_rel_da.sizes["y"]), int(vel_rel_da.sizes["x"])],
            "pixel_spacing_m": [
                round(float(abs(np.median(np.diff(vel_rel_da["y"].values)))), 2),
                round(float(abs(np.median(np.diff(vel_rel_da["x"].values)))), 2),
            ],
            "ps_detrend_threshold": ps_thresh,
            "ref_lonlat": site_cfg["ref_lonlat"],
            "ref_offset_mmyr": round(ref_offset, 3),
            "ref_pixels": ref_npx,
            "coherent_pixels_ge_055": int(good.sum()),
            "coh_median_all": round(float(np.nanmedian(coh_da.values)), 3),
            "vel_p05_mmyr": round(float(np.nanpercentile(vel_rel_da.values[good], 5)), 2) if good.any() else None,
            "vel_p50_mmyr": round(float(np.nanpercentile(vel_rel_da.values[good], 50)), 2) if good.any() else None,
            "vel_p95_mmyr": round(float(np.nanpercentile(vel_rel_da.values[good], 95)), 2) if good.any() else None,
            "incidence_deg_median": round(float(np.nanmedian(inc_deg_da.values)), 2),
            "look_az_deg_median": round(float(np.nanmedian(look_deg_da.values)), 2),
            "network_model": net_summary,
            "files": {
                "los_nc": str(nc_path.name),
                "vel_tif": str(vel_tif.name),
                "coh_tif": str(coh_tif.name),
                "dam_ts_nc": str(ts_path.name) if ts_path else None,
                "preview_png": str(preview_png.name),
            },
            "analysis_runtime_s": round(time.perf_counter() - t0, 1),
        }
        meta_path = out_dir / f"{prefix}_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"\n  Saved outputs to {out_dir}:")
        print(f"    - {nc_path.name} ({nc_path.stat().st_size / 1024**2:.1f} MB)")
        print(f"    - {vel_tif.name} ({vel_tif.stat().st_size / 1024**2:.1f} MB)")
        if ts_path:
            print(f"    - {ts_path.name} ({ts_path.stat().st_size / 1024**2:.1f} MB)")
        print(f"    - {preview_png.name}")
        return meta
    finally:
        client.close()


def _export_coherent_timeseries(
    stack: Any,
    model: Any,
    coh_da: xr.DataArray,
    epsg: int,
    ref_lonlat: list[float],
    ref_radius_m: float,
    out_path: Path,
    coh_min: float = 0.60,
    max_points: int = 120_000,
) -> Path | None:
    """Export per-date LOS displacement time series (mix) for all coherent pixels across the scene."""
    import traceback

    try:
        mix_b = stack.mix(model, ref=0).displacement_los(stack.transform()).multiply(1000.0)
        ds_mix = mix_b.to_dataset(polarization="VV")
        da = ds_mix["VV"]

        coh_aligned = coh_da.reindex_like(da.isel(date=0), method="nearest").values
        used_coh = coh_min
        mask = np.isfinite(coh_aligned) & (coh_aligned >= used_coh)
        # Keep NetCDF size bounded on huge urban scenes by tightening threshold if needed
        while int(mask.sum()) > max_points and used_coh < 0.85:
            used_coh = round(used_coh + 0.05, 2)
            mask = np.isfinite(coh_aligned) & (coh_aligned >= used_coh)
        if int(mask.sum()) < 500:
            used_coh = 0.45
            mask = np.isfinite(coh_aligned) & (coh_aligned >= used_coh)

        iy, ix = np.where(mask)
        if len(iy) == 0:
            return None
        print(
            f"  Extracting per-date mix() time series for {len(iy):,} pixels "
            f"(coherence >= {used_coh:.2f})..."
        )

        xs = da["x"].values
        ys = da["y"].values
        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        rx, ry = tr.transform(ref_lonlat[0], ref_lonlat[1])

        # Compute in a single pass so Dask evaluates mean_date(resid) once per spatial chunk
        arr = da.compute().values  # (date, y, x)
        pts = arr[:, iy, ix].astype(np.float32)

        ref_dist2 = (xs[ix] - rx) ** 2 + (ys[iy] - ry) ** 2
        ref_idx = ref_dist2 <= ref_radius_m**2
        if int(ref_idx.sum()) >= 10:
            ref_ts = np.nanmedian(pts[:, ref_idx], axis=1, keepdims=True)
            pts = pts - ref_ts

        ts_ds = xr.Dataset(
            {
                "disp_los_mm": (("date", "point"), pts),
                "x": (("point",), xs[ix].astype(np.float64)),
                "y": (("point",), ys[iy].astype(np.float64)),
                "coherence": (("point",), coh_aligned[iy, ix].astype(np.float32)),
            },
            coords={"date": da["date"].values},
            attrs={
                "epsg": epsg,
                "coh_threshold": used_coh,
                "n_points": int(len(iy)),
                "ref_points": int(ref_idx.sum()),
            },
        )
        try:
            ts_ds.to_netcdf(out_path, encoding={"disp_los_mm": {"zlib": True, "complevel": 4}})
        except Exception:
            ts_ds.to_netcdf(out_path)
        return out_path
    except Exception as exc:
        print(f"  WARNING: coherent time-series export skipped ({exc})")
        traceback.print_exc(limit=3)
        return None


def _save_preview_png(
    vel_da: xr.DataArray,
    coh_da: xr.DataArray,
    site_cfg: dict[str, Any],
    orbit: str,
    n_dates: int,
    date_range: str,
    out_png: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epsg = int(site_cfg["epsg"])
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)

    xs = vel_da["x"].values
    ys = vel_da["y"].values
    coh_plot = 0.55 if n_dates < 80 else 0.45
    vel = np.where(coh_da.values >= coh_plot, vel_da.values, np.nan)
    coh = coh_da.values

    # Normalize orientation to south-bottom / north-top for origin='lower'
    if ys[0] > ys[-1]:
        ys = ys[::-1]
        vel = vel[::-1, :]
        coh = coh[::-1, :]
    extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]

    vlim = 60.0 if "sardoba" in site_cfg.get("aoi_geojson", "") else 35.0
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=170)

    # Panel 1: Full-AOI LOS velocity
    im0 = axes[0].imshow(
        vel, origin="lower", extent=extent, cmap="RdBu", vmin=-vlim, vmax=vlim, interpolation="nearest"
    )
    axes[0].set_title(
        f"{site_cfg['title']} [{orbit}]\nLOS velocity (coh >= {coh_plot:.2f}) | n={n_dates}", fontsize=10
    )
    plt.colorbar(im0, ax=axes[0], shrink=0.82, label="LOS velocity [mm/yr]")

    # Panel 2: Model coherence
    im1 = axes[1].imshow(
        coh, origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest"
    )
    axes[1].set_title(f"Temporal coherence ({date_range})", fontsize=10)
    plt.colorbar(im1, ax=axes[1], shrink=0.82, label="Coherence")

    # Panel 3: Zoom on primary dam / breach zone
    zw, zs, ze, zn = site_cfg["zoom_bbox_wgs84"]
    zx0, zy0 = tr.transform(zw, zs)
    zx1, zy1 = tr.transform(ze, zn)
    im2 = axes[2].imshow(
        vel, origin="lower", extent=extent, cmap="RdBu", vmin=-vlim, vmax=vlim, interpolation="nearest"
    )
    axes[2].set_xlim(min(zx0, zx1), max(zx0, zx1))
    axes[2].set_ylim(min(zy0, zy1), max(zy0, zy1))
    axes[2].set_title("Zoom on dam crest / target zone", fontsize=10)
    plt.colorbar(im2, ax=axes[2], shrink=0.82, label="LOS velocity [mm/yr]")

    # Overlay reference point & breach location (if applicable)
    rx, ry = tr.transform(*site_cfg["ref_lonlat"])
    for ax in axes:
        ax.scatter([rx], [ry], marker="s", s=36, facecolors="none", edgecolors="black", lw=1.4, label="Ref")
        if site_cfg.get("breach_lonlat"):
            bx, by = tr.transform(*site_cfg["breach_lonlat"])
            ax.scatter([bx], [by], marker="*", s=110, c="yellow", edgecolors="black", lw=0.8, label="Breach")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
    axes[2].legend(loc="upper right", fontsize=8, framealpha=0.85)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-resolution Sentinel-1 burst PS/DS processor (InSAR.dev)")
    ap.add_argument("--site", required=True, help="Site key in configs/burst_sites.json")
    ap.add_argument("--orbit", required=True, choices=["ASC", "DESC"], help="Orbit direction")
    ap.add_argument("--config", default=None, help="Path to burst_sites.json")
    ap.add_argument("--pilot", action="store_true", help="Use shorter pilot date range from config")
    ap.add_argument("--start", default=None, help="Override start date YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="Override end date YYYY-MM-DD")
    ap.add_argument("--max-dates", type=int, default=None, help="Keep at most latest N common dates")
    ap.add_argument("--ref-date", default=None, help="Explicit reference date YYYY-MM-DD (default: mid-stack)")
    ap.add_argument("--resolution", default="12,4", help="Output UTM resolution dy,dx in meters (default: 12,4)")
    ap.add_argument("--step-dv", type=float, default=1.0, help="Velocity search step in mm/yr (default: 1.0)")
    ap.add_argument("--network", action="store_true", help="Also run fit1d_network PS/DS arc network")
    ap.add_argument("--skip-transform", action="store_true", help="Skip download/transform and use existing Zarr")
    ap.add_argument("--zarr-dir", default=None, help="Explicit path to geocoded Zarr store")
    ap.add_argument("--work-dir", default="/tmp/s1_burst_work", help="Ephemeral scratch directory for raw bursts")
    ap.add_argument("--out-dir", default="/kaggle/working/s1_outputs", help="Persistent output directory")
    ap.add_argument("--download-jobs", type=int, default=8, help="Parallel ASF download threads")
    ap.add_argument(
        "--transform-scheduler",
        default="sequential",
        choices=["sequential", "threading", "loky"],
        help="S1.transform scheduler (sequential avoids joblib pickling OOM on >100-date stacks)",
    )
    ap.add_argument("--keep-raw", action="store_true", help="Do not delete raw bursts from work-dir")
    ap.add_argument("--no-dam-ts", action="store_true", help="Skip per-date dam pixel time-series export")
    ap.add_argument("--tar-zarr", action="store_true", help="Archive .zarr into a single .zarr.tar and remove unpacked chunks (fast Kaggle output)")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config) if args.config else repo_root / "configs" / "burst_sites.json"
    cfg = json.loads(cfg_path.read_text())
    if args.site not in cfg["sites"]:
        raise SystemExit(f"Unknown site '{args.site}'. Available: {list(cfg['sites'])}")
    site_cfg = cfg["sites"][args.site]
    if args.orbit not in site_cfg["orbits"]:
        raise SystemExit(f"Orbit '{args.orbit}' not configured for '{args.site}'. Available: {list(site_cfg['orbits'])}")
    orbit_cfg = site_cfg["orbits"][args.orbit]

    res_parts = [float(v.strip()) for v in args.resolution.split(",")]
    if len(res_parts) != 2:
        raise SystemExit("--resolution must be dy,dx (e.g. 12,4)")
    resolution = (res_parts[0], res_parts[1])

    start = args.start or (orbit_cfg["pilot_start"] if args.pilot else orbit_cfg["default_start"])
    end = args.end or (orbit_cfg["pilot_end"] if args.pilot else orbit_cfg["default_end"])

    work_dir = Path(args.work_dir) / f"{args.site}_{args.orbit}"
    out_dir = Path(args.out_dir) / f"{args.site}_{args.orbit}"
    zarr_dir = Path(args.zarr_dir) if args.zarr_dir else (out_dir / f"{args.site}_{args.orbit}.zarr")

    print(f"=== {site_cfg['title']} | {args.orbit} | {start} .. {end} ===")
    print(f"  Bursts     : {orbit_cfg['bursts']}")
    print(f"  EPSG / Res : {site_cfg['epsg']} / {resolution} m (dy, dx)")
    print(f"  Scratch    : {work_dir} (free {_disk_free_gb(work_dir):.1f} GB)")
    print(f"  Output     : {out_dir} (free {_disk_free_gb(out_dir):.1f} GB)")

    ref_date = args.ref_date
    if not args.skip_transform:
        burst_files, common_dates = query_shared_bursts(
            burst_ids=orbit_cfg["bursts"],
            bbox_wgs84=site_cfg["bbox_wgs84"],
            flight_direction=orbit_cfg["flight_direction"],
            start=start,
            end=end,
            max_dates=args.max_dates,
        )
        if ref_date is None:
            ref_date = common_dates[len(common_dates) // 2]
        elif ref_date not in common_dates:
            raise SystemExit(f"--ref-date {ref_date} not in common dates ({common_dates[0]}..{common_dates[-1]})")
        print(f"  Common dates: {len(common_dates)} ({common_dates[0]}..{common_dates[-1]}) | ref={ref_date}")

        build_zarr_stack(
            burst_files=burst_files,
            common_dates=common_dates,
            ref_date=ref_date,
            bbox_wgs84=site_cfg["bbox_wgs84"],
            epsg=int(site_cfg["epsg"]),
            resolution=resolution,
            work_dir=work_dir,
            zarr_dir=zarr_dir,
            download_jobs=args.download_jobs,
            transform_scheduler=args.transform_scheduler,
            keep_raw=args.keep_raw,
        )
    else:
        print(f"  Skipping download/transform; reading existing Zarr at {zarr_dir}")
        if not zarr_dir.exists():
            raise SystemExit(f"Zarr store not found: {zarr_dir}")

    meta = run_insar_analysis(
        zarr_dir=zarr_dir,
        site_cfg=site_cfg,
        orbit_cfg=orbit_cfg,
        site_key=args.site,
        orbit=args.orbit,
        out_dir=out_dir,
        ref_date=ref_date,
        step_dv=args.step_dv,
        run_network=args.network,
        extract_dam_ts=(not args.no_dam_ts),
        repo_root=repo_root,
    )
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in meta.items() if k != "dates"}, indent=2))

    if args.tar_zarr and zarr_dir.exists():
        import tarfile

        tar_path = zarr_dir.with_suffix(".zarr.tar")
        t_tar = time.perf_counter()
        print(f"\nArchiving {zarr_dir.name} -> {tar_path.name} ...")
        with tarfile.open(tar_path, "w") as tf:
            tf.add(zarr_dir, arcname=zarr_dir.name)
        shutil.rmtree(zarr_dir, ignore_errors=True)
        print(f"  Archived in {time.perf_counter() - t_tar:.1f}s ({tar_path.stat().st_size / 1024**2:.1f} MB); unpacked Zarr removed.")


if __name__ == "__main__":
    main()
