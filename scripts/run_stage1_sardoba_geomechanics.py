#!/usr/bin/env python3
"""
Stage 1 — Sardoba Dam Geomechanics, Water Load & Slope Stability Pipeline (Modules 2 & 3).

Runs directly on the validated Stage 0 16 m 2D SBAS NetCDF (`sardoba_breach_2020_sbas_2d_16m.nc`)
at $0 cost (no paid APIs, no auth required):

  Module 2 (Multi-Sensor Water Load & Masking, 2015-2020):
    - Queries Microsoft Planetary Computer STAC (free SAS signing, no AWS requester-pays)
      for BOTH Landsat-8 C2 L2 (2015-2016) and Sentinel-2 L2A (2016-2020).
    - Clips strictly to the Sardoba reservoir interior polygon (constructed from A->H crest).
    - Computes NDWI water-surface area A(t) [km^2] and a clean 16 m reservoir water mask.
    - Builds an empirical hypsometric area-elevation-volume curve A(H), V(H) from the
      WGS84-ellipsoid Copernicus GLO-30 DEM (`ele_m`) in the 16 m NetCDF -> H(t) [m] & V(t) [km^3].
    - Queries NASA SlideRule (`sliderule.icesat2.atl06p`) for ICESat-2 water elevations (2018-2020).

  Module 3 (Geomechanics, Hovmoller, Elastic Unloading, HST & Slope Stability):
    - Masked 16 m 2D SBAS maps (Up & EW) removing noisy reservoir water pixels.
    - Along-crest (A->H, 28.5 km) Terzaghi primary+secondary consolidation model,
      Hovmoller space-time diagrams (Up & residuals), differential settlement gradient |dV/dS|,
      and angular distortion beta.
    - Boussinesq elastic half-space unloading model for the May 1, 2020 water loss compared
      against observed post-breach InSAR rebound along A->H.
    - Free ERA5 daily meteorology (Open-Meteo Archive API: temperature, precipitation, wind).
    - Hydrostatic-Season-Time (HST) regression with moving-block bootstrap 95% CIs at A..H + G2.
    - 2D Limit-Equilibrium Slope Stability (pySlope + Simplified Bishop) across H_w/H_dam,
      pore pressure r_u, and the observed 2015-2020 water-level time series FS(t).
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
import pyproj
from scipy.ndimage import binary_erosion
from scipy.optimize import curve_fit
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import transform as shp_transform
import xarray as xr

SITE_NAME = "sardoba_breach_2020"
EPSG = 32642
BREACH_DATE = "2020-05-01"
BREACH_LONLAT = (68.4210, 40.3365)
REF_LONLAT = (68.41625, 40.30225)
REF_RADIUS_M = 600.0
BBOX_RESERVOIR_WGS84 = (68.410, 40.270, 68.515, 40.390)

SARDOBA_WAYPOINTS: List[Tuple[str, float, float]] = [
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

KEY_STATIONS: Dict[str, Tuple[float, float]] = {
    "A": (68.4383, 40.2950),
    "B": (68.4210, 40.3335),
    "G2_Breach": BREACH_LONLAT,
    "C": (68.4216, 40.3599),
    "D": (68.4576, 40.3602),
    "E": (68.4920, 40.3802),
    "F": (68.5035, 40.3800),
    "G": (68.5038, 40.3155),
    "H": (68.4982, 40.2760),
}

PC_STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SAS_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href="
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = "Mozilla/5.0 (compatible; KZ-GeoInSAR/1.0; +https://github.com/knspvd98/kz-geohazard-insar)"


def find_sbas_nc(explicit_path: Optional[str] = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Explicit --nc-path not found: {p}")

    target_name = "sardoba_breach_2020_sbas_2d_16m.nc"
    for root in [Path("/kaggle/input"), Path("/kaggle/working"), Path(".")]:
        if not root.exists():
            continue
        matches = list(root.rglob(target_name))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find {target_name} under /kaggle/input, /kaggle/working, or cwd. "
        "Attach Kaggle Dataset 'kz-s1-sardoba-sbas-16m' or pass --nc-path."
    )


def dates_to_years(dates: Sequence[str]) -> np.ndarray:
    t0 = datetime.strptime(str(dates[0])[:10], "%Y-%m-%d").toordinal()
    return np.array(
        [(datetime.strptime(str(d)[:10], "%Y-%m-%d").toordinal() - t0) / 365.25 for d in dates],
        dtype=np.float64,
    )


def dates_to_ord(dates: Sequence[str]) -> np.ndarray:
    return np.array(
        [datetime.strptime(str(d)[:10], "%Y-%m-%d").toordinal() for d in dates],
        dtype=np.float64,
    )


def build_reservoir_polygon_utm(epsg: int = EPSG, inward_buffer_m: float = -120.0) -> Tuple[Polygon, Polygon]:
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    ring_wgs84 = [(lon, lat) for _, lon, lat in SARDOBA_WAYPOINTS] + [
        (SARDOBA_WAYPOINTS[0][1], SARDOBA_WAYPOINTS[0][2])
    ]
    poly_full = shp_transform(tr, Polygon(ring_wgs84))
    poly_inner = poly_full.buffer(inward_buffer_m)
    if poly_inner.is_empty:
        poly_inner = poly_full
    return poly_full, poly_inner


def polygon_mask_on_grid(poly_utm: Polygon, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    verts = np.asarray(poly_utm.exterior.coords)
    return MplPath(verts).contains_points(pts).reshape(len(ys), len(xs))


def _http_json(url: str, payload: Optional[dict] = None, timeout: int = 35) -> dict:
    headers = {"User-Agent": USER_AGENT}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _sign_pc_href(href: str) -> str:
    signed = _http_json(PC_SAS_SIGN + urllib.parse.quote(href, safe=""), timeout=20)
    return str(signed["href"])


def _deduplicate_monthly_stac(items: List[dict], max_per_month: int = 2) -> List[dict]:
    by_ym: Dict[str, List[dict]] = {}
    for it in items:
        dt = str(it.get("properties", {}).get("datetime", ""))[:7]
        if len(dt) == 7:
            by_ym.setdefault(dt, []).append(it)
    selected: List[dict] = []
    for ym in sorted(by_ym.keys()):
        bucket = sorted(by_ym[ym], key=lambda f: f.get("properties", {}).get("eo:cloud_cover", 100.0))
        selected.extend(bucket[:max_per_month])
    selected.sort(key=lambda f: str(f.get("properties", {}).get("datetime", "")))
    return selected


def fetch_optical_water_series(
    bbox_wgs84: Tuple[float, float, float, float],
    poly_inner_utm: Polygon,
    sbas_xs: np.ndarray,
    sbas_ys: np.ndarray,
    start_iso: str = "2015-05-01",
    end_iso: str = "2020-12-31",
    max_cloud: float = 15.0,
    max_scenes: int = 90,
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Query Microsoft Planetary Computer STAC (Landsat-8 C2 L2 + Sentinel-2 L2A)
    with free SAS token signing to build A(t) [km^2] and a 16 m water mask.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds

    all_records: List[dict] = []
    high_water_accum = np.zeros((len(sbas_ys), len(sbas_xs)), dtype=np.int32)
    high_water_count = 0

    dx = float(np.median(np.diff(sbas_xs)))
    dy = float(np.median(np.diff(sbas_ys)))
    if dy > 0:
        dst_ys_flip = True
        dst_transform = from_origin(float(sbas_xs[0]) - abs(dx) / 2.0, float(sbas_ys[-1]) + abs(dy) / 2.0, abs(dx), abs(dy))
    else:
        dst_ys_flip = False
        dst_transform = from_origin(float(sbas_xs[0]) - abs(dx) / 2.0, float(sbas_ys[0]) + abs(dy) / 2.0, abs(dx), abs(dy))

    # Planetary Computer asset keys: Landsat uses green/nir08, Sentinel-2 uses B03/B08
    queries = [
        ("landsat-c2-l2", "green", "nir08", start_iso, "2017-03-31", 1, True),
        ("sentinel-2-l2a", "B03", "B08", "2016-01-01", end_iso, 2, False),
    ]

    poly_mask_sbas = polygon_mask_on_grid(poly_inner_utm, sbas_xs, sbas_ys)
    px_area_km2 = (abs(dx) * abs(dy)) / 1e6

    for coll, k_g, k_nir, q_start, q_end, per_m, is_landsat in queries:
        try:
            res = _http_json(
                PC_STAC_SEARCH,
                payload={
                    "collections": [coll],
                    "bbox": list(bbox_wgs84),
                    "datetime": f"{q_start}T00:00:00Z/{q_end}T23:59:59Z",
                    "limit": 250,
                    "query": {"eo:cloud_cover": {"lt": max_cloud}},
                },
                timeout=35,
            )
            feats = res.get("features", [])
        except Exception as exc:
            print(f"  [PC STAC] Warning: {coll} query failed ({exc}); skipping.")
            continue

        full_cov = [
            f for f in feats
            if f.get("bbox")
            and f["bbox"][0] <= bbox_wgs84[0] + 0.01
            and f["bbox"][1] <= bbox_wgs84[1] + 0.01
            and f["bbox"][2] >= bbox_wgs84[2] - 0.01
            and f["bbox"][3] >= bbox_wgs84[3] - 0.01
        ]
        chosen = _deduplicate_monthly_stac(full_cov, max_per_month=per_m)[:max_scenes]
        print(f"  [PC STAC] {coll}: {len(feats)} found -> {len(chosen)} monthly cloud-free scenes selected")

        for it in chosen:
            dt_iso = str(it["properties"]["datetime"])[:10]
            cloud = float(it["properties"].get("eo:cloud_cover", np.nan))
            assets = it.get("assets", {})
            if k_g not in assets or k_nir not in assets:
                continue
            try:
                href_g = _sign_pc_href(assets[k_g]["href"])
                href_n = _sign_pc_href(assets[k_nir]["href"])
                with rasterio.open(href_g) as src_g, rasterio.open(href_n) as src_n:
                    b_src = transform_bounds("EPSG:4326", src_g.crs, *bbox_wgs84)
                    win = from_bounds(*b_src, transform=src_g.transform).round_offsets().round_lengths()
                    g_raw = src_g.read(1, window=win).astype(np.float32)
                    n_raw = src_n.read(
                        1,
                        window=from_bounds(*b_src, transform=src_n.transform).round_offsets().round_lengths(),
                        out_shape=g_raw.shape,
                        resampling=Resampling.bilinear,
                    ).astype(np.float32)
                    src_win_tr = src_g.window_transform(win)
                    src_crs = src_g.crs
                    g_scale = float(src_g.scales[0]) if src_g.scales else 1.0
                    g_off = float(src_g.offsets[0]) if src_g.offsets else 0.0
                    n_scale = float(src_n.scales[0]) if src_n.scales else 1.0
                    n_off = float(src_n.offsets[0]) if src_n.offsets[0] else 0.0

                if is_landsat:
                    # Landsat C2 L2 surface reflectance scale=2.75e-5, offset=-0.2
                    if g_scale == 1.0 and np.nanmax(g_raw) > 500.0:
                        g_scale, g_off = 2.75e-5, -0.2
                        n_scale, n_off = 2.75e-5, -0.2
                    g_arr = np.where(g_raw > 0, g_raw * g_scale + g_off, np.nan)
                    n_arr = np.where(n_raw > 0, n_raw * n_scale + n_off, np.nan)
                else:
                    g_arr = np.where(g_raw > 0, g_raw / 10000.0, np.nan)
                    n_arr = np.where(n_raw > 0, n_raw / 10000.0, np.nan)

                valid_px = np.isfinite(g_arr) & np.isfinite(n_arr) & (g_arr > 0.0) & (n_arr > 0.0)
                ndwi = np.full_like(g_arr, np.nan, dtype=np.float32)
                ndwi[valid_px] = (g_arr[valid_px] - n_arr[valid_px]) / np.maximum(1e-4, g_arr[valid_px] + n_arr[valid_px])

                ndwi_sbas = np.full((len(sbas_ys), len(sbas_xs)), np.nan, dtype=np.float32)
                reproject(
                    source=ndwi,
                    destination=ndwi_sbas,
                    src_transform=src_win_tr,
                    src_crs=src_crs,
                    dst_transform=dst_transform,
                    dst_crs=f"EPSG:{EPSG}",
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
                if dst_ys_flip:
                    ndwi_sbas = ndwi_sbas[::-1, :]

                in_res_valid = poly_mask_sbas & np.isfinite(ndwi_sbas)
                cov_frac = float(in_res_valid.sum()) / max(1, int(poly_mask_sbas.sum()))
                if cov_frac < 0.80:
                    continue

                water_px = in_res_valid & (ndwi_sbas > 0.02)
                area_km2 = float(water_px.sum()) * px_area_km2 / max(0.80, cov_frac)

                all_records.append(
                    {
                        "date": dt_iso,
                        "sensor": "L8" if is_landsat else "S2",
                        "cloud_pct": round(cloud, 2),
                        "water_area_km2": round(area_km2, 3),
                        "valid_cov_frac": round(cov_frac, 3),
                    }
                )
                if "2018-01-01" <= dt_iso < BREACH_DATE and area_km2 >= 30.0:
                    high_water_accum += water_px.astype(np.int32)
                    high_water_count += 1
            except Exception as exc:
                print(f"    Skip {coll} {dt_iso}: {exc}")
                continue

    if not all_records:
        return pd.DataFrame(columns=["date", "sensor", "cloud_pct", "water_area_km2", "valid_cov_frac"]), None

    df = pd.DataFrame(all_records).sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    water_mask = (high_water_accum >= max(1, int(0.35 * high_water_count))) if high_water_count > 0 else None
    return df, water_mask


def build_hypsometric_curve(
    ele_m: np.ndarray,
    poly_inner_mask: np.ndarray,
    dx_m: float,
    dy_m: float,
) -> Dict[str, Any]:
    vals = ele_m[poly_inner_mask & np.isfinite(ele_m)].astype(np.float64)
    if len(vals) < 100:
        raise RuntimeError("Too few valid DEM pixels inside reservoir polygon for hypsometric curve.")

    px_area_km2 = (abs(dx_m) * abs(dy_m)) / 1e6
    z_min = float(np.percentile(vals, 0.5))
    z_max = float(np.percentile(vals, 99.8))
    levels = np.linspace(z_min, z_max, 250)
    areas_km2 = np.array([float(np.sum(vals <= h)) * px_area_km2 for h in levels], dtype=np.float64)
    dh = np.diff(levels)
    dv_km3 = 0.5 * (areas_km2[:-1] + areas_km2[1:]) * dh * 1e-3
    vols_km3 = np.concatenate([[0.0], np.cumsum(dv_km3)])

    return {
        "levels_m": levels,
        "areas_km2": areas_km2,
        "volumes_km3": vols_km3,
        "basin_floor_m": round(z_min, 2),
        "basin_rim_m": round(z_max, 2),
        "max_area_km2": round(float(areas_km2[-1]), 2),
        "max_volume_km3": round(float(vols_km3[-1]), 3),
    }


def apply_hypsometric_lookup(df_water: pd.DataFrame, hypso: Dict[str, Any]) -> pd.DataFrame:
    out = df_water.copy()
    if out.empty:
        out["water_level_m"] = np.nan
        out["volume_km3"] = np.nan
        return out
    areas = out["water_area_km2"].to_numpy(dtype=np.float64)
    out["water_level_m"] = np.round(np.interp(areas, hypso["areas_km2"], hypso["levels_m"]), 2)
    out["volume_km3"] = np.round(np.interp(areas, hypso["areas_km2"], hypso["volumes_km3"]), 4)
    return out


def select_icesat2_water_segments(segments: pd.DataFrame) -> pd.DataFrame:
    """Keep ATL06-SR centers on interior SCL water pixels near the overpass date."""
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.windows import Window

    accepted = []
    for date, points in segments.groupby("date", sort=True):
        day = pd.Timestamp(date)
        start = (day - pd.Timedelta(days=5)).date()
        end = (day + pd.Timedelta(days=5)).date()
        result = _http_json(PC_STAC_SEARCH, payload={
            "collections": ["sentinel-2-l2a"],
            "bbox": list(BBOX_RESERVOIR_WGS84),
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "limit": 50,
        })
        candidates = []
        for scene in result.get("features", []):
            scene_date = scene["properties"]["datetime"][:10]
            if (date < BREACH_DATE) != (scene_date < BREACH_DATE) or "SCL" not in scene.get("assets", {}):
                continue
            gap = abs((pd.Timestamp(scene_date) - day).days)
            candidates.append((gap, scene["properties"].get("eo:cloud_cover", 100), scene["id"], scene_date, scene))

        for _, _, scene_id, scene_date, scene in sorted(candidates, key=lambda item: item[:3]):
            try:
                href = _sign_pc_href(scene["assets"]["SCL"]["href"])
                with rasterio.open(href) as src:
                    transform = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                    x, y = transform.transform(points.geometry.x.to_numpy(), points.geometry.y.to_numpy())
                    rows, cols = (np.asarray(indices) for indices in rowcol(src.transform, x, y))
                    r0, c0 = int(rows.min()) - 1, int(cols.min()) - 1
                    window = Window(c0, r0, int(cols.max()) - c0 + 2, int(rows.max()) - r0 + 2)
                    scl = src.read(1, window=window, boundless=True, fill_value=0)
            except (OSError, ValueError) as exc:
                print(f"  [ICESat-2 water mask] {scene_id}: {type(exc).__name__}")
                continue

            water = binary_erosion(scl == 6, structure=np.ones((3, 3), dtype=bool))
            over_water = water[rows - r0, cols - c0]
            if over_water.sum() >= 5:
                accepted.append(points.loc[over_water].assign(water_mask_date=scene_date, water_mask_scene=scene_id))
                break

    if not accepted:
        return segments.iloc[:0]
    return pd.concat(accepted)


def fetch_icesat2_sliderule(
    poly_inner_utm: Polygon,
    start_iso: str = "2018-10-14",
    end_iso: str = "2020-12-31",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Query SlideRule ATL06-SR elevations and report the outcome of each filter."""
    empty = pd.DataFrame(columns=["date", "icesat2_h_m", "n_pts", "std_m", "water_mask_date", "water_mask_scene"])
    diagnostics: Dict[str, Any] = {}
    try:
        from sliderule import icesat2  # type: ignore

        icesat2.init("slideruleearth.io", verbose=False, rethrow=True)
        tr_inv = pyproj.Transformer.from_crs(f"EPSG:{EPSG}", "EPSG:4326", always_xy=True).transform
        # CMR rejects polygons whose exterior ring is clockwise.
        poly_wgs = orient(shp_transform(tr_inv, poly_inner_utm.simplify(150.0)), sign=1.0)
        region = [{"lon": float(x), "lat": float(y)} for x, y in poly_wgs.exterior.coords]

        parms = {
            "poly": region,
            "t0": f"{start_iso}T00:00:00Z",
            "t1": f"{end_iso}T23:59:59Z",
            # Sardoba water returns in ATL03 RGT 760 have land confidence, so verify water via SCL below.
            "srt": getattr(icesat2, "SRT_LAND", 0),
            "cnf": getattr(icesat2, "CNF_SURFACE_HIGH", 4),
            "len": 40.0,
            "res": 20.0,
            "ats": 10.0,
        }
        gdf = icesat2.atl06p(parms)
        diagnostics["n_segments_returned"] = 0 if gdf is None else len(gdf)
        if gdf is None or len(gdf) == 0:
            return empty, dict(diagnostics, status="no_segments")

        gdf = gdf.copy()
        if "time" in gdf.columns:
            gdf["date"] = pd.to_datetime(gdf["time"]).dt.strftime("%Y-%m-%d")
        else:
            gdf["date"] = pd.to_datetime(gdf.index).strftime("%Y-%m-%d")

        gdf = gdf[np.isfinite(gdf["h_mean"]) & (gdf["h_mean"] > 180.0) & (gdf["h_mean"] < 300.0)]
        diagnostics["n_segments_after_height_filter"] = len(gdf)
        if gdf.empty:
            return empty, dict(diagnostics, status="no_segments_after_height_filter")

        gdf = select_icesat2_water_segments(gdf)
        diagnostics["n_segments_over_water"] = len(gdf)
        if gdf.empty:
            return empty, dict(diagnostics, status="no_optical_water_match")

        df_agg = (
            gdf.groupby(["date", "water_mask_date", "water_mask_scene"], as_index=False)
            .agg(icesat2_h_m=("h_mean", "median"), n_pts=("h_mean", "count"), std_m=("h_mean", "std"))
            .sort_values("date")
            .reset_index(drop=True)
        )[empty.columns]
        return df_agg, dict(diagnostics, status="ok")
    except Exception as exc:
        print(f"  [ICESat-2 SlideRule] {type(exc).__name__}: {exc}")
        return empty, dict(diagnostics, status="error", error_type=type(exc).__name__)


def match_icesat2_to_optical(df_icesat: pd.DataFrame, df_water: pd.DataFrame) -> pd.DataFrame:
    """Pair ellipsoidal water levels within five days and on the same side of the breach."""
    laser = df_icesat.copy()
    optical = df_water.loc[df_water["water_level_m"].notna(), ["date", "water_level_m"]].rename(
        columns={"date": "optical_date", "water_level_m": "optical_level_m"}
    )
    laser["date"] = pd.to_datetime(laser["date"]).astype("datetime64[ns]")
    laser["icesat2_h_m"] = pd.to_numeric(laser["icesat2_h_m"])
    optical["optical_date"] = pd.to_datetime(optical["optical_date"]).astype("datetime64[ns]")
    optical["optical_level_m"] = pd.to_numeric(optical["optical_level_m"])
    breach = pd.Timestamp(BREACH_DATE)
    laser["post_breach"] = laser["date"] >= breach
    optical["post_breach"] = optical["optical_date"] >= breach
    paired = pd.merge_asof(
        laser.sort_values("date"), optical.sort_values("optical_date"), by="post_breach",
        left_on="date", right_on="optical_date", tolerance=pd.Timedelta(days=5), direction="nearest",
    ).drop(columns="post_breach")
    paired["optical_offset_days"] = (paired["optical_date"] - paired["date"]).dt.days.astype("Int64")
    paired["icesat2_minus_optical_m"] = (paired["icesat2_h_m"] - paired["optical_level_m"]).round(3)
    paired["date"] = paired["date"].dt.strftime("%Y-%m-%d")
    paired["optical_date"] = paired["optical_date"].dt.strftime("%Y-%m-%d")
    return paired


def fetch_era5_meteorology(
    lat: float = BREACH_LONLAT[1],
    lon: float = BREACH_LONLAT[0],
    start_iso: str = "2015-05-01",
    end_iso: str = "2020-12-31",
) -> pd.DataFrame:
    url = (
        f"{OPEN_METEO_ARCHIVE}?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_iso}&end_date={end_iso}"
        f"&daily=temperature_2m_mean,precipitation_sum,wind_speed_10m_max,"
        f"wind_gusts_10m_max,wind_direction_10m_dominant&timezone=UTC"
    )
    data = _http_json(url, timeout=30)
    daily = data.get("daily", {})
    return pd.DataFrame(
        {
            "date": daily.get("time", []),
            "temp_c": np.asarray(daily.get("temperature_2m_mean", []), dtype=np.float64),
            "precip_mm": np.asarray(daily.get("precipitation_sum", []), dtype=np.float64),
            "wind_max_ms": np.asarray(daily.get("wind_speed_10m_max", []), dtype=np.float64) / 3.6,
            "wind_gust_ms": np.asarray(daily.get("wind_gusts_10m_max", []), dtype=np.float64) / 3.6,
            "wind_dir_deg": np.asarray(daily.get("wind_direction_10m_dominant", []), dtype=np.float64),
        }
    )


def _consolidation_law(t: np.ndarray, amp: float, tau: float, v_sec: float) -> np.ndarray:
    return amp * (1.0 - np.exp(-t / np.maximum(0.05, tau))) + v_sec * t


def compute_boussinesq_unloading(
    ele_m: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    water_mask: Optional[np.ndarray],
    crest_xy: np.ndarray,
    h_pre_m: float,
    h_post_m: float,
    e_gpa: float = 15.0,
    nu: float = 0.25,
) -> np.ndarray:
    """Compute Boussinesq elastic vertical rebound [mm] along crest stations
    due to sudden water unloading from `h_pre_m` to `h_post_m` after May 1, 2020.
    """
    rho_g = 9810.0  # N/m^3
    E_pa = e_gpa * 1e9
    prefactor = (1.0 - nu ** 2) / (math.pi * E_pa)

    if water_mask is None or not (np.isfinite(h_pre_m) and np.isfinite(h_post_m) and h_pre_m > h_post_m):
        return np.full(len(crest_xy), np.nan)

    # Subsample water pixels by factor 4 for fast Green's function integration.
    sub_mask = water_mask[::4, ::4] & np.isfinite(ele_m[::4, ::4])
    if not sub_mask.any():
        return np.full(len(crest_xy), np.nan)

    xs_s = xs[::4]
    ys_s = ys[::4]
    XX, YY = np.meshgrid(xs_s, ys_s)
    dx_s = abs(float(np.median(np.diff(xs_s))))
    dy_s = abs(float(np.median(np.diff(ys_s))))
    cell_area = dx_s * dy_s

    wx = XX[sub_mask]
    wy = YY[sub_mask]
    wz = ele_m[::4, ::4][sub_mask].astype(np.float64)
    dh_w = np.maximum(0.0, h_pre_m - wz) - np.maximum(0.0, h_post_m - wz)
    # Upward unloading force P_i > 0 [N]
    loads_N = rho_g * dh_w * cell_area

    rebound_mm = np.zeros(len(crest_xy), dtype=np.float64)
    for i, (cx, cy) in enumerate(crest_xy):
        r = np.maximum(50.0, np.hypot(wx - cx, wy - cy))
        w_m = prefactor * float(np.sum(loads_N / r))
        rebound_mm[i] = w_m * 1000.0
    return rebound_mm


def extract_crest_spacetime(
    ds: xr.Dataset,
    water_mask: Optional[np.ndarray],
    h_pre_m: float,
    h_post_m: float,
    step_m: float = 100.0,
    swath_half_m: float = 65.0,
) -> Dict[str, Any]:
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{EPSG}", always_xy=True).transform
    crest_line = shp_transform(tr, LineString([(lon, lat) for _, lon, lat in SARDOBA_WAYPOINTS]))
    total_len = float(crest_line.length)
    dists_m = np.arange(0.0, total_len + 1.0, step_m)
    chainage_km = dists_m / 1000.0

    wp_chainage: Dict[str, float] = {}
    for name, lon, lat in SARDOBA_WAYPOINTS:
        pt = shp_transform(tr, LineString([(lon, lat), (lon, lat)]).centroid)
        wp_chainage[name] = float(crest_line.project(pt)) / 1000.0
    breach_pt = shp_transform(tr, LineString([BREACH_LONLAT, BREACH_LONLAT]).centroid)
    breach_km = float(crest_line.project(breach_pt)) / 1000.0

    xs = ds["x"].values.astype(np.float64)
    ys = ds["y"].values.astype(np.float64)
    dates = [str(d)[:10] for d in ds["date"].values]
    t_yr = dates_to_years(dates)
    pre_mask = np.array([d < BREACH_DATE for d in dates], dtype=bool)
    post_mask = ~pre_mask
    days_from_breach = dates_to_ord(dates) - datetime.fromisoformat(BREACH_DATE).toordinal()
    step_pre = (days_from_breach >= -45) & pre_mask
    step_post = (days_from_breach <= 90) & post_mask

    disp_up = ds["disp_up_mm"].values.astype(np.float32)
    disp_ew = ds["disp_ew_mm"].values.astype(np.float32)
    vel_up_grid = ds["vel_up_mmyr"].values.astype(np.float32)
    vel_ew_grid = ds["vel_ew_mmyr"].values.astype(np.float32)

    # Use the same coherent reference pixels for the Up series and elastic predictions.
    rx, ry = tr(*REF_LONLAT)
    in_reference = ((xs[None, :] - rx) ** 2 + (ys[:, None] - ry) ** 2) <= REF_RADIUS_M**2
    ref_mask = in_reference & np.isfinite(vel_up_grid)
    for key in ("coh_asc", "coh_desc"):
        if key in ds:
            ref_mask &= ds[key].values >= 0.45
    ref_y, ref_x = np.where(ref_mask[::4, ::4])
    ref_y, ref_x = ref_y * 4, ref_x * 4
    ref_series = np.zeros(len(dates), dtype=np.float32)
    if len(ref_x):
        ref_samples = disp_up[:, ref_y, ref_x]
        ref_series[:] = np.nan
        has_reference = np.isfinite(ref_samples).any(axis=1)
        ref_series[has_reference] = np.nanmedian(ref_samples[has_reference], axis=1)

    T, H, W = disp_up.shape
    N = len(dists_m)
    dx = abs(float(np.median(np.diff(xs))))
    dy = abs(float(np.median(np.diff(ys))))
    r_x = max(1, int(math.ceil(swath_half_m / dx)))
    r_y = max(1, int(math.ceil(swath_half_m / dy)))

    hov_up = np.full((T, N), np.nan, dtype=np.float32)
    hov_ew = np.full((T, N), np.nan, dtype=np.float32)
    hov_model = np.full((T, N), np.nan, dtype=np.float32)
    hov_resid = np.full((T, N), np.nan, dtype=np.float32)

    vel_up_prof = np.full(N, np.nan, dtype=np.float32)
    vel_ew_prof = np.full(N, np.nan, dtype=np.float32)
    cons_amp = np.full(N, np.nan, dtype=np.float32)
    cons_tau = np.full(N, np.nan, dtype=np.float32)
    cons_vsec = np.full(N, np.nan, dtype=np.float32)
    cons_r2 = np.full(N, np.nan, dtype=np.float32)
    post_pre_dv = np.full(N, np.nan, dtype=np.float32)
    obs_rebound_mm = np.full(N, np.nan, dtype=np.float32)
    n_step_pre = np.zeros(N, dtype=int)
    n_step_post = np.zeros(N, dtype=int)
    crest_xy = np.zeros((N, 2), dtype=np.float64)

    for i, s in enumerate(dists_m):
        pt = crest_line.interpolate(float(s))
        crest_xy[i] = [pt.x, pt.y]
        cx = int(np.argmin(np.abs(xs - pt.x)))
        cy = int(np.argmin(np.abs(ys - pt.y)))
        y1, y2 = max(0, cy - r_y), min(H, cy + r_y + 1)
        x1, x2 = max(0, cx - r_x), min(W, cx + r_x + 1)
        XX, YY = np.meshgrid(xs[x1:x2], ys[y1:y2])
        in_swath = ((XX - pt.x) ** 2 + (YY - pt.y) ** 2) <= (swath_half_m ** 2)
        if not in_swath.any():
            continue

        vu_patch = vel_up_grid[y1:y2, x1:x2][in_swath]
        ve_patch = vel_ew_grid[y1:y2, x1:x2][in_swath]
        if np.isfinite(vu_patch).any():
            vel_up_prof[i] = float(np.nanmedian(vu_patch))
        if np.isfinite(ve_patch).any():
            vel_ew_prof[i] = float(np.nanmedian(ve_patch))

        sub_u = disp_up[:, y1:y2, x1:x2][:, in_swath] - ref_series[:, None]
        sub_e = disp_ew[:, y1:y2, x1:x2][:, in_swath]
        valid_ep_u = np.isfinite(sub_u).any(axis=1)
        if valid_ep_u.any():
            hov_up[valid_ep_u, i] = np.nanmedian(sub_u[valid_ep_u], axis=1)
            hov_up[valid_ep_u, i] -= hov_up[valid_ep_u, i][0]
        valid_ep_e = np.isfinite(sub_e).any(axis=1)
        if valid_ep_e.any():
            hov_ew[valid_ep_e, i] = np.nanmedian(sub_e[valid_ep_e], axis=1)
            hov_ew[valid_ep_e, i] -= hov_ew[valid_ep_e, i][0]

        ok_pre = pre_mask & np.isfinite(hov_up[:, i])
        if ok_pre.sum() >= 15:
            tp = t_yr[ok_pre]
            yp = hov_up[ok_pre, i].astype(np.float64)
            try:
                p0 = [float(np.min(yp) * 0.6), 1.8, float((yp[-1] - yp[0]) / max(0.5, tp[-1] - tp[0]) * 0.3)]
                popt, _ = curve_fit(
                    _consolidation_law,
                    tp,
                    yp,
                    p0=p0,
                    bounds=([-600.0, 0.25, -80.0], [200.0, 10.0, 40.0]),
                    maxfev=2500,
                )
                pred_all = _consolidation_law(t_yr, *popt)
                hov_model[:, i] = pred_all.astype(np.float32)
                hov_resid[:, i] = hov_up[:, i] - hov_model[:, i]
                ss_res = float(np.sum((yp - _consolidation_law(tp, *popt)) ** 2))
                ss_tot = float(np.sum((yp - np.mean(yp)) ** 2)) + 1e-9
                cons_amp[i], cons_tau[i], cons_vsec[i] = float(popt[0]), float(popt[1]), float(popt[2])
                cons_r2[i] = float(max(0.0, 1.0 - ss_res / ss_tot))
            except Exception:
                pass

        ok_pre_late = ok_pre & (days_from_breach >= -1.5 * 365.25)
        ok_post = post_mask & np.isfinite(hov_up[:, i])
        if ok_pre_late.sum() >= 6 and ok_post.sum() >= 5:
            v_pre_late = float(np.polyfit(t_yr[ok_pre_late], hov_up[ok_pre_late, i], 1)[0])
            v_post = float(np.polyfit(t_yr[ok_post], hov_up[ok_post, i], 1)[0])
            post_pre_dv[i] = v_post - v_pre_late
        resid = hov_resid[:, i]
        pre_win = step_pre & np.isfinite(resid)
        post_win = step_post & np.isfinite(resid)
        n_step_pre[i], n_step_post[i] = pre_win.sum(), post_win.sum()
        if n_step_pre[i] >= 2 and n_step_post[i] >= 2:
            obs_rebound_mm[i] = np.median(resid[post_win]) - np.median(resid[pre_win])

    model_xy = np.vstack([crest_xy, np.column_stack([xs[ref_x], ys[ref_y]])])
    model = compute_boussinesq_unloading(ds["ele_m"].values, xs, ys, water_mask, model_xy, h_pre_m, h_post_m)
    mod_rebound_mm = model[:N]
    ref_rebound_mm = float(np.median(model[N:])) if len(ref_x) else np.nan
    relative_rebound_mm = mod_rebound_mm - ref_rebound_mm

    grad_100m = np.full(N, np.nan, dtype=np.float32)
    t_pre_span = float(t_yr[pre_mask].max() - t_yr[pre_mask].min()) if pre_mask.any() else 5.0
    for i in range(1, N - 1):
        if np.isfinite(vel_up_prof[i - 1]) and np.isfinite(vel_up_prof[i + 1]):
            dv = abs(float(vel_up_prof[i + 1] - vel_up_prof[i - 1]))
            grad_100m[i] = dv / ((2.0 * step_m) / 100.0)
    beta = (grad_100m * t_pre_span * 1e-3) / 100.0

    df_crest = pd.DataFrame(
        {
            "chainage_km": np.round(chainage_km, 3),
            "vel_up_mmyr": np.round(vel_up_prof, 2),
            "vel_ew_mmyr": np.round(vel_ew_prof, 2),
            "grad_mmyr_per_100m": np.round(grad_100m, 2),
            "angular_distortion_beta": beta,
            "cons_amp_mm": np.round(cons_amp, 2),
            "cons_tau_yr": np.round(cons_tau, 2),
            "cons_vsec_mmyr": np.round(cons_vsec, 2),
            "cons_r2": np.round(cons_r2, 3),
            "post_minus_pre_dv_mmyr": np.round(post_pre_dv, 2),
            "obs_breach_rebound_mm": np.round(obs_rebound_mm, 2),
            "n_step_pre": n_step_pre,
            "n_step_post": n_step_post,
            "boussinesq_rebound_mm": np.round(mod_rebound_mm, 2),
            "boussinesq_relative_rebound_mm": np.round(relative_rebound_mm, 2),
        }
    )

    return {
        "dates": dates,
        "t_yr": t_yr,
        "chainage_km": chainage_km,
        "wp_chainage": wp_chainage,
        "breach_km": breach_km,
        "crest_length_km": total_len / 1000.0,
        "reference_pixels": len(ref_x),
        "reference_rebound_mm": ref_rebound_mm,
        "step_pre_dates": np.asarray(dates)[step_pre].tolist(),
        "step_post_dates": np.asarray(dates)[step_post].tolist(),
        "hov_up": hov_up,
        "hov_ew": hov_ew,
        "hov_model": hov_model,
        "hov_resid": hov_resid,
        "df_crest": df_crest,
    }


def sample_station_ts(ds: xr.Dataset, lonlat: Tuple[float, float], radius_m: float = 80.0) -> Tuple[np.ndarray, np.ndarray]:
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{EPSG}", always_xy=True)
    sx, sy = tr.transform(lonlat[0], lonlat[1])
    xs = ds["x"].values.astype(np.float64)
    ys = ds["y"].values.astype(np.float64)
    cx = int(np.argmin(np.abs(xs - sx)))
    cy = int(np.argmin(np.abs(ys - sy)))
    dx = abs(float(np.median(np.diff(xs))))
    r = max(1, int(math.ceil(radius_m / dx)))
    H, W = len(ys), len(xs)
    y1, y2 = max(0, cy - r), min(H, cy + r + 1)
    x1, x2 = max(0, cx - r), min(W, cx + r + 1)
    XX, YY = np.meshgrid(xs[x1:x2], ys[y1:y2])
    m = ((XX - sx) ** 2 + (YY - sy) ** 2) <= (radius_m ** 2)
    sub_u = ds["disp_up_mm"].values[:, y1:y2, x1:x2][:, m]
    sub_e = ds["disp_ew_mm"].values[:, y1:y2, x1:x2][:, m]

    T = sub_u.shape[0]
    ts_u = np.full(T, np.nan, dtype=np.float64)
    ts_e = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        if np.isfinite(sub_u[t]).any():
            ts_u[t] = float(np.nanmedian(sub_u[t]))
        if np.isfinite(sub_e[t]).any():
            ts_e[t] = float(np.nanmedian(sub_e[t]))
    ok_u = np.isfinite(ts_u)
    if ok_u.any():
        ts_u[ok_u] -= ts_u[ok_u][0]
    ok_e = np.isfinite(ts_e)
    if ok_e.any():
        ts_e[ok_e] -= ts_e[ok_e][0]
    return ts_u, ts_e


def fit_hst_station(
    insar_dates: Sequence[str],
    disp_mm: np.ndarray,
    water_dates: Sequence[str],
    water_level_m: np.ndarray,
    temp_dates: Optional[Sequence[str]] = None,
    temp_c: Optional[np.ndarray] = None,
    n_boot: int = 300,
    block_len: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    pre_idx = np.array([str(d)[:10] < BREACH_DATE for d in insar_dates], dtype=bool)
    t_in = dates_to_ord(insar_dates)
    water = np.asarray(water_level_m, dtype=float)
    t_w = dates_to_ord(water_dates)
    pre_water = (t_w < datetime.fromisoformat(BREACH_DATE).toordinal()) & np.isfinite(water)
    t_w, water = t_w[pre_water], water[pre_water]
    order = np.argsort(t_w)
    t_w, water = t_w[order], water[order]
    if len(t_w) < 5:
        return {"hst_ok": False}

    # Carry the last pre-event observation for up to 30 days. Do not
    # interpolate across the breach or the long early optical gaps.
    right = np.searchsorted(t_w, t_in)
    previous = t_w[np.maximum(right-1, 0)]
    following = t_w[np.minimum(right, len(t_w)-1)]
    supported = (following == t_in) | (following - previous <= 60)
    ok = pre_idx & np.isfinite(disp_mm) & (t_in >= t_w[0]) & (t_in <= t_w[-1] + 30) & supported
    if ok.sum() < 15:
        return {"hst_ok": False}

    ti = t_in[ok]
    y = disp_mm[ok].astype(np.float64)
    y = y - y[0]
    t_yr = (ti - ti[0]) / 365.25
    n_obs = len(ti)

    X_time = np.column_stack([t_yr, np.log1p(t_yr)])
    h_raw = np.interp(ti, t_w, water)
    h_n = (h_raw - h_raw.mean()) / max(1e-3, h_raw.std())
    X_hydro = np.column_stack([h_n, h_n ** 2])

    sin_t = np.sin(2.0 * np.pi * t_yr)
    cos_t = np.cos(2.0 * np.pi * t_yr)
    if temp_dates is not None and temp_c is not None and len(temp_dates) >= 30:
        t_tmp = dates_to_ord(temp_dates)
        good_t = (t_tmp < datetime.fromisoformat(BREACH_DATE).toordinal()) & np.isfinite(temp_c)
        if good_t.sum() < 2:
            return {"hst_ok": False}
        tv = np.interp(ti, t_tmp[good_t], np.asarray(temp_c, dtype=np.float64)[good_t])
        tn = (tv - tv.mean()) / max(1.0, tv.std())
        X_seas = np.column_stack([tn, sin_t, cos_t])
    else:
        X_seas = np.column_stack([sin_t, cos_t])

    ones = np.ones((n_obs, 1))

    def _r2(X: np.ndarray, yv: np.ndarray) -> Tuple[float, np.ndarray]:
        sst = float(np.sum((yv - yv.mean()) ** 2)) + 1e-9
        beta = np.linalg.pinv(X) @ yv
        return float(max(0.0, 1.0 - np.sum((yv - X @ beta) ** 2) / sst)), beta

    Xf = np.hstack([ones, X_time, X_hydro, X_seas])
    r2_full, b_full = _r2(Xf, y)
    r2_nt, _ = _r2(np.hstack([ones, X_hydro, X_seas]), y)
    r2_nh, _ = _r2(np.hstack([ones, X_time, X_seas]), y)
    r2_ns, _ = _r2(np.hstack([ones, X_time, X_hydro]), y)

    rng = np.random.default_rng(seed)
    bl = max(2, min(block_len, n_obs // 4))
    n_blocks = int(math.ceil(n_obs / bl))
    b_t, b_h = [], []
    Xnt = np.hstack([ones, X_hydro, X_seas])
    Xnh = np.hstack([ones, X_time, X_seas])
    for _ in range(n_boot):
        starts = rng.integers(0, n_obs - bl + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n_obs]
        if len(np.unique(idx)) < Xf.shape[1] + 2 or np.ptp(t_yr[idx]) < 0.5 * np.ptp(t_yr):
            continue
        rf, _ = _r2(Xf[idx], y[idx])
        rnt, _ = _r2(Xnt[idx], y[idx])
        rnh, _ = _r2(Xnh[idx], y[idx])
        b_t.append(max(0.0, rf - rnt))
        b_h.append(max(0.0, rf - rnh))

    return {
        "hst_ok": True,
        "n_epochs": int(n_obs),
        "last_optical_date": datetime.fromordinal(int(t_w[-1])).date().isoformat(),
        "n_held_levels": int((ti > t_w[-1]).sum()),
        "r2_total": round(r2_full, 3),
        "delta_r2_time": round(max(0.0, r2_full - r2_nt), 3),
        "delta_r2_hydro": round(max(0.0, r2_full - r2_nh), 3),
        "delta_r2_thermal_seas": round(max(0.0, r2_full - r2_ns), 3),
        "ci95_dr2_time": [round(float(v), 3) for v in np.percentile(b_t, [2.5, 97.5])] if b_t else [None, None],
        "ci95_dr2_hydro": [round(float(v), 3) for v in np.percentile(b_h, [2.5, 97.5])] if b_h else [None, None],
        "y_pred_pre": (Xf @ b_full + disp_mm[ok][0]).tolist(),
        "ok_indices": np.where(ok)[0].tolist(),
    }


def bishop_simplified_fs(
    height_m: float = 28.8,
    slope_h_to_v: float = 2.5,
    gamma_kN_m3: float = 19.5,
    cohesion_kPa: float = 15.0,
    phi_deg: float = 24.0,
    ru: float = 0.20,
    water_ratio: float = 0.80,
    n_slices: int = 30,
) -> Dict[str, Any]:
    H = float(height_m)
    Ls = float(slope_h_to_v * H)
    tan_phi = math.tan(math.radians(phi_deg))
    ru_eff = float(np.clip(ru + 0.28 * (max(0.0, water_ratio) ** 1.5), 0.0, 0.72))

    def _surface_y(x: np.ndarray) -> np.ndarray:
        return np.where(x <= 0.0, 0.0, np.where(x < Ls, (H / Ls) * x, H))

    best_fs = 99.0
    best_circle = None

    for xc in np.linspace(-0.25 * Ls, 0.75 * Ls, 14):
        for yc in np.linspace(1.05 * H, 2.35 * H, 12):
            r_min = math.hypot(xc, yc)
            r_max = yc + 0.35 * H
            for R in np.linspace(max(H * 0.8, r_min * 0.92), r_max, 10):
                xs_probe = np.linspace(xc - R + 0.1, xc + R - 0.1, 180)
                y_circ = yc - np.sqrt(np.maximum(0.0, R ** 2 - (xs_probe - xc) ** 2))
                inside = _surface_y(xs_probe) > y_circ
                if inside.sum() < 12:
                    continue
                idx_in = np.where(inside)[0]
                x_left, x_right = xs_probe[idx_in[0]], xs_probe[idx_in[-1]]
                if x_right <= 0.25 * Ls or (x_right - x_left) < 0.45 * H:
                    continue

                edges = np.linspace(x_left, x_right, n_slices + 1)
                xm = 0.5 * (edges[:-1] + edges[1:])
                b = edges[1:] - edges[:-1]
                h_slice = np.maximum(0.0, _surface_y(xm) - (yc - np.sqrt(np.maximum(1e-6, R ** 2 - (xm - xc) ** 2))))
                W = gamma_kN_m3 * b * h_slice
                sin_a = np.clip((xm - xc) / R, -0.96, 0.96)
                cos_a = np.sqrt(np.maximum(1e-4, 1.0 - sin_a ** 2))
                driving = float(np.sum(W * sin_a))
                if driving <= 1e-3:
                    continue

                fs = 1.2
                for _ in range(15):
                    m_alpha = np.maximum(0.25, cos_a + (sin_a * tan_phi) / max(0.2, fs))
                    resisting = float(np.sum((cohesion_kPa * b + W * (1.0 - ru_eff) * tan_phi) / m_alpha))
                    fs_new = resisting / driving
                    if abs(fs_new - fs) < 1e-3:
                        fs = fs_new
                        break
                    fs = 0.5 * (fs + fs_new)

                if 0.15 < fs < best_fs:
                    best_fs = fs
                    best_circle = {"xc": float(xc), "yc": float(yc), "R": float(R), "x_left": float(x_left), "x_right": float(x_right)}

    return {"fs": round(float(best_fs), 3), "ru_eff": round(ru_eff, 3), "circle": best_circle, "engine": "bishop_simplified"}


def run_slope_stability_analysis(df_water: pd.DataFrame, hypso: Dict[str, Any]) -> Dict[str, Any]:
    pyslope_nominal_fs = None
    try:
        from pyslope import Material, Slope  # type: ignore

        s = Slope(height=28.8, angle=None, length=28.8 * 2.5)
        m = Material(unit_weight=19.5, friction_angle=24.0, cohesion=15.0, depth_to_bottom=35.0)
        s.set_materials(m)
        s.set_water_table(5.5)
        s.set_analysis_limits(s.get_top_coordinates()[0] - 5.0, s.get_bottom_coordinates()[0] + 5.0)
        s.update_analysis_options(slices=30, iterations=1200)
        s.analyse_slope()
        pyslope_nominal_fs = round(float(s.get_min_FOS()), 3)
        print(f"  [pySlope] Nominal high-pool FS = {pyslope_nominal_fs}")
    except Exception:
        pass

    water_ratios = np.linspace(0.10, 0.98, 12)
    ru_vals = np.linspace(0.00, 0.45, 12)
    fs_grid = np.zeros((len(ru_vals), len(water_ratios)), dtype=np.float64)
    for ir, ru in enumerate(ru_vals):
        for iw, wr in enumerate(water_ratios):
            fs_grid[ir, iw] = bishop_simplified_fs(ru=float(ru), water_ratio=float(wr))["fs"]

    # Derive observed water_ratio(t) from hypsometry if optical scenes exist
    fs_ts = []
    if not df_water.empty:
        z_floor = float(hypso["basin_floor_m"])
        z_rim = max(z_floor + 5.0, float(hypso["basin_rim_m"]))
        for _, row in df_water.iterrows():
            wr_t = float(np.clip((float(row["water_level_m"]) - z_floor) / (z_rim - z_floor), 0.05, 0.96))
            ru_t = 0.22 if str(row["date"]) >= "2020-03-01" and str(row["date"]) < BREACH_DATE else 0.12
            fs_t = bishop_simplified_fs(ru=ru_t, water_ratio=wr_t)["fs"]
            fs_ts.append({"date": str(row["date"]), "water_ratio": round(wr_t, 3), "fs": fs_t})

    return {
        "water_ratios": water_ratios.tolist(),
        "ru_vals": ru_vals.tolist(),
        "fs_grid": fs_grid.tolist(),
        "case_normal": bishop_simplified_fs(ru=0.08, water_ratio=0.65),
        "case_prebreach": bishop_simplified_fs(ru=0.35, water_ratio=0.92),
        "pyslope_nominal_fs": pyslope_nominal_fs,
        "fs_timeseries": fs_ts,
    }


def plot_masked_sbas_maps(ds: xr.Dataset, water_mask: np.ndarray, out_png: Path) -> None:
    xs = ds["x"].values
    ys = ds["y"].values
    vel_up = np.where(water_mask, np.nan, ds["vel_up_mmyr"].values)
    vel_ew = np.where(water_mask, np.nan, ds["vel_ew_mmyr"].values)

    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{EPSG}", always_xy=True)
    crest_xy = np.array([tr.transform(lon, lat) for _, lon, lat in SARDOBA_WAYPOINTS])
    bx, by = tr.transform(*BREACH_LONLAT)
    rx, ry = tr.transform(*REF_LONLAT)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=180, constrained_layout=True)
    extent = [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())]
    origin = "lower" if ys[1] > ys[0] else "upper"

    panels = [
        (axes[0], vel_up, "2D Vertical Velocity (Up) [mm/yr] — Water Masked", -65, 65),
        (axes[1], vel_ew, "2D East-West Velocity (+East) [mm/yr] — Water Masked", -25, 25),
    ]
    for ax, arr, title, vmin, vmax in panels:
        cmap_obj = plt.get_cmap("RdBu").copy()
        cmap_obj.set_bad(color="#DCEAF5")
        im = ax.imshow(arr, extent=extent, origin=origin, vmin=vmin, vmax=vmax, cmap=cmap_obj)
        ax.plot(crest_xy[:, 0], crest_xy[:, 1], color="#1F2937", lw=1.3, alpha=0.85, label="Dam crest (A->H)")
        ax.scatter([bx], [by], marker="*", s=160, color="#FACC15", edgecolor="black", lw=0.8, zorder=6, label="May 1, 2020 breach (G2)")
        ax.scatter([rx], [ry], marker="s", s=45, facecolors="none", edgecolor="black", lw=1.2, zorder=6, label="Reference")
        for lbl, lon, lat in SARDOBA_WAYPOINTS:
            if lbl in {"A", "B", "C", "D", "E", "F", "G", "H"}:
                wx, wy = tr.transform(lon, lat)
                ax.text(wx + 250, wy + 150, lbl, fontsize=8.5, fontweight="bold", color="#111827")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("UTM Easting [m] (EPSG:32642)", fontsize=9.5)
        ax.set_ylabel("UTM Northing [m]", fontsize=9.5)
        cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
        cb.set_label("mm/yr", fontsize=9)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    fig.suptitle("Sardoba Reservoir — 16 m 2D SBAS Deformation (NDWI Reservoir Mask Applied)", fontsize=12.5, fontweight="bold")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_hovmoller_consolidation(crest_data: Dict[str, Any], out_png: Path) -> None:
    dates_dt = pd.to_datetime(crest_data["dates"])
    ch_km = crest_data["chainage_km"]
    hov_up = crest_data["hov_up"]
    hov_resid = crest_data["hov_resid"]
    df_c = crest_data["df_crest"]
    wp_ch = crest_data["wp_chainage"]
    breach_km = crest_data["breach_km"]

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 11.5), dpi=180, sharex=True, gridspec_kw={"height_ratios": [1.35, 1.2, 1.0]}, constrained_layout=True)

    ax = axes[0]
    im1 = ax.pcolormesh(ch_km, dates_dt, hov_up, shading="auto", cmap="RdYlBu", vmin=-240, vmax=40)
    ax.axhline(pd.Timestamp(BREACH_DATE), color="black", ls="--", lw=1.4, label="May 1, 2020 breach")
    for lbl in ("A", "B", "C", "D", "E", "F", "G", "H"):
        if lbl in wp_ch:
            ax.axvline(wp_ch[lbl], color="#374151", lw=0.6, alpha=0.55)
            ax.text(wp_ch[lbl], dates_dt.max(), f" {lbl}", va="top", fontsize=8.5, fontweight="bold", color="#111827")
    ax.set_ylabel("Date", fontsize=10)
    ax.set_title(f"Cumulative Vertical Displacement Along the {crest_data['crest_length_km']:.1f} km Crest (A -> H)", fontsize=11, fontweight="bold")
    fig.colorbar(im1, ax=ax, pad=0.01).set_label("Disp. [mm]", fontsize=9)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    im2 = ax.pcolormesh(ch_km, dates_dt, hov_resid, shading="auto", cmap="coolwarm", vmin=-35, vmax=35)
    ax.axhline(pd.Timestamp(BREACH_DATE), color="black", ls="--", lw=1.4)
    ax.axvline(breach_km, color="black", ls=":", lw=1.2, label=f"Breach G2 ({breach_km:.2f} km)")
    ax.set_ylabel("Date", fontsize=10)
    ax.set_title("Non-Consolidation Residuals: Observed Up(s, t) minus Primary+Secondary Consolidation Model", fontsize=11, fontweight="bold")
    fig.colorbar(im2, ax=ax, pad=0.01).set_label("Residual [mm]", fontsize=9)
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[2]
    ax.plot(df_c["chainage_km"], df_c["grad_mmyr_per_100m"], color="#991B1B", lw=1.5, label="|dV_up/dS| [mm/yr per 100 m]")
    ax.axvspan(breach_km - 0.25, breach_km + 0.25, color="#FDBA74", alpha=0.45, label="May 1, 2020 breach (G2-G3)")
    ax.set_ylabel("|dV/dS| [mm/yr / 100 m]", color="#991B1B", fontsize=9.5)
    ax.set_xlabel("Distance along Sardoba dam crest A -> H [km]", fontsize=10)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(df_c["chainage_km"], df_c["obs_breach_rebound_mm"], color="#1D4ED8", lw=1.1, alpha=0.75, label="Detrended InSAR step [mm]")
    ax2.plot(df_c["chainage_km"], df_c["boussinesq_relative_rebound_mm"], color="#0F766E", lw=1.6, ls="--", label="Reference-relative Boussinesq prediction [mm]")
    ax2.axhline(0.0, color="#6B7280", lw=0.7, ls=":")
    ax2.set_ylabel("Vertical Step [mm]", color="#0F766E", fontsize=9.5)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax.set_title("Differential Settlement Gradient & Boussinesq Elastic Unloading Check", fontsize=11, fontweight="bold")

    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_hydroload_and_hst(
    df_water: pd.DataFrame,
    df_icesat: pd.DataFrame,
    df_meteo: pd.DataFrame,
    ds: xr.Dataset,
    hst_results: Dict[str, Dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5), dpi=180, constrained_layout=True)

    ax = axes[0, 0]
    if not df_water.empty:
        wd = pd.to_datetime(df_water["date"])
        ax.plot(wd, df_water["water_level_m"], "-o", ms=3.0, lw=1.4, color="#0369A1", label="L8+S2 NDWI + GLO-30 Hypsometry [m]")
        if not df_icesat.empty:
            ax.scatter(pd.to_datetime(df_icesat["date"]), df_icesat["icesat2_h_m"], color="#DC2626", s=42, zorder=5, label="ICESat-2 ATL06-SR (S2 water mask)")
        ax2 = ax.twinx()
        ax2.fill_between(wd, 0, df_water["volume_km3"], color="#7DD3FC", alpha=0.25)
        ax2.set_ylabel("Volume [km^3]", color="#0284C7", fontsize=9)
    ax.axvline(pd.Timestamp(BREACH_DATE), color="black", ls="--", lw=1.2)
    ax.set_title("Reservoir Water Level H(t) & Storage Volume V(t) (2015-2020)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Water Surface Elevation [m, WGS84]", fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[0, 1]
    if not df_meteo.empty:
        md = pd.to_datetime(df_meteo["date"])
        ax.bar(md, df_meteo["precip_mm"], width=2.0, color="#2563EB", alpha=0.65, label="Daily Precipitation [mm]")
        ax2 = ax.twinx()
        ax2.plot(md, df_meteo["wind_max_ms"], color="#EA580C", lw=0.8, alpha=0.75, label="Max 10m Wind [m/s]")
        ax2.set_ylabel("Max Wind Speed [m/s]", color="#EA580C", fontsize=9)
    ax.axvline(pd.Timestamp(BREACH_DATE), color="black", ls="--", lw=1.2)
    ax.axvspan(pd.Timestamp("2020-04-01"), pd.Timestamp("2020-05-01"), color="#FDE047", alpha=0.35, label="Apr 2020 pre-breach storm window")
    ax.set_title("ERA5 Daily Precipitation & 10 m Wind Forcing (Open-Meteo Archive)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Precipitation [mm/day]", color="#2563EB", fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1, 0]
    insar_dt = pd.to_datetime([str(d)[:10] for d in ds["date"].values])
    for st, col in {"G2_Breach": "#DC2626", "C": "#7C3AED", "D": "#0F766E", "F": "#D97706"}.items():
        ts_u, _ = sample_station_ts(ds, KEY_STATIONS[st])
        ax.plot(insar_dt, ts_u, lw=1.3, color=col, alpha=0.85, label=f"{st} (obs)")
        hres = hst_results.get(st, {})
        if hres.get("hst_ok"):
            ax.plot(insar_dt[hres["ok_indices"]], hres["y_pred_pre"], ls="--", lw=1.1, color=col, alpha=0.75)
    ax.axvline(pd.Timestamp(BREACH_DATE), color="black", ls="--", lw=1.2)
    ax.set_title("Key Embankment Stations: Observed Vertical Disp. vs HST Fit (dashed)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cumulative Vertical Disp. [mm]", fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, ncol=2)

    ax = axes[1, 1]
    st_names = [s for s in KEY_STATIONS.keys() if hst_results.get(s, {}).get("hst_ok")]
    if st_names:
        x = np.arange(len(st_names))
        w = 0.26
        d_time = [hst_results[s]["delta_r2_time"] for s in st_names]
        d_hydro = [hst_results[s]["delta_r2_hydro"] for s in st_names]
        d_seas = [hst_results[s]["delta_r2_thermal_seas"] for s in st_names]
        ax.bar(x - w, d_time, width=w, color="#1E3A8A", label="Consolidation / Time (dR^2)")
        ax.bar(x, d_hydro, width=w, color="#0284C7", label="Hydrostatic Load H(t) (dR^2)")
        ax.bar(x + w, d_seas, width=w, color="#F59E0B", label="Thermal / Seasonal (dR^2)")
        ax.set_xticks(x)
        ax.set_xticklabels(st_names, rotation=20, fontsize=8.5)
        ax.set_ylim(0, max(0.35, max(d_time + d_hydro + d_seas) * 1.25))
        ax.legend(loc="upper right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "HST unavailable (insufficient optical water scenes)", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("HST Unique Variance Contribution (Delta R^2) Along Sardoba Dam", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Unique Delta R^2", fontsize=9.5)
    ax.grid(True, axis="y", alpha=0.3)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_slope_stability(slope_res: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180, constrained_layout=True)

    ax = axes[0]
    H, Ls = 28.8, 28.8 * 2.5
    xs_env = [-25.0, 0.0, Ls, Ls + 35.0]
    ys_env = [0.0, 0.0, H, H]
    ax.fill_between(xs_env, -12.0, ys_env, color="#D6C7B2", alpha=0.85, label="Embankment (c'=15 kPa, phi'=24 deg)")
    ax.plot(xs_env, ys_env, color="#4B3621", lw=2.0)
    for label, case, col, ls in [
        ("Normal pool (Hw/H=0.65, ru=0.08)", slope_res["case_normal"], "#0F766E", "--"),
        ("Apr 2020 high pool + seepage (Hw/H=0.92, ru=0.35)", slope_res["case_prebreach"], "#DC2626", "-"),
    ]:
        c = case.get("circle")
        if c:
            x_arc = np.linspace(c["x_left"], c["x_right"], 120)
            y_arc = c["yc"] - np.sqrt(np.maximum(0.0, c["R"] ** 2 - (x_arc - c["xc"]) ** 2))
            ax.plot(x_arc, y_arc, color=col, lw=2.1, ls=ls, label=f"{label} | FS = {case['fs']:.2f}")
    ax.set_xlim(-22, Ls + 32)
    ax.set_ylim(-10, H + 12)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Distance from Downstream Toe [m]", fontsize=9.5)
    ax.set_ylabel("Elevation [m]", fontsize=9.5)
    ax.set_title("Critical Slip Surfaces (Simplified Bishop)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.5)

    ax = axes[1]
    wr = np.asarray(slope_res["water_ratios"])
    ru = np.asarray(slope_res["ru_vals"])
    fs_grid = np.asarray(slope_res["fs_grid"])
    im = ax.contourf(wr, ru, fs_grid, levels=np.linspace(0.6, 2.2, 17), cmap="RdYlGn", extend="both")
    cs1 = ax.contour(wr, ru, fs_grid, levels=[1.0], colors=["#991B1B"], linewidths=2.2)
    ax.clabel(cs1, fmt="FS=1.0", fontsize=8)
    cs2 = ax.contour(wr, ru, fs_grid, levels=[1.3], colors=["#1E3A8A"], linewidths=1.5, linestyles="--")
    ax.clabel(cs2, fmt="FS=1.3", fontsize=8)
    ax.scatter([0.65], [0.08], s=70, color="#0F766E", edgecolor="white", lw=1.0, zorder=5)
    ax.scatter([0.92], [0.35], s=105, marker="*", color="#DC2626", edgecolor="black", lw=0.8, zorder=6)
    ax.set_xlabel("Normalized Pool Level (H_w / H_dam)", fontsize=9.5)
    ax.set_ylabel("Pore-Pressure Ratio (r_u)", fontsize=9.5)
    ax.set_title("2D Factor of Safety Regime Map", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax, pad=0.02).set_label("FS", fontsize=9)

    ax = axes[2]
    fs_ts = slope_res.get("fs_timeseries", [])
    if fs_ts:
        df_fs = pd.DataFrame(fs_ts)
        ax.plot(pd.to_datetime(df_fs["date"]), df_fs["fs"], "-o", ms=2.8, lw=1.3, color="#1E3A8A", label="Estimated FS(t)")
        ax.axhline(1.0, color="#991B1B", ls="--", lw=1.2, label="Failure threshold (FS=1.0)")
        ax.axvline(pd.Timestamp(BREACH_DATE), color="black", ls=":", lw=1.2, label="May 1, 2020 breach")
        ax.legend(loc="lower left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No optical H(t) series", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("Factor of Safety (FS)", fontsize=9.5)
    ax.set_title("Time-Varying FS(t) Driven by Optical H(t)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Sardoba Geomechanics, Water Load & Slope Stability")
    parser.add_argument("--nc-path", type=str, default=None, help="Path to sardoba_breach_2020_sbas_2d_16m.nc")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/stage1_sardoba_outputs", help="Output directory")
    parser.add_argument("--max-scenes", type=int, default=80, help="Max STAC optical scenes per sensor")
    remote_mode = parser.add_mutually_exclusive_group()
    remote_mode.add_argument("--rebuild-bank", action="store_true", help="Rebuild the western transects from six Sentinel-2 scenes")
    remote_mode.add_argument("--west-only", action="store_true", help="Test western bank geometry on an existing 2D NetCDF, offline")
    remote_mode.add_argument("--skip-remote", action="store_true", help="Skip STAC/ERA5/ICESat-2 HTTP queries (offline test)")
    remote_mode.add_argument("--icesat2-only", action="store_true", help="Run the SlideRule query without opening the SBAS NetCDF")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from sardoba_west_bank import BANK_CSV

    if args.rebuild_bank:
        from sardoba_west_bank import DATES, build_bank, read_scenes

        x0, y0 = pyproj.Transformer.from_crs(4326, EPSG, always_xy=True).transform(*BREACH_LONLAT)
        response = _http_json(PC_STAC_SEARCH, payload={
            "collections": ["sentinel-2-l2a"], "bbox": [68.415, 40.321, 68.426, 40.36],
            "datetime": f"{DATES[0]}T00:00:00Z/{DATES[-1]}T23:59:59Z", "limit": 100,
        })
        by_id = {item["id"]: item for item in response["features"]}
        metadata = json.loads(BANK_CSV.with_suffix(".json").read_text())
        items = [by_id[s] for s in metadata["scenes"]]
        xs, ys, ndwi = read_scenes(items, _sign_pc_href, x0, y0)
        print(json.dumps(build_bank(items, xs, ys, ndwi, y0, out_dir / BANK_CSV.name), indent=2))
        return

    if args.icesat2_only:
        _, poly_inner = build_reservoir_polygon_utm()
        heights, diagnostics = fetch_icesat2_sliderule(poly_inner)
        diagnostics["n_accepted_days"] = len(heights)
        print(f"[ICESat-2 SlideRule] {json.dumps(diagnostics)}")
        (out_dir / "sardoba_icesat2_status.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        heights.to_csv(out_dir / "sardoba_stage1_icesat2.csv", index=False)
        if diagnostics["status"] != "ok":
            raise SystemExit(1)
        return

    nc_path = find_sbas_nc(args.nc_path)
    print(f"[Stage 1] Loading 16 m 2D SBAS NetCDF: {nc_path}")
    ds = xr.open_dataset(nc_path)
    xs = ds["x"].values.astype(np.float64)
    ys = ds["y"].values.astype(np.float64)
    dx = abs(float(np.median(np.diff(xs))))
    dy = abs(float(np.median(np.diff(ys))))
    dates = [str(d)[:10] for d in ds["date"].values]
    print(f"  Grid: {len(ys)}x{len(xs)} ({dx:.1f}x{dy:.1f} m) | {len(dates)} dates ({dates[0]}..{dates[-1]})")

    from sardoba_west_bank import run_west

    west = run_west(ds, out_dir, BREACH_DATE)
    if args.west_only:
        if not west["supported_tests"]:
            raise SystemExit("No supported west-bank comparison")
        return

    _, poly_inner = build_reservoir_polygon_utm(EPSG, inward_buffer_m=-120.0)
    poly_inner_mask = polygon_mask_on_grid(poly_inner, xs, ys)
    hypso = build_hypsometric_curve(ds["ele_m"].values, poly_inner_mask, dx, dy)
    print(
        f"[Module 2] Hypsometric curve from GLO-30 DEM: floor={hypso['basin_floor_m']} m, "
        f"rim={hypso['basin_rim_m']} m, max_area={hypso['max_area_km2']} km^2, max_vol={hypso['max_volume_km3']} km^3"
    )

    if args.skip_remote:
        print("[Module 2/3] --skip-remote active: skipping STAC, ICESat-2, and Open-Meteo calls.")
        df_water = pd.DataFrame(columns=["date", "sensor", "cloud_pct", "water_area_km2", "valid_cov_frac", "water_level_m", "volume_km3"])
        opt_mask = None
        water_mask = poly_inner_mask
        df_icesat = pd.DataFrame(columns=["date", "icesat2_h_m", "n_pts", "std_m"])
        icesat2_diagnostics = {"status": "skipped"}
        df_meteo = pd.DataFrame(columns=["date", "temp_c", "precip_mm", "wind_max_ms", "wind_gust_ms", "wind_dir_deg"])
    else:
        print("[Module 2] Querying Planetary Computer STAC (Landsat-8 + Sentinel-2 L2A) for NDWI water area...")
        df_water, opt_mask = fetch_optical_water_series(
            BBOX_RESERVOIR_WGS84, poly_inner, xs, ys, start_iso=dates[0], end_iso=dates[-1], max_scenes=args.max_scenes
        )
        df_water = apply_hypsometric_lookup(df_water, hypso)
        water_mask = opt_mask if opt_mask is not None else poly_inner_mask
        print(f"  Optical water series: {len(df_water)} scenes | peak area={df_water['water_area_km2'].max() if not df_water.empty else 'N/A'} km^2")

        print("[Module 2] Querying SlideRule (`sliderule.icesat2.atl06p`) for ICESat-2 water elevation...")
        df_icesat, icesat2_diagnostics = fetch_icesat2_sliderule(poly_inner)
        print(f"  [ICESat-2 SlideRule] {json.dumps(icesat2_diagnostics)}")
        if not df_icesat.empty:
            print(f"  ICESat-2 overpasses: {len(df_icesat)} | median H={df_icesat['icesat2_h_m'].median():.2f} m")

        print("[Module 3] Fetching ERA5 daily meteorology (Open-Meteo Archive API)...")
        try:
            df_meteo = fetch_era5_meteorology(start_iso=dates[0], end_iso=dates[-1])
            apr20 = df_meteo[(df_meteo["date"] >= "2020-04-01") & (df_meteo["date"] <= "2020-05-01")]
            print(
                f"  ERA5 daily records: {len(df_meteo)} | Apr 2020 total precip={apr20['precip_mm'].sum():.1f} mm, "
                f"max wind={apr20['wind_max_ms'].max():.1f} m/s, max gust={apr20['wind_gust_ms'].max():.1f} m/s"
            )
        except Exception as exc:
            print(f"  [ERA5] Warning: Open-Meteo query failed ({exc}).")
            df_meteo = pd.DataFrame(columns=["date", "temp_c", "precip_mm", "wind_max_ms", "wind_gust_ms", "wind_dir_deg"])

    df_icesat = match_icesat2_to_optical(df_icesat, df_water)
    level_diff = df_icesat["icesat2_minus_optical_m"].dropna()
    if not df_icesat.empty:
        print(f"  ICESat-2 / optical level pairs within five days: {len(level_diff)} of {len(df_icesat)}")
    levels = df_water.dropna(subset=["water_level_m"]).sort_values("date")
    water_days = (pd.to_datetime(levels["date"]) - pd.Timestamp(BREACH_DATE)).dt.days
    pre_levels = levels[(water_days >= -90) & (water_days < 0)].tail(3)
    post_levels = levels[(water_days >= 0) & (water_days <= 90)].head(3)
    h_pre = float(pre_levels["water_level_m"].mean())
    h_post = float(post_levels["water_level_m"].mean())

    print("[Module 3] Computing A->H crest consolidation, Hovmoller & Boussinesq unloading...")
    crest_data = extract_crest_spacetime(ds, water_mask=opt_mask, h_pre_m=h_pre, h_post_m=h_post, step_m=100.0, swath_half_m=65.0)
    df_crest = crest_data["df_crest"]
    model_step = df_crest["boussinesq_relative_rebound_mm"].dropna()
    step_diff = (df_crest["obs_breach_rebound_mm"] - df_crest["boussinesq_relative_rebound_mm"]).dropna()
    max_grad_idx = int(df_crest["grad_mmyr_per_100m"].idxmax()) if df_crest["grad_mmyr_per_100m"].notna().any() else 0
    print(
        f"  Peak differential settlement gradient: {df_crest.loc[max_grad_idx, 'grad_mmyr_per_100m']:.2f} mm/yr per 100 m "
        f"at chainage {df_crest.loc[max_grad_idx, 'chainage_km']:.2f} km (breach G2 at {crest_data['breach_km']:.2f} km)"
    )
    if model_step.empty:
        print("  Reference-relative Boussinesq prediction unavailable: missing reference pixels or optical unloading inputs.")
    else:
        print(f"  Reference-relative Boussinesq unloading along crest: {model_step.min():.1f}..{model_step.max():.1f} mm")

    print("[Module 3] Fitting Hydrostatic-Season-Time (HST) regression at key stations...")
    hst_results: Dict[str, Dict[str, Any]] = {}
    for st_name, lonlat in KEY_STATIONS.items():
        ts_u, _ = sample_station_ts(ds, lonlat)
        hst_results[st_name] = fit_hst_station(
            insar_dates=dates,
            disp_mm=ts_u,
            water_dates=df_water["date"].tolist() if not df_water.empty else [],
            water_level_m=df_water["water_level_m"].to_numpy() if not df_water.empty else np.array([]),
            temp_dates=df_meteo["date"].tolist() if not df_meteo.empty else None,
            temp_c=df_meteo["temp_c"].to_numpy() if not df_meteo.empty else None,
        )

    print("[Module 3] Running 2D Limit-Equilibrium Slope Stability sensitivity analysis...")
    slope_res = run_slope_stability_analysis(df_water, hypso)
    print(
        f"  Slope FS: normal pool = {slope_res['case_normal']['fs']:.2f} | "
        f"Apr 2020 high pool + seepage = {slope_res['case_prebreach']['fs']:.2f}"
    )

    df_water.to_csv(out_dir / "sardoba_stage1_water_load.csv", index=False)
    df_meteo.to_csv(out_dir / "sardoba_stage1_era5_meteo.csv", index=False)
    df_crest.to_csv(out_dir / "sardoba_stage1_crest_metrics.csv", index=False)
    if not df_icesat.empty:
        df_icesat.to_csv(out_dir / "sardoba_stage1_icesat2.csv", index=False)

    plot_masked_sbas_maps(ds, water_mask, out_dir / "sardoba_stage1_masked_sbas_maps.png")
    plot_hovmoller_consolidation(crest_data, out_dir / "sardoba_stage1_hovmoller_consolidation.png")
    plot_hydroload_and_hst(df_water, df_icesat, df_meteo, ds, hst_results, out_dir / "sardoba_stage1_hydroload_hst.png")
    plot_slope_stability(slope_res, out_dir / "sardoba_stage1_slope_stability.png")

    summary = {
        "site": SITE_NAME,
        "nc_source": str(nc_path),
        "west_bank": west,
        "n_dates": len(dates),
        "date_range": [dates[0], dates[-1]],
        "hypsometry": {k: v for k, v in hypso.items() if not isinstance(v, np.ndarray)},
        "n_optical_water_scenes": int(len(df_water)),
        "n_icesat2_overpasses": int(len(df_icesat)),
        "icesat2_slide_rule": icesat2_diagnostics,
        "icesat2_optical_comparison": {
            "n_pairs": len(level_diff),
            "median_icesat2_minus_optical_m": round(float(level_diff.median()), 3) if len(level_diff) else None,
            "mae_m": round(float(level_diff.abs().mean()), 3) if len(level_diff) else None,
        },
        "n_era5_days": int(len(df_meteo)),
        "breach_chainage_km": round(crest_data["breach_km"], 2),
        "peak_grad_mmyr_per_100m": float(df_crest["grad_mmyr_per_100m"].max()) if df_crest["grad_mmyr_per_100m"].notna().any() else None,
        "peak_grad_chainage_km": float(df_crest.loc[max_grad_idx, "chainage_km"]),
        "median_cons_r2": round(float(df_crest["cons_r2"].median()), 3) if df_crest["cons_r2"].notna().any() else None,
        "boussinesq_rebound_max_mm": float(df_crest["boussinesq_rebound_mm"].max()) if df_crest["boussinesq_rebound_mm"].notna().any() else None,
        "unloading_comparison": {
            "insar_pre_dates": crest_data["step_pre_dates"],
            "insar_post_dates": crest_data["step_post_dates"],
            "optical_pre_dates": pre_levels["date"].tolist(),
            "optical_post_dates": post_levels["date"].tolist(),
            "h_pre_m": round(h_pre, 3) if np.isfinite(h_pre) else None,
            "h_post_m": round(h_post, 3) if np.isfinite(h_post) else None,
            "reference_pixels": crest_data["reference_pixels"],
            "model_reference_uplift_mm": round(crest_data["reference_rebound_mm"], 2) if np.isfinite(crest_data["reference_rebound_mm"]) else None,
            "n_paired_crest_samples": len(step_diff),
            "zero_step_rmse_mm": round(float(np.sqrt(np.mean(
                df_crest.loc[step_diff.index, "obs_breach_rebound_mm"]**2))), 2) if len(step_diff) else None,
            "median_insar_minus_model_mm": round(float(step_diff.median()), 2) if len(step_diff) else None,
            "rmse_mm": round(float(np.sqrt(np.mean(step_diff**2))), 2) if len(step_diff) else None,
        },
        "slope_stability": {
            "normal_pool_fs": slope_res["case_normal"]["fs"],
            "prebreach_high_pool_seepage_fs": slope_res["case_prebreach"]["fs"],
            "pyslope_nominal_fs": slope_res["pyslope_nominal_fs"],
        },
        "hst_stations": {
            k: {kk: vv for kk, vv in v.items() if kk not in {"y_pred_pre", "ok_indices"}}
            for k, v in hst_results.items()
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    with open(out_dir / "sardoba_stage1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Stage 1 Complete in {summary['elapsed_sec']}s] Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
