#!/usr/bin/env python3
"""Step 3 (Fast Parallel): Fetch Channels 2 & 3 from Microsoft Planetary Computer STAC.

- Global scene-level ThreadPoolExecutor(max_workers=24) for ~15-20x speedup over per-site sequential reads.
- Observation date rule: obs_date < event_date in cache; for lead in {1, 7, 30}, only obs_date <= event_date - lead.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString
from shapely.ops import transform as shp_transform

warnings.filterwarnings("ignore")

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("VSI_CACHE_SIZE", "33554432")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "25")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "2")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "1")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("GDAL_HTTP_VERSION", "2")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")

WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
OUT = WORK_ROOT / "stage12_multiphysics_pilot"
CACHE_DIR = OUT / "cache_eo"
STAC_SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"

_local = threading.local()
_sign_cache: dict[str, tuple[str, float]] = {}
_sign_lock = threading.Lock()


def get_session() -> requests.Session:
    if not hasattr(_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "stage12-multiphysics-pilot/1.0"})
        _local.session = s
    return _local.session


def sign_href(href: str) -> str:
    now = time.monotonic()
    with _sign_lock:
        if href in _sign_cache and _sign_cache[href][1] > now:
            return _sign_cache[href][0]
    sess = get_session()
    for attempt in range(4):
        try:
            r = sess.get(SAS_SIGN, params={"href": href}, timeout=20)
            if r.status_code == 200:
                signed = r.json()["href"]
                with _sign_lock:
                    _sign_cache[href] = (signed, now + 1800.0)
                return signed
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return href


def stac_search(body: dict) -> list[dict]:
    sess = get_session()
    for attempt in range(4):
        try:
            r = sess.post(STAC_SEARCH, json=body, timeout=30)
            if r.status_code == 200:
                return r.json().get("features", [])
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return []
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return []


def build_grid_and_masks(site_rec: dict) -> dict:
    epsg = int(site_rec["epsg"])
    pad = int(site_rec.get("roi_pad_m", 500))
    res = 10.0
    tf_fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    tf_inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

    crest_ll = LineString([(p[0], p[1]) for p in site_rec["crest_lonlat"]])
    crest_utm = shp_transform(tf_fwd.transform, crest_ll)

    if site_rec["site"] == "sardoba_2020":
        bx, by = tf_fwd.transform(site_rec["breach_lonlat"][0], site_rec["breach_lonlat"][1])
        xmin, ymin, xmax, ymax = bx - 1500.0, by - 1500.0, bx + 1500.0, by + 1500.0
    else:
        minx, miny, maxx, maxy = crest_utm.bounds
        xmin, ymin, xmax, ymax = minx - pad, miny - pad, maxx + pad, maxy + pad

    xmin = math.floor(xmin / res) * res
    ymin = math.floor(ymin / res) * res
    xmax = math.ceil(xmax / res) * res
    ymax = math.ceil(ymax / res) * res

    width = int(round((xmax - xmin) / res))
    height = int(round((ymax - ymin) / res))
    if width > 450 or height > 450:
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        half = 2250.0
        xmin, ymin, xmax, ymax = cx - half, cy - half, cx + half, cy + half
        width, height = 450, 450

    dst_transform = from_origin(xmin, ymax, res, res)
    xs = xmin + (np.arange(width) + 0.5) * res
    ys = ymax - (np.arange(height) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)

    coords = np.asarray(crest_utm.coords, dtype=np.float64)
    dist2 = np.full((height, width), np.inf, dtype=np.float64)
    for i in range(len(coords) - 1):
        ax, ay = coords[i]
        bx, by = coords[i + 1]
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-6:
            d2 = (gx - ax) ** 2 + (gy - ay) ** 2
        else:
            t = np.clip(((gx - ax) * vx + (gy - ay) * vy) / l2, 0.0, 1.0)
            px = ax + t * vx
            py = ay + t * vy
            d2 = (gx - px) ** 2 + (gy - py) ** 2
        np.minimum(dist2, d2, out=dist2)
    dist = np.sqrt(dist2)

    corners_ll = [tf_inv.transform(x, y) for x, y in [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]]
    lons = [c[0] for c in corners_ll]
    lats = [c[1] for c in corners_ll]
    bbox_ll = [min(lons), min(lats), max(lons), max(lats)]

    return {
        "epsg": epsg,
        "crs": f"EPSG:{epsg}",
        "transform": dst_transform,
        "height": height,
        "width": width,
        "bounds": (xmin, ymin, xmax, ymax),
        "bbox_ll": bbox_ll,
        "roi_mask": dist <= float(pad),
        "corridor_mask": dist <= 45.0,
    }


def read_asset_to_grid(href: str, grid: dict, resampling=Resampling.bilinear, dtype=np.float32) -> np.ndarray | None:
    signed = sign_href(href)
    dst = np.full((grid["height"], grid["width"]), np.nan, dtype=dtype)
    try:
        with rasterio.open(signed) as src:
            left, bottom, right, top = grid["bounds"]
            same_crs = (src.crs is not None) and (str(src.crs).upper() == grid["crs"].upper() or src.crs.to_epsg() == grid["epsg"])
            if same_crs and abs(src.transform.a - 10.0) < 0.01 and abs(src.transform.e + 10.0) < 0.01:
                win = from_bounds(left, bottom, right, top, transform=src.transform).round_offsets().round_lengths()
                full = Window(0, 0, src.width, src.height)
                if win.col_off >= 0 and win.row_off >= 0 and win.col_off + win.width <= src.width and win.row_off + win.height <= src.height and win.width == grid["width"] and win.height == grid["height"]:
                    arr = src.read(1, window=win, masked=False).astype(dtype, copy=False)
                    if src.nodata is not None and np.isfinite(src.nodata):
                        arr = np.where(arr == src.nodata, np.nan, arr)
                    return arr
            # General fallback with small padded source window read before reproject
            sb = transform_bounds(grid["crs"], src.crs, left, bottom, right, top, densify_pts=5)
            pad_x = max(abs(src.transform.a) * 4, 0.0)
            pad_y = max(abs(src.transform.e) * 4, 0.0)
            win = from_bounds(sb[0] - pad_x, sb[1] - pad_y, sb[2] + pad_x, sb[3] + pad_y, transform=src.transform)
            win = win.round_offsets().round_lengths().intersection(Window(0, 0, src.width, src.height))
            if win.width < 1 or win.height < 1:
                return None
            src_arr = src.read(1, window=win, masked=False).astype(np.float32, copy=False)
            if src.nodata is not None and np.isfinite(src.nodata):
                src_arr = np.where(src_arr == src.nodata, np.nan, src_arr)
            src_tr = src.window_transform(win)
            reproject(
                source=src_arr,
                destination=dst,
                src_transform=src_tr,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=grid["transform"],
                dst_crs=grid["crs"],
                dst_nodata=np.nan,
                resampling=resampling,
            )
        return dst
    except Exception:
        return None


def select_s1_scenes(items: list[dict], ev_date: date, max_n: int = 18) -> tuple[list[dict], dict]:
    ev_str = ev_date.isoformat()
    clean = [it for it in items if it["properties"]["datetime"][:10] < ev_str and "vv" in it["assets"] and "vh" in it["assets"]]
    if not clean:
        return [], {"n_total": 0}
    clean.sort(key=lambda x: x["properties"]["datetime"], reverse=True)
    ref_orbit = clean[0]["properties"].get("sat:relative_orbit")
    ref_dir = clean[0]["properties"].get("sat:orbit_state")
    same_rel = [it for it in clean if it["properties"].get("sat:relative_orbit") == ref_orbit]
    if len(same_rel) >= 6:
        pool, mode = same_rel, f"same_rel_orbit_{ref_orbit}"
    else:
        same_dir = [it for it in clean if it["properties"].get("sat:orbit_state") == ref_dir]
        pool, mode = (same_dir, f"same_dir_{ref_dir}") if len(same_dir) >= 6 else (clean, "all")
    by_date = {}
    for it in pool:
        dt = it["properties"]["datetime"][:10]
        if dt not in by_date:
            by_date[dt] = it
    pool = sorted(by_date.values(), key=lambda x: x["properties"]["datetime"])
    cut45 = (ev_date - timedelta(days=45)).isoformat()
    recent = [it for it in pool if it["properties"]["datetime"][:10] >= cut45]
    older = [it for it in pool if it["properties"]["datetime"][:10] < cut45]
    by_month = {}
    for it in older:
        by_month[it["properties"]["datetime"][:7]] = it
    old_sel = sorted(by_month.values(), key=lambda x: x["properties"]["datetime"])
    selected = old_sel + recent
    if len(selected) > max_n:
        n_old = max(0, max_n - len(recent))
        if n_old > 0 and len(old_sel) > n_old:
            idx = np.linspace(0, len(old_sel) - 1, n_old).round().astype(int)
            old_sel = [old_sel[i] for i in idx]
        else:
            old_sel = old_sel[-n_old:] if n_old > 0 else []
        selected = old_sel + recent[-max_n:]
    return selected, {"n_total": len(clean), "n_selected": len(selected), "match_mode": mode, "ref_orbit": ref_orbit, "ref_dir": ref_dir}


def select_s2_scenes(items: list[dict], ev_date: date, max_n: int = 14) -> list[dict]:
    ev_str = ev_date.isoformat()
    needed = {"B04", "B08", "B8A", "B11", "SCL"}
    clean = [
        it for it in items
        if it["properties"]["datetime"][:10] < ev_str
        and needed.issubset(it["assets"].keys())
        and (it["properties"].get("eo:cloud_cover") is not None and it["properties"].get("eo:cloud_cover") <= 35.0)
    ]
    if not clean:
        return []
    by_date = {}
    for it in clean:
        dt = it["properties"]["datetime"][:10]
        if dt not in by_date or it["properties"]["eo:cloud_cover"] < by_date[dt]["properties"]["eo:cloud_cover"]:
            by_date[dt] = it
    pool = list(by_date.values())
    cut90 = (ev_date - timedelta(days=90)).isoformat()
    recent = sorted([it for it in pool if it["properties"]["datetime"][:10] >= cut90], key=lambda x: x["properties"]["eo:cloud_cover"])[:4]
    older = [it for it in pool if it["properties"]["datetime"][:10] < cut90]
    by_month = {}
    for it in older:
        ym = it["properties"]["datetime"][:7]
        if ym not in by_month or it["properties"]["eo:cloud_cover"] < by_month[ym]["properties"]["eo:cloud_cover"]:
            by_month[ym] = it
    old_sel = sorted(by_month.values(), key=lambda x: x["properties"]["datetime"])
    if len(old_sel) > (max_n - 4):
        idx = np.linspace(0, len(old_sel) - 1, max_n - 4).round().astype(int)
        old_sel = [old_sel[i] for i in idx]
    return sorted(old_sel + recent, key=lambda x: x["properties"]["datetime"])[:max_n]


def select_ls_scenes(items: list[dict], ev_date: date, max_n: int = 10) -> list[dict]:
    ev_str = ev_date.isoformat()
    clean = [
        it for it in items
        if it["properties"]["datetime"][:10] < ev_str
        and "lwir11" in it["assets"]
        and (it["properties"].get("eo:cloud_cover") is not None and it["properties"].get("eo:cloud_cover") <= 25.0)
    ]
    if not clean:
        return []
    by_date = {}
    for it in clean:
        dt = it["properties"]["datetime"][:10]
        if dt not in by_date or it["properties"]["eo:cloud_cover"] < by_date[dt]["properties"]["eo:cloud_cover"]:
            by_date[dt] = it
    pool = sorted(by_date.values(), key=lambda x: x["properties"]["datetime"])
    cut90 = (ev_date - timedelta(days=90)).isoformat()
    recent = sorted([it for it in pool if it["properties"]["datetime"][:10] >= cut90], key=lambda x: x["properties"]["eo:cloud_cover"])[:3]
    older = [it for it in pool if it["properties"]["datetime"][:10] < cut90]
    if len(older) > (max_n - 3):
        idx = np.linspace(0, len(older) - 1, max_n - 3).round().astype(int)
        older = [older[i] for i in idx]
    return sorted(older + recent, key=lambda x: x["properties"]["datetime"])[:max_n]


def process_s1_scene(site: str, grid: dict, corridor: np.ndarray, roi_mask: np.ndarray, it: dict) -> dict | None:
    dt = it["properties"]["datetime"][:10]
    vv = read_asset_to_grid(it["assets"]["vv"]["href"], grid, Resampling.bilinear)
    vh = read_asset_to_grid(it["assets"]["vh"]["href"], grid, Resampling.bilinear)
    if vv is None or vh is None:
        return None
    valid_roi = roi_mask & np.isfinite(vv) & (vv > 0)
    if int(valid_roi.sum()) < 50:
        return None
    vv_db = 10.0 * np.log10(np.maximum(vv, 1e-6))
    vh_db = 10.0 * np.log10(np.maximum(vh, 1e-6))
    water_frac = float(np.mean(vv_db[valid_roi] < -15.5))
    valid_corridor = corridor & np.isfinite(vv) & (vv > 0) & np.isfinite(vh) & (vh > 0)
    if int(valid_corridor.sum()) < 5:
        return None
    vv_d = vv_db[valid_corridor]
    vhvv_d = vh_db[valid_corridor] - vv_d
    return {
        "date": dt,
        "rel_orbit": it["properties"].get("sat:relative_orbit"),
        "orbit_state": it["properties"].get("sat:orbit_state"),
        "water_frac": round(water_frac, 5),
        "dam_vv_med": round(float(np.median(vv_d)), 4),
        "dam_vv_p95": round(float(np.percentile(vv_d, 95)), 4),
        "dam_vhvv_med": round(float(np.median(vhvv_d)), 4),
        "dam_vhvv_contrast": round(float(np.percentile(vhvv_d, 95) - np.median(vhvv_d)), 4),
        "n_corridor_px": int(valid_corridor.sum()),
    }


def process_s2_scene(site: str, grid: dict, corridor: np.ndarray, roi_mask: np.ndarray, it: dict) -> dict | None:
    dt = it["properties"]["datetime"][:10]
    bad_scl = [0, 1, 3, 8, 9, 10, 11]
    scl = read_asset_to_grid(it["assets"]["SCL"]["href"], grid, Resampling.nearest)
    if scl is None:
        return None
    clear = np.isfinite(scl) & (~np.isin(scl.astype(np.int32), bad_scl))
    clear_corridor = clear & corridor
    n_corr_tot = max(1, int(corridor.sum()))
    if float(clear_corridor.sum()) / float(n_corr_tot) < 0.50:
        return None
    b04 = read_asset_to_grid(it["assets"]["B04"]["href"], grid, Resampling.bilinear)
    b08 = read_asset_to_grid(it["assets"]["B08"]["href"], grid, Resampling.bilinear)
    b8a = read_asset_to_grid(it["assets"]["B8A"]["href"], grid, Resampling.bilinear)
    b11 = read_asset_to_grid(it["assets"]["B11"]["href"], grid, Resampling.bilinear)
    if any(x is None for x in (b04, b08, b8a, b11)):
        return None
    valid = clear_corridor & np.isfinite(b04) & np.isfinite(b08) & np.isfinite(b8a) & np.isfinite(b11)
    if int(valid.sum()) < 5:
        return None
    r04, r08, r8a, r11 = b04[valid], b08[valid], b8a[valid], b11[valid]
    ndmi = (r8a - r11) / np.where(np.abs(r8a + r11) > 1e-6, r8a + r11, np.nan)
    ndvi = (r08 - r04) / np.where(np.abs(r08 + r04) > 1e-6, r08 + r04, np.nan)
    bsi = ((r11 + r04) - r08) / np.where(np.abs(r11 + r04 + r08) > 1e-6, r11 + r04 + r08, np.nan)
    ndmi = ndmi[np.isfinite(ndmi)]
    ndvi = ndvi[np.isfinite(ndvi)]
    bsi = bsi[np.isfinite(bsi)]
    if len(ndmi) < 5 or len(ndvi) < 5 or len(bsi) < 5:
        return None
    clear_roi = clear & roi_mask
    s2_water = float(np.mean(scl[clear_roi] == 6)) if int(clear_roi.sum()) >= 50 else np.nan
    return {
        "date": dt,
        "cloud_cover": round(float(it["properties"].get("eo:cloud_cover", -1)), 2),
        "clear_frac_corridor": round(float(clear_corridor.sum()) / float(n_corr_tot), 3),
        "ndmi_med": round(float(np.median(ndmi)), 5),
        "ndmi_contrast": round(float(np.percentile(ndmi, 95) - np.median(ndmi)), 5),
        "ndvi_med": round(float(np.median(ndvi)), 5),
        "ndvi_contrast": round(float(np.percentile(ndvi, 95) - np.median(ndvi)), 5),
        "bsi_med": round(float(np.median(bsi)), 5),
        "bsi_contrast": round(float(np.percentile(bsi, 95) - np.median(bsi)), 5),
        "water_frac": None if not np.isfinite(s2_water) else round(s2_water, 5),
        "n_corridor_px": int(len(ndmi)),
    }


def process_ls_scene(site: str, grid: dict, corridor: np.ndarray, it: dict) -> dict | None:
    dt = it["properties"]["datetime"][:10]
    lw = read_asset_to_grid(it["assets"]["lwir11"]["href"], grid, Resampling.bilinear)
    if lw is None:
        return None
    valid = corridor & np.isfinite(lw) & (lw > 0)
    if "qa_pixel" in it["assets"]:
        qa = read_asset_to_grid(it["assets"]["qa_pixel"]["href"], grid, Resampling.nearest)
        if qa is not None:
            qai = np.where(np.isfinite(qa), qa, 0).astype(np.uint32)
            cloud_mask = (qai & ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4))) != 0
            valid = valid & (~cloud_mask)
    if int(valid.sum()) < 5:
        return None
    temp_c = 0.00341802 * lw[valid] + 149.0 - 273.15
    temp_c = temp_c[(temp_c > -40.0) & (temp_c < 75.0)]
    if len(temp_c) < 5:
        return None
    med_t = float(np.median(temp_c))
    p05_t = float(np.percentile(temp_c, 5))
    return {
        "date": dt,
        "cloud_cover": round(float(it["properties"].get("eo:cloud_cover", -1)), 2),
        "lst_med_c": round(med_t, 3),
        "lst_p05_c": round(p05_t, 3),
        "lst_cold_contrast": round(med_t - p05_t, 3),
        "n_corridor_px": int(len(temp_c)),
    }


def plan_site(site_rec: dict) -> dict:
    site = site_rec["site"]
    ev_str = site_rec["incident_date"]
    ev_date = date.fromisoformat(ev_str)
    s_start = (ev_date - timedelta(days=540)).isoformat()
    s_end = (ev_date - timedelta(days=1)).isoformat()
    grid = build_grid_and_masks(site_rec)

    # Fixed footprint for every cutoff. The historical occurrence raster
    # can contain observations acquired after an incident.
    corridor = grid["corridor_mask"]

    s1_items = stac_search({"collections": ["sentinel-1-rtc"], "bbox": grid["bbox_ll"], "datetime": f"{s_start}T00:00:00Z/{s_end}T23:59:59Z", "limit": 100})
    s1_sel, s1_meta = select_s1_scenes(s1_items, ev_date, max_n=18)

    s2_items = stac_search({"collections": ["sentinel-2-l2a"], "bbox": grid["bbox_ll"], "datetime": f"{s_start}T00:00:00Z/{s_end}T23:59:59Z", "query": {"eo:cloud_cover": {"lte": 35}}, "limit": 100})
    s2_sel = select_s2_scenes(s2_items, ev_date, max_n=14)

    run_ls = (site_rec["cohort"] == "global_5") or (float(site_rec["crest_length_m"]) >= 300.0)
    ls_sel = []
    if run_ls:
        ls_items = stac_search({"collections": ["landsat-c2-l2"], "bbox": grid["bbox_ll"], "datetime": f"{s_start}T00:00:00Z/{s_end}T23:59:59Z", "query": {"eo:cloud_cover": {"lte": 25}}, "limit": 80})
        ls_sel = select_ls_scenes(ls_items, ev_date, max_n=10)

    return {
        "site": site,
        "incident_date": ev_str,
        "cohort": site_rec["cohort"],
        "grid": grid,
        "corridor": corridor,
        "s1_meta": s1_meta,
        "s1_sel": s1_sel,
        "s2_sel": s2_sel,
        "ls_eligible": run_ls,
        "ls_sel": ls_sel,
    }


def causal_z(obs: list[dict], key: str, t_cut: date, win_days: int, base_start: date) -> tuple[float, float, int]:
    w_start = (t_cut - timedelta(days=win_days)).isoformat()
    t_str = t_cut.isoformat()
    b_start = base_start.isoformat()
    b_end = (t_cut - timedelta(days=win_days + 1)).isoformat()
    win_vals = [float(o[key]) for o in obs if o.get(key) is not None and w_start <= o["date"] <= t_str]
    base_vals = [float(o[key]) for o in obs if o.get(key) is not None and b_start <= o["date"] <= b_end]
    if not win_vals:
        return np.nan, np.nan, 0
    w_val = float(np.mean(win_vals))
    if len(base_vals) < 3:
        return round(w_val, 5), np.nan, len(win_vals)
    mu = float(np.mean(base_vals))
    sd = float(np.std(base_vals, ddof=1))
    z = 0.0 if sd < 1e-6 else (w_val - mu) / sd
    return round(w_val, 5), round(float(z), 4), len(win_vals)


def compute_eo_features(c: dict) -> list[dict]:
    site = c["site"]
    ev_str = c["incident_date"]
    ev_date = date.fromisoformat(ev_str)
    base_start = ev_date - timedelta(days=540)
    s1_obs = c.get("s1_obs", [])
    s2_obs = c.get("s2_obs", [])
    ls_obs = c.get("ls_obs", [])
    for o in s1_obs + s2_obs + ls_obs:
        if o["date"] >= ev_str:
            raise ValueError(f"{site}: observation on or after incident")

    rows = []
    for lead in (1, 7, 30):
        t_cut = ev_date - timedelta(days=lead)
        rec = {
            "site": site,
            "lead_days": lead,
            "cutoff_date": t_cut.isoformat(),
            "mask_policy": c["mask_policy"],
            "n_corridor_px": c["n_corridor_px"],
            "n_s1_total": sum(o["date"] <= t_cut.isoformat() for o in s1_obs),
            "n_s2_total": sum(o["date"] <= t_cut.isoformat() for o in s2_obs),
            "n_ls_total": sum(o["date"] <= t_cut.isoformat() for o in ls_obs),
            "ls_eligible": bool(c.get("ls_eligible", False)),
        }
        w_val, w_z, n_s1w = causal_z(s1_obs, "water_frac", t_cut, 30, base_start)
        vv_val, vv_z, _ = causal_z(s1_obs, "dam_vv_med", t_cut, 30, base_start)
        vhvv_val, vhvv_z, _ = causal_z(s1_obs, "dam_vhvv_contrast", t_cut, 30, base_start)
        p_start = (t_cut - timedelta(days=90)).isoformat()
        p_end = (t_cut - timedelta(days=31)).isoformat()
        prior_w = [float(o["water_frac"]) for o in s1_obs if o.get("water_frac") is not None and p_start <= o["date"] <= p_end]
        surge = (w_val - float(np.mean(prior_w))) if (np.isfinite(w_val) and len(prior_w) >= 1) else np.nan
        rec.update({
            "n_s1_win": n_s1w, "s1_water_frac": w_val, "s1_water_z": w_z,
            "s1_water_surge": round(surge, 5) if np.isfinite(surge) else np.nan,
            "s1_vv_med": vv_val, "s1_vv_z": vv_z,
            "s1_vhvv_contrast": vhvv_val, "s1_vhvv_contrast_z": vhvv_z,
        })
        ndmi_v, ndmi_z, n_s2w = causal_z(s2_obs, "ndmi_med", t_cut, 90, base_start)
        ndmic_v, ndmic_z, _ = causal_z(s2_obs, "ndmi_contrast", t_cut, 90, base_start)
        ndvic_v, ndvic_z, _ = causal_z(s2_obs, "ndvi_contrast", t_cut, 90, base_start)
        bsic_v, bsic_z, _ = causal_z(s2_obs, "bsi_contrast", t_cut, 90, base_start)
        s2w_v, s2w_z, _ = causal_z(s2_obs, "water_frac", t_cut, 90, base_start)
        rec.update({
            "n_s2_win": n_s2w, "s2_ndmi_med": ndmi_v, "s2_ndmi_z": ndmi_z,
            "s2_ndmi_contrast": ndmic_v, "s2_ndmi_contrast_z": ndmic_z,
            "s2_ndvi_contrast": ndvic_v, "s2_ndvi_contrast_z": ndvic_z,
            "s2_bsi_contrast": bsic_v, "s2_bsi_contrast_z": bsic_z,
            "s2_water_frac": s2w_v, "s2_water_z": s2w_z,
        })
        lst_v, lst_z, n_lsw = causal_z(ls_obs, "lst_cold_contrast", t_cut, 90, base_start)
        rec.update({"n_ls_win": n_lsw, "lst_cold_contrast": lst_v, "lst_cold_z": lst_z})
        rows.append(rec)
    return rows


def main():
    t0 = time.monotonic()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pilot_cohort.json") as f:
        cohort = json.load(f)["sites"]

    cached_results = {}
    todo = []
    for s in cohort:
        cp = CACHE_DIR / f"{s['site']}.json"
        if cp.exists():
            with open(cp) as f:
                c = json.load(f)
            if (c.get("mask_policy") != "geometry_only_v1" or c.get("jrc_ok")
                    or "n_corridor_px" not in c or c.get("site") != s["site"] or c.get("incident_date") != s["incident_date"]):
                raise ValueError(f"Legacy EO cache at {cp}. Use a fresh work root.")
            for ch in ("s1_obs", "s2_obs", "ls_obs"):
                for o in c.get(ch, []):
                    assert o["date"] < s["incident_date"]
            cached_results[s["site"]] = c
        else:
            todo.append(s)

    print(f"EO: {len(cached_results)} cached, {len(todo)} to fetch", flush=True)
    if todo:
        # Phase A: plan grids and STAC searches (12 workers)
        plans = {}
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(plan_site, s): s["site"] for s in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                site = futs[fut]
                try:
                    plans[site] = fut.result()
                except Exception as e:
                    print(f"PLAN ERROR {site}: {e}", flush=True)
        tot_s1 = sum(len(p["s1_sel"]) for p in plans.values())
        tot_s2 = sum(len(p["s2_sel"]) for p in plans.values())
        tot_ls = sum(len(p["ls_sel"]) for p in plans.values())
        print(f"Phase A done in {time.monotonic()-t0:.1f}s: planned s1={tot_s1}, s2={tot_s2}, ls={tot_ls}", flush=True)

        # Phase B: global scene-level parallel reads (24 workers)
        obs_acc = {site: {"s1_obs": [], "s2_obs": [], "ls_obs": []} for site in plans}
        remaining = {site: len(p["s1_sel"]) + len(p["s2_sel"]) + len(p["ls_sel"]) for site, p in plans.items()}
        done_sites = 0

        def save_if_done(site: str):
            nonlocal done_sites
            if remaining[site] == 0:
                p = plans[site]
                out = {
                    "site": site,
                    "incident_date": p["incident_date"],
                    "cohort": p["cohort"],
                    "jrc_ok": False,
                    "mask_policy": "geometry_only_v1",
                    "n_corridor_px": int(p["corridor"].sum()),
                    "n_roi_px": int(p["grid"]["roi_mask"].sum()),
                    "fallback_dry": False,
                    "s1_meta": p["s1_meta"],
                    "s1_obs": sorted(obs_acc[site]["s1_obs"], key=lambda x: x["date"]),
                    "s2_obs": sorted(obs_acc[site]["s2_obs"], key=lambda x: x["date"]),
                    "ls_eligible": p["ls_eligible"],
                    "ls_obs": sorted(obs_acc[site]["ls_obs"], key=lambda x: x["date"]),
                }
                with open(CACHE_DIR / f"{site}.json", "w") as f:
                    json.dump(out, f)
                cached_results[site] = out
                done_sites += 1
                if done_sites % 5 == 0 or done_sites == len(plans):
                    print(
                        f"Saved [{done_sites:2d}/{len(plans)}] {site:16s} s1={len(out['s1_obs']):2d} s2={len(out['s2_obs']):2d} ls={len(out['ls_obs']):2d} ({time.monotonic()-t0:.1f}s)",
                        flush=True,
                    )

        for site in list(plans.keys()):
            if remaining[site] == 0:
                save_if_done(site)

        with ThreadPoolExecutor(max_workers=24) as ex:
            futs = {}
            for site, p in plans.items():
                for it in p["s1_sel"]:
                    futs[ex.submit(process_s1_scene, site, p["grid"], p["corridor"], p["grid"]["roi_mask"], it)] = (site, "s1_obs")
                for it in p["s2_sel"]:
                    futs[ex.submit(process_s2_scene, site, p["grid"], p["corridor"], p["grid"]["roi_mask"], it)] = (site, "s2_obs")
                for it in p["ls_sel"]:
                    futs[ex.submit(process_ls_scene, site, p["grid"], p["corridor"], it)] = (site, "ls_obs")

            total_jobs = len(futs)
            done_jobs = 0
            for fut in as_completed(futs):
                site, bucket = futs[fut]
                done_jobs += 1
                try:
                    res = fut.result()
                    if res is not None:
                        obs_acc[site][bucket].append(res)
                except Exception:
                    pass
                remaining[site] -= 1
                save_if_done(site)
                if done_jobs % 150 == 0:
                    print(f"  progress: {done_jobs}/{total_jobs} scenes ({time.monotonic()-t0:.1f}s)", flush=True)

    results = [cached_results[s["site"]] for s in cohort if s["site"] in cached_results]
    if len(results) != len(cohort):
        raise RuntimeError("Incomplete scene plans. Check the failed sites before scoring.")
    all_rows = []
    for res in sorted(results, key=lambda x: x["site"]):
        all_rows.extend(compute_eo_features(res))
    df = pd.DataFrame(all_rows)
    out_csv = OUT / "features_eo.csv"
    df.to_csv(out_csv, index=False)

    diag = {
        "n_sites": len(cohort),
        "n_done": len(results),
        "n_jrc_ok": sum(1 for r in results if r["jrc_ok"]),
        "n_s1_ge4": sum(1 for r in results if len(r["s1_obs"]) >= 4),
        "n_s1_any": sum(1 for r in results if len(r["s1_obs"]) >= 1),
        "n_s2_ge4": sum(1 for r in results if len(r["s2_obs"]) >= 4),
        "n_s2_any": sum(1 for r in results if len(r["s2_obs"]) >= 1),
        "n_ls_eligible": sum(1 for r in results if r.get("ls_eligible")),
        "n_ls_any": sum(1 for r in results if len(r["ls_obs"]) >= 1),
        "n_fallback_dry": sum(1 for r in results if r.get("fallback_dry")),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    with open(OUT / "fetch_diagnostics.json", "w") as f:
        json.dump(diag, f, indent=2)
    print("\nDONE EO:", json.dumps(diag, indent=2), flush=True)
    if diag["n_s1_ge4"] < 0.70 * len(cohort):
        print("WARNING: STOP TRIGGER — STAC S1-RTC failed on >30% of sites!", flush=True)


if __name__ == "__main__":
    main()
