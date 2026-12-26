"""Stage 7 blinded geometry extraction, 20% audit, preflight manifest, and cohort freeze.

Modes:
  fetch              -- Read ONLY blind_candidates.csv; fetch pre-cutoff NAIP, 3DEP, 3x S2, ERA5.
  trace              -- Read ONLY blind_candidates.csv; extract Method A crest, Method B 20% audit,
                        build blind 3x3 QA contact sheets, apply blind_qc_overrides.json.
  preflight-manifest -- Export blind-QC-passing candidates for 1-scene Kaggle SLC preflight.
  freeze             -- Read blind_key.csv + preflight_report.csv; 1:3 match, calibrate Stage 6
                        thresholds, verify balance, freeze aoi/transfer/stage7/*.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label, median_filter, uniform_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp
from shapely.geometry import LineString, Point

import dam_stage6 as s6
import dam_stage7_cohort as c7

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
ES_STAC = "https://earth-search.aws.element84.com/v1/search"
DEP_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"

NAIP_HALF_M = 400.0
NAIP_RES_M = 1.5
NAIP_SIZE = 534  # ceil(800 / 1.5)
GRID_RES_M = 3.0
GRID_SIZE = 267  # 267 * 3 = 801 m covering 800 m window
S2_HALF_M = 1400.0  # covers 1100 m ref candidates + 250 m radius


def _disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= radius * radius


def _sample_grid(arr: np.ndarray, t6: list[float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # rasterio Affine order: (a, b, c, d, e, f) => x = a*col + c, y = e*row + f
    a, _, c, _, e, f = t6
    col = np.rint((x - c) / a - 0.5).astype(int)
    row = np.rint((y - f) / e - 0.5).astype(int)
    ok = (row >= 0) & (row < arr.shape[0]) & (col >= 0) & (col < arr.shape[1])
    out = np.full(x.shape, np.nan, dtype=float)
    out[ok] = arr[row[ok], col[ok]]
    return out


def _fetch_naip(lon: float, lat: float, epsg: int, ux: float, uy: float, cutoff_365: str, dest: Path) -> dict[str, Any] | None:
    if dest.exists():
        d = np.load(dest)
        return {"scene": str(d["scene"]), "date": str(d["date"])}
    for attempt in range(2):
        try:
            r = requests.get(
                PC_STAC,
                params={"collections": "naip", "bbox": f"{lon-0.0002},{lat-0.0002},{lon+0.0002},{lat+0.0002}", "limit": 30},
                timeout=40,
            )
            r.raise_for_status()
            feats = r.json().get("features", [])
            break
        except Exception:
            if attempt == 1:
                return None
            time.sleep(2)
    feats = [f for f in feats if f["properties"]["datetime"][:10] <= cutoff_365]
    feats.sort(key=lambda f: f["properties"]["datetime"], reverse=True)
    for f in feats[:6]:
        try:
            href = f["assets"]["image"]["href"]
            signed = requests.get(PC_SAS, params={"href": href}, timeout=30).json()["href"]
            with rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_HTTP_TIMEOUT="20",
                GDAL_HTTP_CONNECTTIMEOUT="10",
                GDAL_HTTP_MAX_RETRY="1",
                GDAL_HTTP_RETRY_DELAY="1",
            ), rasterio.open(signed) as s:
                tr = from_origin(ux - NAIP_HALF_M, uy + NAIP_HALF_M, NAIP_RES_M, NAIP_RES_M)
                with WarpedVRT(s, crs=f"EPSG:{epsg}", transform=tr, width=NAIP_SIZE, height=NAIP_SIZE) as vrt:
                    z = vrt.read()
            if z.shape[0] >= 4 and (z[0] > 0).mean() > 0.85:
                dt = f["properties"]["datetime"][:10]
                np.savez_compressed(dest, z=z[:4].astype(np.uint8), ux=ux, uy=uy, epsg=epsg, scene=f["id"], date=dt)
                return {"scene": f["id"], "date": dt}
        except Exception:
            continue
    return None


def _fetch_3dep(epsg: int, ux: float, uy: float, dest: Path) -> bool:
    if dest.exists():
        return True
    bbox = f"{ux-NAIP_HALF_M},{uy-NAIP_HALF_M},{ux+NAIP_HALF_M},{uy+NAIP_HALF_M}"
    for attempt in range(3):
        try:
            r = requests.get(
                DEP_URL,
                params={
                    "bbox": bbox,
                    "bboxSR": epsg,
                    "imageSR": epsg,
                    "size": f"{NAIP_SIZE},{NAIP_SIZE}",
                    "format": "tiff",
                    "pixelType": "F32",
                    "f": "image",
                },
                timeout=80,
            )
            r.raise_for_status()
            with MemoryFile(r.content) as m, m.open() as ds:
                z = ds.read(1, masked=True).filled(np.nan).astype(np.float32)
                if np.isfinite(z).mean() < 0.80:
                    return False
                np.savez_compressed(dest, z=z, t=np.array(list(ds.transform)[:6], dtype=float), epsg=epsg)
            return True
        except Exception:
            if attempt == 2:
                return False
            time.sleep(2 * (attempt + 1))
    return False


def _fetch_s2_scenes(lon: float, lat: float, cutoff_365: str, dest_dir: Path, blind_id: str) -> list[dict[str, Any]]:
    existing = sorted(dest_dir.glob(f"{blind_id}.s2_*.npz"))
    if len(existing) == 3:
        return [{"path": str(p), "id": str(np.load(p)["scene"]), "date": str(np.load(p)["date"])} for p in existing]
    c365 = pd.Timestamp(cutoff_365)
    start = (c365 - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    try:
        r = requests.get(
            ES_STAC,
            params={
                "collections": "sentinel-2-l2a",
                "bbox": f"{lon-0.01},{lat-0.01},{lon+0.01},{lat+0.01}",
                "datetime": f"{start}T00:00:00Z/{cutoff_365}T23:59:59Z",
                "limit": 80,
            },
            timeout=50,
        )
        r.raise_for_status()
        feats = r.json().get("features", [])
    except Exception:
        return []
    feats = [f for f in feats if float(f["properties"].get("eo:cloud_cover", 100.0)) < 20.0]
    feats.sort(key=lambda f: (float(f["properties"].get("eo:cloud_cover", 100.0)), f["properties"]["datetime"]))

    picked: list[dict[str, Any]] = []
    picked_dates: list[pd.Timestamp] = []
    for f in feats[:12]:
        if len(picked) >= 3:
            break
        dt_s = f["properties"]["datetime"][:10]
        dt = pd.Timestamp(dt_s)
        if any(abs((dt - pdt).days) < 15 for pdt in picked_dates):
            continue
        try:
            data: dict[str, Any] = {}
            s_epsg = None
            for band in ("green", "nir", "scl"):
                with rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                    GDAL_HTTP_TIMEOUT="20",
                    GDAL_HTTP_CONNECTTIMEOUT="10",
                    GDAL_HTTP_MAX_RETRY="1",
                    GDAL_HTTP_RETRY_DELAY="1",
                ), rasterio.open(f["assets"][band]["href"]) as s:
                    s_epsg = int(s.crs.to_epsg())
                    u, v = pyproj.Transformer.from_crs(4326, s_epsg, always_xy=True).transform(lon, lat)
                    j, k = s.index(u, v)
                    n = int(S2_HALF_M / abs(s.res[0]))
                    w = rasterio.windows.Window(k - n, j - n, 2 * n, 2 * n)
                    arr = s.read(1, window=w, boundless=True, fill_value=0)
                    t = s.window_transform(w)
                    data[band] = arr
                    data[f"{band}_t"] = np.array(list(t)[:6], dtype=float)
            scl = data["scl"]
            if np.isin(scl, [4, 5, 6, 7]).mean() < 0.85:
                continue
            idx = len(picked) + 1
            out_p = dest_dir / f"{blind_id}.s2_{idx}.npz"
            np.savez_compressed(out_p, **data, scene=f["id"], date=dt_s, epsg=s_epsg)
            picked.append({"path": str(out_p), "id": f["id"], "date": dt_s})
            picked_dates.append(dt)
        except Exception:
            continue
    return picked


def _fetch_era5(lon: float, lat: float, start_s: str, end_s: str, dest: Path) -> bool:
    if dest.exists():
        return True
    for attempt in range(3):
        try:
            r = requests.get(
                ERA5_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start_s,
                    "end_date": end_s,
                    "daily": "precipitation_sum",
                    "models": "era5",
                },
                timeout=35,
            )
            r.raise_for_status()
            dest.write_text(json.dumps(r.json()["daily"]))
            return True
        except Exception:
            if attempt == 2:
                return False
            time.sleep(2 * (attempt + 1))
    return False


def _trailing_rain_pct(era5_json: Path, cutoff: str) -> float:
    d = json.loads(era5_json.read_text())
    s = pd.Series(d["precipitation_sum"], index=pd.to_datetime(d["time"]), dtype=float).fillna(0.0)
    roll = s.rolling(30, min_periods=20).sum().dropna()
    end = pd.Timestamp(cutoff)
    hist = roll[(roll.index <= end) & (roll.index >= end - pd.Timedelta(days=365))]
    if len(hist) < 30:
        return float("nan")
    cur = hist.iloc[-1]
    return float((hist <= cur).mean())


def pick_best_ref(
    ref_candidates: list[dict[str, Any]],
    s2_paths: list[Path],
    target_epsg: int,
) -> dict[str, Any] | None:
    """Score interior reference candidates across 3 pre-cutoff S2 scenes."""
    scenes = [dict(np.load(p)) for p in s2_paths]
    scored = []
    for cand in ref_candidates:
        cx, cy = float(cand["x"]), float(cand["y"])
        # Sample 250 m circle on 20 m grid
        offs = np.arange(-240.0, 241.0, 20.0)
        ox, oy = np.meshgrid(offs, offs)
        m = (ox * ox + oy * oy) <= 250.0**2
        px, py = cx + ox[m], cy + oy[m]
        open_dry_vals = []
        bare_vals = []
        for q in scenes:
            tr = pyproj.Transformer.from_crs(target_epsg, int(q["epsg"]), always_xy=True)
            qx, qy = tr.transform(px, py)
            g = _sample_grid(q["green"], q["green_t"].tolist(), qx, qy)
            nir = _sample_grid(q["nir"], q["nir_t"].tolist(), qx, qy)
            scl = _sample_grid(q["scl"], q["scl_t"].tolist(), qx, qy)
            valid = np.isin(scl, [4, 5, 6, 7]) & (g > 0) & (nir > 0)
            if valid.mean() < 0.70:
                open_dry_vals.append(0.0)
                bare_vals.append(0.0)
                continue
            dry = np.isin(scl, [4, 5]) & (g <= nir)
            bare = scl == 5
            open_dry_vals.append(float(dry.mean()))
            bare_vals.append(float(bare.mean()))
        od = float(np.mean(open_dry_vals))
        bf = float(np.mean(bare_vals))
        if od < 0.75:
            continue
        scored.append((od >= 0.80, round(bf, 4), round(od, 4), float(cand["ref_edge_margin_m"]), cand))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
    best = dict(scored[0][4])
    best["open_dry_frac"] = scored[0][2]
    best["bare_urban_frac"] = scored[0][1]
    return best


def fetch_all(out_dir: Path, max_workers: int = 6) -> None:
    blind_df = pd.read_csv(out_dir / "blind_candidates.csv")
    raw_dir = out_dir / "raw_blind"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _job(r: dict[str, Any]) -> dict[str, Any]:
        bid = str(r["blind_id"])
        lon, lat, epsg = float(r["lon"]), float(r["lat"]), int(r["epsg"])
        c365, c180, c30 = str(r["cutoff_365"]), str(r["cutoff_180"]), str(r["cutoff_30"])
        ux, uy = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)

        naip_meta = _fetch_naip(lon, lat, epsg, ux, uy, c365, raw_dir / f"{bid}.naip.npz")
        dep_ok = _fetch_3dep(epsg, ux, uy, raw_dir / f"{bid}.dem.npz")
        s2_list = _fetch_s2_scenes(lon, lat, c365, raw_dir, bid)
        era_start = (pd.Timestamp(c365) - pd.Timedelta(days=380)).strftime("%Y-%m-%d")
        era_end = str(r["far_end"]) if pd.notna(r.get("far_end")) and str(r["far_end"]).strip() else c30
        # Run ERA5 with a shorter timeout so transient 429s never stall fetching
        era_ok = _fetch_era5(lon, lat, era_start, era_end, raw_dir / f"{bid}.era5.json")

        ref_best = None
        if len(s2_list) == 3:
            ref_cands = json.loads(str(r["ref_candidates_json"]))
            ref_best = pick_best_ref(ref_cands, [Path(x["path"]) for x in s2_list], epsg)
        status = {
            "blind_id": bid,
            "naip_ok": naip_meta is not None,
            "naip_scene": "" if naip_meta is None else naip_meta["scene"],
            "dep_ok": dep_ok,
            "n_s2": len(s2_list),
            "s2_scenes": json.dumps([x["id"] for x in s2_list]),
            "era_ok": era_ok,
            "ref_ok": ref_best is not None,
            "ref_json": "" if ref_best is None else json.dumps(ref_best, separators=(",", ":")),
            "ux": round(float(ux), 2),
            "uy": round(float(uy), 2),
        }
        status["fetch_ok"] = bool(status["naip_ok"] and status["dep_ok"] and status["n_s2"] == 3 and status["ref_ok"])
        return status

    print(f"Fetching blind pre-cutoff NAIP/3DEP/3xS2/ERA5 for {len(blind_df)} candidates...", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for i, res in enumerate(exe.map(_job, blind_df.to_dict(orient="records")), 1):
            rows.append(res)
            if i % 10 == 0 or i == len(blind_df):
                n_ok = sum(x["fetch_ok"] for x in rows)
                print(f"  progress {i}/{len(blind_df)} | fetch_ok={n_ok}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "blind_fetch_status.csv", index=False)


def _trace_method_a_3dep(
    dem_3m: np.ndarray,
    water_buf_3m: np.ndarray,
    open_3m: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    ux: float,
    uy: float,
) -> tuple[LineString | None, dict[str, Any]]:
    """Automated Method A: extract reservoir shoreline contours, score straight/open
    embankment faces that form a ridge (rise from water, drop downstream), and snap
    each normal section onto the 3DEP crest ridge.
    """
    lbl, n_cc = cc_label(water_buf_3m)
    if n_cc == 0:
        return None, {"reason": "no_water_body"}
    d_center = np.hypot(gx - ux, gy - uy)
    best_cc = None
    best_score = -1e18
    for cid in range(1, n_cc + 1):
        m = lbl == cid
        area_px = int(m.sum())
        if area_px < 40:
            continue
        min_d = float(d_center[m].min())
        if min_d > 260.0:
            continue
        score = math.log1p(area_px) * 100.0 - min_d
        if score > best_score:
            best_score = score
            best_cc = cid
    if best_cc is None:
        return None, {"reason": "no_central_water_body"}

    water_main = lbl == best_cc
    # Water elevation estimate from shoreline pixels (just inside/at contour)
    dist_w = distance_transform_edt(~water_main) * GRID_RES_M
    ox, oy = float(gx[0, 0]), float(gy[0, 0])
    near_w = (dist_w > 0.0) & (dist_w <= 6.0) & np.isfinite(dem_3m)
    if near_w.sum() < 15:
        return None, {"reason": "thin_shoreline_ring"}
    w_elev = float(np.nanpercentile(dem_3m[near_w], 25))

    # Extract smooth contour paths of the main water body (in UTM coords)
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(gx[0, :], gy[:, 0], water_main.astype(float), levels=[0.5])
    segs = []
    for seg in cs.allsegs[0]:
        if len(seg) >= 12:
            segs.append(np.asarray(seg, dtype=float))
    plt.close(fig_tmp)
    if not segs:
        return None, {"reason": "no_contour"}

    # Evaluate candidate shoreline sub-arcs (step along contour every ~6 m)
    best_cand = None
    best_cscore = -1e18
    for seg in segs:
        ls_raw = LineString(seg)
        if ls_raw.length < 90.0:
            continue
        s_grid = np.arange(0.0, ls_raw.length + 0.1, 6.0)
        pts = np.array([ls_raw.interpolate(s).coords[0] for s in s_grid])
        n_pts = len(pts)
        if n_pts < 12:
            continue
        # Outward unit normal pointing from water -> land
        tang = np.zeros_like(pts)
        tang[1:-1] = pts[2:] - pts[:-2]
        tang[0] = pts[1] - pts[0]
        tang[-1] = pts[-1] - pts[-2]
        tlen = np.hypot(tang[:, 0], tang[:, 1])
        tlen[tlen == 0] = 1.0
        tang /= tlen[:, None]
        n1 = np.column_stack([-tang[:, 1], tang[:, 0]])

        # Pick normal sign pointing into dry land on average
        def _is_water(pxy: np.ndarray) -> np.ndarray:
            ix = np.clip(np.rint((pxy[:, 0] - ox) / GRID_RES_M).astype(int), 0, GRID_SIZE - 1)
            iy = np.clip(np.rint((oy - pxy[:, 1]) / GRID_RES_M).astype(int), 0, GRID_SIZE - 1)
            return water_main[iy, ix]

        if _is_water(pts + 9.0 * n1).mean() > _is_water(pts - 9.0 * n1).mean():
            n1 = -n1

        # Sample normal ridge profile [0..39 m] (crest + downstream slope check)
        offs = np.arange(0.0, 42.0, 3.0)
        ridge_off = np.full(n_pts, np.nan)
        ridge_h = np.full(n_pts, np.nan)
        drop_h = np.full(n_pts, np.nan)
        is_open = np.zeros(n_pts, dtype=bool)
        for i in range(n_pts):
            px = pts[i, 0] + offs * n1[i, 0]
            py = pts[i, 1] + offs * n1[i, 1]
            ix = np.rint((px - ox) / GRID_RES_M).astype(int)
            iy = np.rint((oy - py) / GRID_RES_M).astype(int)
            ok = (ix >= 0) & (ix < GRID_SIZE) & (iy >= 0) & (iy < GRID_SIZE)
            if ok.sum() < 4:
                continue
            vals = np.full(len(offs), np.nan)
            vals[ok] = dem_3m[iy[ok], ix[ok]]
            # Crest is max in [0..24 m] (first 9 bins)
            crest_vals = vals[:9]
            if not np.isfinite(crest_vals).any():
                continue
            k = int(np.nanargmax(crest_vals))
            ridge_off[i] = offs[k]
            ridge_h[i] = crest_vals[k]
            # Check downstream drop beyond crest (k+2 .. end)
            tail = vals[min(len(vals) - 1, k + 2) :]
            if np.isfinite(tail).any():
                drop_h[i] = float(crest_vals[k] - np.nanmin(tail))
            ix_k = int(np.clip(round((pts[i, 0] + offs[k] * n1[i, 0] - ox) / GRID_RES_M), 0, GRID_SIZE - 1))
            iy_k = int(np.clip(round((oy - (pts[i, 1] + offs[k] * n1[i, 1])) / GRID_RES_M), 0, GRID_SIZE - 1))
            is_open[i] = bool(open_3m[iy_k, ix_k])

        # Sliding window search over candidate shoreline chords (90..600 m, step 30 m)
        for w_m in (180.0, 240.0, 300.0, 360.0, 420.0, 500.0, 580.0):
            w_pts = int(round(w_m / 6.0))
            if w_pts > n_pts:
                continue
            for st in range(0, n_pts - w_pts + 1, 2):
                en = st + w_pts
                sub_pts = pts[st:en]
                sub_off = ridge_off[st:en]
                sub_h = ridge_h[st:en]
                sub_drop = drop_h[st:en]
                sub_open = is_open[st:en]
                if not (np.isfinite(sub_off).mean() >= 0.85):
                    continue
                # Straightness: arc_len / chord_len <= 1.18 (allows gently curved dams, rejects corners!)
                chord = float(np.hypot(*(sub_pts[-1] - sub_pts[0])))
                if chord < 140.0:
                    continue
                arc = float(np.sum(np.hypot(np.diff(sub_pts[:, 0]), np.diff(sub_pts[:, 1]))))
                tort = arc / chord
                if tort > 1.18:
                    continue
                med_drop = float(np.nanmedian(sub_drop)) if np.isfinite(sub_drop).any() else 0.0
                med_elev = float(np.nanmedian(sub_h)) - w_elev
                open_f = float(sub_open.mean())
                if open_f < 0.72:
                    continue
                mid_d = float(np.hypot(sub_pts[:, 0].mean() - ux, sub_pts[:, 1].mean() - uy))
                # Favor: ridge drop (true embankment vs rising hillside!), open crest, length, near center
                cscore = (
                    2.5 * min(med_drop, 8.0)
                    + 1.0 * min(max(med_elev, 0.0), 8.0)
                    + 8.0 * open_f
                    + 0.012 * min(chord, 520.0)
                    - 0.025 * mid_d
                    - 10.0 * (tort - 1.0)
                )
                if cscore > best_cscore:
                    best_cscore = cscore
                    off_clean = np.where(np.isfinite(sub_off), sub_off, float(np.nanmedian(sub_off)))
                    off_smooth = median_filter(off_clean, size=min(7, len(off_clean)))
                    coords = sub_pts + off_smooth[:, None] * n1[st:en]
                    best_cand = (coords, med_elev, med_drop, tort, arc)

    if best_cand is None:
        return None, {"reason": "no_crest_band"}

    coords, med_elev, med_drop, tort, arc = best_cand
    # Keep straightness & water-ring metrics for QC
    p_a, p_b = coords[0], coords[-1]
    cv = p_b - p_a
    cl = float(np.hypot(*cv))
    if cl > 0:
        nv = np.array([-cv[1] / cl, cv[0] / cl])
        lat_std = float(np.std((coords - p_a) @ nv))
    else:
        lat_std = 999.0
    ix_c = np.clip(np.rint((coords[:, 0] - ox) / GRID_RES_M).astype(int), 0, GRID_SIZE - 1)
    iy_c = np.clip(np.rint((oy - coords[:, 1]) / GRID_RES_M).astype(int), 0, GRID_SIZE - 1)
    med_dist_water = float(np.median(dist_w[iy_c, ix_c]))
    line = LineString(coords.tolist())
    return line, {
        "reason": "ok",
        "prominence_m": round(med_elev, 2),
        "drop_m": round(med_drop, 2),
        "tortuosity": round(tort, 3),
        "lat_std_m": round(lat_std, 2),
        "med_dist_water_m": round(med_dist_water, 2),
    }


def _trace_method_b_naip_offset(
    axis: LineString,
    rgb_3m: np.ndarray,
    ndvi_3m: np.ndarray,
    water_buf_3m: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> tuple[float, float]:
    """Independent pure-NAIP crest check (bright, low-NDVI strip without 3DEP)."""
    ox, oy = gx[0, 0], gy[0, 0]
    lum = rgb_3m.mean(axis=2)
    score_img = lum - 120.0 * np.clip(ndvi_3m, 0.0, 1.0)
    score_img[water_buf_3m] = np.nan
    s_vals = np.arange(10.0, max(15.0, axis.length - 10.0), 10.0)
    offsets = np.arange(-15.0, 15.1, 3.0)
    abs_diffs = []
    for sv in s_vals:
        p0 = np.array(axis.interpolate(sv).coords[0])
        p1 = np.array(axis.interpolate(min(axis.length, sv + 1.0)).coords[0])
        pm = np.array(axis.interpolate(max(0.0, sv - 1.0)).coords[0])
        dv = p1 - pm
        if np.hypot(*dv) == 0:
            continue
        dv /= np.hypot(*dv)
        nv = np.array([-dv[1], dv[0]])
        px = p0[0] + offsets * nv[0]
        py = p0[1] + offsets * nv[1]
        ix = np.rint((px - ox) / GRID_RES_M).astype(int)
        iy = np.rint((oy - py) / GRID_RES_M).astype(int)
        ok = (ix >= 0) & (ix < GRID_SIZE) & (iy >= 0) & (iy < GRID_SIZE)
        sc = np.full(len(offsets), np.nan)
        sc[ok] = score_img[iy[ok], ix[ok]]
        if np.isfinite(sc).sum() >= 3:
            abs_diffs.append(abs(float(offsets[int(np.nanargmax(sc))])))
    if not abs_diffs:
        return float("nan"), float("nan")
    return float(np.median(abs_diffs)), float(np.percentile(abs_diffs, 90))


def _grid_capacity(axis: LineString, dry_3m: np.ndarray, ox: float, oy: float) -> int:
    """Minimum number of supported 25 m centers across 16 shifted 8 m grid phases."""
    counts = []
    for dx in (1, 3, 5, 7):
        for dy in (1, 3, 5, 7):
            xg = np.arange(ox + dx, ox + GRID_SIZE * GRID_RES_M, 8.0)
            yg = np.arange(oy - dy, oy - GRID_SIZE * GRID_RES_M, -8.0)
            xx, yy = np.meshgrid(xg, yg)
            ix = np.floor((xx - ox) / GRID_RES_M).astype(int)
            iy = np.floor((oy - yy) / GRID_RES_M).astype(int)
            ok = (ix >= 0) & (ix < GRID_SIZE) & (iy >= 0) & (iy < GRID_SIZE)
            m = np.zeros(xx.shape, dtype=bool)
            m[ok] = dry_3m[iy[ok], ix[ok]]
            pt = np.column_stack([xx.ravel(), yy.ravel()])
            try:
                f = s6.profile({"xy": pt, "coh": np.ones(len(pt)), "rate": np.zeros(len(pt))}, axis, m.ravel())
                counts.append(len(f))
            except ValueError:
                counts.append(0)
    return int(min(counts))


def trace_all(out_dir: Path, apply_overrides: bool = False) -> None:
    fetch_df = pd.read_csv(out_dir / "blind_fetch_status.csv")
    raw_dir = out_dir / "raw_blind"
    geom_dir = out_dir / "blind_geom"
    qa_dir = out_dir / "blind_qa"
    geom_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    overrides: dict[str, Any] = {}
    ov_path = out_dir / "blind_qc_overrides.json"
    if apply_overrides and ov_path.exists():
        overrides = json.loads(ov_path.read_text())

    # Deterministic 20% subset for independent Method B audit
    ok_ids = sorted(fetch_df[fetch_df["fetch_ok"]]["blind_id"].astype(str).tolist())
    rng = np.random.default_rng(42)
    audit_ids = set(rng.choice(ok_ids, size=max(1, int(round(0.20 * len(ok_ids)))), replace=False).tolist()) if ok_ids else set()

    summary_rows = []
    audit_rows = []
    qa_items = []

    for r in fetch_df.itertuples(index=False):
        bid = str(r.blind_id)
        if not bool(r.fetch_ok):
            summary_rows.append({"blind_id": bid, "blind_qc_pass": False, "reason": "fetch_failed", "crest_length_m": 0.0, "open_crest_fraction": 0.0, "min_centers": 0})
            continue
        naip = np.load(raw_dir / f"{bid}.naip.npz")
        dem = np.load(raw_dir / f"{bid}.dem.npz")
        ux, uy, epsg = float(naip["ux"]), float(naip["uy"]), int(naip["epsg"])
        origin = [ux - NAIP_HALF_M, uy + NAIP_HALF_M]
        gx_1d = origin[0] + GRID_RES_M * (np.arange(GRID_SIZE) + 0.5)
        gy_1d = origin[1] - GRID_RES_M * (np.arange(GRID_SIZE) + 0.5)
        gx, gy = np.meshgrid(gx_1d, gy_1d)

        # Downsample 534x534 NAIP (1.5 m) -> 267x267 (3 m)
        z4 = naip["z"].astype(float)
        rgb_3m = np.stack([z4[b].reshape(GRID_SIZE, 2, GRID_SIZE, 2).mean((1, 3)) for b in range(3)], axis=2)
        red_3m = rgb_3m[:, :, 0]
        nir_3m = z4[3].reshape(GRID_SIZE, 2, GRID_SIZE, 2).mean((1, 3))
        ndvi_3m = (nir_3m - red_3m) / (nir_3m + red_3m + 1e-6)

        dem_3m = _sample_grid(dem["z"], dem["t"].tolist(), gx, gy)
        # 4.5 m roughness (3x3 window on 1.5 m DEM)
        d_raw = dem["z"].astype(float)
        d_fin = np.where(np.isfinite(d_raw), d_raw, np.nanmedian(d_raw))
        mean_d = uniform_filter(d_fin, size=3)
        var_d = np.maximum(0.0, uniform_filter(d_fin * d_fin, size=3) - mean_d * mean_d)
        rough_3m = _sample_grid(np.sqrt(var_d), dem["t"].tolist(), gx, gy)

        # Conservative dynamic water mask across ANY of 3 pre-cutoff S2 scenes.
        # Gate NAIP low-NIR fallback by low NDVI (< 0.08) so dark forest canopy / shadows are never misclassified as water.
        s2_paths = sorted(raw_dir.glob(f"{bid}.s2_*.npz"))
        s2_any_water = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        for sp in s2_paths:
            q = np.load(sp)
            tr = pyproj.Transformer.from_crs(epsg, int(q["epsg"]), always_xy=True)
            qx, qy = tr.transform(gx, gy)
            g = _sample_grid(q["green"], q["green_t"].tolist(), qx, qy)
            b = _sample_grid(q["nir"], q["nir_t"].tolist(), qx, qy)
            scl = _sample_grid(q["scl"], q["scl_t"].tolist(), qx, qy)
            valid = np.isin(scl, [4, 5, 6, 7]) & (g > 0) & (b > 0)
            s2_any_water |= valid & (g > b)

        nir_thr = float(np.clip(np.percentile(nir_3m[s2_any_water], 60) + 8.0, 35.0, 75.0)) if s2_any_water.any() else 50.0
        naip_water = (nir_3m < nir_thr) & (ndvi_3m < 0.08)
        water_raw = s2_any_water | naip_water
        water_buf_3m = binary_dilation(water_raw, structure=_disk(2))  # 6 m buffer
        # 3DEP is primarily bare-earth DTM; detect canopy from optical NAIP texture + dark high-NDVI signature.
        nir_mean = uniform_filter(nir_3m, size=3)
        nir_var = np.maximum(0.0, uniform_filter(nir_3m * nir_3m, size=3) - nir_mean * nir_mean)
        nir_std = np.sqrt(nir_var)
        lum_3m = rgb_3m.mean(axis=2)
        forest_3m = (ndvi_3m > 0.35) & (lum_3m < 105.0) & ((nir_std > 10.0) | (rough_3m > 1.2))
        dry_3m = ~water_buf_3m
        open_3m = dry_3m & (~forest_3m)

        ov = overrides.get(bid, {})
        if ov.get("reject_code"):
            summary_rows.append({"blind_id": bid, "blind_qc_pass": False, "reason": str(ov["reject_code"]), "crest_length_m": 0.0, "open_crest_fraction": 0.0, "min_centers": 0})
            continue
        if "axis_xy" in ov:
            axis = LineString(ov["axis_xy"])
            meta = {"reason": "override_axis"}
        else:
            axis, meta = _trace_method_a_3dep(dem_3m, water_buf_3m, open_3m, gx, gy, ux, uy)

        if axis is None or axis.length < 10.0:
            summary_rows.append({"blind_id": bid, "blind_qc_pass": False, "reason": meta["reason"], "crest_length_m": 0.0, "open_crest_fraction": 0.0, "min_centers": 0})
            continue

        # Measure open fraction along 10 m corridor around traced crest
        samples = np.array([axis.interpolate(t).coords[0] for t in np.arange(0.0, axis.length + 0.1, 3.0)])
        ix = np.clip(np.rint((samples[:, 0] - origin[0]) / GRID_RES_M).astype(int), 0, GRID_SIZE - 1)
        iy = np.clip(np.rint((origin[1] - samples[:, 1]) / GRID_RES_M).astype(int), 0, GRID_SIZE - 1)
        open_frac = float((~forest_3m[iy, ix]).mean())
        dry_frac = float(dry_3m[iy, ix].mean())
        crest_len = float(axis.length)
        lat_std = float(meta.get("lat_std_m", 0.0))
        med_dw = float(meta.get("med_dist_water_m", 0.0))
        min_centers = _grid_capacity(axis, dry_3m, origin[0], origin[1]) if crest_len >= 150.0 else 0
        mean_ndvi = float(np.nanmean(ndvi_3m[iy, ix]))

        tort = float(meta.get("tortuosity", 1.0))
        geom_clean = ("override_axis" in meta.get("reason", "")) or (tort <= 1.22 and med_dw <= 24.0)
        qc_pass = (crest_len >= 150.0) and (open_frac >= 0.80) and (min_centers >= 6) and geom_clean
        reason = "ok" if qc_pass else (
            "reject_short_lt_150m" if crest_len < 150.0
            else "reject_forested" if open_frac < 0.80
            else "reject_crooked_or_offwater" if not geom_clean
            else "reject_low_grid_capacity"
        )

        if bid in audit_ids:
            med_off, p90_off = _trace_method_b_naip_offset(axis, rgb_3m, ndvi_3m, water_buf_3m, gx, gy)
            audit_rows.append(
                {
                    "blind_id": bid,
                    "crest_length_m": round(crest_len, 1),
                    "inter_method_median_offset_m": round(med_off, 2),
                    "inter_method_p90_offset_m": round(p90_off, 2),
                }
            )

        np.savez_compressed(
            geom_dir / f"{bid}.npz",
            axis=np.asarray(axis.coords, dtype=float),
            origin=np.asarray(origin, dtype=float),
            epsg=epsg,
            dry=dry_3m.astype(np.uint8),
            water_buf=water_buf_3m.astype(np.uint8),
            crest_length_m=crest_len,
            open_crest_fraction=open_frac,
            dry_crest_fraction=dry_frac,
            mean_ndvi=mean_ndvi,
            min_centers=min_centers,
        )
        summary_rows.append(
            {
                "blind_id": bid,
                "blind_qc_pass": bool(qc_pass),
                "reason": reason,
                "crest_length_m": round(crest_len, 1),
                "open_crest_fraction": round(open_frac, 3),
                "dry_crest_fraction": round(dry_frac, 3),
                "mean_ndvi": round(mean_ndvi, 3),
                "min_centers": int(min_centers),
            }
        )
        if qc_pass:
            qa_items.append((bid, rgb_3m.clip(0, 255).astype(np.uint8), axis, water_buf_3m, origin, crest_len, open_frac, min_centers))

    pd.DataFrame(summary_rows).to_csv(out_dir / "blind_geometry_summary.csv", index=False)
    if audit_rows:
        pd.DataFrame(audit_rows).to_csv(out_dir / "geometry_audit.csv", index=False)

    # Render blind 3x3 contact sheets (ZERO labels, ONLY blind_id!)
    for old_png in qa_dir.glob("sheet_*.png"):
        old_png.unlink()
    for si in range(0, len(qa_items), 9):
        batch = qa_items[si : si + 9]
        fig, axs = plt.subplots(3, 3, figsize=(11, 11))
        for ax, item in zip(axs.ravel(), batch):
            bid, rgb, axis, wb, origin, clen, ofrac, mc = item
            ext = (origin[0], origin[0] + GRID_SIZE * GRID_RES_M, origin[1] - GRID_SIZE * GRID_RES_M, origin[1])
            ax.imshow(rgb, extent=ext)
            ax.contour(
                np.linspace(ext[0], ext[1], GRID_SIZE),
                np.linspace(ext[3], ext[2], GRID_SIZE),
                wb.astype(float),
                levels=[0.5],
                colors=["cyan"],
                linewidths=0.6,
                alpha=0.7,
            )
            ax.plot(*axis.xy, color="yellow", lw=1.6)
            b = axis.bounds
            pad = max(80.0, 0.35 * max(b[2] - b[0], b[3] - b[1]))
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            ax.set_xlim(cx - pad, cx + pad)
            ax.set_ylim(cy - pad, cy + pad)
            ax.set_title(f"{bid} | L={clen:.0f}m open={ofrac:.0%} c={mc}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axs.ravel()[len(batch) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(qa_dir / f"sheet_{si // 9 + 1:03d}.png", dpi=110)
        plt.close(fig)

    sdf = pd.DataFrame(summary_rows)
    print(
        f"Trace complete: total={len(sdf)} | blind_qc_pass={int(sdf['blind_qc_pass'].sum())} | "
        f"sheets={math.ceil(len(qa_items)/9)} | audit_n={len(audit_rows)}"
    )
    print(sdf["reason"].value_counts().to_dict())


def export_preflight_manifest(out_dir: Path, repo_dir: Path) -> None:
    blind_df = pd.read_csv(out_dir / "blind_candidates.csv")
    fetch_df = pd.read_csv(out_dir / "blind_fetch_status.csv")
    geom_df = pd.read_csv(out_dir / "blind_geometry_summary.csv")
    m = blind_df.merge(fetch_df[["blind_id", "ref_json", "ux", "uy"]], on="blind_id").merge(
        geom_df[["blind_id", "blind_qc_pass", "crest_length_m"]], on="blind_id"
    )
    passing = m[m["blind_qc_pass"]].sort_values("blind_id")
    manifest = []
    for r in passing.itertuples(index=False):
        bid = str(r.blind_id)
        cat = json.loads((out_dir / "asf_catalog" / f"{bid}.json").read_text())
        g = np.load(out_dir / "blind_geom" / f"{bid}.npz")
        ref = json.loads(str(r.ref_json))
        first_date = sorted(cat["files"])[0]
        lon, lat = float(r.lon), float(r.lat)
        manifest.append(
            {
                "blind_id": bid,
                "bid": cat["bid"],
                "orbit": cat["orbit"],
                "first_date": first_date,
                "first_file_id": cat["files"][first_date],
                "epsg": int(cat["epsg"]),
                "crop": [round(lon - 0.014, 5), round(lat - 0.011, 5), round(lon + 0.014, 5), round(lat + 0.011, 5)],
                "ref": [float(ref["lon"]), float(ref["lat"])],
                "axis": np.round(g["axis"], 2).tolist(),
            }
        )
    stage7_repo = repo_dir / "aoi" / "transfer" / "stage7"
    stage7_repo.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, separators=(",", ":"))
    (out_dir / "preflight_manifest.json").write_text(text)
    (stage7_repo / "preflight_manifest.json").write_text(text)
    print(f"Exported preflight_manifest.json with {len(manifest)} sites.")


def _calibrate_stage6_thresholds(stage6_scores_csv: Path) -> dict[str, float]:
    df = pd.read_csv(stage6_scores_csv)
    if "case" not in df.columns:
        labels_p = stage6_scores_csv.parent / "labels.csv"
        if labels_p.exists():
            df = df.merge(pd.read_csv(labels_p), on="site")
    if "lead" in df.columns:
        df = df[df["lead"] == 30]
    ctrls = df[df["case"] == 0]
    col = "c30_S" if "c30_S" in ctrls.columns else "combined"
    vals = ctrls[col].dropna().to_numpy(dtype=float)
    return {
        "source_csv": str(stage6_scores_csv),
        "source_col": col,
        "n_stage6_controls": int(len(vals)),
        "T_high_spec": round(float(np.percentile(vals, 90)), 4),
        "T_balanced": round(float(np.percentile(vals, 80)), 4),
        "T_legacy_20": 20.0,
    }


def _make_far_windows(far_start: str, far_end: str) -> list[str]:
    if not far_start or not far_end:
        return []
    t0 = pd.Timestamp(far_start)
    t1 = pd.Timestamp(far_end)
    wins = []
    cur = t0
    while cur <= t1 + pd.Timedelta(days=1) and len(wins) < 24:
        wins.append(cur.strftime("%Y-%m-%d"))
        cur += pd.Timedelta(days=30)
    return wins


def freeze_cohort(out_dir: Path, repo_dir: Path, stage6_scores_csv: Path, max_geo: int = 35, max_hyd: int = 12) -> None:
    """Only here join blind_key.csv + preflight_report.csv, perform 1:3 matching, and freeze stage7/."""
    blind_df = pd.read_csv(out_dir / "blind_candidates.csv")
    key_df = pd.read_csv(out_dir / "blind_key.csv")
    fetch_df = pd.read_csv(out_dir / "blind_fetch_status.csv")
    geom_df = pd.read_csv(out_dir / "blind_geometry_summary.csv")
    pref_df = pd.read_csv(out_dir / "preflight_report.csv")
    pref_df["preflight_ok"] = pref_df["ok"].astype(str).str.lower().isin(("true", "1"))

    df = (
        blind_df.merge(key_df, on="blind_id", validate="one_to_one")
        .merge(fetch_df[["blind_id", "ref_json", "s2_scenes"]], on="blind_id", validate="one_to_one")
        .merge(geom_df, on="blind_id", validate="one_to_one")
        .merge(pref_df[["blind_id", "preflight_ok", "corridor_finite_frac", "ref_finite_frac", "bg_finite_frac"]], on="blind_id", how="left")
    )
    df["preflight_ok"] = df["preflight_ok"].fillna(False).astype(bool)
    passing = df[df["blind_qc_pass"] & df["preflight_ok"]].copy()

    # Select primary geotech & secondary hydro_overtop cases (NEVER inspecting SAR!)
    def _pick_cases(stratum: str, cap: int) -> pd.DataFrame:
        sub = passing[passing["stratum"] == stratum].copy()
        sub["is_fail"] = sub["incident_type"].astype(str).str.lower() == "failure"
        sub["h"] = sub["blind_id"].map(lambda s: hashlib.sha256(s.encode()).hexdigest())
        sub = sub.sort_values(["is_fail", "open_crest_fraction", "h"], ascending=[False, False, True])
        return sub.head(cap).drop(columns=["is_fail", "h"])

    cases_geo = _pick_cases("geotech", max_geo)
    cases_hyd = _pick_cases("hydro_overtop", max_hyd)
    cases = pd.concat([cases_geo, cases_hyd], ignore_index=True)
    ctrls = passing[passing["stratum"] == "control"].copy().reset_index(drop=True)

    # 1:3 linear_sum_assignment matching
    n_c = len(cases)
    n_k = len(ctrls)
    BIG = 1e6
    cost = np.full((3 * n_c, n_k), BIG, dtype=float)
    for ci, cr in cases.iterrows():
        for ki, kr in ctrls.iterrows():
            rel_len = abs(kr.crest_length_m - cr.crest_length_m) / max(cr.crest_length_m, 1.0)
            if rel_len > 0.25:
                continue
            if kr.orbit != cr.orbit:
                continue
            if abs(int(kr.n_dates_365) - int(cr.n_dates_365)) > 4:
                continue
            if c7.haversine_km(float(kr.lat), float(kr.lon), float(cr.lat), float(cr.lon)) <= 5.0:
                continue
            val = (
                2.0 * rel_len
                + 1.0 * abs(float(kr.mean_ndvi) - float(cr.mean_ndvi))
                + 0.5 * float(kr.state != cr.state)
                + 0.5 * float(kr.control_verification_tier != "tier1_regular_post_satisfactory")
                + 0.3 * float(not bool(kr.far_eligible))
            )
            for slot in range(3):
                cost[3 * ci + slot, ki] = val

    ri, ci_matched = linear_sum_assignment(cost)
    chosen_cases_idx = set()
    matched_pairs = []
    for r_idx, k_idx in zip(ri, ci_matched):
        if cost[r_idx, k_idx] >= BIG * 0.5:
            continue
        case_idx = r_idx // 3
        chosen_cases_idx.add(case_idx)
        matched_pairs.append((case_idx, k_idx, float(cost[r_idx, k_idx])))

    # Retain only matched cases and their matched controls
    final_rows = []
    for case_idx in sorted(chosen_cases_idx):
        cr = cases.iloc[case_idx].to_dict()
        gid = f"G_{cr['blind_id']}"
        cr["matched_group_id"] = gid
        final_rows.append(cr)
    for case_idx, k_idx, mcost in matched_pairs:
        cr = cases.iloc[case_idx]
        kr = ctrls.iloc[k_idx].to_dict()
        kr["matched_group_id"] = f"G_{cr['blind_id']}"
        # Assign exact matched case seasonality (±0 days)
        kr["cutoff_365"] = cr["cutoff_365"]
        kr["cutoff_180"] = cr["cutoff_180"]
        kr["cutoff_30"] = cr["cutoff_30"]
        kr["incident_date"] = cr["incident_date"]
        kr["match_cost"] = round(mcost, 4)
        final_rows.append(kr)

    final_df = pd.DataFrame(final_rows).reset_index(drop=True)
    # Balance audit
    c_geo = final_df[final_df["stratum"] == "geotech"]
    k_geo = final_df[final_df["matched_group_id"].isin(c_geo["matched_group_id"]) & (final_df["case"] == 0)]
    med_lc = float(c_geo["crest_length_m"].median())
    med_lk = float(k_geo["crest_length_m"].median())
    ks_res = ks_2samp(c_geo["crest_length_m"], k_geo["crest_length_m"])
    balance = {
        "n_geotech_cases": int(len(c_geo)),
        "n_hydro_cases": int((final_df["stratum"] == "hydro_overtop").sum()),
        "n_controls_matched": int((final_df["case"] == 0).sum()),
        "n_far_eligible": int(final_df["far_eligible"].sum()),
        "median_L_geotech_m": round(med_lc, 1),
        "median_L_ctrl_m": round(med_lk, 1),
        "rel_median_L_diff": round(abs(med_lc - med_lk) / max(med_lc, 1.0), 4),
        "ks_length_stat": round(float(ks_res.statistic), 4),
        "ks_length_p": round(float(ks_res.pvalue), 4),
    }
    pd.DataFrame([balance]).to_csv(out_dir / "balance_pre_sar.csv", index=False)
    print("PRE-SAR BALANCE:", json.dumps(balance, indent=2))

    # Build frozen plan.json (ZERO label columns!) & labels.csv
    plan: dict[str, Any] = {}
    label_rows = []
    for r in final_df.itertuples(index=False):
        site = str(r.blind_id)
        cat = json.loads((out_dir / "asf_catalog" / f"{site}.json").read_text())
        g = np.load(out_dir / "blind_geom" / f"{site}.npz")
        ref = json.loads(str(r.ref_json))
        era_p = out_dir / "raw_blind" / f"{site}.era5.json"
        lon, lat = float(r.lon), float(r.lat)
        windows = {}
        for lead, c_col in ((365, "cutoff_365"), (180, "cutoff_180"), (30, "cutoff_30")):
            stop = str(getattr(r, c_col))
            rain = _trailing_rain_pct(era_p, stop) if era_p.exists() else float("nan")
            windows[str(lead)] = {"stop": stop, "rain": None if math.isnan(rain) else round(rain, 4)}
        far_wins = _make_far_windows(str(cat.get("far_start", "")), str(cat.get("far_end", ""))) if bool(r.far_eligible) else []
        plan[site] = {
            "bid": cat["bid"],
            "orbit": cat["orbit"],
            "epsg": int(cat["epsg"]),
            "crop": [round(lon - 0.014, 5), round(lat - 0.011, 5), round(lon + 0.014, 5), round(lat + 0.011, 5)],
            "ref": [float(ref["lon"]), float(ref["lat"])],
            "axis": np.round(g["axis"], 3).tolist(),
            "origin": np.round(g["origin"], 3).tolist(),
            "dry": g["dry"].astype(int).tolist(),
            "windows": windows,
            "files": cat["files"],
            "far_windows": far_wins,
            "far_files": cat["far_files"] if far_wins else {},
            "shore_scenes": json.loads(str(r.s2_scenes)),
            "crest_length_m": round(float(r.crest_length_m), 1),
            "open_crest_fraction": round(float(r.open_crest_fraction), 3),
            "preflight_ref_frac": round(float(r.ref_finite_frac), 4),
        }
        label_rows.append(
            {
                "site": site,
                "nid": str(r.nid),
                "case": int(r.case),
                "stratum": str(r.stratum),
                "matched_group_id": str(r.matched_group_id),
                "incident_date": str(r.incident_date),
                "incident_type": str(r.incident_type),
                "incident_mech_1": str(r.incident_mech_1),
                "control_verification_tier": str(r.control_verification_tier),
                "far_eligible": bool(r.far_eligible),
                "state": str(r.state),
            }
        )

    stage7_repo = repo_dir / "aoi" / "transfer" / "stage7"
    stage7_repo.mkdir(parents=True, exist_ok=True)
    plan_text = json.dumps(plan, separators=(",", ":")) + "\n"
    (stage7_repo / "plan.json").write_text(plan_text)
    pd.DataFrame(label_rows).to_csv(stage7_repo / "labels.csv", index=False)

    # Exclusion audit strictly on frozen cohort
    ex_df = pd.DataFrame(json.loads((out_dir / "excluded_sites.json").read_text()))
    ex_audit = c7.assert_no_overlap(final_df[["nid", "lat", "lon"]], ex_df, 5.0)
    ex_audit.to_csv(stage7_repo / "exclusion_audit.csv", index=False)

    thresholds = _calibrate_stage6_thresholds(stage6_scores_csv)
    plan_sha = hashlib.sha256(plan_text.encode()).hexdigest()
    sbas_sha = hashlib.sha256((repo_dir / "scripts" / "dam_stage7_sbas.py").read_bytes()).hexdigest()
    protocol = {
        "stage": 7,
        "primary_endpoint": "c30_fixed_M",
        "primary_stratum": "geotech",
        "secondary_strata": ["hydro_overtop", "all_combined", "tier1_only"],
        "secondary_endpoint": "d_local_spatial",
        "baseline_endpoint": "v30_fixed_M",
        "M_rule": "6 non-overlapping 25 m centers evenly spaced along supported dry crest",
        "frozen_stage6_thresholds": thresholds,
        "n_boot": 10000,
        "seed": 42,
        "far_episode_gap_days": 90,
        "balance_pre_sar": balance,
        "plan_sha256": plan_sha,
        "sbas_script_sha256": sbas_sha,
    }
    (stage7_repo / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (stage7_repo / "protocol.md").write_text(
        "# Stage 7 Confirmatory External Validation Protocol (Frozen Pre-SAR)\n\n"
        f"- **Plan SHA-256:** `{plan_sha}`\n"
        f"- **Primary stratum:** `geotech` (n = {balance['n_geotech_cases']} cases, matched 1:3 on length ±25%, orbit, season ±0d)\n"
        f"- **Negative-control stratum:** `hydro_overtop` (n = {balance['n_hydro_cases']} cases)\n"
        f"- **Matched controls:** n = {balance['n_controls_matched']} (FAR-eligible: {balance['n_far_eligible']})\n"
        f"- **Pre-SAR length balance:** cases median {balance['median_L_geotech_m']} m vs controls {balance['median_L_ctrl_m']} m (KS p = {balance['ks_length_p']})\n"
        f"- **Primary endpoint:** `c30_fixed_M` (M = 6 non-overlapping 25 m centers)\n"
        f"- **Secondary endpoint:** `d_local_spatial = max_S(SC30 - SC365)`\n"
        f"- **Frozen Stage 6 FAR thresholds:** `T_high_spec = {thresholds['T_high_spec']}`, `T_balanced = {thresholds['T_balanced']}`, `T_legacy_20 = 20.0` mm/yr\n"
        f"- **FAR clustering:** 90-day episode gap (`alerts per 100 dam-years`, 95% dam-clustered bootstrap CI)\n"
    )
    print(f"FROZE {len(plan)} Stage 7 sites in {stage7_repo}")


def _fetch_s2_scenes_relaxed(
    lon: float,
    lat: float,
    cutoff_365: str,
    dest_dir: Path,
    blind_id: str,
    lookback_days: int = 540,
    max_cloud: float = 45.0,
    min_scl: float = 0.65,
    min_gap_days: int = 10,
    max_try: int = 28,
) -> list[dict[str, Any]]:
    """Top up missing pre-cutoff S2 scenes up to 3, strictly <= cutoff_365."""
    existing = sorted(dest_dir.glob(f"{blind_id}.s2_*.npz"))
    picked: list[dict[str, Any]] = []
    picked_dates: list[pd.Timestamp] = []
    used_ids: set[str] = set()
    for p in existing:
        d = np.load(p)
        picked.append({"path": str(p), "id": str(d["scene"]), "date": str(d["date"])})
        picked_dates.append(pd.Timestamp(str(d["date"])))
        used_ids.add(str(d["scene"]))
    if len(picked) >= 3:
        return picked[:3]

    c365 = pd.Timestamp(cutoff_365)
    start = (c365 - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    try:
        r = requests.get(
            ES_STAC,
            params={
                "collections": "sentinel-2-l2a",
                "bbox": f"{lon-0.01},{lat-0.01},{lon+0.01},{lat+0.01}",
                "datetime": f"{start}T00:00:00Z/{cutoff_365}T23:59:59Z",
                "limit": 100,
            },
            timeout=50,
        )
        r.raise_for_status()
        feats = r.json().get("features", [])
    except Exception:
        return picked
    feats = [
        f for f in feats
        if float(f["properties"].get("eo:cloud_cover", 100.0)) < max_cloud
        and f["id"] not in used_ids
        and f["properties"]["datetime"][:10] <= cutoff_365
    ]
    feats.sort(key=lambda f: (float(f["properties"].get("eo:cloud_cover", 100.0)), f["properties"]["datetime"]))

    for f in feats[:max_try]:
        if len(picked) >= 3:
            break
        dt_s = f["properties"]["datetime"][:10]
        dt = pd.Timestamp(dt_s)
        if any(abs((dt - pdt).days) < min_gap_days for pdt in picked_dates):
            continue
        try:
            data: dict[str, Any] = {}
            s_epsg = None
            for band in ("green", "nir", "scl"):
                with rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                    GDAL_HTTP_TIMEOUT="20",
                    GDAL_HTTP_CONNECTTIMEOUT="10",
                    GDAL_HTTP_MAX_RETRY="1",
                    GDAL_HTTP_RETRY_DELAY="1",
                ), rasterio.open(f["assets"][band]["href"]) as s:
                    s_epsg = int(s.crs.to_epsg())
                    u, v = pyproj.Transformer.from_crs(4326, s_epsg, always_xy=True).transform(lon, lat)
                    j, k = s.index(u, v)
                    n = int(S2_HALF_M / abs(s.res[0]))
                    w = rasterio.windows.Window(k - n, j - n, 2 * n, 2 * n)
                    arr = s.read(1, window=w, boundless=True, fill_value=0)
                    t = s.window_transform(w)
                    data[band] = arr
                    data[f"{band}_t"] = np.array(list(t)[:6], dtype=float)
            scl = data["scl"]
            if np.isin(scl, [4, 5, 6, 7]).mean() < min_scl:
                continue
            idx = len(picked) + 1
            out_p = dest_dir / f"{blind_id}.s2_{idx}.npz"
            while out_p.exists():
                idx += 1
                out_p = dest_dir / f"{blind_id}.s2_{idx}.npz"
            np.savez_compressed(out_p, **data, scene=f["id"], date=dt_s, epsg=s_epsg)
            picked.append({"path": str(out_p), "id": f["id"], "date": dt_s})
            picked_dates.append(dt)
        except Exception:
            continue
    return picked


def retry_missing_s2(out_dir: Path, max_workers: int = 8) -> None:
    blind_df = pd.read_csv(out_dir / "blind_candidates.csv").set_index("blind_id")
    fetch_df = pd.read_csv(out_dir / "blind_fetch_status.csv")
    raw_dir = out_dir / "raw_blind"
    todo_idx = fetch_df.index[(fetch_df["n_s2"] < 3) & fetch_df["naip_ok"] & fetch_df["dep_ok"]].tolist()
    print(f"Retrying S2 (relaxed pre-cutoff) for {len(todo_idx)} sites...", flush=True)

    def _job(idx: int) -> tuple[int, int, str, bool, str]:
        row = fetch_df.loc[idx]
        bid = str(row["blind_id"])
        br = blind_df.loc[bid]
        s2_list = _fetch_s2_scenes_relaxed(
            float(br["lon"]), float(br["lat"]), str(br["cutoff_365"]), raw_dir, bid
        )
        ref_best = None
        if len(s2_list) >= 3:
            s2_list = s2_list[:3]
            ref_best = pick_best_ref(
                json.loads(str(br["ref_candidates_json"])),
                [Path(x["path"]) for x in s2_list],
                int(br["epsg"]),
            )
        return (
            idx,
            len(s2_list),
            json.dumps([x["id"] for x in s2_list]),
            ref_best is not None,
            "" if ref_best is None else json.dumps(ref_best, separators=(",", ":")),
        )

    recovered = 0
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for step, (idx, n_s2, s2_json, ref_ok, ref_json) in enumerate(exe.map(_job, todo_idx), 1):
            fetch_df.at[idx, "n_s2"] = n_s2
            fetch_df.at[idx, "s2_scenes"] = s2_json
            fetch_df.at[idx, "ref_ok"] = ref_ok
            fetch_df.at[idx, "ref_json"] = ref_json
            ok = bool(fetch_df.at[idx, "naip_ok"] and fetch_df.at[idx, "dep_ok"] and n_s2 >= 3 and ref_ok)
            fetch_df.at[idx, "fetch_ok"] = ok
            if ok:
                recovered += 1
            if step % 15 == 0 or step == len(todo_idx):
                print(f"  retry {step}/{len(todo_idx)} | recovered={recovered} | total_ok={int(fetch_df['fetch_ok'].sum())}", flush=True)
    fetch_df.to_csv(out_dir / "blind_fetch_status.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fetch", "retry-s2", "trace", "preflight-manifest", "freeze"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, default=Path("."))
    ap.add_argument("--stage6-scores", type=Path, default=Path("outputs/dam_stage6_validation/site_scores.csv"))
    ap.add_argument("--apply-overrides", action="store_true")
    ap.add_argument("--max-workers", type=int, default=6)
    args = ap.parse_args()
    if args.mode == "fetch":
        fetch_all(args.out_dir, max_workers=args.max_workers)
    elif args.mode == "retry-s2":
        retry_missing_s2(args.out_dir, max_workers=args.max_workers)
    elif args.mode == "trace":
        trace_all(args.out_dir, apply_overrides=args.apply_overrides)
    elif args.mode == "preflight-manifest":
        export_preflight_manifest(args.out_dir, args.repo_dir)
    elif args.mode == "freeze":
        freeze_cohort(args.out_dir, args.repo_dir, args.stage6_scores)


if __name__ == "__main__":
    main()
