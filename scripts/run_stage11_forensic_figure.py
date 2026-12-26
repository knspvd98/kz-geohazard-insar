"""Stage 11 Step 1 (Task 3b): Full-Resolution Forensic Figure for Top Confirmed Failures & Pilot Grove.

Renders forensic_confirmed_failures.png with:
  - Crisp Esri World Imagery (zoom 18, zero downsampling, cached locally in W_OUT/imagery_cache/)
  - Dam crest line, peak station star, ONLY coherent anomalous pixels (coh>=0.40, |v|>10 mm/yr)
  - 365d vs 30d along-crest spatial contrast profile panel underneath each map.
"""

from __future__ import annotations

import os

import gzip
import io
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pyproj
from PIL import Image
from shapely.geometry import LineString

import dam_stage5 as s5
import dam_stage7_evaluate as ev

R = Path(__file__).resolve().parent.parent
W = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
W_OUT = W / "dam_stage11_sbas_variance"
IMG_CACHE = W_OUT / "imagery_cache"

COHORT_DIR = W / "dam_stage7_results" / "cohort_checkpoints"
PLAN_GZ = R / "aoi" / "transfer" / "stage7" / "plan.json.gz"
AUDIT_CSV = W / "dam_stage8_lite" / "case_audit_34.csv"
if not AUDIT_CSV.exists():
    AUDIT_CSV = R / "results/stage11_sbas_variance/case_audit_34.csv"

TARGETS = [
    ("S7_0293", "Lake Kimble Dam, TX\n(Confirmed Failure — Piping/Spillway)"),
    ("S7_0062", "Weso Creek, WI\n(Confirmed Failure — Piping Sinkhole)"),
    ("S7_0253", "Pilot Grove Site 62, TX\n(Confirmed Defect — 150 ft Slide)"),
]

EARTH_RADIUS = 6378137.0
ORIGIN_SHIFT = 2.0 * math.pi * EARTH_RADIUS / 2.0


def lonlat_to_tile_xy(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 2**z
    tx = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    ty = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return tx, ty


def fetch_esri_chip(bbox_lonlat: tuple[float, float, float, float], site: str, zoom: int = 18) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Fetch and stitch native-resolution Esri World Imagery tiles covering bbox_lonlat.
    Returns (rgb_array, extent_3857=(xmin, xmax, ymin, ymax)).
    """
    IMG_CACHE.mkdir(parents=True, exist_ok=True)
    lon0, lat0, lon1, lat1 = bbox_lonlat
    tx0f, ty1f = lonlat_to_tile_xy(lon0, lat0, zoom)
    tx1f, ty0f = lonlat_to_tile_xy(lon1, lat1, zoom)
    tx0, tx1 = int(math.floor(tx0f)), int(math.floor(tx1f))
    ty0, ty1 = int(math.floor(ty0f)), int(math.floor(ty1f))

    # Guard against huge mosaic: step down zoom if > 5x5 tiles
    while (tx1 - tx0 + 1) > 5 or (ty1 - ty0 + 1) > 5:
        zoom -= 1
        tx0f, ty1f = lonlat_to_tile_xy(lon0, lat0, zoom)
        tx1f, ty0f = lonlat_to_tile_xy(lon1, lat1, zoom)
        tx0, tx1 = int(math.floor(tx0f)), int(math.floor(tx1f))
        ty0, ty1 = int(math.floor(ty0f)), int(math.floor(ty1f))

    tile_px = 256
    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * tile_px, (ty1 - ty0 + 1) * tile_px))
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            cpath = IMG_CACHE / f"esri_{zoom}_{ty}_{tx}.jpg"
            if not cpath.exists():
                url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    cpath.write_bytes(resp.read())
            im = Image.open(cpath).convert("RGB")
            mosaic.paste(im, ((tx - tx0) * tile_px, (ty - ty0) * tile_px))

    arr = np.asarray(mosaic)
    # Full mosaic bounds in EPSG:3857
    n = 2**zoom
    def _tile_to_3857(tx: float, ty: float) -> tuple[float, float]:
        mx = (tx / n) * 2.0 * ORIGIN_SHIFT - ORIGIN_SHIFT
        my = ORIGIN_SHIFT - (ty / n) * 2.0 * ORIGIN_SHIFT
        return mx, my

    x_min_m, y_max_m = _tile_to_3857(tx0, ty0)
    x_max_m, y_min_m = _tile_to_3857(tx1 + 1, ty1 + 1)

    # Crop tightly to requested bbox in EPSG:3857 without resampling
    tr_4326_3857 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    bx0, by0 = tr_4326_3857.transform(lon0, lat0)
    bx1, by1 = tr_4326_3857.transform(lon1, lat1)
    h, w = arr.shape[:2]
    px_per_m_x = w / (x_max_m - x_min_m)
    px_per_m_y = h / (y_max_m - y_min_m)
    c0 = max(0, int(math.floor((bx0 - x_min_m) * px_per_m_x)))
    c1 = min(w, int(math.ceil((bx1 - x_min_m) * px_per_m_x)))
    r0 = max(0, int(math.floor((y_max_m - by1) * px_per_m_y)))
    r1 = min(h, int(math.ceil((y_max_m - by0) * px_per_m_y)))

    crop = arr[r0:r1, c0:c1]
    ext_x0 = x_min_m + c0 / px_per_m_x
    ext_x1 = x_min_m + c1 / px_per_m_x
    ext_y1 = y_max_m - r0 / px_per_m_y
    ext_y0 = y_max_m - r1 / px_per_m_y
    print(f"  {site}: Esri z={zoom}, native crop={crop.shape[1]}x{crop.shape[0]} px")
    return crop, (ext_x0, ext_x1, ext_y0, ext_y1)


def main() -> None:
    W_OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads(gzip.decompress(PLAN_GZ.read_bytes()).decode())
    audit = pd.read_csv(AUDIT_CSV).set_index("site")
    need = {s for s, _ in TARGETS}

    tracks_30: dict[str, dict[str, Any]] = {}
    pf_30: dict[str, pd.DataFrame] = {}
    pf_365: dict[str, pd.DataFrame] = {}
    meta_30: dict[str, dict[str, Any]] = {}

    for fname, raw in ev._iter_npz_blobs(COHORT_DIR):
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            meta = json.loads(str(a["result"]))
            site = str(meta["site"])
            tag = str(meta["tag"])
            if site not in need or tag not in ("30", "365"):
                continue
            pdf = pd.DataFrame.from_records(a["profile"])
            pdf["spatial_contrast"] = (pdf["differential"] + pdf["curvature"]) / 2.0
            if tag == "365":
                pf_365[site] = pdf
            elif tag == "30":
                pf_30[site] = pdf
                meta_30[site] = meta
                tracks_30[site] = {
                    "dates": a["dates"].astype("datetime64[D]"),
                    "edges": a["edges"].astype(int),
                    "pair_coh": a["pair_coh"],
                    "pair_los": a["pair_los"],
                    "pair_xy": a["pair_xy"],
                    "ref": a["ref"].astype(bool),
                    "bg": a["bg"].astype(bool),
                    "corridor": a["corridor"].astype(bool),
                }

    fig = plt.figure(figsize=(18.0, 9.6), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[2.25, 1.0], hspace=0.22, wspace=0.16,
                          left=0.04, right=0.93, top=0.82, bottom=0.07)

    cmap = plt.get_cmap("RdBu_r")
    norm = mcolors.TwoSlopeNorm(vmin=-35.0, vcenter=0.0, vmax=35.0)
    last_sc = None

    for col, (site, title) in enumerate(TARGETS):
        sp = plan[site]
        epsg = int(sp["epsg"])
        axis_utm = LineString(sp["axis"])
        tr_utm_4326 = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        tr_utm_3857 = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:3857", always_xy=True)

        # Solve 30d SBAS for pixel velocities
        t = tracks_30[site]
        sol = s5.solve(t, str(t["dates"].min()), str(t["dates"].max()), project_plane=True)

        # Compute exact M0_raw peak center
        ft = pf_30[site].copy()
        fb = pf_365[site].copy()
        ft["ck"] = ft["center"].round(3)
        fb["ck"] = fb["center"].round(3)
        common = ft.merge(fb, on="ck", suffixes=("_t", "_b")).sort_values("ck")
        diff_sc = common["spatial_contrast_t"] - common["spatial_contrast_b"]
        ipk = int(np.argmax(diff_sc.to_numpy(dtype=float)))
        pk_ck = float(common["ck"].iloc[ipk])
        pk_val = float(diff_sc.iloc[ipk])
        pk_pt_utm = axis_utm.interpolate(pk_ck)
        pk_mx, pk_my = tr_utm_3857.transform(pk_pt_utm.x, pk_pt_utm.y)

        # Compute bbox around crest with padding
        pad_m = max(130.0, 0.35 * axis_utm.length)
        ax_x0, ax_y0, ax_x1, ax_y1 = axis_utm.bounds
        cx, cy = 0.5 * (ax_x0 + ax_x1), 0.5 * (ax_y0 + ax_y1)
        half = max(0.5 * (ax_x1 - ax_x0), 0.5 * (ax_y1 - ax_y0)) + pad_m
        lon0, lat0 = tr_utm_4326.transform(cx - half, cy - half)
        lon1, lat1 = tr_utm_4326.transform(cx + half, cy + half)
        chip, (ex0, ex1, ey0, ey1) = fetch_esri_chip((lon0, lat0, lon1, lat1), site, zoom=18)

        # Map axis & coherent anomalous pixels to EPSG:3857
        ax_coords = np.asarray(axis_utm.coords)
        ax_mx, ax_my = tr_utm_3857.transform(ax_coords[:, 0], ax_coords[:, 1])
        px_mx, px_my = tr_utm_3857.transform(sol["xy"][:, 0], sol["xy"][:, 1])
        rate = sol["rate"]
        coh = sol["coh"]
        # ONLY coherent anomalous pixels (|v| > 10 mm/yr)
        anom = (coh >= 0.40) & np.isfinite(rate) & (np.abs(rate) > 10.0)
        anom_in = anom & (px_mx >= ex0) & (px_mx <= ex1) & (px_my >= ey0) & (px_my <= ey1)

        # Top row: satellite imagery + sparse anomalous pixels
        ax_map = fig.add_subplot(gs[0, col])
        ax_map.imshow(chip, extent=[ex0, ex1, ey0, ey1], origin="upper", interpolation="none", zorder=0)
        ax_map.plot(ax_mx, ax_my, color="white", lw=3.0, alpha=0.85, zorder=2)
        ax_map.plot(ax_mx, ax_my, color="#00E5FF", lw=1.6, zorder=3, label="Dam crest")
        if anom_in.any():
            last_sc = ax_map.scatter(
                px_mx[anom_in], px_my[anom_in],
                c=rate[anom_in], cmap=cmap, norm=norm,
                s=14, alpha=0.82, edgecolors="none", zorder=4,
                label="|v| > 10 mm/yr (coh≥0.4)"
            )
        ax_map.scatter([pk_mx], [pk_my], marker="*", s=260, c="#FFD700", edgecolors="black", linewidths=0.9, zorder=5,
                       label=f"Peak ΔSC={pk_val:.1f} mm/yr")
        ax_map.set_xlim(ex0, ex1)
        ax_map.set_ylim(ey0, ey1)
        ax_map.set_aspect("equal")
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        # Crisp 100 m scale bar in Web Mercator (adjust for latitude cos(lat))
        mid_lat = 0.5 * (lat0 + lat1)
        bar_3857 = 100.0 / math.cos(math.radians(mid_lat))
        bx = ex0 + 0.06 * (ex1 - ex0)
        by = ey0 + 0.06 * (ey1 - ey0)
        ax_map.plot([bx, bx + bar_3857], [by, by], color="white", lw=4.0, zorder=6)
        ax_map.plot([bx, bx + bar_3857], [by, by], color="black", lw=2.0, zorder=7)
        ax_map.text(bx + 0.5 * bar_3857, by + 0.025 * (ey1 - ey0), "100 m",
                    ha="center", va="bottom", color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, ec="none"), zorder=8)
        n_ep = int(meta_30[site]["epochs"])
        ev_date = str(audit.loc[site, "date"])
        ax_map.set_title(f"{title}\nEvent: {ev_date} | 30d window: {n_ep} ep | {int(anom_in.sum())} anom px",
                         fontsize=10.0, fontweight="bold", pad=6)
        ax_map.legend(loc="upper right", fontsize=7.2, framealpha=0.82, facecolor="white", edgecolor="#cccccc")

        # Bottom row: 365d vs 30d along-crest spatial contrast profile
        ax_p = fig.add_subplot(gs[1, col])
        ck = common["ck"].to_numpy(dtype=float)
        sc_b = common["spatial_contrast_b"].to_numpy(dtype=float)
        sc_t = common["spatial_contrast_t"].to_numpy(dtype=float)
        ax_p.plot(ck, sc_b, color="#5f6368", ls="--", lw=1.6, label="365d baseline SC")
        ax_p.plot(ck, sc_t, color="#c62828", ls="-", lw=2.0, label="30d pre-event SC")
        ax_p.fill_between(ck, sc_b, sc_t, where=(sc_t > sc_b), color="#ef5350", alpha=0.28, label="Excess ΔSC > 0")
        ax_p.axvline(pk_ck, color="#b8860b", ls=":", lw=1.8, label=f"Peak @ {pk_ck:.0f} m (Δ={pk_val:.1f})")
        ax_p.set_xlabel("Distance along dam crest (m)", fontsize=9.0)
        if col == 0:
            ax_p.set_ylabel("Spatial contrast\nSC (mm/yr)", fontsize=9.0)
        ax_p.grid(True, alpha=0.25, lw=0.6)
        ax_p.set_ylim(0.0, max(float(sc_t.max()), float(sc_b.max())) * 1.22)
        ax_p.legend(loc="upper right", fontsize=7.2, framealpha=0.9)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)

    if last_sc is not None:
        cax = fig.add_axes([0.942, 0.35, 0.013, 0.48])
        cb = fig.colorbar(last_sc, cax=cax)
        cb.set_label("30d LOS velocity (mm/yr)", fontsize=9.5)

    fig.suptitle(
        "Stage 11 Forensic Zoom: Top Confirmed Failures & Pilot Grove (Esri World Imagery + Coherent |v| > 10 mm/yr)",
        fontsize=12.8, fontweight="bold", y=0.965,
    )
    out_png = W_OUT / "forensic_confirmed_failures.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
