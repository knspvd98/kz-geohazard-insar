"""Export strictly coherence-masked, Web-Mercator-aligned transparent InSAR velocity overlays
for the interactive Leaflet screening portal (`docs/overlays/*.png` + `manifest.json`).

Every water pixel, decorrelated area, and phase-unwrapping outlier (`tCoh < 0.85` or `nTri > 0`)
is masked to `alpha = 0`, ensuring zero radar artifacts on reservoirs or tailings ponds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import pyproj
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_4site_physics_audit import (
    SITE_SPECS,
    _resolve_utm_epsg,
    find_site_dir,
    load_2d_velocity,
    load_mintpy_orbit,
    rasterize_geojson,
)


VMAX_BY_SITE = {
    "sardoba_breach_2020": 25.0,
    "shardara_dam": 15.0,
    "aktogay_mine": 25.0,
    "kostanay_ssgpo_karatomar": 15.0,
}


def _build_src_crs_and_transform(attrs: dict, feats: List[dict], shape: tuple):
    x0 = float(attrs["X_FIRST"])
    y0 = float(attrs["Y_FIRST"])
    dx = abs(float(attrs["X_STEP"]))
    dy = abs(float(attrs["Y_STEP"]))
    epsg = _resolve_utm_epsg(attrs, feats)
    src_crs = rasterio.crs.CRS.from_epsg(epsg if epsg is not None else 4326)
    src_tf = from_origin(x0, y0, dx, dy)
    return src_crs, src_tf


def export_site_overlay(
    site_id: str,
    spec: dict,
    site_dir: Path,
    out_dir: Path,
    tcoh_min: float = 0.85,
) -> dict:
    aoi_path = REPO_ROOT / spec["aoi"]
    gj = json.loads(aoi_path.read_text())
    feats = gj["features"]

    orb_d = load_mintpy_orbit(site_dir, "DESC")
    H, W = orb_d["vel"].shape
    masks, _ = rasterize_geojson(aoi_path, orb_d["attrs"], (H, W))

    # Strict QC mask: only high-coherence, zero-closure-error pixels survive (water -> 0% alpha)
    qc = np.isfinite(orb_d["vel"]) & (orb_d["tcoh"] >= tcoh_min) & (orb_d["ntri"] == 0)

    vu, _ = load_2d_velocity(site_dir, (H, W))
    if vu is not None:
        layer_type = "2D Vertical Up-Down"
        raw = vu.astype(np.float32)
        qc = qc & np.isfinite(raw)
        # Also require ASC QC if available so 2D overlay matches strict dual-orbit benchmark
        asc_dir = site_dir / "ASC" / "mintpy"
        if (asc_dir / "temporalCoherence.h5").exists():
            orb_a = load_mintpy_orbit(site_dir, "ASC")
            if orb_a["tcoh"].shape == (H, W):
                qc = qc & (orb_a["tcoh"] >= tcoh_min) & (orb_a["ntri"] == 0)
    else:
        layer_type = "1D DESC LOS"
        raw = orb_d["vel"].astype(np.float32)

    # Local-reference relative to urban control median (0 mm/yr = stable built-up ground)
    ref_mask = masks.get(spec["urban_ref"])
    if ref_mask is not None and (ref_mask & qc).sum() >= 10:
        ref_val = float(np.nanmedian(raw[ref_mask & qc]))
        vel = raw - ref_val
    else:
        vel = raw.copy()

    vel_masked = np.where(qc, vel, np.nan).astype(np.float32)

    # Reproject to EPSG:3857 (Web Mercator) so Leaflet L.imageOverlay aligns with zero latitude warp
    src_crs, src_tf = _build_src_crs_and_transform(orb_d["attrs"], feats, (H, W))
    dst_crs = rasterio.crs.CRS.from_epsg(3857)
    dst_tf, dst_w, dst_h = calculate_default_transform(src_crs, dst_crs, W, H, *rasterio.transform.array_bounds(H, W, src_tf))
    dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=vel_masked,
        destination=dst_arr,
        src_transform=src_tf,
        src_crs=src_crs,
        dst_transform=dst_tf,
        dst_crs=dst_crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )

    # Exact WGS84 corners of the EPSG:3857 raster for Leaflet imageOverlay
    left_m, bottom_m, right_m, top_m = rasterio.transform.array_bounds(dst_h, dst_w, dst_tf)
    inv_merc = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    west, south = inv_merc.transform(left_m, bottom_m)
    east, north = inv_merc.transform(right_m, top_m)

    vmax = float(VMAX_BY_SITE.get(site_id, 20.0))
    valid = np.isfinite(dst_arr)
    norm = np.clip((dst_arr + vmax) / (2.0 * vmax), 0.0, 1.0)
    rgba = (cm.get_cmap("RdBu")(np.where(valid, norm, 0.5)) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(valid, 235, 0).astype(np.uint8)

    png_name = f"{site_id}_vel.png"
    out_png = out_dir / png_name
    Image.fromarray(rgba, mode="RGBA").save(out_png, optimize=True)

    return {
        "site_id": site_id,
        "file": f"overlays/{png_name}",
        "layer_type": layer_type,
        "vmin": -vmax,
        "vmax": vmax,
        "units": "mm/yr",
        "bounds": [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]],
        "valid_px": int(valid.sum()),
        "shape": [int(dst_h), int(dst_w)],
        "size_kb": round(out_png.stat().st_size / 1024.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["/kaggle/working/kz_data", "/kaggle/input"])
    ap.add_argument("--out-dir", default="/kaggle/working/physics_audit_outputs/overlays")
    ap.add_argument("--tcoh-min", type=float, default=0.85)
    args = ap.parse_args()

    roots = [Path(r) for r in args.roots]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, dict] = {}
    for site_id, spec in SITE_SPECS.items():
        sdir = find_site_dir(site_id, roots)
        if sdir is None:
            print(f"[SKIP] {site_id} not found")
            continue
        info = export_site_overlay(site_id, spec, sdir, out_dir, tcoh_min=args.tcoh_min)
        manifest[site_id] = info
        print(
            f"[OK] {site_id}: {info['file']} ({info['layer_type']}, "
            f"±{info['vmax']:.0f} mm/yr, {info['valid_px']} px, {info['size_kb']} KB)"
        )

    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved manifest:", mpath)


if __name__ == "__main__":
    main()
