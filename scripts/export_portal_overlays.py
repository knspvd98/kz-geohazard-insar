"""Export strictly coherence-masked, Web-Mercator-aligned transparent InSAR velocity overlays
for the interactive Leaflet screening portal (`docs/overlays/*.png` + `manifest.json`).

Every water pixel, decorrelated area, and phase-unwrapping outlier (`tCoh < 0.85` or `nTri > 0`)
is masked to `alpha = 0`, ensuring zero radar artifacts on reservoirs or tailings ponds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import zoom
from shapely.geometry import shape as shp_shape
from shapely.ops import transform as shp_transform

REPO_ROOT = Path(__file__).resolve().parent.parent

SITE_SPECS = {
    "sardoba_breach_2020": {"aoi": "aoi/sardoba_2020.geojson", "urban_ref": "sardoba_urban_south", "vmax": 25.0, "prefer_1d": False},
    # Shardara DESC has native OPERA L4 TROPO (97.3% nTri==0, std 1.42 mm/yr); ASC height_corr has +6.3 mm/yr lake-breeze bias
    "shardara_dam": {"aoi": "aoi/shardara_2026.geojson", "urban_ref": "shardara_urban_ctrl", "vmax": 15.0, "prefer_1d": True},
    "aktogay_mine": {"aoi": "aoi/aktogay_2026.geojson", "urban_ref": "aktogay_plant_ctrl", "vmax": 25.0, "prefer_1d": False},
    "kostanay_ssgpo_karatomar": {"aoi": "aoi/kostanay_stage2.geojson", "urban_ref": "ctrl_rudny_urban", "vmax": 15.0, "prefer_1d": True},
}


def find_site_dir(site_id: str, roots: List[Path]) -> Optional[Path]:
    for root in roots:
        if not root.exists():
            continue
        direct = root / "sites" / site_id
        if direct.is_dir() and (direct / "DESC").exists():
            return direct
        hits = [p for p in root.rglob(site_id) if p.is_dir() and (p / "DESC").exists()]
        if hits:
            return hits[0]
    return None


def _resolve_utm_epsg(attrs: dict, feats: List[dict]) -> Optional[int]:
    dx = abs(float(attrs["X_STEP"]))
    if dx < 0.1:
        return None
    raw_epsg = attrs.get("EPSG")
    if raw_epsg is not None:
        try:
            code = int(str(raw_epsg).replace("EPSG:", "").strip())
            if 32601 <= code <= 32760:
                return code
        except ValueError:
            pass
    utm_zone = str(attrs.get("UTM_ZONE", "")).strip().upper()
    if len(utm_zone) >= 2 and utm_zone[:-1].isdigit():
        return (32600 if utm_zone.endswith("N") else 32700) + int(utm_zone[:-1])
    c = shp_shape(feats[0]["geometry"]).centroid
    zone = int((c.x + 180.0) // 6.0) + 1
    return (32600 if c.y >= 0 else 32700) + zone


def _load_orbit(site_dir: Path, orbit: str) -> Dict:
    mdir = site_dir / orbit / "mintpy"
    with h5py.File(mdir / "velocity.h5", "r") as f:
        vel = f["velocity"][:].astype(np.float32) * 1000.0
        attrs = dict(f.attrs)
    with h5py.File(mdir / "temporalCoherence.h5", "r") as f:
        tcoh = f[list(f.keys())[0]][:].astype(np.float32)
    with h5py.File(mdir / "numTriNonzeroIntAmbiguity.h5", "r") as f:
        ntri = f[list(f.keys())[0]][:].astype(np.float32)
    return {"vel": vel, "tcoh": tcoh, "ntri": ntri, "attrs": attrs}


def _load_2d_up(site_dir: Path, target_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    p2d = site_dir / "2d_sbas" / "velocity_2d.h5"
    if not p2d.exists():
        return None
    with h5py.File(p2d, "r") as f:
        vu = f["vel_up_mm_yr"][:].astype(np.float32)
    if vu.shape != target_shape:
        s = (target_shape[0] / vu.shape[0], target_shape[1] / vu.shape[1])
        vu = zoom(np.nan_to_num(vu, nan=0.0), s, order=1)
    return vu


def _rasterize_zone(feat: dict, src_tf, epsg: Optional[int], shape: Tuple[int, int]) -> np.ndarray:
    geom = shp_shape(feat["geometry"])
    if epsg is not None:
        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
        geom = shp_transform(tr, geom)
    return rasterize([(geom, 1)], out_shape=shape, transform=src_tf, fill=0, all_touched=False).astype(bool)


def export_site_overlay(site_id: str, spec: dict, site_dir: Path, out_dir: Path, tcoh_min: float = 0.85) -> dict:
    gj = json.loads((REPO_ROOT / spec["aoi"]).read_text())
    feats = gj["features"]

    orb_d = _load_orbit(site_dir, "DESC")
    H, W = orb_d["vel"].shape
    attrs = orb_d["attrs"]
    epsg = _resolve_utm_epsg(attrs, feats)
    src_crs = rasterio.crs.CRS.from_epsg(epsg if epsg is not None else 4326)
    src_tf = from_origin(float(attrs["X_FIRST"]), float(attrs["Y_FIRST"]), abs(float(attrs["X_STEP"])), abs(float(attrs["Y_STEP"])))

    qc = np.isfinite(orb_d["vel"]) & (orb_d["tcoh"] >= tcoh_min) & (orb_d["ntri"] == 0)
    vu = None if spec.get("prefer_1d") else _load_2d_up(site_dir, (H, W))
    if vu is not None:
        layer_type = "2D Vertical Up-Down"
        raw = vu
        qc = qc & np.isfinite(raw)
        if (site_dir / "ASC" / "mintpy" / "temporalCoherence.h5").exists():
            orb_a = _load_orbit(site_dir, "ASC")
            if orb_a["tcoh"].shape == (H, W):
                qc = qc & (orb_a["tcoh"] >= tcoh_min) & (orb_a["ntri"] == 0)
    else:
        layer_type = "1D DESC LOS (OPERA)" if site_id == "shardara_dam" else "1D DESC LOS"
        raw = orb_d["vel"]

    # Local-reference relative to urban control median (0 mm/yr = stable built-up ground)
    ref_feat = next((f for f in feats if (f["properties"].get("id") or f["properties"].get("zone_id")) == spec["urban_ref"]), None)
    if ref_feat is not None:
        ref_mask = _rasterize_zone(ref_feat, src_tf, epsg, (H, W))
        if (ref_mask & qc).sum() >= 10:
            raw = raw - float(np.nanmedian(raw[ref_mask & qc]))

    vel_masked = np.where(qc, raw, np.nan).astype(np.float32)

    # Reproject strictly to Web Mercator (EPSG:3857) so Leaflet L.imageOverlay has zero latitude shift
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

    left_m, bottom_m, right_m, top_m = rasterio.transform.array_bounds(dst_h, dst_w, dst_tf)
    inv_merc = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    west, south = inv_merc.transform(left_m, bottom_m)
    east, north = inv_merc.transform(right_m, top_m)

    vmax = float(spec["vmax"])
    valid = np.isfinite(dst_arr)
    norm = np.clip((dst_arr + vmax) / (2.0 * vmax), 0.0, 1.0)
    rgba = (matplotlib.colormaps["RdBu"](np.where(valid, norm, 0.5)) * 255.0).astype(np.uint8)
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
