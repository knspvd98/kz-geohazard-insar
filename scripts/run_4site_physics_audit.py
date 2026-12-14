"""End-to-end 4-Site Pure-Physics InSAR Audit, Hydro-Elastic Coupling, 300-DPI Figures & Interactive Portal.

Runs with ZERO Deep Learning and ZERO LLM dependencies on CPU or GPU.
Auto-discovers the 4 sites (`kostanay_ssgpo_karatomar`, `sardoba_breach_2020`, `aktogay_mine`, `shardara_dam`)
under given search roots (e.g., `/kaggle/working/kz_data` and `/kaggle/input`).

Outputs (written to `--out-dir`):
  - `physics_audit_4sites.csv` & `physics_audit_4sites.json`
  - `sardoba_exact_polygon_benchmark.json` (Pure-Physics vs Raw MintPy on exact GeoJSON dam crest!)
  - `fig_4site_physics_summary.png` (300 DPI)
  - `kz_geohazard_portal.html` (Interactive Leaflet portal with Esri World Imagery + CartoDB Positron)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.warp
import rasterio.windows
from rasterio.features import rasterize
from scipy.ndimage import zoom
from shapely.geometry import shape as shp_shape
from shapely.ops import transform as shp_transform
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kz_insar.geomechanics import (
    CREST_CENTERLINES_WGS84,
    compute_fukuzono_inverse_velocity_score,
    evaluate_imbalanced_early_warning,
    extract_crest_chainage_profile,
    fetch_open_meteo_daily_temp,
    fit_hst_model,
)
from kz_insar.physics_suite import (
    build_s2_water_area_series,
    causal_cusum_subsidence,
    classify_physical_regime,
    compute_hydro_elastic_coupling,
    dates_to_decimal_years,
    fit_deseasonalized_physics_grid,
    robust_zscore_scene,
    subtract_local_background,
)
from kz_insar.s2_optical import read_s2_multispectral_crop, search_s2_l2a
from kz_insar.validation import audit_timeseries, compute_dual_detection_limits


def find_site_dir(site_id: str, roots: List[Path]) -> Optional[Path]:
    for root in roots:
        if not root.exists():
            continue
        hits = [p for p in root.rglob(site_id) if p.is_dir() and (p / "DESC").exists()]
        if hits:
            return hits[0]
    return None


def load_mintpy_orbit(site_dir: Path, orbit: str) -> Dict:
    mdir = site_dir / orbit / "mintpy"
    ts_files = sorted(mdir.glob("timeseries_*demErr.h5"))
    ts_path = ts_files[-1] if ts_files else (mdir / "timeseries.h5")
    with h5py.File(ts_path, "r") as f:
        ts_mm = f["timeseries"][:].astype(np.float32) * 1000.0
        dates = [d.decode() if isinstance(d, bytes) else str(d) for d in f["date"][:]]
        attrs = dict(f.attrs)
    with h5py.File(mdir / "velocity.h5", "r") as f:
        vel = f["velocity"][:].astype(np.float32) * 1000.0
        if "EPSG" not in attrs:
            attrs.update(dict(f.attrs))
    with h5py.File(mdir / "temporalCoherence.h5", "r") as f:
        tcoh = f[list(f.keys())[0]][:].astype(np.float32)
    with h5py.File(mdir / "numTriNonzeroIntAmbiguity.h5", "r") as f:
        ntri = f[list(f.keys())[0]][:].astype(np.float32)
    with h5py.File(mdir / "inputs/geometryGeo.h5", "r") as f:
        dem = f["height"][:].astype(np.float32)
    return {
        "ts_mm": ts_mm,
        "dates": dates,
        "t_yr": dates_to_decimal_years(dates),
        "vel": vel,
        "tcoh": tcoh,
        "ntri": ntri,
        "dem": dem,
        "attrs": attrs,
        "ts_name": ts_path.name,
    }


def load_2d_velocity(site_dir: Path, target_shape: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    p2d = site_dir / "2d_sbas/velocity_2d.h5"
    if not p2d.exists():
        return None, None
    with h5py.File(p2d, "r") as f:
        vu = f["vel_up_mm_yr"][:].astype(np.float32)
        ve = f["vel_ew_mm_yr"][:].astype(np.float32)
    if vu.shape != target_shape:
        s = (target_shape[0] / vu.shape[0], target_shape[1] / vu.shape[1])
        vu = zoom(np.nan_to_num(vu, nan=0.0), s, order=1)
        ve = zoom(np.nan_to_num(ve, nan=0.0), s, order=1)
    return vu, ve


def _resolve_utm_epsg(attrs: dict, feats: List[dict]) -> Optional[int]:
    """Return projected EPSG code (e.g. 32642) for meter grids, or None for geographic degree grids.
    Guards against MintPy/GDAL unit codes like EPSG:9122 (degree) written into the EPSG attribute."""
    dx = abs(float(attrs["X_STEP"]))
    if dx < 0.1:
        return None  # already EPSG:4326 degrees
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
        z = int(utm_zone[:-1])
        return (32600 if utm_zone.endswith("N") else 32700) + z
    # Fallback: derive WGS84 UTM zone directly from first feature centroid
    c = shp_shape(feats[0]["geometry"]).centroid
    z = int((c.x + 180.0) // 6.0) + 1
    return (32600 if c.y >= 0 else 32700) + z


def rasterize_geojson(geojson_path: Path, attrs: dict, shape: Tuple[int, int]) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    H, W = shape
    x0, dx = float(attrs["X_FIRST"]), float(attrs["X_STEP"])
    y0, dy = float(attrs["Y_FIRST"]), float(attrs["Y_STEP"])
    tf = rasterio.transform.from_origin(x0, y0, abs(dx), abs(dy))
    with open(geojson_path) as f:
        feats = json.load(f)["features"]
    epsg = _resolve_utm_epsg(attrs, feats)
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform if epsg is not None else None
    masks = {}
    for feat in feats:
        zid = feat["properties"]["id"]
        geom = shp_shape(feat["geometry"])
        geom_proj = shp_transform(tr, geom) if tr is not None else geom
        masks[zid] = rasterize(
            [(geom_proj, 1)], out_shape=(H, W), transform=tf, fill=0, all_touched=False
        ).astype(bool)
    return masks, feats


def compute_opt_change_z(site_dir: Path, site_id: str, shape: Tuple[int, int], valid_mask: np.ndarray, extra_s2_dir: Path) -> Optional[np.ndarray]:
    candidates = [
        site_dir / "s2_optical/s2_pair.npz",
        extra_s2_dir / f"{site_id}_s2_pair.npz",
        extra_s2_dir / "shardara_s2_pair.npz" if site_id == "shardara_dam" else Path("/nonexistent"),
    ]
    s2_path = next((p for p in candidates if p.exists()), None)
    if s2_path is None:
        return None
    s2 = np.load(s2_path)
    H, W = shape
    def rs(a):
        return zoom(a.astype(np.float32), (H / a.shape[0], W / a.shape[1]), order=1)
    r0, g0, b0 = rs(s2["t0_red"]), rs(s2["t0_green"]), rs(s2["t0_blue"])
    r1, g1, b1 = rs(s2["t1_red"]), rs(s2["t1_green"]), rs(s2["t1_blue"])
    d_rgb = np.sqrt((r1 - r0) ** 2 + (g1 - g0) ** 2 + (b1 - b0) ** 2)
    z_rgb = robust_zscore_scene(d_rgb, valid_mask)
    if "t0_bsi" in s2 and "t1_bsi" in s2:
        d_bsi = np.abs(rs(s2["t1_bsi"]) - rs(s2["t0_bsi"]))
        z_bsi = robust_zscore_scene(d_bsi, valid_mask)
        return np.maximum(z_rgb, z_bsi).astype(np.float32)
    return z_rgb.astype(np.float32)


def build_leaflet_portal(
    out_html: Path,
    site_configs: dict,
    zone_rows: List[dict],
    geojson_by_site: Dict[str, List[dict]],
) -> None:
    """Write a standalone interactive Leaflet portal using Esri World Imagery + CartoDB Positron (zero OSM 403!)."""
    row_lookup = {(r["site_id"], r["zone_id"]): r for r in zone_rows}
    status_colors = {
        "SILENT_GEOTECHNICAL_CREEP": "#dc2626",
        "ACTIVE_EARTHWORKS_OR_MINING": "#f97316",
        "AGRICULTURAL_SUBSIDENCE": "#eab308",
        "STABLE_HYDRO_ELASTIC": "#0284c7",
        "STABLE_BELOW_2SIGMA": "#16a34a",
        "INCONCLUSIVE_QC": "#64748b",
    }

    features_js = []
    for sid, feats in geojson_by_site.items():
        for feat in feats:
            zid = feat["properties"]["id"]
            r = row_lookup.get((sid, zid))
            if not r:
                continue
            props = {
                "site_id": sid,
                "site_name": site_configs[sid]["name"],
                "zone_id": zid,
                "zone_name": feat["properties"].get("name", zid),
                "role": feat["properties"].get("role", ""),
                "color": status_colors.get(r["status"], "#64748b"),
                "status": r["status"],
                "mechanism": r["mechanism"],
                "n_px": r["n_qc_px"],
                "vel_rel": r["vel_rel_mmyr"],
                "lodo": f"[{r['lodo_min']}, {r['lodo_max']}]",
                "ci95": f"[{r['boot_ci95_lo']}, {r['boot_ci95_hi']}]",
                "accel": r["accel_mmyr2"],
                "p_accel": r["p_accel"],
                "vel_up": r["vel_up_rel_mmyr"],
                "vel_ew": r["vel_ew_rel_mmyr"],
                "r_hydro": r["r_hydro_detrended"],
                "limit_2s": r["dam_2sigma_mmyr"],
                "opt_z": r["opt_change_z"],
            }
            features_js.append({"type": "Feature", "properties": props, "geometry": feat["geometry"]})

    site_buttons = []
    for sid in ["sardoba_breach_2020", "shardara_dam", "aktogay_mine", "kostanay_ssgpo_karatomar"]:
        if sid in site_configs:
            sc = site_configs[sid]
            site_buttons.append((sid, sc["name"].split("(")[0].strip(), sc["center_lat"], sc["center_lon"]))

    btn_html = "\n".join(
        f'<button onclick="map.flyTo([{lat}, {lon}], 13)" style="margin:2px;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer;font-size:12px;">{label}</button>'
        for _, label, lat, lon in site_buttons
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>KZ-GeoInSAR — 4-Site Pure-Physics Geohazard Portal</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map {{ height: 100%; margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .panel {{ position: absolute; top: 12px; left: 54px; z-index: 1000; background: rgba(255,255,255,0.94); padding: 10px 14px; border-radius: 10px; box-shadow: 0 2px 12px rgba(0,0,0,0.18); max-width: 460px; }}
  .legend {{ position: absolute; bottom: 24px; right: 14px; z-index: 1000; background: rgba(255,255,255,0.94); padding: 10px 12px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.18); font-size: 12px; line-height: 1.6; }}
  .dot {{ display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:6px; vertical-align:middle; }}
</style>
</head>
<body>
<div id="map"></div>
<div class="panel">
  <div style="font-weight:700;font-size:14px;margin-bottom:4px;">KZ-GeoInSAR — 4-Site Pure-Physics Audit Portal</div>
  <div style="font-size:11px;color:#475569;margin-bottom:6px;">Sentinel-1 2D SBAS + OPERA TROPO + LODO/Bootstrap + Sentinel-2 NDWI Hydro-Coupling</div>
  <div>{btn_html}</div>
</div>
<div class="legend">
  <b>Physical Attribution</b><br/>
  <span class="dot" style="background:#dc2626"></span>Silent Geotechnical Creep<br/>
  <span class="dot" style="background:#f97316"></span>Active Earthworks / Mining<br/>
  <span class="dot" style="background:#eab308"></span>Agricultural / Groundwater Compaction<br/>
  <span class="dot" style="background:#0284c7"></span>Stable (Hydro-Elastic Breathing)<br/>
  <span class="dot" style="background:#16a34a"></span>Stable (&lt; 2&sigma; Dam Limit)<br/>
  <span class="dot" style="background:#64748b"></span>Inconclusive QC
</div>
<script>
const esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
  attribution: 'Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics', maxZoom: 18
}});
const cartoLight = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
  attribution: '&copy; CARTO', maxZoom: 19
}});
const map = L.map('map', {{ center: [41.253, 67.968], zoom: 12, layers: [esriSat] }});
L.control.layers({{"Esri Satellite": esriSat, "CartoDB Light": cartoLight}}).addTo(map);

const data = {json.dumps({"type": "FeatureCollection", "features": features_js}, ensure_ascii=False)};
L.geoJSON(data, {{
  style: f => ({{ color: f.properties.color, weight: 2.5, fillColor: f.properties.color, fillOpacity: 0.28 }}),
  onEachFeature: (f, layer) => {{
    const p = f.properties;
    const fmt = v => (v === null || v === undefined || Number.isNaN(v)) ? 'n/a' : v;
    layer.bindPopup(`
      <div style="font-size:12px;min-width:250px;">
        <b>${{p.zone_name}}</b><br/>
        <span style="color:#64748b">${{p.site_name}}</span><hr style="margin:5px 0"/>
        <b>Status:</b> <span style="color:${{p.color}};font-weight:700">${{p.status}}</span><br/>
        <b>Mechanism:</b> ${{p.mechanism}}<br/>
        <b>Rel. LOS vel:</b> ${{fmt(p.vel_rel)}} mm/yr (2&sigma; limit: &plusmn;${{fmt(p.limit_2s)}})<br/>
        <b>LODO range:</b> ${{p.lodo}} | <b>95% CI:</b> ${{p.ci95}}<br/>
        <b>Acceleration:</b> ${{fmt(p.accel)}} mm/yr&sup2; (p=${{fmt(p.p_accel)}})<br/>
        <b>2D Up / EW:</b> ${{fmt(p.vel_up)}} / ${{fmt(p.vel_ew)}} mm/yr<br/>
        <b>Hydro r (detrended):</b> ${{fmt(p.r_hydro)}} | <b>S2 z:</b> ${{fmt(p.opt_z)}} | <b>QC px:</b> ${{p.n_px}}
      </div>
    `);
  }}
}}).addTo(map);
</script>
</body>
</html>"""
    out_html.write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["/kaggle/working/kz_data", "/kaggle/input"])
    ap.add_argument("--out-dir", default="/kaggle/working/physics_audit_outputs")
    ap.add_argument("--skip-hydro", action="store_true", help="Skip live Sentinel-2 STAC water-area queries")
    args = ap.parse_args()

    roots = [Path(r) for r in args.roots]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(REPO_ROOT / "configs/sites.json") as f:
        cfg_all = json.load(f)["sites"]

    active_sites = ["sardoba_breach_2020", "shardara_dam", "aktogay_mine", "kostanay_ssgpo_karatomar"]
    zone_rows: List[dict] = []
    geojson_by_site: Dict[str, List[dict]] = {}
    plot_cache: Dict[str, dict] = {}
    sardoba_benchmark: Dict[str, dict] = {}
    hst_summary: Dict[str, dict] = {}
    crest_profiles: Dict[str, dict] = {}
    crest_summary: Dict[str, dict] = {}
    qc_sensitivity: Dict[str, dict] = {}
    shardara_tropo_ablation: Dict[str, dict] = {}
    # Reservoir-specific HST eligibility (exclude tailings dams 15km away from Karatomar reservoir!)
    hst_allowed_zones = {
        "sardoba_breach_2020": ("sardoba_north_dam", "sardoba_west_dam", "sardoba_dry_ctrl_west"),
        "shardara_dam": ("shardara_main_dam", "shardara_natural_ctrl"),
        "kostanay_ssgpo_karatomar": ("karatomarskoe_dam", "ctrl_stable_north"),
    }

    for sid in active_sites:
        sdir = find_site_dir(sid, roots)
        if sdir is None:
            print(f"[SKIP] {sid} not found in {roots}")
            continue
        scfg = cfg_all[sid]
        aoi_path = REPO_ROOT / scfg["aoi_geojson"]
        print(f"\n================ {sid} ({sdir}) ================")

        orb_d = load_mintpy_orbit(sdir, "DESC")
        H, W = orb_d["vel"].shape
        masks, feats = rasterize_geojson(aoi_path, orb_d["attrs"], (H, W))
        geojson_by_site[sid] = feats

        qc_d = np.isfinite(orb_d["vel"]) & (orb_d["tcoh"] >= 0.75) & (orb_d["ntri"] == 0)
        # Build urban & natural control masks from GeoJSON roles
        urban_m = np.zeros((H, W), dtype=bool)
        nat_m = np.zeros((H, W), dtype=bool)
        for feat in feats:
            r = feat["properties"].get("role", "")
            zid = feat["properties"]["id"]
            if r == "urban_control":
                urban_m |= masks[zid]
            elif r in ("natural_control", "stable_ctrl"):
                nat_m |= masks[zid]

        # Local stable background reference (prefer urban_control, fallback natural_control)
        ref_m = urban_m if (urban_m & qc_d).sum() >= 25 else nat_m
        ts_rel, bg_series = subtract_local_background(orb_d["ts_mm"], ref_m, qc_mask=qc_d)

        # Pure-physics vectorized grid fit + strictly causal CUSUM
        phys = fit_deseasonalized_physics_grid(ts_rel, orb_d["t_yr"])
        cusum_cube, cusum_final = causal_cusum_subsidence(ts_rel, drift_mm=0.25)

        # Dual detection limits on local-background-referenced velocity
        vel_rel = phys["vel_deseas"]
        limits = compute_dual_detection_limits(vel_rel, qc_d, urban_m, nat_m if nat_m.sum() > 20 else urban_m)
        dam_limit = limits.get("natural_dam_limit_2sigma")
        if dam_limit is None or not np.isfinite(dam_limit):
            dam_limit = limits.get("urban_floor_2sigma", 5.0)
        print(f"  Dual 2sigma limits: urban={limits.get('urban_floor_2sigma')} mm/yr | natural/dam={dam_limit} mm/yr")

        # 2D Up-Down & East-West velocities (also background-referenced to ref_m!)
        vu, ve = load_2d_velocity(sdir, (H, W))
        if vu is not None and (ref_m & np.isfinite(vu)).sum() >= 10:
            vu = vu - float(np.nanmedian(vu[ref_m]))
            ve = ve - float(np.nanmedian(ve[ref_m]))

        # Optical within-scene change z-score
        opt_z_map = compute_opt_change_z(sdir, sid, (H, W), np.isfinite(orb_d["vel"]) & (orb_d["tcoh"] >= 0.5), Path("/kaggle/working"))

        # Sentinel-2 NDWI reservoir water-area time series + Open-Meteo ERA5 daily temperature (for HST model!)
        water_series = None
        temp_dates, temp_c = None, None
        if (not args.skip_hydro) and ("water_bbox_wgs84" in scfg):
            d_start = f"{orb_d['dates'][0][:4]}-{orb_d['dates'][0][4:6]}-{orb_d['dates'][0][6:8]}"
            d_end = f"{orb_d['dates'][-1][:4]}-{orb_d['dates'][-1][4:6]}-{orb_d['dates'][-1][6:8]}"
            print(f"  Querying S2 NDWI water-area series (up to 45 scenes, {d_start}..{d_end})...", flush=True)
            water_series = build_s2_water_area_series(tuple(scfg["water_bbox_wgs84"]), d_start, d_end, max_cloud=12.0, max_scenes=45)
            print(f"  -> {len(water_series['dates'])} cloud-free S2 scenes | area range: "
                  f"{water_series['area_km2'].min():.2f}..{water_series['area_km2'].max():.2f} km^2" if len(water_series["dates"]) else "  -> 0 S2 scenes")
            try:
                temp_dates, temp_c = fetch_open_meteo_daily_temp(scfg["center_lat"], scfg["center_lon"], d_start, d_end)
                print(f"  -> Open-Meteo ERA5 daily temp: {len(temp_c)} days ({temp_c.min():.1f}..{temp_c.max():.1f} C)")
            except Exception as ex:
                print(f"  -> [WARN] Open-Meteo temp unavailable ({ex}); HST will use sin/cos seasonal basis")

        # Per-zone quantitative physics audit
        site_ts_curves = {}
        for feat in feats:
            zid = feat["properties"]["id"]
            role = feat["properties"].get("role", "")
            if role == "water_ref":
                continue
            zm = masks[zid]
            fin = zm & np.isfinite(orb_d["vel"])
            z_qc = zm & qc_d
            n_tot = int(fin.sum())
            n_qc = int(z_qc.sum())
            if n_tot < 5:
                continue
            use_m = z_qc if n_qc >= 10 else fin
            ntri_zero_frac = float((orb_d["ntri"][fin] == 0).mean())
            tcoh_med = float(np.nanmedian(orb_d["tcoh"][fin]))

            # Zone median time series (local-background-referenced!)
            z_ts = np.nanmedian(ts_rel[:, use_m], axis=1)
            aud = audit_timeseries(orb_d["t_yr"], z_ts, bg_mm=None, n_boot=1000)

            vel_med = float(np.nanmedian(vel_rel[use_m]))
            vel_p05 = float(np.nanpercentile(vel_rel[use_m], 5))
            acc_med = float(np.nanmedian(phys["accel_mmyr2"][use_m]))
            p_acc_med = float(np.nanmedian(phys["p_accel"][use_m]))
            seas_med = float(np.nanmedian(phys["seas_amp_mm"][use_m]))
            vu_med = round(float(np.nanmedian(vu[use_m])), 2) if (vu is not None and np.isfinite(vu[use_m]).any()) else None
            ve_med = round(float(np.nanmedian(ve[use_m])), 2) if (ve is not None and np.isfinite(ve[use_m]).any()) else None
            opt_z_med = round(float(np.nanmedian(opt_z_map[use_m])), 2) if opt_z_map is not None else 0.0

            hydro = {"r_hydro_raw": None, "r_hydro_detrended": None, "water_range_km2": None}
            if water_series is not None and len(water_series["dates"]) >= 4:
                hydro = compute_hydro_elastic_coupling(orb_d["dates"], z_ts, water_series["dates"], water_series["area_km2"])

            attr = classify_physical_regime(
                vel_mmyr=vel_med,
                limit_2sigma_mmyr=float(dam_limit),
                num_tri_zero_frac=ntri_zero_frac,
                tcoh_med=tcoh_med,
                opt_change_z=opt_z_med,
                n_qc_px=n_qc,
                role=role,
                r_hydro_detrended=hydro["r_hydro_detrended"],
                vel_up_mmyr=vu_med,
                vel_ew_mmyr=ve_med,
            )

            row = {
                "site_id": sid,
                "zone_id": zid,
                "role": role,
                "n_px": n_tot,
                "n_qc_px": n_qc,
                "tcoh_med": round(tcoh_med, 3),
                "ntri0_pct": round(ntri_zero_frac * 100.0, 1),
                "vel_rel_mmyr": round(vel_med, 2),
                "vel_p05_mmyr": round(vel_p05, 2),
                "lodo_min": round(aud.lodo_min, 2),
                "lodo_max": round(aud.lodo_max, 2),
                "boot_ci95_lo": round(aud.boot_ci95_low, 2),
                "boot_ci95_hi": round(aud.boot_ci95_high, 2),
                "accel_mmyr2": round(acc_med, 2),
                "p_accel": round(p_acc_med, 4),
                "seas_amp_mm": round(seas_med, 2),
                "vel_up_rel_mmyr": vu_med,
                "vel_ew_rel_mmyr": ve_med,
                "r_hydro_raw": hydro["r_hydro_raw"],
                "r_hydro_detrended": hydro["r_hydro_detrended"],
                "water_range_km2": hydro["water_range_km2"],
                "opt_change_z": opt_z_med,
                "urban_2sigma_mmyr": limits.get("urban_floor_2sigma"),
                "dam_2sigma_mmyr": dam_limit,
                "status": attr["status"],
                "mechanism": attr["mechanism"],
            }
            zone_rows.append(row)
            site_ts_curves[zid] = z_ts
            print(f"  [{zid:22s}] QC={n_qc:4d}/{n_tot:4d} (nTri0={ntri_zero_frac*100:4.1f}%) | "
                  f"v={vel_med:+6.2f} (p05={vel_p05:+6.2f}) | LODO=[{aud.lodo_min:+5.1f},{aud.lodo_max:+5.1f}] | "
                  f"2D=({vu_med},{ve_med}) | r_hy={hydro['r_hydro_detrended']} | {attr['status']}")

            # Run full geotechnical HST model ONLY on true reservoir dams + placebo natural controls (NOT SSGPO 15km away!)
            if zid in hst_allowed_zones.get(sid, ()) and water_series is not None and len(water_series["dates"]) >= 5:
                hst = fit_hst_model(orb_d["dates"], z_ts, water_series["dates"], water_series["area_km2"], temp_dates, temp_c)
                if hst.get("hst_ok"):
                    hst["is_placebo_control"] = role in ("natural_control", "stable_ctrl", "urban_control")
                    hst_summary[f"{sid}:{zid}"] = hst
                    tag = "PLACEBO" if hst["is_placebo_control"] else "DAM"
                    print(f"    -> HST-{tag} [{zid}] RMS={hst['disp_rms_mm']:.2f}mm | R2={hst['r2_hst_total']:.3f} (opt lag={hst['opt_lag_days']}d) | "
                          f"fixed-0d(dR2_T={hst['fixed_lag_0d']['delta_r2_time']:.3f} CI{hst['block_boot_ci95_dr2_time_lag0']}, "
                          f"dR2_H={hst['fixed_lag_0d']['delta_r2_hydro']:.3f} CI{hst['block_boot_ci95_dr2_hydro_lag0']}) | v_T={hst['hst_vel_time_mmyr']:+.2f} mm/yr")

            # QC strictness sensitivity check on primary deforming dams (Sardoba North Dam & Aktogay TSF Dam)
            if zid in ("sardoba_north_dam", "aktogay_tsf_dam"):
                tiers = {}
                for tname, tm in [
                    ("strict_nTri0_tCoh85", zm & np.isfinite(vel_rel) & (orb_d["ntri"] == 0) & (orb_d["tcoh"] >= 0.85)),
                    ("standard_nTri0_tCoh75", zm & np.isfinite(vel_rel) & (orb_d["ntri"] == 0) & (orb_d["tcoh"] >= 0.75)),
                    ("relaxed_all_tCoh70", zm & np.isfinite(vel_rel) & (orb_d["tcoh"] >= 0.70)),
                ]:
                    if tm.sum() >= 5:
                        tiers[tname] = {
                            "n_px": int(tm.sum()),
                            "vel_los_med": round(float(np.nanmedian(vel_rel[tm])), 2),
                            "vel_los_p05": round(float(np.nanpercentile(vel_rel[tm], 5)), 2),
                            "vel_up_med": round(float(np.nanmedian(vu[tm])), 2) if (vu is not None and np.isfinite(vu[tm]).any()) else None,
                        }
                qc_sensitivity[f"{sid}:{zid}"] = tiers
                print(f"    -> QC SENSITIVITY [{zid}]: " + " | ".join(
                    f"{k}: n={v['n_px']}, v={v['vel_los_med']:+.2f} (Up={v['vel_up_med']})" for k, v in tiers.items()
                ))

        # Along-crest chainage profile (0 -> L km) + differential settlement gradient (dS/dL)
        # Note: for Shardara, ASC fell back to empirical height_correlation (+6.27 mm/yr lake-breeze bias,
        # std 5.24 mm/yr), so along-crest gradient uses native OPERA L4 TROPO DESC (std 1.42 mm/yr, 97.3% nTri==0).
        if sid in CREST_CENTERLINES_WGS84:
            cl = CREST_CENTERLINES_WGS84[sid]
            epsg_site = _resolve_utm_epsg(orb_d["attrs"], feats) or 32642
            use_2d_prof = sid != "shardara_dam"
            prof = extract_crest_chainage_profile(
                coords_wgs84=cl["coords"],
                attrs=orb_d["attrs"],
                epsg=epsg_site,
                vel_los=vel_rel,
                qc_mask=qc_d,
                vel_up=vu if use_2d_prof else None,
                vel_ew=ve if use_2d_prof else None,
                cusum_final=cusum_final,
                t_span_yr=float(orb_d["t_yr"][-1]),
            )
            crest_profiles[sid] = prof
            crest_summary[sid] = {
                k: v for k, v in prof.items()
                if not isinstance(v, np.ndarray)
            }
            print(f"  [CHAINAGE {cl['title']}] L={prof['length_km']} km | min={prof['min_vel_mmyr']:+.2f} mm/yr | "
                  f"peak-to-peak={prof['peak_to_peak_mmyr']:.2f} mm/yr | "
                  f"max |dV/dS|={prof['max_grad_mm_yr_100m']:.2f} mm/yr per 100m (p95={prof['p95_grad_mm_yr_100m']:.2f}, beta={prof['max_angular_distortion_beta']:.1e})")

        # Shardara ASC (height_correlation) vs DESC (OPERA TROPO) quantitative ablation
        if sid == "shardara_dam":
            orb_a = load_mintpy_orbit(sdir, "ASC")
            m_a, _ = rasterize_geojson(aoi_path, orb_a["attrs"], orb_a["vel"].shape)
            qc_a = np.isfinite(orb_a["vel"]) & (orb_a["tcoh"] >= 0.75) & (orb_a["ntri"] == 0)
            va_dam = orb_a["vel"][m_a["shardara_main_dam"] & qc_a]
            va_urb = orb_a["vel"][m_a["shardara_urban_ctrl"] & qc_a]
            vd_dam = orb_d["vel"][masks["shardara_main_dam"] & qc_d]
            vd_urb = orb_d["vel"][masks["shardara_urban_ctrl"] & qc_d]
            ts_a_rel = np.nanmedian(orb_a["ts_mm"][:, m_a["shardara_main_dam"] & qc_a], axis=1) - np.nanmedian(orb_a["ts_mm"][:, m_a["shardara_urban_ctrl"] & qc_a], axis=1)
            ts_d_rel = np.nanmedian(orb_d["ts_mm"][:, masks["shardara_main_dam"] & qc_d], axis=1) - np.nanmedian(orb_d["ts_mm"][:, masks["shardara_urban_ctrl"] & qc_d], axis=1)
            shardara_tropo_ablation = {
                "ASC_height_corr": {
                    "ts_file": orb_a["ts_name"],
                    "dam_vel_med": round(float(np.nanmedian(va_dam)), 2),
                    "urb_vel_med": round(float(np.nanmedian(va_urb)), 2),
                    "dam_minus_urb": round(float(np.nanmedian(va_dam) - np.nanmedian(va_urb)), 2),
                    "dam_spatial_std": round(float(np.nanstd(va_dam)), 2),
                    "n_steps_gt4mm": int(np.sum(np.abs(np.diff(ts_a_rel)) > 4.0)),
                },
                "DESC_OPERA_tropo": {
                    "ts_file": orb_d["ts_name"],
                    "dam_vel_med": round(float(np.nanmedian(vd_dam)), 2),
                    "urb_vel_med": round(float(np.nanmedian(vd_urb)), 2),
                    "dam_minus_urb": round(float(np.nanmedian(vd_dam) - np.nanmedian(vd_urb)), 2),
                    "dam_spatial_std": round(float(np.nanstd(vd_dam)), 2),
                    "n_steps_gt4mm": int(np.sum(np.abs(np.diff(ts_d_rel)) > 4.0)),
                },
            }
            print(f"  [SHARDARA OPERA vs HEIGHT_CORR] ASC (height_corr): rel={shardara_tropo_ablation['ASC_height_corr']['dam_minus_urb']:+.2f}, std={shardara_tropo_ablation['ASC_height_corr']['dam_spatial_std']:.2f}, steps>4mm={shardara_tropo_ablation['ASC_height_corr']['n_steps_gt4mm']}")
            print(f"                                  DESC(OPERA TROPO): rel={shardara_tropo_ablation['DESC_OPERA_tropo']['dam_minus_urb']:+.2f}, std={shardara_tropo_ablation['DESC_OPERA_tropo']['dam_spatial_std']:.2f}, steps>4mm={shardara_tropo_ablation['DESC_OPERA_tropo']['n_steps_gt4mm']}")

        # Exact-GeoJSON-polygon imbalanced Q1 benchmark on Sardoba (ROC-AUC, PR-AUC, Recall@1%FAR, FAR/km2, Fukuzono 1/v!)
        if sid == "sardoba_breach_2020":
            for orb_name in ["DESC", "ASC"]:
                orb_o = orb_d if orb_name == "DESC" else load_mintpy_orbit(sdir, "ASC")
                m_o, _ = rasterize_geojson(aoi_path, orb_o["attrs"], orb_o["vel"].shape)
                qc_o = np.isfinite(orb_o["vel"]) & (orb_o["tcoh"] >= 0.70)
                ref_o = m_o["sardoba_urban_south"] & qc_o
                ts_o, _ = subtract_local_background(orb_o["ts_mm"], ref_o)
                ph_o = fit_deseasonalized_physics_grid(ts_o, orb_o["t_yr"])
                cu_cube, cu_fin = causal_cusum_subsidence(ts_o, drift_mm=0.25)
                fuk_score = compute_fukuzono_inverse_velocity_score(ts_o, orb_o["t_yr"])

                m_dam = m_o["sardoba_north_dam"] & qc_o
                bg_keys = [k for k in ("sardoba_ag_fields", "sardoba_urban_south", "sardoba_dry_ctrl_west") if k in m_o]
                m_bg = np.zeros_like(qc_o)
                for bk in bg_keys:
                    m_bg |= m_o[bk]
                m_bg &= qc_o
                y_true = np.concatenate([np.ones(m_dam.sum()), np.zeros(m_bg.sum())])
                scores_dict = {
                    "Raw MintPy -velocity": -orb_o["vel"],
                    "De-seasonalized -vel (local ref)": -ph_o["vel_deseas"],
                    "Physics Persistence (-v*R2)": ph_o["persistence_score"],
                    "Causal CUSUM (zero look-ahead)": cu_fin,
                    "Fukuzono 1/v Acceleration": fuk_score,
                }
                if orb_name == "DESC" and vu is not None:
                    scores_dict["2D Vertical -Up (ASC+DESC)"] = -vu

                # 1. Evaluate 1D methods on full 1D swath mask
                print(f"\n  === Q1 IMBALANCED SARDOBA BENCHMARK [{orb_name}_FULL_1D] (dam={m_dam.sum()} px vs bg={m_bg.sum()} px, pos={m_dam.sum()/(m_dam.sum()+m_bg.sum())*100:.1f}%) ===")
                sardoba_benchmark[orb_name] = {}
                for sname, smap in scores_dict.items():
                    if sname.startswith("2D "):
                        continue
                    vals = np.concatenate([smap[m_dam], smap[m_bg]])
                    ev = evaluate_imbalanced_early_warning(y_true, vals)
                    sardoba_benchmark[orb_name][sname] = ev
                    print(f"    {sname:34s}: ROC={ev['roc_auc']:.3f} | PR-AUC={ev['pr_auc']:.3f} | "
                          f"Rec@1%FAR={ev['recall_at_1pct_far']:4.1f}% | Rec@5%FAR={ev['recall_at_5pct_far']:4.1f}% | "
                          f"FA@50%Rec={ev['fa_area_km2_at_50rec']:.2f}/{ev['bg_area_km2']:.1f} km²")

                # 2. STRICTLY FAIR 1D vs 2D comparison on the EXACT SAME INTERSECTION MASK (identical dam & bg pixels & prevalence!)
                if orb_name == "DESC" and vu is not None:
                    common_valid = np.isfinite(vu)
                    for smap in scores_dict.values():
                        common_valid &= np.isfinite(smap)
                    m_dam_c = m_dam & common_valid
                    m_bg_c = m_bg & common_valid
                    y_c = np.concatenate([np.ones(m_dam_c.sum()), np.zeros(m_bg_c.sum())])
                    print(f"\n  === STRICTLY IDENTICAL-MASK 1D vs 2D BENCHMARK [DESC_COMMON_MASK] (dam={m_dam_c.sum()} px vs bg={m_bg_c.sum()} px, pos={m_dam_c.sum()/(m_dam_c.sum()+m_bg_c.sum())*100:.1f}%) ===")
                    sardoba_benchmark["DESC_COMMON_MASK"] = {}
                    for sname, smap in scores_dict.items():
                        vals_c = np.concatenate([smap[m_dam_c], smap[m_bg_c]])
                        ev_c = evaluate_imbalanced_early_warning(y_c, vals_c)
                        sardoba_benchmark["DESC_COMMON_MASK"][sname] = ev_c
                        print(f"    {sname:34s}: ROC={ev_c['roc_auc']:.3f} | PR-AUC={ev_c['pr_auc']:.3f} | "
                              f"Rec@1%FAR={ev_c['recall_at_1pct_far']:4.1f}% | Rec@5%FAR={ev_c['recall_at_5pct_far']:4.1f}% | "
                              f"FA@50%Rec={ev_c['fa_area_km2_at_50rec']:.2f}/{ev_c['bg_area_km2']:.1f} km²")

                if orb_name == "DESC":
                    q_idx = np.linspace(max(4, len(orb_o["dates"]) // 5), len(orb_o["dates"]) - 1, 5).round().astype(int)
                    causal_pts = []
                    for qi in q_idx:
                        ev_q = evaluate_imbalanced_early_warning(y_true, np.concatenate([cu_cube[qi][m_dam], cu_cube[qi][m_bg]]))
                        pt = {
                            "date": orb_o["dates"][qi],
                            "dam_p90": float(np.nanpercentile(cu_cube[qi][m_dam], 90)),
                            "bg_p90": float(np.nanpercentile(cu_cube[qi][m_bg], 90)),
                            "roc_auc": ev_q["roc_auc"],
                            "pr_auc": ev_q["pr_auc"],
                            "rec_5pct_far": ev_q["recall_at_5pct_far"],
                        }
                        causal_pts.append(pt)
                        print(f"    [Causal CUSUM <= {pt['date']}] ROC={pt['roc_auc']:.3f} | PR-AUC={pt['pr_auc']:.3f} | "
                              f"Rec@5%FAR={pt['rec_5pct_far']:4.1f}% | Dam p90={pt['dam_p90']:5.1f} vs BG p90={pt['bg_p90']:5.1f} mm")
                    plot_cache["sardoba_causal"] = causal_pts

        plot_cache[sid] = {
            "dates": orb_d["dates"],
            "t_yr": orb_d["t_yr"],
            "curves": site_ts_curves,
            "water": water_series,
            "vel_rel": vel_rel,
            "vu": vu,
            "ve": ve,
            "qc_d": qc_d,
            "attrs": orb_d["attrs"],
            "epsg": _resolve_utm_epsg(orb_d["attrs"], feats) or 32642,
            "feats": feats,
        }

    # Save CSV + JSON tables
    df = pd.DataFrame(zone_rows)
    df.to_csv(out_dir / "physics_audit_4sites.csv", index=False)
    (out_dir / "physics_audit_4sites.json").write_text(json.dumps(zone_rows, indent=2, ensure_ascii=False))
    (out_dir / "sardoba_exact_polygon_benchmark.json").write_text(json.dumps(sardoba_benchmark, indent=2, ensure_ascii=False))
    (out_dir / "hst_model_summary.json").write_text(json.dumps(hst_summary, indent=2, ensure_ascii=False))
    (out_dir / "crest_profiles_summary.json").write_text(json.dumps(crest_summary, indent=2, ensure_ascii=False))
    (out_dir / "qc_sensitivity.json").write_text(json.dumps(qc_sensitivity, indent=2, ensure_ascii=False))
    (out_dir / "shardara_tropo_ablation.json").write_text(json.dumps(shardara_tropo_ablation, indent=2, ensure_ascii=False))

    # --- FIGURE 1 (300 DPI): 10m Sentinel-2 Optical Context + GeoJSON Polygons (incl. Sardoba POST-BREACH May 2020!) ---
    s2_fig1_specs = [
        ("sardoba_breach_2020", "A. Sardoba POST-BREACH (May 2020 S2 + Pre-Breach Polygons)", (68.34, 40.29, 68.48, 40.39), "2020-05-03", "2020-05-30"),
        ("shardara_dam", "B. Shardara 5.3 km Mega-Dam (Summer 2026 S2)", (67.90, 41.22, 68.05, 41.295), "2026-07-01", "2026-09-15"),
        ("aktogay_mine", "C. Aktogay Copper Pit & TSF (Summer 2026 S2)", (79.84, 46.88, 80.12, 47.055), "2026-07-01", "2026-09-15"),
        ("kostanay_ssgpo_karatomar", "D. Kostanay SSGPO Tailings & Karatomar (Summer 2026 S2)", (63.01, 52.89, 63.37, 53.09), "2026-07-01", "2026-09-15"),
    ]
    role_colors = {
        "dam_crest": "#ef4444", "dam_ref": "#06b6d4", "dam_slope": "#f97316", "dam_toe": "#fbbf24",
        "beach_pond": "#a855f7", "open_pit": "#f97316", "urban_control": "#22c55e",
        "natural_control": "#38bdf8", "stable_ctrl": "#38bdf8", "cropland_control": "#facc15",
    }
    env_s2 = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_CHUNK_SIZE="65536")
    fig1, axes1 = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=300)
    with rasterio.Env(**env_s2):
        for ax, (sid, title, bbox, d0, d1) in zip(axes1.flat, s2_fig1_specs):
            try:
                its = search_s2_l2a(bbox, d0, d1, max_cloud=15.0)
                if not its:
                    its = search_s2_l2a(bbox, d0, "2020-06-30" if "2020" in d0 else d1, max_cloud=30.0)
                it = its[0]
                with rasterio.open(it["assets"]["visual"]["href"]) as src:
                    b_src = rasterio.warp.transform_bounds("EPSG:4326", src.crs, *bbox)
                    win = rasterio.windows.from_bounds(*b_src, transform=src.transform).round_offsets().round_lengths()
                    rgb = np.moveaxis(src.read([1, 2, 3], window=win, out_shape=(3, 550, 550), resampling=rasterio.enums.Resampling.bilinear), 0, -1)
                ax.imshow(rgb, extent=[bbox[0], bbox[2], bbox[1], bbox[3]], aspect="auto")
                dt_lbl = it["properties"]["datetime"][:10]
            except Exception as ex:
                dt_lbl = f"S2 err: {ex}"
            for feat in geojson_by_site.get(sid, []):
                role = feat["properties"].get("role", "")
                if role == "water_ref":
                    continue
                col = role_colors.get(role, "#ffffff")
                g = shp_shape(feat["geometry"])
                if g.geom_type == "Polygon":
                    xs, ys = g.exterior.xy
                    ax.plot(xs, ys, color=col, lw=1.8)
            if sid in CREST_CENTERLINES_WGS84:
                cl = CREST_CENTERLINES_WGS84[sid]["coords"]
                ax.plot([p[0] for p in cl], [p[1] for p in cl], "--", color="#ffffff", lw=1.4, label="Chainage axis")
            if sid == "sardoba_breach_2020":
                ax.scatter([68.436], [40.3607], marker="*", s=160, color="#fde047", edgecolor="black", zorder=10, label="May 1, 2020 breach")
                ax.legend(loc="lower left", fontsize=7.5)
            ax.set_xlim(bbox[0], bbox[2]); ax.set_ylim(bbox[1], bbox[3])
            ax.set_title(f"{title} [{dt_lbl}]", fontsize=9.2, fontweight="bold")
            ax.set_xlabel("Lon (°E)", fontsize=8); ax.set_ylabel("Lat (°N)", fontsize=8)
            ax.tick_params(labelsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_study_area_and_s2_context.png", dpi=300)
    plt.close(fig1)

    # --- FIGURE 2 (300 DPI): 2D Spatial Velocity Maps across ALL 4 Sites (with Scale Bar, North Arrow & Polygons!) ---
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=300)
    map_specs = [
        ("sardoba_breach_2020", "A. Sardoba 2D Vertical Up-Down (mm/yr, 2018-11..2020-04)", True, (-25, 25)),
        ("shardara_dam", "B. Shardara 2D Vertical Up-Down (mm/yr, 2025-04..2026-12)", True, (-15, 15)),
        ("aktogay_mine", "C. Aktogay 2D Vertical Up-Down (mm/yr, 2025-05..2026-12)", True, (-30, 30)),
        ("kostanay_ssgpo_karatomar", "D. Kostanay 1D DESC LOS Velocity (mm/yr, 2025-04..2026-12)", False, (-20, 20)),
    ]
    for ax, (sid, title, prefer_2d, (vmin, vmax)) in zip(axes2.flat, map_specs):
        if sid not in plot_cache:
            ax.set_visible(False)
            continue
        pc = plot_cache[sid]
        arr = pc["vu"] if (prefer_2d and pc["vu"] is not None) else pc["vel_rel"]
        att = pc["attrs"]
        H_m, W_m = arr.shape
        x0_m, dx_m = float(att["X_FIRST"]), float(att["X_STEP"])
        y0_m, dy_m = float(att["Y_FIRST"]), float(att["Y_STEP"])
        ext = [x0_m / 1000.0, (x0_m + W_m * dx_m) / 1000.0, (y0_m + H_m * dy_m) / 1000.0, y0_m / 1000.0]
        im = ax.imshow(arr, cmap="RdBu", vmin=vmin, vmax=vmax, extent=ext, aspect="equal")
        plt.colorbar(im, ax=ax, shrink=0.82, label="mm/yr")
        tr_p = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{pc['epsg']}", always_xy=True).transform
        for feat in pc["feats"]:
            role = feat["properties"].get("role", "")
            if role == "water_ref":
                continue
            g_utm = shp_transform(tr_p, shp_shape(feat["geometry"]))
            if g_utm.geom_type == "Polygon":
                xs, ys = g_utm.exterior.xy
                ax.plot(np.array(xs) / 1000.0, np.array(ys) / 1000.0, color="#0f172a" if "dam" in role else "#16a34a", lw=1.4)
        if sid == "sardoba_breach_2020":
            bx, by = tr_p(68.436, 40.3607)
            ax.scatter([bx / 1000.0], [by / 1000.0], marker="*", s=160, color="#fde047", edgecolor="black", zorder=10, label="May 1, 2020 breach")
            ax.legend(loc="lower left", fontsize=7.5)
        # Scale bar (2 km) + North arrow
        sx0 = ext[0] + 0.06 * (ext[1] - ext[0])
        sy0 = ext[2] + 0.07 * (ext[3] - ext[2])
        ax.plot([sx0, sx0 + 2.0], [sy0, sy0], color="black", lw=3)
        ax.text(sx0 + 1.0, sy0 + 0.02 * (ext[3] - ext[2]), "2 km", ha="center", fontsize=8, fontweight="bold", bbox=dict(fc="white", alpha=0.7, ec="none", pad=1))
        ax.text(ext[1] - 0.06 * (ext[1] - ext[0]), ext[3] - 0.08 * (ext[3] - ext[2]), "N\n↑", ha="center", va="center", fontsize=9, fontweight="bold", bbox=dict(fc="white", alpha=0.75, ec="none", pad=2))
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("UTM Easting (km)", fontsize=8); ax.set_ylabel("UTM Northing (km)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_4site_2d_velocity_maps.png", dpi=300)
    plt.close(fig2)

    # Build dedicated 300-DPI 4-panel Along-Crest Chainage & Differential Settlement Figure
    fig_c, axes_c = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=300)
    for ax, sid in zip(axes_c.flat, active_sites):
        if sid not in crest_profiles:
            ax.set_visible(False)
            continue
        pr = crest_profiles[sid]
        cl = CREST_CENTERLINES_WGS84[sid]
        s_km = pr["chainage_km"]
        if np.isfinite(pr["vel_up"]).sum() > 5:
            ax.plot(s_km, pr["vel_up"], "-", color="#dc2626", lw=2.0, label="2D Vertical Up-Down (mm/yr)")
            ax.plot(s_km, pr["vel_ew"], "--", color="#2563eb", lw=1.3, alpha=0.85, label="2D East-West (mm/yr)")
        ax.plot(s_km, pr["vel_los"], ":" if np.isfinite(pr["vel_up"]).sum() > 5 else "-", color="#0f172a", lw=1.6, label="1D DESC LOS (mm/yr)")
        ax.axhline(0, color="#94a3b8", lw=0.8)
        if cl.get("highlight_km"):
            h0, h1 = cl["highlight_km"]
            ax.axvspan(h0, h1, color="#fef08a", alpha=0.45, label=cl["highlight_label"])
        ax2 = ax.twinx()
        ax2.fill_between(s_km, 0, np.nan_to_num(pr["grad_mm_yr_per_100m"]), color="#f97316", alpha=0.18, label="|dV/dS| (mm/yr per 100m)")
        ax2.set_ylabel("|dV/dS| (mm/yr / 100m)", color="#c2410c", fontsize=8.5)
        ax2.set_ylim(0, max(12.0, float(np.nanmax(pr["grad_mm_yr_per_100m"])) * 1.25) if np.isfinite(pr["grad_mm_yr_per_100m"]).any() else 12.0)
        ax.set_title(f"{cl['title']} (max |dV/dS|={pr['max_grad_mm_yr_100m']:.1f} mm/yr/100m)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Chainage along crest (km)"); ax.set_ylabel("Local-Ref Velocity (mm/yr)")
        ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_4site_crest_profiles.png", dpi=300)
    plt.close(fig_c)

    # Build 300-DPI 4-panel summary figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)

    # Panel A: Sardoba exact-polygon displacement + Sentinel-2 water area + Causal CUSUM
    ax = axes[0, 0]
    if "sardoba_breach_2020" in plot_cache:
        pc = plot_cache["sardoba_breach_2020"]
        t = pc["t_yr"]
        if "sardoba_north_dam" in pc["curves"]:
            ax.plot(t, pc["curves"]["sardoba_north_dam"], "-o", ms=3, color="#dc2626", lw=2, label="North Dam (breach wall)")
        if "sardoba_ag_fields" in pc["curves"]:
            ax.plot(t, pc["curves"]["sardoba_ag_fields"], "--", color="#64748b", lw=1.4, label="Irrigated Fields")
        if "sardoba_urban_south" in pc["curves"]:
            ax.plot(t, pc["curves"]["sardoba_urban_south"], ":", color="#16a34a", lw=1.4, label="Urban Control")
        ax.axvline(t[-1], color="black", ls="--", lw=1.2, label="Breach (2020-05-01)")
        if pc["water"] is not None and len(pc["water"]["dates"]) >= 4:
            ax2 = ax.twinx()
            tw = dates_to_decimal_years([pc["dates"][0]] + list(pc["water"]["dates"]))[1:]
            ax2.plot(tw, pc["water"]["area_km2"], "-s", ms=3, color="#0284c7", alpha=0.65, lw=1.3, label="S2 Water Area (km²)")
            ax2.set_ylabel("Reservoir Area (km²)", color="#0284c7", fontsize=9)
        ax.set_title("A. Sardoba Pre-Breach (Exact GeoJSON + S2 Water)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Local-Ref LOS Disp (mm)"); ax.set_xlabel("Years since 2018-11")
        ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=7.5)

    # Panel B: Shardara hydro-elastic coupling
    ax = axes[0, 1]
    if "shardara_dam" in plot_cache:
        pc = plot_cache["shardara_dam"]
        t = pc["t_yr"]
        if "shardara_main_dam" in pc["curves"]:
            ax.plot(t, pc["curves"]["shardara_main_dam"], "-o", ms=3, color="#0f766e", lw=2, label="Shardara Main Dam (5.3 km)")
        if "shardara_urban_ctrl" in pc["curves"]:
            ax.plot(t, pc["curves"]["shardara_urban_ctrl"], ":", color="#16a34a", lw=1.4, label="Urban Control")
        if "shardara_ag_west" in pc["curves"]:
            ax.plot(t, pc["curves"]["shardara_ag_west"], "--", color="#64748b", lw=1.3, label="Irrigated Fields")
        if pc["water"] is not None and len(pc["water"]["dates"]) >= 4:
            ax2 = ax.twinx()
            tw = dates_to_decimal_years([pc["dates"][0]] + list(pc["water"]["dates"]))[1:]
            ax2.plot(tw, pc["water"]["area_km2"], "-s", ms=3, color="#0284c7", alpha=0.7, lw=1.4)
            ax2.set_ylabel("S2 Water Area (km²)", color="#0284c7", fontsize=9)
        ax.set_title("B. Shardara Mega-Dam (Hydro-Elastic Coupling)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Local-Ref LOS Disp (mm)"); ax.set_xlabel("Years since 2025-04")
        ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=7.5)

    # Panel C: Aktogay Mine (TSF Dam vs Open Pit vs Controls)
    ax = axes[1, 0]
    if "aktogay_mine" in plot_cache:
        pc = plot_cache["aktogay_mine"]
        t = pc["t_yr"]
        for zid, col, lbl in [
            ("aktogay_tsf_dam", "#dc2626", "TSF Containment Dam"),
            ("aktogay_open_pit", "#f97316", "Open Pit Benches"),
            ("aktogay_plant_ctrl", "#16a34a", "Plant Hard Control"),
            ("aktogay_natural_ctrl", "#64748b", "Natural Steppe Control"),
        ]:
            if zid in pc["curves"]:
                ax.plot(t, pc["curves"][zid], "-o" if "dam" in zid else "--", ms=3, color=col, lw=1.8 if "dam" in zid else 1.3, label=lbl)
        ax.set_title("C. Aktogay Mine & TSF (Semi-Arid 2D Benchmark)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Local-Ref LOS Disp (mm)"); ax.set_xlabel("Years since start")
        ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=7.5)

    # Panel D: Kostanay SSGPO + Karatomar hydro-elastic
    ax = axes[1, 1]
    if "kostanay_ssgpo_karatomar" in plot_cache:
        pc = plot_cache["kostanay_ssgpo_karatomar"]
        t = pc["t_yr"]
        for zid, col, lbl in [
            ("ssgpo_crest", "#dc2626", "SSGPO Crest"),
            ("ssgpo_slope", "#f97316", "SSGPO Dry Slope"),
            ("karatomarskoe_dam", "#0f766e", "Karatomar Dam"),
            ("ctrl_rudny_urban", "#16a34a", "Rudny Urban Control"),
        ]:
            if zid in pc["curves"]:
                ax.plot(t, pc["curves"][zid], "-o" if zid in ("ssgpo_crest", "karatomarskoe_dam") else "--", ms=3, color=col, lw=1.7, label=lbl)
        if pc["water"] is not None and len(pc["water"]["dates"]) >= 4:
            ax2 = ax.twinx()
            tw = dates_to_decimal_years([pc["dates"][0]] + list(pc["water"]["dates"]))[1:]
            ax2.plot(tw, pc["water"]["area_km2"], "-s", ms=3, color="#0284c7", alpha=0.65, lw=1.3)
            ax2.set_ylabel("Karatomar Water Area (km²)", color="#0284c7", fontsize=9)
        ax.set_title("D. Kostanay SSGPO + Karatomar (Harsh Winter 1D)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Local-Ref LOS Disp (mm)"); ax.set_xlabel("Years since 2025-04")
        ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_dir / "fig_4site_physics_summary.png", dpi=300)
    plt.close()

    # Interactive Leaflet portal (Esri Satellite + CartoDB Light, zero OSM 403!)
    build_leaflet_portal(out_dir / "kz_geohazard_portal.html", cfg_all, zone_rows, geojson_by_site)
    print(f"\nALL DONE! Outputs saved to {out_dir}:")
    for f in sorted(out_dir.iterdir()):
        print(f"  - {f.name} ({f.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
