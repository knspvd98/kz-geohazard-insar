"""Build the standalone GitHub Pages screening portal (`docs/kz_geohazard_portal.html`)
directly from `aoi/*.geojson`, `results/physics_audit_4sites.json`, and optional
coherence-masked InSAR velocity overlays (`docs/overlays/manifest.json`).

Design follows a quiet dark-graphite GIS workstation layout:
  - Docked collapsible 272px left instrument rail (`#0f0f10` / `#141415` / `#232325`)
  - IBM Plex Sans (400/500) + IBM Plex Mono (tabular-nums)
  - Real transparent InSAR velocity overlays (`L.imageOverlay`) + thin 1.5px zone outlines
  - Free basemaps only (Esri World Imagery + Labels, OpenStreetMap) — zero API keys
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent

SITE_CONFIG = [
    {
        "key": "sardoba",
        "site_id": "sardoba_breach_2020",
        "aoi": "aoi/sardoba_2020.geojson",
        "short_name": "Sardoba Dam",
        "region": "Syrdarya, UZ",
        "span": "Nov 2018 – Apr 2020",
        "sensor": "S1 2D (ASC + DESC)",
        "primary_zone": "sardoba_north_dam",
        "center": [40.352, 68.436],
        "zoom": 13,
        "status_color": "#e5484d",
        "summary": "Northern breach wall subsided persistently before the May 1, 2020 failure with no Sentinel-2 surface change. Eastern reservoir dike lies outside the Sentinel-1 DESC swath.",
    },
    {
        "key": "shardara",
        "site_id": "shardara_dam",
        "aoi": "aoi/shardara_2026.geojson",
        "short_name": "Shardara Dam",
        "region": "Turkestan, KZ",
        "span": "Apr 2025 – Dec 2026",
        "sensor": "S1 2D + OPERA L4",
        "primary_zone": "shardara_main_dam",
        "center": [41.254, 67.945],
        "zoom": 13,
        "status_color": "#4cc38a",
        "summary": "5.3 km main embankment stays below the site 2σ noise floor with zero irreversible creep. OPERA tropospheric correction reduced velocity noise 2.1× vs empirical height correlation.",
    },
    {
        "key": "aktogay",
        "site_id": "aktogay_mine",
        "aoi": "aoi/aktogay_2026.geojson",
        "short_name": "Aktogay Mine & TSF",
        "region": "Abai, KZ",
        "span": "May 2025 – Dec 2026",
        "sensor": "S1 2D + NISAR 2026",
        "primary_zone": "aktogay_tsf_dam",
        "center": [46.906, 79.898],
        "zoom": 13,
        "status_color": "#e07a38",
        "summary": "Active tailings dam consolidation accompanied by strong Sentinel-2 surface change. Cross-validated against early 2026 NISAR L-band interferograms over Jul – Nov 2026.",
    },
    {
        "key": "kostanay",
        "site_id": "kostanay_ssgpo_karatomar",
        "aoi": "aoi/kostanay_stage2.geojson",
        "short_name": "Kostanay SSGPO",
        "region": "Kostanay, KZ",
        "span": "Apr 2025 – Dec 2026",
        "sensor": "S1 1D + NISAR 2026",
        "primary_zone": "ssgpo_crest",
        "center": [53.032, 63.232],
        "zoom": 13,
        "status_color": "#4da3d4",
        "summary": "Harsh-winter stress test covering SSGPO tailings Cell #1 and Karatomar reservoir dam. Dry embankments remain within 2σ; wet tailings pond interior is flagged inconclusive QC.",
    },
]

ENGLISH_ZONE_NAMES = {
    "sardoba_north_dam": "Sardoba Northern Embankment (PK 6–10 breach wall)",
    "sardoba_west_dam": "Sardoba Western Embankment (N–S & SW arm)",
    "sardoba_urban_south": "Urban Reference South",
    "sardoba_dry_ctrl_west": "Dry Steppe Placebo Control West",
    "sardoba_ag_fields": "Irrigated Cropland Control West",
    "shardara_main_dam": "Shardara Main Embankment (5.3 km)",
    "shardara_urban_ctrl": "Shardara Town Urban Reference",
    "shardara_natural_ctrl": "Dry Steppe Placebo Control East",
    "shardara_ag_west": "Kyzylkum Canal Cropland Control",
    "aktogay_tsf_dam": "Aktogay TSF Rockfill Containment Dam",
    "aktogay_tsf_beach": "Aktogay TSF Tailings Basin",
    "aktogay_open_pit": "Aktogay Copper Open Pit",
    "aktogay_plant_ctrl": "Concentrator Plant Reference",
    "aktogay_natural_ctrl": "Semi-Arid Steppe Control NW",
    "ssgpo_crest": "SSGPO Tailings Crest (Cell #1)",
    "ssgpo_slope": "SSGPO Downstream Slope (Cell #1)",
    "ssgpo_toe": "SSGPO Embankment Toe (Cell #1)",
    "ssgpo_beach_pond": "SSGPO Wet Beach & Pond Interior",
    "karatomarskoe_dam": "Karatomar Reservoir Dam (Tobol River)",
    "ctrl_stable_north": "Steppe Placebo Control North",
    "ctrl_stable_east": "Dry Ground Control East",
    "ctrl_rudny_urban": "Rudny Urban Reference",
}

ROLE_LABELS = {
    "dam_crest": "Dam crest",
    "dam_slope": "Downstream slope",
    "dam_toe": "Embankment toe",
    "dam_ref": "Water dam",
    "beach_pond": "Tailings basin",
    "open_pit": "Open-pit mine",
    "urban_control": "Urban reference",
    "natural_control": "Natural control",
    "stable_ctrl": "Natural control",
    "cropland_control": "Cropland control",
}

STATUS_COLORS = {
    "SILENT_GEOTECHNICAL_CREEP": "#e5484d",
    "ACTIVE_EARTHWORKS_OR_MINING": "#e07a38",
    "STABLE_HYDRO_ELASTIC": "#4da3d4",
    "STABLE_BELOW_2SIGMA": "#4cc38a",
    "INCONCLUSIVE_QC": "#85858b",
}

STATUS_LABELS = {
    "SILENT_GEOTECHNICAL_CREEP": "Silent creep",
    "ACTIVE_EARTHWORKS_OR_MINING": "Active earthworks",
    "STABLE_HYDRO_ELASTIC": "Hydro-elastic",
    "STABLE_BELOW_2SIGMA": "Stable (< 2σ)",
    "INCONCLUSIVE_QC": "Inconclusive QC",
}


def fmt_vel(v) -> str:
    if v is None:
        return "n/a"
    sign = "+" if v > 0.04 else ("−" if v < -0.04 else "")
    return f"{sign}{abs(v):.1f}"


def build_portal() -> Path:
    audit_rows = json.loads((REPO_ROOT / "results/physics_audit_4sites.json").read_text())
    by_key: Dict[tuple, dict] = {(r["site_id"], r["zone_id"]): r for r in audit_rows}

    overlay_manifest_path = REPO_ROOT / "docs/overlays/manifest.json"
    overlays = json.loads(overlay_manifest_path.read_text()) if overlay_manifest_path.exists() else {}

    features: List[dict] = []
    sites_payload: Dict[str, dict] = {}

    for sc in SITE_CONFIG:
        gj = json.loads((REPO_ROOT / sc["aoi"]).read_text())
        prim = by_key.get((sc["site_id"], sc["primary_zone"]), {})
        has_2d = prim.get("vel_up_mmyr") is not None
        headline_vel = prim.get("vel_up_mmyr") if has_2d else prim.get("vel_rel_mmyr")
        vel_mode = "2D Up" if has_2d else "1D LOS"

        sites_payload[sc["key"]] = {
            "site_id": sc["site_id"],
            "short_name": sc["short_name"],
            "region": sc["region"],
            "span": sc["span"],
            "sensor": sc["sensor"],
            "center": sc["center"],
            "zoom": sc["zoom"],
            "status_color": sc["status_color"],
            "headline_vel": fmt_vel(headline_vel),
            "vel_mode": vel_mode,
            "limit_2s": prim.get("dam_2sigma_mmyr"),
            "summary": sc["summary"],
            "overlay": overlays.get(sc["site_id"]),
        }

        for feat in gj["features"]:
            zid = feat["properties"].get("id") or feat["properties"].get("zone_id")
            row = by_key.get((sc["site_id"], zid))
            if row is None:
                continue
            status = row["status"]
            features.append({
                "type": "Feature",
                "properties": {
                    "site_key": sc["key"],
                    "site_id": sc["site_id"],
                    "site_name": sc["short_name"],
                    "zone_id": zid,
                    "zone_name": ENGLISH_ZONE_NAMES.get(zid, feat["properties"].get("name", zid)),
                    "role": ROLE_LABELS.get(row.get("role", ""), row.get("role", "")),
                    "status": status,
                    "status_label": STATUS_LABELS.get(status, status),
                    "color": STATUS_COLORS.get(status, "#85858b"),
                    "n_px": row.get("n_qc_px", 0),
                    "pct_ntri0": row.get("pct_ntri0"),
                    "vel_rel": row.get("vel_rel_mmyr"),
                    "vel_up": row.get("vel_up_mmyr"),
                    "vel_ew": row.get("vel_ew_mmyr"),
                    "ci_lo": row.get("boot_ci_lo"),
                    "ci_hi": row.get("boot_ci_hi"),
                    "limit_2s": row.get("dam_2sigma_mmyr"),
                    "opt_z": row.get("opt_change_z"),
                    "r_hydro": row.get("r_hydro_detrended"),
                },
                "geometry": feat["geometry"],
            })

    geojson_str = json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False)
    sites_str = json.dumps(sites_payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>KZ-GeoInSAR — Central Asia Dam &amp; Tailings InSAR Screening</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500&display=swap" rel="stylesheet"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {{
    --bg-rail: #0f0f10;
    --bg-surface: #141415;
    --bg-card: #19191b;
    --bg-active: #232325;
    --hairline: rgba(237, 237, 237, 0.08);
    --hairline-strong: rgba(237, 237, 237, 0.14);
    --text-primary: #ededed;
    --text-secondary: #a1a1a6;
    --text-muted: #85858b;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
    --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, monospace;
  }}

  * {{ box-sizing: border-box; }}
  html, body {{
    height: 100%; width: 100%; margin: 0;
    background: var(--bg-rail);
    color: var(--text-primary);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 20px;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }}

  .shell {{
    display: flex;
    height: 100%;
    width: 100%;
  }}

  .rail {{
    width: 276px;
    flex: 0 0 276px;
    height: 100%;
    background: var(--bg-rail);
    border-right: 1px solid var(--hairline);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    z-index: 1000;
    transition: transform 240ms var(--ease), opacity 200ms var(--ease);
  }}
  .rail.collapsed {{
    display: none;
  }}

  .rail-head {{
    padding: 16px;
    border-bottom: 1px solid var(--hairline);
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }}
  .brand {{
    font-size: 16px;
    font-weight: 500;
    line-height: 20px;
    color: var(--text-primary);
  }}
  .brand-sub {{
    font-size: 12px;
    line-height: 16px;
    color: var(--text-muted);
    margin-top: 4px;
  }}

  .icon-btn {{
    width: 28px; height: 28px;
    border-radius: 6px;
    border: 1px solid var(--hairline);
    background: var(--bg-surface);
    color: var(--text-muted);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    flex-shrink: 0;
    transition: background-color 150ms var(--ease), color 150ms var(--ease), border-color 150ms var(--ease);
  }}
  .icon-btn:hover {{
    background: var(--bg-active);
    color: var(--text-primary);
    border-color: var(--hairline-strong);
  }}

  .section {{
    padding: 16px;
    border-bottom: 1px solid var(--hairline);
  }}
  .section-label {{
    font-size: 12px;
    line-height: 16px;
    font-weight: 400;
    color: var(--text-muted);
    margin-bottom: 8px;
  }}

  .site-list {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .site-row {{
    width: 100%;
    height: 40px;
    padding: 0 12px;
    border-radius: 8px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-primary);
    font-family: var(--sans);
    display: grid;
    grid-template-columns: 8px 1fr auto;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    text-align: left;
    transition: background-color 150ms var(--ease), border-color 150ms var(--ease);
  }}
  .site-row:hover {{
    background: var(--bg-card);
  }}
  .site-row.active {{
    background: var(--bg-active);
    border-color: var(--hairline-strong);
    box-shadow: inset 0 1px 0 rgba(237, 237, 237, 0.06);
  }}
  .site-row.overview {{
    height: 32px;
    margin-top: 4px;
    color: var(--text-secondary);
    grid-template-columns: 16px 1fr;
  }}
  .dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
  }}
  .row-name {{
    font-size: 13px;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .row-val {{
    font-family: var(--mono);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
    white-space: nowrap;
  }}
  .site-row.active .row-val {{
    color: var(--text-primary);
  }}

  .summary-text {{
    font-size: 13px;
    line-height: 20px;
    color: var(--text-secondary);
    margin: 0 0 12px 0;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: auto 1fr;
    row-gap: 4px;
    column-gap: 12px;
    font-size: 12px;
    line-height: 16px;
  }}
  .meta-k {{
    color: var(--text-muted);
  }}
  .meta-v {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    text-align: right;
  }}

  .layer-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 32px;
    font-size: 13px;
    color: var(--text-secondary);
  }}
  .layer-row label {{
    display: flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    color: var(--text-primary);
  }}
  .layer-row input[type="checkbox"] {{
    accent-color: #ededed;
    width: 14px;
    height: 14px;
    margin: 0;
    cursor: pointer;
  }}
  .layer-meta {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
  }}

  .opacity-wrap {{
    margin-top: 8px;
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .opacity-wrap input[type="range"] {{
    flex: 1;
    accent-color: #ededed;
    height: 4px;
    cursor: pointer;
  }}

  .cbar-wrap {{
    margin-top: 12px;
  }}
  .cbar {{
    height: 8px;
    border-radius: 4px;
    background: linear-gradient(90deg, #67001f 0%, #b2182b 16%, #d6604d 32%, #f4a582 42%, #f7f7f7 50%, #92c5de 58%, #4393c3 68%, #2166ac 84%, #053061 100%);
    border: 1px solid var(--hairline);
  }}
  .cbar-ticks {{
    display: flex;
    justify-content: space-between;
    margin-top: 4px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 16px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
  }}

  .seg {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px;
    background: var(--bg-surface);
    padding: 4px;
    border-radius: 8px;
    border: 1px solid var(--hairline);
    margin-top: 12px;
  }}
  .seg-btn {{
    height: 28px;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--text-muted);
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: background-color 150ms var(--ease), color 150ms var(--ease);
  }}
  .seg-btn.active {{
    background: var(--bg-active);
    color: var(--text-primary);
  }}

  .legend-list {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 12px;
    line-height: 16px;
    color: var(--text-secondary);
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}

  .rail-foot {{
    margin-top: auto;
    padding: 12px 16px;
    border-top: 1px solid var(--hairline);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    line-height: 16px;
    color: var(--text-muted);
  }}
  .rail-foot a {{
    color: var(--text-secondary);
    text-decoration: none;
    transition: color 150ms var(--ease);
  }}
  .rail-foot a:hover {{
    color: var(--text-primary);
  }}

  .stage {{
    position: relative;
    flex: 1;
    height: 100%;
    background: #0b0c0e;
  }}
  #map {{
    height: 100%;
    width: 100%;
  }}

  .open-rail-btn {{
    position: absolute;
    top: 16px;
    left: 16px;
    z-index: 1000;
    height: 32px;
    padding: 0 12px;
    border-radius: 8px;
    border: 1px solid var(--hairline-strong);
    background: var(--bg-rail);
    color: var(--text-primary);
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 500;
    display: none;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    transition: background-color 150ms var(--ease);
  }}
  .open-rail-btn:hover {{
    background: var(--bg-active);
  }}
  .open-rail-btn.visible {{
    display: inline-flex;
  }}

  /* Dark graphite Leaflet overrides */
  .leaflet-bar {{
    border: 1px solid var(--hairline-strong) !important;
    border-radius: 8px !important;
    overflow: hidden;
    box-shadow: none !important;
  }}
  .leaflet-bar a {{
    background: var(--bg-rail) !important;
    color: var(--text-primary) !important;
    border-bottom: 1px solid var(--hairline) !important;
    width: 32px !important;
    height: 32px !important;
    line-height: 32px !important;
    font-size: 15px !important;
  }}
  .leaflet-bar a:hover {{
    background: var(--bg-active) !important;
  }}
  .leaflet-control-attribution {{
    background: rgba(15, 15, 16, 0.82) !important;
    color: var(--text-muted) !important;
    font-size: 11px !important;
  }}
  .leaflet-control-attribution a {{
    color: var(--text-secondary) !important;
  }}
  .leaflet-popup-content-wrapper {{
    background: var(--bg-surface);
    color: var(--text-primary);
    border: 1px solid var(--hairline-strong);
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    padding: 0;
  }}
  .leaflet-popup-tip {{
    background: var(--bg-surface);
    border: 1px solid var(--hairline-strong);
  }}
  .leaflet-popup-content {{
    margin: 14px 16px;
    font-family: var(--sans);
  }}
  .leaflet-container a.leaflet-popup-close-button {{
    color: var(--text-muted);
    padding: 8px 10px 0 0;
  }}
  .leaflet-container a.leaflet-popup-close-button:hover {{
    color: var(--text-primary);
  }}

  .pop-wrap {{
    min-width: 248px;
    max-width: 280px;
  }}
  .pop-title {{
    font-size: 14px;
    font-weight: 500;
    line-height: 18px;
    color: var(--text-primary);
  }}
  .pop-sub {{
    font-size: 12px;
    line-height: 16px;
    color: var(--text-muted);
    margin-top: 2px;
    margin-bottom: 10px;
  }}
  .pop-status {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--text-primary);
    margin-bottom: 10px;
  }}
  .pop-table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1px solid var(--hairline);
  }}
  .pop-table td {{
    padding: 5px 0;
    font-size: 12px;
    line-height: 16px;
    border-bottom: 1px solid var(--hairline);
  }}
  .pop-table td:first-child {{
    color: var(--text-muted);
  }}
  .pop-table td:last-child {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    text-align: right;
  }}

  .pin-label {{
    background: var(--bg-rail);
    color: var(--text-primary);
    border: 1px solid var(--hairline-strong);
    border-radius: 6px;
    padding: 4px 8px;
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 500;
    white-space: nowrap;
  }}

  @media (max-width: 720px) {{
    .rail {{
      position: absolute;
      top: 0; left: 0; bottom: 0;
      width: 280px;
      box-shadow: 8px 0 32px rgba(0, 0, 0, 0.55);
    }}
  }}
</style>
</head>
<body>
<div class="shell">
  <aside class="rail" id="rail">
    <div class="rail-head">
      <div>
        <div class="brand">KZ-GeoInSAR</div>
        <div class="brand-sub">Central Asia dam &amp; tailings InSAR</div>
      </div>
      <button class="icon-btn" onclick="setRailOpen(false)" title="Hide panel" aria-label="Hide panel">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M15 18l-6-6 6-6"/></svg>
      </button>
    </div>

    <div class="section">
      <div class="section-label">Sites</div>
      <div class="site-list" id="siteList"></div>
    </div>

    <div class="section">
      <div class="section-label">Selected site</div>
      <p class="summary-text" id="siteSummary"></p>
      <div class="meta-grid" id="siteMeta"></div>
    </div>

    <div class="section">
      <div class="section-label">Layers</div>
      <div class="layer-row">
        <label><input type="checkbox" id="chkVel" checked onchange="toggleVelocityLayer()"/>InSAR velocity</label>
        <span class="layer-meta" id="velLayerState">QC masked</span>
      </div>
      <div class="opacity-wrap" id="opacityWrap">
        <span class="layer-meta">Opacity</span>
        <input type="range" id="velOpacity" min="0" max="100" value="82" oninput="updateVelocityOpacity(this.value)"/>
        <span class="layer-meta" id="velOpacityVal">82%</span>
      </div>
      <div class="cbar-wrap" id="cbarWrap">
        <div class="cbar"></div>
        <div class="cbar-ticks">
          <span id="cbarMin">&minus;25</span>
          <span>0 mm/yr</span>
          <span id="cbarMax">+25</span>
        </div>
      </div>
      <div class="layer-row" style="margin-top:8px;">
        <label><input type="checkbox" id="chkOutlines" checked onchange="toggleOutlines()"/>Zone outlines</label>
        <span class="layer-meta">1.5px dry</span>
      </div>
      <div class="seg" role="group" aria-label="Basemap">
        <button class="seg-btn active" id="bm-sat" onclick="setBasemap('sat')">Satellite</button>
        <button class="seg-btn" id="bm-osm" onclick="setBasemap('osm')">Light map</button>
      </div>
    </div>

    <div class="section">
      <div class="section-label">Attribution</div>
      <div class="legend-list">
        <div class="legend-item"><span class="dot" style="background:#e5484d"></span>Silent geotechnical creep</div>
        <div class="legend-item"><span class="dot" style="background:#e07a38"></span>Active earthworks / tailings</div>
        <div class="legend-item"><span class="dot" style="background:#4da3d4"></span>Stable hydro-elastic</div>
        <div class="legend-item"><span class="dot" style="background:#4cc38a"></span>Stable below site 2&sigma;</div>
        <div class="legend-item"><span class="dot" style="background:#85858b"></span>Inconclusive QC</div>
      </div>
    </div>

    <div class="rail-foot">
      <span>Screening only</span>
      <a href="https://github.com/knspvd98/kz-geohazard-insar" target="_blank" rel="noopener">GitHub</a>
    </div>
  </aside>

  <main class="stage">
    <button class="open-rail-btn" id="openRailBtn" onclick="setRailOpen(true)">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18l6-6-6-6"/></svg>
      <span>Sites</span>
    </button>
    <div id="map"></div>
  </main>
</div>

<script>
const SITES = {sites_str};
const GEOJSON = {geojson_str};

const esriSat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ attribution: 'Esri, Maxar', maxZoom: 18 }}
);
const esriLabels = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ attribution: '', maxZoom: 18, opacity: 0.78 }}
);
const satLayer = L.layerGroup([esriSat, esriLabels]);
const osmLayer = L.tileLayer(
  'https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{ attribution: '&copy; OpenStreetMap', maxZoom: 19 }}
);

const map = L.map('map', {{
  center: SITES.sardoba.center,
  zoom: SITES.sardoba.zoom,
  zoomControl: false,
  layers: [satLayer]
}});
L.control.zoom({{ position: 'topright' }}).addTo(map);

// Render site navigation rows on strict 4px grid
const siteListEl = document.getElementById('siteList');
Object.entries(SITES).forEach(([key, s]) => {{
  const btn = document.createElement('button');
  btn.className = 'site-row' + (key === 'sardoba' ? ' active' : '');
  btn.id = 'row-' + key;
  btn.onclick = () => selectSite(key);
  btn.innerHTML = `<span class="dot" style="background:${{s.status_color}}"></span>`
    + `<span class="row-name">${{s.short_name}}</span>`
    + `<span class="row-val">${{s.headline_vel}} mm/yr</span>`;
  siteListEl.appendChild(btn);
}});

const ovBtn = document.createElement('button');
ovBtn.className = 'site-row overview';
ovBtn.id = 'row-overview';
ovBtn.onclick = () => selectOverview();
ovBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/></svg>`
  + `<span class="row-name" style="font-weight:400;">All four sites</span>`;
siteListEl.appendChild(ovBtn);

// Velocity raster overlays (strictly coherence-masked transparent PNGs, loaded from overlays/manifest.json)
const velocityOverlays = {{}};
const velocityGroup = L.layerGroup().addTo(map);

function mountOverlays(manifest) {{
  let mounted = 0;
  Object.entries(SITES).forEach(([key, s]) => {{
    const info = (manifest && manifest[s.site_id]) || s.overlay;
    if (!info || !info.file || !info.bounds) return;
    s.overlay = info;
    if (!velocityOverlays[key]) {{
      const ov = L.imageOverlay(info.file, info.bounds, {{
        opacity: Number(document.getElementById('velOpacity').value) / 100.0,
        interactive: false
      }});
      velocityOverlays[key] = ov;
      velocityGroup.addLayer(ov);
    }}
    mounted += 1;
  }});
  const stateEl = document.getElementById('velLayerState');
  if (mounted === 0) {{
    stateEl.textContent = 'Not exported';
  }} else {{
    stateEl.textContent = 'QC masked';
  }}
  syncColorbar(activeSiteKey);
}}

// Check live manifest so newly uploaded overlays work immediately without rebuilding HTML
fetch('overlays/manifest.json', {{ cache: 'no-cache' }})
  .then(r => r.ok ? r.json() : null)
  .then(m => mountOverlays(m))
  .catch(() => mountOverlays(null));

// Clean 1.5px zone outlines (low 0.08 fill so satellite dam & InSAR raster remain unobstructed)
const fmtNum = (v, unit = '') => (v === null || v === undefined || Number.isNaN(v)) ? 'n/a' : `${{v > 0 ? '+' : ''}}${{v}}${{unit}}`;

const outlineLayer = L.geoJSON(GEOJSON, {{
  style: f => ({{
    color: f.properties.color,
    weight: 1.6,
    dashArray: f.properties.status === 'INCONCLUSIVE_QC' ? '4 4' : null,
    fillColor: f.properties.color,
    fillOpacity: 0.08
  }}),
  onEachFeature: (f, layer) => {{
    const p = f.properties;
    layer.on('mouseover', () => layer.setStyle({{ fillOpacity: 0.20, weight: 2.2 }}));
    layer.on('mouseout', () => outlineLayer.resetStyle(layer));
    layer.bindPopup(`
      <div class="pop-wrap">
        <div class="pop-title">${{p.zone_name}}</div>
        <div class="pop-sub">${{p.site_name}} &middot; ${{p.role}}</div>
        <div class="pop-status"><span class="dot" style="background:${{p.color}}"></span>${{p.status_label}}</div>
        <table class="pop-table">
          <tr><td>LOS velocity</td><td>${{fmtNum(p.vel_rel, ' mm/yr')}}</td></tr>
          <tr><td>2D vertical</td><td>${{p.vel_up === null ? 'n/a (1D)' : fmtNum(p.vel_up, ' mm/yr')}}</td></tr>
          <tr><td>2D east-west</td><td>${{p.vel_ew === null ? 'n/a (1D)' : fmtNum(p.vel_ew, ' mm/yr')}}</td></tr>
          <tr><td>Site 2&sigma; floor</td><td>&plusmn;${{p.limit_2s}} mm/yr</td></tr>
          <tr><td>S2 optical z</td><td>${{fmtNum(p.opt_z)}}</td></tr>
          <tr><td>Clean QC pixels</td><td>${{p.n_px}} (${{p.pct_ntri0}}%)</td></tr>
        </table>
      </div>
    `);
  }}
}}).addTo(map);

// Quiet cartographic crosshair for Sardoba May 1, 2020 breach zone
const breachSvg = `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="9" cy="9" r="5" stroke="#ededed" stroke-width="1.5" fill="rgba(229,72,77,0.35)"/>
  <path d="M9 1v3M9 14v3M1 9h3M14 9h3" stroke="#ededed" stroke-width="1.5" stroke-linecap="round"/>
</svg>`;
L.marker([40.3603, 68.4360], {{
  icon: L.divIcon({{ className: '', html: breachSvg, iconSize: [18, 18], iconAnchor: [9, 9] }})
}}).addTo(map).bindPopup(`
  <div class="pop-wrap">
    <div class="pop-title">May 1, 2020 breach zone</div>
    <div class="pop-sub">Sardoba Northern Embankment, PK 6&ndash;8</div>
    <table class="pop-table">
      <tr><td>Coordinates</td><td>40.3603&deg;N, 68.4360&deg;E</td></tr>
      <tr><td>Pre-breach 2D Up</td><td>&minus;23.0 mm/yr</td></tr>
    </table>
  </div>
`);

// Regional overview pins (shown only at zoom <= 7)
const overviewPins = L.layerGroup();
Object.entries(SITES).forEach(([key, s]) => {{
  const m = L.marker(s.center, {{
    icon: L.divIcon({{
      className: '',
      html: `<div class="pin-label">${{s.short_name}}</div>`,
      iconSize: [130, 26],
      iconAnchor: [65, 13]
    }})
  }});
  m.on('click', () => selectSite(key));
  overviewPins.addLayer(m);
}});

function syncOverviewPins() {{
  if (map.getZoom() <= 7) {{
    if (!map.hasLayer(overviewPins)) overviewPins.addTo(map);
  }} else {{
    if (map.hasLayer(overviewPins)) map.removeLayer(overviewPins);
  }}
}}
map.on('zoomend', syncOverviewPins);

let activeSiteKey = 'sardoba';

function syncColorbar(key) {{
  const s = SITES[key];
  const vmax = (s && s.overlay && s.overlay.vmax) ? s.overlay.vmax : ((key === 'shardara' || key === 'kostanay') ? 15 : 25);
  document.getElementById('cbarMin').innerHTML = `&minus;${{vmax}}`;
  document.getElementById('cbarMax').textContent = `+${{vmax}}`;
}}

function selectSite(key) {{
  const s = SITES[key];
  if (!s) return;
  activeSiteKey = key;
  document.querySelectorAll('.site-row').forEach(el => el.classList.remove('active'));
  const row = document.getElementById('row-' + key);
  if (row) row.classList.add('active');
  document.getElementById('siteSummary').textContent = s.summary;
  document.getElementById('siteMeta').innerHTML = `
    <span class="meta-k">Region</span><span class="meta-v">${{s.region}}</span>
    <span class="meta-k">Span</span><span class="meta-v">${{s.span}}</span>
    <span class="meta-k">Sensors</span><span class="meta-v">${{s.sensor}}</span>
    <span class="meta-k">Primary (${{s.vel_mode}})</span><span class="meta-v">${{s.headline_vel}} mm/yr</span>
    <span class="meta-k">Site 2&sigma; floor</span><span class="meta-v">&plusmn;${{s.limit_2s}} mm/yr</span>
  `;
  syncColorbar(key);
  map.flyTo(s.center, s.zoom, {{ duration: 0.85 }});
}}

function selectOverview() {{
  document.querySelectorAll('.site-row').forEach(el => el.classList.remove('active'));
  document.getElementById('row-overview').classList.add('active');
  document.getElementById('siteSummary').textContent = 'Four Central Asian dam and tailings benchmarks spanning arid southern reservoirs, semi-arid copper mining, and snow-dominated northern basins.';
  document.getElementById('siteMeta').innerHTML = `
    <span class="meta-k">Coverage</span><span class="meta-v">KZ &amp; UZ (4 sites)</span>
    <span class="meta-k">Window</span><span class="meta-v">2018 &ndash; 2026</span>
    <span class="meta-k">Stack</span><span class="meta-v">S1 + NISAR + S2</span>
  `;
  map.flyTo([46.8, 70.5], 5, {{ duration: 0.9 }});
}}

function toggleVelocityLayer() {{
  const on = document.getElementById('chkVel').checked;
  if (on) {{
    if (!map.hasLayer(velocityGroup)) velocityGroup.addTo(map);
  }} else {{
    if (map.hasLayer(velocityGroup)) map.removeLayer(velocityGroup);
  }}
}}

function updateVelocityOpacity(val) {{
  document.getElementById('velOpacityVal').textContent = val + '%';
  const op = Number(val) / 100.0;
  Object.values(velocityOverlays).forEach(ov => ov.setOpacity(op));
}}

function toggleOutlines() {{
  const on = document.getElementById('chkOutlines').checked;
  if (on) {{
    if (!map.hasLayer(outlineLayer)) outlineLayer.addTo(map);
  }} else {{
    if (map.hasLayer(outlineLayer)) map.removeLayer(outlineLayer);
  }}
}}

function setBasemap(mode) {{
  document.getElementById('bm-sat').classList.toggle('active', mode === 'sat');
  document.getElementById('bm-osm').classList.toggle('active', mode === 'osm');
  if (mode === 'sat') {{
    if (map.hasLayer(osmLayer)) map.removeLayer(osmLayer);
    if (!map.hasLayer(satLayer)) satLayer.addTo(map);
  }} else {{
    if (map.hasLayer(satLayer)) map.removeLayer(satLayer);
    if (!map.hasLayer(osmLayer)) osmLayer.addTo(map);
  }}
}}

function setRailOpen(open) {{
  document.getElementById('rail').classList.toggle('collapsed', !open);
  document.getElementById('openRailBtn').classList.toggle('visible', !open);
  setTimeout(() => map.invalidateSize(), 260);
}}

// Initialize
selectSite('sardoba');
if (window.innerWidth < 720) setRailOpen(false);
syncOverviewPins();
</script>
</body>
</html>
"""
    out_path = REPO_ROOT / "docs/kz_geohazard_portal.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_portal()
    print(f"Built {p} ({p.stat().st_size / 1024:.1f} KB)")
