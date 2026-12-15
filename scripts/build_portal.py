"""Build the standalone GitHub Pages InSAR map (`docs/kz_geohazard_portal.html`)
directly from `aoi/*.geojson`, `results/physics_audit_4sites.json`, and
coherence-masked Web-Mercator InSAR overlays (`docs/overlays/manifest.json`).

Design:
  - Full-bleed Esri World Imagery satellite map + real transparent InSAR velocity rasters
  - Compact 232px light cartographic control panel (no dark void, no status dots, no pills, no basemap clutter)
  - Thin 1.2px outlines (zero opaque polygon fill) with click popups for exact zone numbers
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
        "label": "Sardoba",
        "primary_zone": "sardoba_north_dam",
        "use_2d_headline": True,
        "center": [40.352, 68.436],
        "zoom": 13,
    },
    {
        "key": "shardara",
        "site_id": "shardara_dam",
        "aoi": "aoi/shardara_2026.geojson",
        "label": "Shardara",
        "primary_zone": "shardara_main_dam",
        "use_2d_headline": False,  # DESC OPERA TROPO (-0.1 mm/yr) avoids ASC height_corr bias
        "center": [41.254, 67.945],
        "zoom": 13,
    },
    {
        "key": "aktogay",
        "site_id": "aktogay_mine",
        "aoi": "aoi/aktogay_2026.geojson",
        "label": "Aktogay",
        "primary_zone": "aktogay_tsf_dam",
        "use_2d_headline": True,
        "center": [46.906, 79.898],
        "zoom": 13,
    },
    {
        "key": "kostanay",
        "site_id": "kostanay_ssgpo_karatomar",
        "aoi": "aoi/kostanay_stage2.geojson",
        "label": "Kostanay",
        "primary_zone": "ssgpo_crest",
        "use_2d_headline": False,
        "center": [53.032, 63.232],
        "zoom": 13,
    },
]

ZONE_NAMES = {
    "sardoba_north_dam": "Sardoba Northern Embankment (C–D)",
    "sardoba_west_dam": "Sardoba Western Embankment (B–C breach section)",
    "sardoba_urban_south": "Urban Reference South",
    "sardoba_dry_ctrl_west": "Dry Steppe Control West",
    "sardoba_ag_fields": "Irrigated Cropland West",
    "shardara_main_dam": "Shardara Main Embankment (5.3 km)",
    "shardara_urban_ctrl": "Shardara Urban Reference",
    "shardara_natural_ctrl": "Steppe Control East",
    "shardara_ag_west": "Kyzylkum Canal Cropland",
    "aktogay_tsf_dam": "Aktogay TSF Rockfill Dam",
    "aktogay_tsf_beach": "Aktogay TSF Tailings Basin",
    "aktogay_open_pit": "Aktogay Copper Open Pit",
    "aktogay_plant_ctrl": "Concentrator Plant Reference",
    "aktogay_natural_ctrl": "Steppe Control NW",
    "ssgpo_crest": "SSGPO Tailings Crest (Cell #1)",
    "ssgpo_slope": "SSGPO Downstream Slope",
    "ssgpo_toe": "SSGPO Embankment Toe",
    "ssgpo_beach_pond": "SSGPO Wet Beach & Pond",
    "karatomarskoe_dam": "Karatomar Reservoir Dam",
    "ctrl_stable_north": "Steppe Control North",
    "ctrl_stable_east": "Dry Ground Control East",
    "ctrl_rudny_urban": "Rudny Urban Reference",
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
        val = prim.get("vel_up_rel_mmyr") if (sc["use_2d_headline"] and prim.get("vel_up_rel_mmyr") is not None) else prim.get("vel_rel_mmyr")
        ov = overlays.get(sc["site_id"])

        sites_payload[sc["key"]] = {
            "site_id": sc["site_id"],
            "label": sc["label"],
            "center": sc["center"],
            "zoom": sc["zoom"],
            "headline": fmt_vel(val),
            "overlay": ov,
        }

        for feat in gj["features"]:
            zid = feat["properties"].get("id") or feat["properties"].get("zone_id")
            row = by_key.get((sc["site_id"], zid))
            if row is None:
                continue
            is_dam = row.get("role") in {"dam_crest", "dam_slope", "dam_toe", "dam_ref"}
            features.append({
                "type": "Feature",
                "properties": {
                    "site_key": sc["key"],
                    "site_name": sc["label"],
                    "zone_name": ZONE_NAMES.get(zid, zid),
                    "is_dam": is_dam,
                    "n_px": row.get("n_qc_px", 0),
                    "pct_ntri0": row.get("ntri0_pct"),
                    "vel_rel": row.get("vel_rel_mmyr"),
                    "vel_up": row.get("vel_up_rel_mmyr"),
                    "vel_ew": row.get("vel_ew_rel_mmyr"),
                    "limit_2s": row.get("dam_2sigma_mmyr"),
                    "opt_z": row.get("opt_change_z"),
                },
                "geometry": feat["geometry"],
            })

    geojson_str = json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False)
    sites_str = json.dumps(sites_payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>KZ-GeoInSAR</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500&display=swap" rel="stylesheet"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {{
    --bg: #ffffff;
    --bg-raised: #f4f4f2;
    --line: rgba(23, 23, 23, 0.10);
    --line-strong: rgba(23, 23, 23, 0.18);
    --ink: #171717;
    --ink-2: #525252;
    --ink-3: #737373;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
    --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, monospace;
  }}

  * {{ box-sizing: border-box; }}
  html, body, #map {{
    height: 100%;
    width: 100%;
    margin: 0;
    font-family: var(--sans);
    font-size: 13px;
    line-height: 20px;
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
  }}

  .panel {{
    position: absolute;
    top: 16px;
    left: 16px;
    z-index: 1000;
    width: 232px;
    background: var(--bg);
    border: 1px solid var(--line-strong);
    border-radius: 10px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.14);
    overflow: hidden;
  }}
  .panel.collapsed .panel-body {{
    display: none;
  }}

  .panel-head {{
    height: 40px;
    padding: 0 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--line);
  }}
  .panel.collapsed .panel-head {{
    border-bottom: none;
  }}
  .title {{
    font-size: 14px;
    font-weight: 500;
    color: var(--ink);
  }}
  .head-actions {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .head-link {{
    font-size: 12px;
    color: var(--ink-3);
    text-decoration: none;
    transition: color 150ms var(--ease);
  }}
  .head-link:hover {{
    color: var(--ink);
  }}
  .min-btn {{
    border: none;
    background: transparent;
    color: var(--ink-3);
    width: 24px;
    height: 24px;
    padding: 0;
    border-radius: 4px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background-color 150ms var(--ease), color 150ms var(--ease);
  }}
  .min-btn:hover {{
    background: var(--bg-raised);
    color: var(--ink);
  }}

  .block {{
    padding: 8px;
    border-bottom: 1px solid var(--line);
  }}
  .block:last-child {{
    border-bottom: none;
    padding: 12px;
  }}

  .site-list {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .site-row {{
    width: 100%;
    height: 32px;
    padding: 0 8px;
    border: 1px solid transparent;
    border-radius: 6px;
    background: transparent;
    color: var(--ink-2);
    font-family: var(--sans);
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    cursor: pointer;
    transition: background-color 150ms var(--ease), color 150ms var(--ease), border-color 150ms var(--ease);
  }}
  .site-row:hover {{
    background: var(--bg-raised);
    color: var(--ink);
  }}
  .site-row.active {{
    background: var(--bg-raised);
    border-color: var(--line-strong);
    color: var(--ink);
    font-weight: 500;
  }}
  .val {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 400;
    font-variant-numeric: tabular-nums;
    color: var(--ink-3);
  }}
  .site-row.active .val {{
    color: var(--ink);
  }}

  .scale-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12px;
    line-height: 16px;
    margin-bottom: 6px;
  }}
  .scale-title {{
    color: var(--ink);
    font-weight: 500;
  }}
  .scale-sub {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-3);
  }}
  .cbar {{
    height: 8px;
    border-radius: 4px;
    background: linear-gradient(90deg, #67001f 0%, #b2182b 16%, #d6604d 32%, #f4a582 42%, #f7f7f7 50%, #92c5de 58%, #4393c3 68%, #2166ac 84%, #053061 100%);
    border: 1px solid var(--line);
  }}
  .cbar-ticks {{
    display: flex;
    justify-content: space-between;
    margin-top: 4px;
    font-family: var(--mono);
    font-size: 11px;
    line-height: 16px;
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
  }}

  .ctrl-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 10px;
    font-size: 12px;
    color: var(--ink-2);
  }}
  .ctrl-row label {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
  }}
  .ctrl-row input[type="checkbox"] {{
    accent-color: var(--ink);
    margin: 0;
    cursor: pointer;
  }}
  .ctrl-row input[type="range"] {{
    width: 104px;
    accent-color: var(--ink);
    height: 4px;
    cursor: pointer;
  }}

  .leaflet-image-overlay {{
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }}

  /* Clean light Leaflet controls & popups */
  .leaflet-bar {{
    border: 1px solid var(--line-strong) !important;
    border-radius: 8px !important;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.10) !important;
  }}
  .leaflet-bar a {{
    background: var(--bg) !important;
    color: var(--ink) !important;
    border-bottom: 1px solid var(--line) !important;
    width: 30px !important;
    height: 30px !important;
    line-height: 30px !important;
  }}
  .leaflet-popup-content-wrapper {{
    background: var(--bg);
    color: var(--ink);
    border: 1px solid var(--line-strong);
    border-radius: 10px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16);
    padding: 0;
  }}
  .leaflet-popup-content {{
    margin: 12px 14px;
    font-family: var(--sans);
  }}
  .pop-wrap {{
    min-width: 224px;
  }}
  .pop-title {{
    font-size: 13px;
    font-weight: 500;
    line-height: 18px;
    color: var(--ink);
    margin-bottom: 8px;
  }}
  .pop-table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1px solid var(--line);
  }}
  .pop-table td {{
    padding: 4px 0;
    font-size: 12px;
    line-height: 16px;
    border-bottom: 1px solid var(--line);
  }}
  .pop-table td:first-child {{
    color: var(--ink-3);
  }}
  .pop-table td:last-child {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    text-align: right;
  }}
</style>
</head>
<body>
<div id="map"></div>

<div class="panel" id="panel">
  <div class="panel-head">
    <span class="title">KZ-GeoInSAR</span>
    <div class="head-actions">
      <a class="head-link" href="https://github.com/knspvd98/kz-geohazard-insar" target="_blank" rel="noopener">GitHub</a>
      <button class="min-btn" id="minBtn" onclick="togglePanel()" title="Collapse" aria-label="Collapse">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M18 15l-6-6-6 6"/></svg>
      </button>
    </div>
  </div>
  <div class="panel-body">
    <div class="block">
      <div class="site-list" id="siteList"></div>
    </div>
    <div class="block">
      <div class="scale-head">
        <span class="scale-title">Velocity</span>
        <span class="scale-sub" id="layerType">2D Vertical</span>
      </div>
      <div class="cbar"></div>
      <div class="cbar-ticks">
        <span id="cbarMin">&minus;25</span>
        <span>0 mm/yr</span>
        <span id="cbarMax">+25</span>
      </div>
      <div class="ctrl-row">
        <label><input type="checkbox" id="chkVel" checked onchange="toggleVel()"/>InSAR</label>
        <input type="range" id="velOp" min="0" max="100" value="85" oninput="setOp(this.value)"/>
      </div>
      <div class="ctrl-row">
        <label><input type="checkbox" id="chkOut" checked onchange="toggleOut()"/>Outlines</label>
        <span class="val" id="opVal">85%</span>
      </div>
    </div>
  </div>
</div>

<script>
const SITES = {sites_str};
const GEOJSON = {geojson_str};

const esriSat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{ attribution: 'Esri, Maxar', maxZoom: 18 }}
);

const map = L.map('map', {{
  center: SITES.sardoba.center,
  zoom: SITES.sardoba.zoom,
  zoomControl: false,
  layers: [esriSat]
}});
L.control.zoom({{ position: 'topright' }}).addTo(map);

// Site list (plain text + tabular velocity, zero colored dots)
const listEl = document.getElementById('siteList');
Object.entries(SITES).forEach(([key, s]) => {{
  const b = document.createElement('button');
  b.className = 'site-row' + (key === 'sardoba' ? ' active' : '');
  b.id = 'row-' + key;
  b.onclick = () => selectSite(key);
  b.innerHTML = `<span>${{s.label}}</span><span class="val">${{s.headline}} mm/yr</span>`;
  listEl.appendChild(b);
}});

// Coherence-masked InSAR velocity overlays (zero pixels on water)
const velGroup = L.layerGroup().addTo(map);
const velLayers = {{}};
Object.entries(SITES).forEach(([key, s]) => {{
  const ov = s.overlay;
  if (!ov || !ov.file || !ov.bounds) return;
  const img = L.imageOverlay(ov.file, ov.bounds, {{ opacity: 0.85, interactive: false }});
  velLayers[key] = img;
  velGroup.addLayer(img);
}});

// Crisp 1.2px outlines with zero opaque fill so real radar pixels stay fully visible
const fmt = (v, u = '') => (v === null || v === undefined || Number.isNaN(v)) ? 'n/a' : `${{v > 0 ? '+' : ''}}${{v}}${{u}}`;
const outlineLayer = L.geoJSON(GEOJSON, {{
  style: f => ({{
    color: f.properties.is_dam ? '#ffffff' : 'rgba(255,255,255,0.55)',
    weight: f.properties.is_dam ? 1.4 : 1.0,
    dashArray: f.properties.is_dam ? null : '3 3',
    fillOpacity: 0.0
  }}),
  onEachFeature: (f, layer) => {{
    const p = f.properties;
    layer.on('mouseover', () => layer.setStyle({{ weight: 2.2, fillColor: '#ffffff', fillOpacity: 0.10 }}));
    layer.on('mouseout', () => outlineLayer.resetStyle(layer));
    layer.bindPopup(`
      <div class="pop-wrap">
        <div class="pop-title">${{p.zone_name}}</div>
        <table class="pop-table">
          <tr><td>DESC LOS</td><td>${{fmt(p.vel_rel, ' mm/yr')}}</td></tr>
          <tr><td>2D Vertical</td><td>${{p.vel_up === null ? 'n/a (1D)' : fmt(p.vel_up, ' mm/yr')}}</td></tr>
          <tr><td>2D East-West</td><td>${{p.vel_ew === null ? 'n/a (1D)' : fmt(p.vel_ew, ' mm/yr')}}</td></tr>
          <tr><td>Site 2&sigma;</td><td>&plusmn;${{p.limit_2s}} mm/yr</td></tr>
          <tr><td>QC pixels</td><td>${{p.n_px}} (${{p.pct_ntri0}}%)</td></tr>
        </table>
      </div>
    `);
  }}
}}).addTo(map);

// Quiet cartographic crosshair at May 1, 2020 Sardoba breach (western wall B-C, Xie et al. 2022)
const breachIcon = L.divIcon({{
  className: '',
  html: `<svg width="16" height="16" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="4.5" stroke="#ffffff" stroke-width="1.5"/><path d="M8 1v2.5M8 12.5V15M1 8h2.5M12.5 8H15" stroke="#ffffff" stroke-width="1.5" stroke-linecap="round"/></svg>`,
  iconSize: [16, 16],
  iconAnchor: [8, 8]
}});
L.marker([40.3365, 68.4210], {{ icon: breachIcon }}).addTo(map).bindPopup(`
  <div class="pop-wrap">
    <div class="pop-title">May 1, 2020 breach (west wall B&ndash;C)</div>
    <table class="pop-table">
      <tr><td>Location</td><td>40.3365&deg;N, 68.4210&deg;E</td></tr>
      <tr><td>West dam p05</td><td>&minus;19.9 mm/yr LOS</td></tr>
    </table>
  </div>
`);

function selectSite(key) {{
  const s = SITES[key];
  if (!s) return;
  document.querySelectorAll('.site-row').forEach(el => el.classList.remove('active'));
  document.getElementById('row-' + key).classList.add('active');
  const vmax = s.overlay ? s.overlay.vmax : 25;
  document.getElementById('layerType').textContent = s.overlay ? s.overlay.layer_type : 'InSAR';
  document.getElementById('cbarMin').innerHTML = `&minus;${{vmax}}`;
  document.getElementById('cbarMax').textContent = `+${{vmax}}`;
  map.flyTo(s.center, s.zoom, {{ duration: 0.8 }});
}}

function toggleVel() {{
  const on = document.getElementById('chkVel').checked;
  if (on) {{ if (!map.hasLayer(velGroup)) velGroup.addTo(map); }}
  else {{ if (map.hasLayer(velGroup)) map.removeLayer(velGroup); }}
}}

function setOp(val) {{
  document.getElementById('opVal').textContent = val + '%';
  const op = Number(val) / 100.0;
  Object.values(velLayers).forEach(l => l.setOpacity(op));
}}

function toggleOut() {{
  const on = document.getElementById('chkOut').checked;
  if (on) {{ if (!map.hasLayer(outlineLayer)) outlineLayer.addTo(map); }}
  else {{ if (map.hasLayer(outlineLayer)) map.removeLayer(outlineLayer); }}
}}

function togglePanel() {{
  const p = document.getElementById('panel');
  const collapsed = p.classList.toggle('collapsed');
  document.getElementById('minBtn').innerHTML = collapsed
    ? '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M6 9l6 6 6-6"/></svg>'
    : '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M18 15l-6-6-6 6"/></svg>';
}}

selectSite('sardoba');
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
