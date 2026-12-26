#!/usr/bin/env python3
"""Step 1: Build Stage 12 Multiphysics Pilot Cohort Manifest (49 dams).

44 US matched dams (11 failures + 33 controls) from Stage 7/11
+ 5 global large water-retaining failures (Edenville, Toddbrook, Swar Chaung, Spencer, Sardoba).
"""
from __future__ import annotations

import os

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

R = Path(__file__).resolve().parent.parent
WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
OUT = WORK_ROOT / "stage12_multiphysics_pilot"
S11_CSV = WORK_ROOT / "dam_stage11_sbas_variance" / "cohort_variance_features.csv"
P2_MANIFEST = WORK_ROOT / "water_dams_forensic" / "phase2" / "phase2_manifest.json"
P2_METRICS = WORK_ROOT / "water_dams_forensic" / "phase2" / "phase2_metrics.csv"

if not S11_CSV.exists():
    S11_CSV = R / "results/stage11_sbas_variance/cohort_variance_features.csv"
if not P2_MANIFEST.exists() and not P2_METRICS.exists():
    P2_MANIFEST = R / "results/stage12_multiphysics_pilot/global_geometry.json"
    P2_METRICS = R / "results/followup/water_dams/phase2_metrics.csv"

# Sardoba A..H crest waypoints from R/scripts/run_stage1_sardoba_geomechanics.py
SARDOBA_WAYPOINTS = [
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


def f_or_none(val):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    try:
        v = float(val)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    except Exception:
        return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(R / "aoi/transfer/stage7/labels.csv")
    fails = labels[labels["incident_type"] == "failure"].copy()
    gids = set(fails["matched_group_id"])
    cohort_df = labels[labels["matched_group_id"].isin(gids)].copy()
    assert len(fails) == 11, f"Expected 11 failures, got {len(fails)}"
    assert len(cohort_df) == 44, f"Expected 44 US matched dams, got {len(cohort_df)}"

    with gzip.open(R / "aoi/transfer/stage7/plan.json.gz", "rt") as f:
        plan = json.load(f)

    s11 = pd.read_csv(S11_CSV).set_index("site")

    records = []
    for _, row in cohort_df.iterrows():
        site = str(row["site"])
        p = plan[site]
        epsg = int(p["epsg"])
        tf = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        axis_utm = p["axis"]
        crest_lonlat = []
        xs, ys = [], []
        for pt in axis_utm:
            x, y = float(pt[0]), float(pt[1])
            lon, lat = tf.transform(x, y)
            crest_lonlat.append([round(lon, 7), round(lat, 7)])
            xs.append(x)
            ys.append(y)
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        clon, clat = tf.transform(cx, cy)

        srow = s11.loc[site] if site in s11.index else None
        mech = "" if pd.isna(row["incident_mech_1"]) else str(row["incident_mech_1"])
        records.append({
            "site": site,
            "cohort": "us_44",
            "nid": str(row["nid"]),
            "case": int(row["case"]),
            "stratum": str(row["stratum"]),
            "matched_group_id": str(row["matched_group_id"]),
            "incident_date": str(row["incident_date"]),
            "incident_mech_1": mech,
            "state": str(row["state"]),
            "country": "USA",
            "epsg": epsg,
            "crest_length_m": round(float(p["crest_length_m"]), 1),
            "lon": round(float(clon), 6),
            "lat": round(float(clat), 6),
            "crest_lonlat": crest_lonlat,
            "roi_pad_m": 500,
            "insar": {
                "M0_raw": f_or_none(srow["M0_raw"]) if srow is not None else None,
                "M2_norm_diff_comb": f_or_none(srow["M2_norm_diff_comb"]) if srow is not None else None,
                "M4_norm_diff_comb_ev": f_or_none(srow["M4_norm_diff_comb_ev"]) if srow is not None else None,
                "min_epochs": int(srow["min_epochs"]) if (srow is not None and pd.notna(srow["min_epochs"])) else None,
                "usable": bool(srow["usable"]) if (srow is not None and pd.notna(srow["usable"])) else None,
            },
        })

    # Add 4 global Phase 2 water-retaining failures
    with open(P2_MANIFEST) as f:
        pm = json.load(f)
    p2m = pd.read_csv(P2_METRICS).set_index("site")

    for site in ["edenville_2020", "toddbrook_2019", "swar_chaung_2018", "spencer_2019"]:
        sd = pm["sites"][site]
        mr = p2m.loc[site]
        epsg = int(sd["epsg"])
        tf_fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        tf_inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        crest_ll = [[round(float(lon), 7), round(float(lat), 7)] for lon, lat in sd["crest_lonlat"]]
        utm_pts = [tf_fwd.transform(lon, lat) for lon, lat in crest_ll]
        cx = float(np.mean([p[0] for p in utm_pts]))
        cy = float(np.mean([p[1] for p in utm_pts]))
        clon, clat = tf_inv.transform(cx, cy)

        records.append({
            "site": site,
            "cohort": "global_5",
            "nid": site,
            "case": 1,
            "stratum": "global_large_water",
            "matched_group_id": f"G_{site}",
            "incident_date": str(sd["event_date"]),
            "incident_mech_1": str(sd["mechanism"]),
            "state": str(sd.get("country", "")),
            "country": str(sd.get("country", "")),
            "epsg": epsg,
            "crest_length_m": round(float(sd["crest_length_m"]), 1),
            "lon": round(float(clon), 6),
            "lat": round(float(clat), 6),
            "crest_lonlat": crest_ll,
            "roi_pad_m": 1500,
            "insar": {
                "M0_raw": f_or_none(mr["M0_raw_7d"]),
                "M2_norm_diff_comb": f_or_none(mr["M2_7d"]),
                "M4_norm_diff_comb_ev": f_or_none(mr["M4_7d"]),
                "min_epochs": None,
                "usable": True,
                "breach_vel_med_mmyr": f_or_none(mr["breach_vel_med_mmyr"]),
                "intact_vel_med_mmyr": f_or_none(mr["intact_vel_med_mmyr"]),
            },
        })

    # Add Sardoba 2020 (focus on western/northern breach zone A..D for crisp corridor,
    # full A..H for length & geometry; keep full A..H crest_lonlat, centroid near breach/crest).
    sardoba_ll = [[round(lon, 7), round(lat, 7)] for _, lon, lat in SARDOBA_WAYPOINTS]
    tf_s_fwd = Transformer.from_crs("EPSG:4326", "EPSG:32642", always_xy=True)
    tf_s_inv = Transformer.from_crs("EPSG:32642", "EPSG:4326", always_xy=True)
    s_utm = [tf_s_fwd.transform(lon, lat) for lon, lat in sardoba_ll]
    crest_len_s = sum(
        math.hypot(s_utm[i + 1][0] - s_utm[i][0], s_utm[i + 1][1] - s_utm[i][1])
        for i in range(len(s_utm) - 1)
    )
    # Use breach point (68.4210, 40.3365) as hydro/query center (within 5km of whole reservoir)
    records.append({
        "site": "sardoba_2020",
        "cohort": "global_5",
        "nid": "sardoba_2020",
        "case": 1,
        "stratum": "global_large_water",
        "matched_group_id": "G_sardoba_2020",
        "incident_date": "2020-05-01",
        "incident_mech_1": "piping / internal erosion (west embankment B-C breach)",
        "state": "Uzbekistan",
        "country": "Uzbekistan",
        "epsg": 32642,
        "crest_length_m": round(crest_len_s, 1),
        "lon": 68.4210,
        "lat": 40.3365,
        "crest_lonlat": sardoba_ll,
        "breach_lonlat": [68.4210, 40.3365],
        "roi_pad_m": 1500,
        "insar": {
            "M0_raw": None,
            "M2_norm_diff_comb": None,
            "M4_norm_diff_comb_ev": None,
            "min_epochs": None,
            "usable": True,
            "note": "Stage 0/1 2D SBAS 16m documented separately (no Stage 11 M0/M2/M4 score).",
        },
    })

    out_path = OUT / "pilot_cohort.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "n_total": len(records),
                "n_us_44": sum(1 for r in records if r["cohort"] == "us_44"),
                "n_us_failures": sum(1 for r in records if r["cohort"] == "us_44" and r["case"] == 1),
                "n_us_controls": sum(1 for r in records if r["cohort"] == "us_44" and r["case"] == 0),
                "n_global_5": sum(1 for r in records if r["cohort"] == "global_5"),
                "sites": records,
            },
            f,
            indent=2,
        )
    print(f"Wrote {out_path}: total={len(records)}, us_44={sum(1 for r in records if r['cohort']=='us_44')}, global_5={sum(1 for r in records if r['cohort']=='global_5')}")
    for r in records[-5:]:
        print(f"  {r['site']}: date={r['incident_date']}, epsg={r['epsg']}, len={r['crest_length_m']}m, lon={r['lon']}, lat={r['lat']}")


if __name__ == "__main__":
    main()
