"""Stage 7 candidate cohort builder with strict exclusion, past-only ASF, and blinding."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import requests
from shapely.geometry import Point, box, shape
from shapely.ops import transform as shapely_transform

# 8 Eurasia/Africa sites excluded from external validation (external_protocol.md §1)
EXCLUDED_EURASIA_AFRICA: list[tuple[str, float, float]] = [
    ("sardoba", 40.3365, 68.4210),
    ("shardara", 41.2500, 67.9700),
    ("voroshilov", 43.4513, 76.8096),
    ("aktogay", 46.9700, 79.9900),
    ("ssgpo", 52.9700, 63.1200),
    ("karatomar", 52.8800, 63.0200),
    ("verkhnetobolsk", 52.5300, 62.1900),
    ("bou_mansour_derna", 32.7500, 22.6300),
]

ASDSO_URL = "https://damsafety.org/incidents/data-export"
NID_QUERY_URL = (
    "https://geospatial.sec.usace.army.mil/dls/rest/services/NID/"
    "National_Inventory_of_Dams_Public_Service/FeatureServer/0/query"
)
ASF_SEARCH_URL = "https://api.daac.asf.alaska.edu/services/search/param"

NID_FIELDS = (
    "NIDID,NAME,PRIMARY_DAM_TYPE,DAM_TYPES,STATE,YEAR_COMPLETED,YEARS_MODIFIED,"
    "DAM_LENGTH,DAM_HEIGHT,LATITUDE,LONGITUDE,LAST_INSPECTION_DATE,"
    "INSPECTION_FREQUENCY,HAZARD_POTENTIAL,CONDITION_ASSESSMENT,"
    "CONDITION_ASSESS_DATE,OPERATIONAL_STATUS,OPERATIONAL_STATUS_DATE"
)

GEOTECH_MECHS = {
    "piping",
    "excessive/increased seepage",
    "slope stability",
    "sliding",
    "sinkhole",
    "cracking",
    "foundation deficiency",
    "abutment failure",
    "landslide",
    "erosion",
}

MECHANICAL_ONLY_TOKENS = (
    "gate/valve",
    "trashrack",
    "debris clogging",
    "mechanical",
    "conduit gate",
    "animal activity",
    "electrical",
    "equipment",
)

HYDRO_TOKENS = (
    "overtop",
    "high reservoir",
    "insufficient spillway",
)

FORBIDDEN_BLIND_COLUMNS = {
    "case",
    "label",
    "stratum",
    "nid",
    "nidid",
    "dam_name",
    "incident_mech",
    "incident_mech_1",
    "incident_mech_2",
    "incident_type",
    "incident_date",
    "control_verification_tier",
    "inc_id",
}

CONUS_LAT = (24.5, 49.0)
CONUS_LON = (-124.5, -67.0)
MIN_EXCLUSION_KM = 5.0
BURST_CROP_MARGIN_M = 1500.0
REF_EDGE_MARGIN_M = 1000.0
REF_RADIUS_M = 250.0
CROP_DLON = 0.014
CROP_DLAT = 0.011
FT_TO_M = 0.3048
FAR_END_CAP = pd.Timestamp("2025-12-31")


def utm_epsg_from_lon(lon: float) -> int:
    return 32601 + int((lon + 180.0) // 6.0)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def haversine_matrix_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    r = 6371.0088
    p1 = np.radians(lat1)[:, None]
    p2 = np.radians(lat2)[None, :]
    dp = p2 - p1
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def build_excluded_table(stage6_registry_csv: Path) -> pd.DataFrame:
    rows = [
        {"site": name, "lat": float(lat), "lon": float(lon), "source": "eurasia_africa"}
        for name, lat, lon in EXCLUDED_EURASIA_AFRICA
    ]
    reg = pd.read_csv(stage6_registry_csv)
    for _, r in reg.iterrows():
        rows.append(
            {
                "site": str(r["site"]).strip(),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "source": "stage6_us",
            }
        )
    out = pd.DataFrame(rows)
    if len(out) < 53:
        raise ValueError(f"Expected >= 53 excluded anchors, got {len(out)}")
    return out


def compute_exclusion_distances(
    candidates_df: pd.DataFrame, excluded_df: pd.DataFrame
) -> pd.DataFrame:
    if candidates_df.empty:
        return pd.DataFrame(
            columns=["id", "lat", "lon", "nid_match", "nearest_excluded", "min_haversine_km"]
        )
    ex_ids = {str(x).strip().upper() for x in excluded_df["site"].tolist()}
    c_lat = candidates_df["lat"].to_numpy(dtype=float)
    c_lon = candidates_df["lon"].to_numpy(dtype=float)
    e_lat = excluded_df["lat"].to_numpy(dtype=float)
    e_lon = excluded_df["lon"].to_numpy(dtype=float)
    dmat = haversine_matrix_km(c_lat, c_lon, e_lat, e_lon)
    nearest_idx = np.argmin(dmat, axis=1)
    min_d = dmat[np.arange(len(candidates_df)), nearest_idx]
    id_col = "nid" if "nid" in candidates_df.columns else "site"
    ids = candidates_df[id_col].astype(str).str.strip().tolist()
    nid_match = [i.upper() in ex_ids for i in ids]
    return pd.DataFrame(
        {
            "id": ids,
            "lat": c_lat,
            "lon": c_lon,
            "nid_match": nid_match,
            "nearest_excluded": excluded_df["site"].iloc[nearest_idx].to_list(),
            "min_haversine_km": np.round(min_d, 4),
        }
    )


def assert_no_overlap(
    candidates_df: pd.DataFrame, excluded_df: pd.DataFrame, min_km: float = MIN_EXCLUSION_KM
) -> pd.DataFrame:
    audit = compute_exclusion_distances(candidates_df, excluded_df)
    if audit.empty:
        return audit
    bad_id = audit[audit["nid_match"]]
    if not bad_id.empty:
        raise ValueError(f"Excluded NID collision(s): {bad_id['id'].tolist()[:10]}")
    bad_dist = audit[audit["min_haversine_km"] <= min_km]
    if not bad_dist.empty:
        first = bad_dist.iloc[0]
        raise ValueError(
            f"Candidate {first['id']} is {first['min_haversine_km']:.3f} km from "
            f"{first['nearest_excluded']} (limit > {min_km:.1f} km)"
        )
    return audit


def filter_non_overlapping(
    candidates_df: pd.DataFrame, excluded_df: pd.DataFrame, min_km: float = MIN_EXCLUSION_KM
) -> pd.DataFrame:
    if candidates_df.empty:
        return candidates_df.copy()
    audit = compute_exclusion_distances(candidates_df, excluded_df)
    keep = (~audit["nid_match"]) & (audit["min_haversine_km"] > min_km)
    return candidates_df.loc[keep.to_numpy()].reset_index(drop=True)


def deduplicate_mutual_distance(df: pd.DataFrame, min_km: float = MIN_EXCLUSION_KM) -> pd.DataFrame:
    """Keep rows in existing priority order, dropping later rows within min_km."""
    if len(df) <= 1:
        return df.copy()
    keep_idx: list[int] = []
    kept_coords: list[tuple[float, float]] = []
    for idx, r in enumerate(df.itertuples(index=False)):
        lat, lon = float(r.lat), float(r.lon)
        if all(haversine_km(lat, lon, kl, ko) > min_km for kl, ko in kept_coords):
            keep_idx.append(idx)
            kept_coords.append((lat, lon))
    return df.iloc[keep_idx].reset_index(drop=True)


def parse_drupal_asdso(raw: list[dict[str, Any]]) -> pd.DataFrame:
    records = []
    for x in raw:
        rec = {}
        for k, v in x.items():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "value" in v[0]:
                rec[k] = v[0].get("value")
            elif not isinstance(v, list):
                rec[k] = v
        records.append(rec)
    return pd.DataFrame(records)


def assign_stratum(incident_type_clean: str, mech1: str, mech2: str) -> str | None:
    """Assign deterministic pre-registered stratum or None if excluded."""
    m1 = (mech1 or "").strip().lower()
    m2 = (mech2 or "").strip().lower()
    it = (incident_type_clean or "").strip().lower()
    if it not in ("failure", "non-failure"):
        return None
    has_geotech = (m1 in GEOTECH_MECHS) or (m2 in GEOTECH_MECHS)
    is_mech_only = (
        any(tok in m1 for tok in MECHANICAL_ONLY_TOKENS)
        and m2 not in GEOTECH_MECHS
    )
    if has_geotech and not is_mech_only:
        return "geotech"
    if it == "failure" and any(tok in m1 for tok in HYDRO_TOKENS):
        return "hydro_overtop"
    return None


def screen_asdso_dataframe(
    raw_df: pd.DataFrame,
    excluded_df: pd.DataFrame,
    min_date: str = "2017-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """Normalize, screen, deduplicate, and stratify ASDSO records."""
    df = raw_df.copy()
    for col in (
        "nid",
        "dam_name",
        "dam_type",
        "state",
        "incident_type",
        "incident_mech_1",
        "incident_mech_2",
        "inc_id",
        "inc_date",
    ):
        if col not in df.columns:
            df[col] = ""
    df["nid"] = df["nid"].fillna("").astype(str).str.strip().str.upper()
    all_asdso_nids = {n for n in df["nid"].tolist() if n}

    df["date"] = pd.to_datetime(df["inc_date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["dam_height_ft"] = pd.to_numeric(df.get("dam_height"), errors="coerce")
    df["dam_type_clean"] = df["dam_type"].fillna("").astype(str).str.strip().str.upper()
    df["incident_type_clean"] = df["incident_type"].fillna("").astype(str).str.strip().str.lower()
    df["mech1"] = df["incident_mech_1"].fillna("").astype(str).str.strip().str.lower()
    df["mech2"] = df["incident_mech_2"].fillna("").astype(str).str.strip().str.lower()

    ex_nids = {str(x).strip().upper() for x in excluded_df["site"].tolist()}
    reasons = []
    strata = []
    for r in df.itertuples(index=False):
        if not r.nid:
            reasons.append("drop_missing_nid")
            strata.append(None)
        elif pd.isna(r.date) or r.date < min_date:
            reasons.append("drop_before_min_date")
            strata.append(None)
        elif r.dam_type_clean not in ("RE", "ER"):
            reasons.append("drop_non_embankment_type")
            strata.append(None)
        elif (
            pd.isna(r.lat)
            or pd.isna(r.lon)
            or not (CONUS_LAT[0] <= r.lat <= CONUS_LAT[1])
            or not (CONUS_LON[0] <= r.lon <= CONUS_LON[1])
        ):
            reasons.append("drop_outside_conus")
            strata.append(None)
        elif r.nid in ex_nids:
            reasons.append("drop_excluded_stage6_nid")
            strata.append(None)
        else:
            st = assign_stratum(r.incident_type_clean, r.mech1, r.mech2)
            if st is None:
                reasons.append("drop_non_qualifying_mechanism")
                strata.append(None)
            else:
                dmin = min(
                    haversine_km(r.lat, r.lon, float(er.lat), float(er.lon))
                    for er in excluded_df.itertuples(index=False)
                )
                if dmin <= MIN_EXCLUSION_KM:
                    reasons.append("drop_within_5km_excluded")
                    strata.append(None)
                else:
                    reasons.append("keep_candidate")
                    strata.append(st)

    df["screen_reason"] = reasons
    df["stratum"] = strata

    log_cols = [
        "nid",
        "dam_name",
        "state",
        "date",
        "dam_type_clean",
        "incident_type_clean",
        "mech1",
        "mech2",
        "lat",
        "lon",
        "stratum",
        "screen_reason",
    ]
    screening_log = df[log_cols].copy()

    kept = df[df["screen_reason"] == "keep_candidate"].copy()
    kept["is_failure"] = kept["incident_type_clean"] == "failure"
    # Keep earliest failure if any, else earliest qualifying incident per NID
    kept = kept.sort_values(["nid", "is_failure", "date", "inc_id"], ascending=[True, False, True, True])
    kept = kept.drop_duplicates("nid", keep="first").reset_index(drop=True)
    # Mutual separation: prioritize failures, then geotech, then recent dates
    kept["is_geotech"] = kept["stratum"] == "geotech"
    kept = kept.sort_values(
        ["is_geotech", "is_failure", "date", "nid"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    kept = deduplicate_mutual_distance(kept, MIN_EXCLUSION_KM)
    return kept, screening_log, all_asdso_nids


def load_asdso_cases(
    snapshot_path: Path, fallback_path: Path, timeout: int = 60
) -> tuple[pd.DataFrame, dict[str, Any]]:
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    source = "fallback"
    try:
        resp = requests.get(ASDSO_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list) and len(payload) >= 1360:
            snapshot_path.write_bytes(resp.content)
            source = "live_asdso"
        else:
            shutil.copyfile(fallback_path, snapshot_path)
    except Exception:
        shutil.copyfile(fallback_path, snapshot_path)

    raw_bytes = snapshot_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = json.loads(raw_bytes)
    df = parse_drupal_asdso(raw)
    meta = {"source": source, "records": len(df), "sha256": sha, "path": str(snapshot_path)}
    return df, meta


def parse_years_modified(val: Any) -> list[int]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    return [int(m.group(0)) for m in re.finditer(r"\b(19|20)\d{2}\b", str(val))]


def epoch_ms_to_ts(val: Any) -> pd.Timestamp | None:
    if val is None or pd.isna(val):
        return None
    try:
        num = float(val)
        if not np.isfinite(num):
            return None
        return pd.Timestamp(num, unit="ms", tz="UTC").tz_convert(None).normalize()
    except Exception:
        return None


def _nid_get(params: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    for attempt in range(3):
        try:
            r = requests.get(NID_QUERY_URL, params=params, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise ValueError(f"NID API error: {data['error']}")
            return data
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Unreachable")


def enrich_cases_with_nid(cases_df: pd.DataFrame) -> pd.DataFrame:
    df = cases_df.copy()
    nids = sorted(set(df["nid"].astype(str).tolist()))
    rows = []
    for start in range(0, len(nids), 40):
        chunk = nids[start : start + 40]
        quoted = ",".join(f"'{n}'" for n in chunk)
        data = _nid_get(
            {
                "f": "json",
                "where": f"NIDID IN ({quoted})",
                "outFields": NID_FIELDS,
                "returnGeometry": "false",
                "resultRecordCount": 200,
            }
        )
        rows.extend(feat["attributes"] for feat in data.get("features", []))
    if rows:
        nid_df = pd.DataFrame(rows).drop_duplicates("NIDID")
        nid_df["nid"] = nid_df["NIDID"].astype(str).str.strip().str.upper()
        nid_df["nid_length_m"] = pd.to_numeric(nid_df["DAM_LENGTH"], errors="coerce") * FT_TO_M
        nid_df["nid_height_m"] = pd.to_numeric(nid_df["DAM_HEIGHT"], errors="coerce") * FT_TO_M
        nid_df["nid_state"] = nid_df["STATE"].fillna("").astype(str).str.strip().str.upper()
        nid_df["nid_year_completed"] = pd.to_numeric(nid_df["YEAR_COMPLETED"], errors="coerce")
        keep_cols = [
            "nid",
            "nid_length_m",
            "nid_height_m",
            "nid_state",
            "nid_year_completed",
            "YEARS_MODIFIED",
            "HAZARD_POTENTIAL",
            "CONDITION_ASSESSMENT",
        ]
        df = df.merge(nid_df[keep_cols], on="nid", how="left")
    else:
        df["nid_length_m"] = np.nan
        df["nid_height_m"] = np.nan
        df["nid_state"] = df.get("state", "")
        df["nid_year_completed"] = np.nan
    df["state_norm"] = (
        df["nid_state"]
        .where(df["nid_state"].notna() & (df["nid_state"] != ""), df["state"])
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )
    # Retain cases with nid_length_m >= 135 m OR missing DAM_LENGTH (verified blindly on NAIP+3DEP in Phase 2)
    mask = df["nid_length_m"].isna() | (df["nid_length_m"] >= 135.0)
    return df.loc[mask].reset_index(drop=True)


def fetch_nid_control_pool(
    all_asdso_nids: set[str],
    excluded_df: pd.DataFrame,
    max_pages: int = 8,
    page_size: int = 2000,
) -> pd.DataFrame:
    where = (
        "PRIMARY_DAM_TYPE='Earth' AND CONDITION_ASSESSMENT='Satisfactory' "
        "AND (OPERATIONAL_STATUS='Normal Operations' OR OPERATIONAL_STATUS IS NULL) "
        "AND DAM_LENGTH BETWEEN 480 AND 4500 "
        "AND DAM_HEIGHT >= 20 AND YEAR_COMPLETED < 2012 "
        f"AND LATITUDE BETWEEN {CONUS_LAT[0]} AND {CONUS_LAT[1]} "
        f"AND LONGITUDE BETWEEN {CONUS_LON[0]} AND {CONUS_LON[1]}"
    )
    rows = []
    for page in range(max_pages):
        offset = page * page_size
        data = _nid_get(
            {
                "f": "json",
                "where": where,
                "outFields": NID_FIELDS,
                "returnGeometry": "false",
                "orderByFields": "NIDID ASC",
                "resultOffset": offset,
                "resultRecordCount": page_size,
            }
        )
        feats = data.get("features", [])
        if not feats:
            break
        rows.extend(f["attributes"] for f in feats)
        if len(feats) < page_size:
            break

    if not rows:
        raise RuntimeError(f"USACE NID control pool query returned 0 features for where={where}")
    df = pd.DataFrame(rows).drop_duplicates("NIDID").copy()
    df["nid"] = df["NIDID"].astype(str).str.strip().str.upper()
    df["dam_name"] = df["NAME"].fillna("").astype(str).str.strip()
    df["state_norm"] = df["STATE"].fillna("").astype(str).str.strip().str.upper()
    df["lat"] = pd.to_numeric(df["LATITUDE"], errors="coerce")
    df["lon"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")
    df["nid_length_m"] = pd.to_numeric(df["DAM_LENGTH"], errors="coerce") * FT_TO_M
    df["nid_height_m"] = pd.to_numeric(df["DAM_HEIGHT"], errors="coerce") * FT_TO_M
    df["insp_freq"] = pd.to_numeric(df["INSPECTION_FREQUENCY"], errors="coerce")
    df["last_insp_dt"] = df["LAST_INSPECTION_DATE"].map(epoch_ms_to_ts)
    df["cond_dt"] = df["CONDITION_ASSESS_DATE"].map(epoch_ms_to_ts)
    df["years_mod_list"] = df["YEARS_MODIFIED"].map(parse_years_modified)

    df = df.dropna(subset=["lat", "lon", "nid_length_m", "last_insp_dt", "cond_dt"]).copy()
    df = df[~df["nid"].isin(all_asdso_nids)].reset_index(drop=True)
    df = filter_non_overlapping(df, excluded_df, MIN_EXCLUSION_KM)
    return df


def classify_control_for_cutoff(
    ctrl_row: Any, cutoff_ts: pd.Timestamp
) -> tuple[str | None, bool, str, str]:
    """Return (verification_tier, far_eligible, far_start, far_end)."""
    req_dt = cutoff_ts + pd.Timedelta(days=90)
    last_dt = ctrl_row.last_insp_dt
    cond_dt = ctrl_row.cond_dt
    if pd.isna(last_dt) or pd.isna(cond_dt) or last_dt < req_dt or cond_dt < req_dt:
        return None, False, "", ""
    cy = cutoff_ts.year
    if any(cy - 2 <= y <= cy + 1 for y in ctrl_row.years_mod_list):
        return None, False, "", ""

    freq = ctrl_row.insp_freq
    if pd.notna(freq) and freq <= 3:
        tier = "tier1_regular_post_satisfactory"
    elif pd.isna(freq) or freq <= 5:
        tier = "tier2_relaxed_freq"
    else:
        return None, False, "", ""

    # Operational 2-year FAR window: 24 monthly steps (step=30d, span=690d) ending before last_insp - 30d
    far_end = min(last_dt - pd.Timedelta(days=30), FAR_END_CAP)
    far_start = far_end - pd.Timedelta(days=23 * 30)
    min_far_start = pd.Timestamp("2018-07-01")
    far_eligible = False
    far_start_s = ""
    far_end_s = ""
    if far_start >= min_far_start:
        # Ensure no modification overlaps [far_start - 1y, far_end]
        no_mod = not any((far_start.year - 1) <= y <= far_end.year for y in ctrl_row.years_mod_list)
        if no_mod:
            far_eligible = True
            far_start_s = far_start.strftime("%Y-%m-%d")
            far_end_s = far_end.strftime("%Y-%m-%d")
    return tier, far_eligible, far_start_s, far_end_s


def _asf_query(params: dict[str, Any], timeout: int = 60) -> list[dict[str, Any]]:
    for attempt in range(3):
        try:
            r = requests.get(ASF_SEARCH_URL, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json().get("features", [])
        except Exception:
            if attempt == 2:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def compute_burst_margins(
    geom_geojson: dict[str, Any], lon: float, lat: float
) -> tuple[bool, float, Any, int]:
    """Return (covers_safe_crop, min_edge_margin_m, burst_utm, epsg)."""
    epsg = utm_epsg_from_lon(lon)
    to_utm = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform
    burst_utm = shapely_transform(to_utm, shape(geom_geojson))
    crop_ll = box(lon - CROP_DLON, lat - CROP_DLAT, lon + CROP_DLON, lat + CROP_DLAT)
    crop_utm = shapely_transform(to_utm, crop_ll)
    covers_safe = bool(burst_utm.buffer(-BURST_CROP_MARGIN_M).covers(crop_utm))
    min_margin = float(burst_utm.boundary.distance(crop_utm)) if burst_utm.contains(crop_utm) else -float(crop_utm.distance(burst_utm))
    return covers_safe, min_margin, burst_utm, epsg


def select_best_burst_past_only(
    features: list[dict[str, Any]],
    lon: float,
    lat: float,
    cutoff_365: str,
) -> dict[str, Any] | None:
    """Strictly past-only burst selection using ONLY dates <= cutoff_365."""
    c365 = pd.Timestamp(cutoff_365)
    start_ts = c365 - pd.Timedelta(days=179)
    by_bid: dict[str, dict[str, Any]] = {}

    for f in features:
        props = f.get("properties", {})
        pol = str(props.get("polarization", ""))
        if "VV" not in pol:
            continue
        date_s = str(props.get("startTime", ""))[:10]
        if not date_s:
            continue
        dt = pd.Timestamp(date_s)
        # Hard causal guard: never consider future scenes even if caller passed them
        if dt > c365 or dt < start_ts:
            continue
        bid = props.get("burst", {}).get("fullBurstID")
        if not bid:
            continue
        orbit_raw = str(props.get("flightDirection", "")).upper()
        orbit = "ASC" if orbit_raw.startswith("ASC") else "DESC"
        entry = by_bid.get(bid)
        if entry is None:
            covers_safe, margin_m, burst_utm, epsg = compute_burst_margins(
                f["geometry"], lon, lat
            )
            if not covers_safe:
                by_bid[bid] = {"rejected": True}
                continue
            entry = {
                "rejected": False,
                "bid": bid,
                "orbit": orbit,
                "epsg": epsg,
                "margin_m": margin_m,
                "burst_utm": burst_utm,
                "dates": set(),
                "files": {},
            }
            by_bid[bid] = entry
        if entry.get("rejected"):
            continue
        entry["dates"].add(date_s)
        entry["files"][date_s] = str(props.get("fileID", ""))

    valid_entries = []
    for entry in by_bid.values():
        if entry.get("rejected"):
            continue
        ds = sorted(entry["dates"])
        if len(ds) < 6:
            continue
        span_days = (pd.Timestamp(ds[-1]) - pd.Timestamp(ds[0])).days
        gap_days = (c365 - pd.Timestamp(ds[-1])).days
        if span_days < 60 or gap_days > 36:
            continue
        entry["n_dates_365"] = len(ds)
        entry["span_days"] = span_days
        entry["gap_days"] = gap_days
        valid_entries.append(entry)

    if not valid_entries:
        return None

    # Rank strictly by past-only criteria: (n_dates_365, min_edge_margin_m, orbit == "ASC", bid)
    valid_entries.sort(
        key=lambda e: (e["n_dates_365"], round(e["margin_m"], 1), e["orbit"] == "ASC", e["bid"]),
        reverse=True,
    )
    return valid_entries[0]


def select_interior_ref_candidates(
    lon: float, lat: float, epsg: int, burst_utm: Any
) -> list[dict[str, float]]:
    """Generate 16 interior reference candidates at 800/1100 m strictly inside burst - 1000 m."""
    to_utm = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform
    to_ll = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True).transform
    ux, uy = to_utm(lon, lat)
    safe_poly = burst_utm.buffer(-REF_EDGE_MARGIN_M)
    cands = []
    for radius in (800.0, 1100.0):
        for az_deg in range(0, 360, 45):
            rad = math.radians(az_deg)
            cx = ux + radius * math.sin(rad)
            cy = uy + radius * math.cos(rad)
            circle = Point(cx, cy).buffer(REF_RADIUS_M)
            if safe_poly.covers(circle):
                margin_m = float(burst_utm.boundary.distance(Point(cx, cy))) - REF_RADIUS_M
                rlon, rlat = to_ll(cx, cy)
                cands.append(
                    {
                        "x": round(float(cx), 2),
                        "y": round(float(cy), 2),
                        "lon": round(float(rlon), 6),
                        "lat": round(float(rlat), 6),
                        "dist_m": radius,
                        "az_deg": float(az_deg),
                        "ref_edge_margin_m": round(margin_m, 1),
                    }
                )
    return cands


def query_asf_past_only(
    lon: float,
    lat: float,
    cutoff_365: str,
    cutoff_30: str,
    far_window: tuple[str, str] | None = None,
) -> dict[str, Any] | None:
    """Two-step strictly causal ASF query: lock bid on <= cutoff_365, then fetch locked bid."""
    c365 = pd.Timestamp(cutoff_365)
    start_365 = (c365 - pd.Timedelta(days=179)).strftime("%Y-%m-%d")
    feats = _asf_query(
        {
            "processingLevel": "BURST",
            "platform": "Sentinel-1",
            "intersectsWith": f"POINT({lon} {lat})",
            "start": start_365,
            "end": f"{cutoff_365}T23:59:59Z",
            "output": "geojson",
            "maxResults": 250,
        }
    )
    if not feats:
        return None
    best = select_best_burst_past_only(feats, lon, lat, cutoff_365)
    if best is None:
        return None
    ref_cands = select_interior_ref_candidates(lon, lat, best["epsg"], best["burst_utm"])
    if not ref_cands:
        return None

    bid = best["bid"]
    # Step 2: locked bid ONLY up to cutoff_30 (never switches bid!)
    feats_ext = _asf_query(
        {
            "processingLevel": "BURST",
            "platform": "Sentinel-1",
            "fullBurstID": bid,
            "start": start_365,
            "end": f"{cutoff_30}T23:59:59Z",
            "output": "geojson",
            "maxResults": 500,
        }
    )
    files: dict[str, str] = dict(best["files"])
    for f in feats_ext:
        p = f.get("properties", {})
        if "VV" not in str(p.get("polarization", "")):
            continue
        ds = str(p.get("startTime", ""))[:10]
        fid = str(p.get("fileID", ""))
        if ds and fid and start_365 <= ds <= cutoff_30:
            files.setdefault(ds, fid)

    # Check cutoff_30 has at least 4 dates in trailing 180d
    c30 = pd.Timestamp(cutoff_30)
    d30_start = (c30 - pd.Timedelta(days=179)).strftime("%Y-%m-%d")
    n_dates_30 = sum(1 for d in files if d30_start <= d <= cutoff_30)
    if n_dates_30 < 4:
        return None

    far_files: dict[str, str] = {}
    if far_window and far_window[0] and far_window[1]:
        fs_start = (pd.Timestamp(far_window[0]) - pd.Timedelta(days=179)).strftime("%Y-%m-%d")
        fs_end = far_window[1]
        feats_far = _asf_query(
            {
                "processingLevel": "BURST",
                "platform": "Sentinel-1",
                "fullBurstID": bid,
                "start": fs_start,
                "end": f"{fs_end}T23:59:59Z",
                "output": "geojson",
                "maxResults": 500,
            }
        )
        for f in feats_far:
            p = f.get("properties", {})
            if "VV" not in str(p.get("polarization", "")):
                continue
            ds = str(p.get("startTime", ""))[:10]
            fid = str(p.get("fileID", ""))
            if ds and fid and fs_start <= ds <= fs_end:
                far_files.setdefault(ds, fid)

    return {
        "bid": bid,
        "orbit": best["orbit"],
        "epsg": int(best["epsg"]),
        "burst_margin_m": round(float(best["margin_m"]), 1),
        "n_dates_365": int(best["n_dates_365"]),
        "n_dates_30": int(n_dates_30),
        "files": dict(sorted(files.items())),
        "far_files": dict(sorted(far_files.items())),
        "ref_candidates": ref_cands,
    }


def make_cutoffs(incident_date: str) -> tuple[str, str, str]:
    t = pd.Timestamp(incident_date)
    return (
        (t - pd.Timedelta(days=365)).strftime("%Y-%m-%d"),
        (t - pd.Timedelta(days=180)).strftime("%Y-%m-%d"),
        (t - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
    )


def build_blind_outputs(
    selected_df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle with fixed seed and split strictly into blind_candidates and sealed blind_key."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(selected_df))
    shuffled = selected_df.iloc[order].reset_index(drop=True)
    shuffled["blind_id"] = [f"S7_{i + 1:04d}" for i in range(len(shuffled))]

    blind_cols = [
        "blind_id",
        "lat",
        "lon",
        "epsg",
        "cutoff_365",
        "cutoff_180",
        "cutoff_30",
        "bid",
        "orbit",
        "burst_margin_m",
        "n_dates_365",
        "n_dates_30",
        "ref_candidates_json",
        "far_start",
        "far_end",
    ]
    key_cols = [
        "blind_id",
        "nid",
        "case",
        "stratum",
        "dam_name",
        "incident_date",
        "incident_type",
        "incident_mech_1",
        "nid_length_m",
        "control_verification_tier",
        "far_eligible",
        "state",
    ]
    blind_df = shuffled[blind_cols].copy()
    overlap = FORBIDDEN_BLIND_COLUMNS.intersection({c.lower() for c in blind_df.columns})
    if overlap:
        raise ValueError(f"Forbidden label columns leaked into blind table: {overlap}")
    key_df = shuffled[key_cols].copy()
    return blind_df, key_df


def _process_case_asf(row_dict: dict[str, Any]) -> dict[str, Any] | None:
    c365, c180, c30 = make_cutoffs(row_dict["date"])
    res = query_asf_past_only(float(row_dict["lon"]), float(row_dict["lat"]), c365, c30)
    if res is None:
        return None
    out = dict(row_dict)
    out.update(
        {
            "cutoff_365": c365,
            "cutoff_180": c180,
            "cutoff_30": c30,
            "far_start": "",
            "far_end": "",
            "far_eligible": False,
            "control_verification_tier": "",
            "case": 1,
            "incident_date": row_dict["date"],
            "incident_type": row_dict["incident_type_clean"],
            "incident_mech_1": row_dict["mech1"],
            "state": row_dict["state_norm"],
            **{k: v for k, v in res.items() if k not in ("files", "far_files", "ref_candidates")},
            "files": res["files"],
            "far_files": res["far_files"],
            "ref_candidates_json": json.dumps(res["ref_candidates"], separators=(",", ":")),
        }
    )
    return out


def _shortlist_controls_for_cases(
    cases_kept: list[dict[str, Any]],
    ctrl_pool: pd.DataFrame,
    per_case: int = 5,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Broadly shortlist candidate controls per case and verify past-only ASF burst margin."""
    used_nids: set[str] = set()
    kept_coords: list[tuple[float, float]] = [
        (float(c["lat"]), float(c["lon"])) for c in cases_kept
    ]
    all_selected: list[dict[str, Any]] = []

    def _try_ctrl(task: tuple[Any, dict[str, Any]]) -> dict[str, Any] | None:
        cr, case = task
        tier, far_ok, far_s, far_e = classify_control_for_cutoff(cr, pd.Timestamp(case["incident_date"]))
        if tier is None:
            return None
        c365, c180, c30 = case["cutoff_365"], case["cutoff_180"], case["cutoff_30"]
        fw = (far_s, far_e) if far_ok else None
        res = query_asf_past_only(float(cr.lon), float(cr.lat), c365, c30, far_window=fw)
        if res is None:
            return None
        if res["orbit"] != case["orbit"]:
            return None
        return {
            "nid": cr.nid,
            "dam_name": cr.dam_name,
            "state": cr.state_norm,
            "lat": float(cr.lat),
            "lon": float(cr.lon),
            "nid_length_m": float(cr.nid_length_m),
            "case": 0,
            "stratum": "control",
            "incident_date": case["incident_date"],
            "incident_type": "control",
            "incident_mech_1": "",
            "control_verification_tier": tier,
            "far_eligible": bool(far_ok and len(res["far_files"]) >= 36),
            "far_start": far_s if (far_ok and len(res["far_files"]) >= 36) else "",
            "far_end": far_e if (far_ok and len(res["far_files"]) >= 36) else "",
            "cutoff_365": c365,
            "cutoff_180": c180,
            "cutoff_30": c30,
            **{k: v for k, v in res.items() if k not in ("files", "far_files", "ref_candidates")},
            "files": res["files"],
            "far_files": res["far_files"] if (far_ok and len(res["far_files"]) >= 36) else {},
            "ref_candidates_json": json.dumps(res["ref_candidates"], separators=(",", ":")),
        }

    # Build a shuffled deterministic pool array
    pool_records = list(ctrl_pool.sort_values("nid").itertuples(index=False))

    # Process each case with a modest candidate wave
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for case in cases_kept:
            clen = case.get("nid_length_m")
            c_state = case["state"]
            c_ts = pd.Timestamp(case["incident_date"])
            # Score candidates cheaply without network
            ranked = []
            for cr in pool_records:
                if cr.nid in used_nids:
                    continue
                tier, far_ok, _, _ = classify_control_for_cutoff(cr, c_ts)
                if tier is None:
                    continue
                if pd.notna(clen) and float(clen) > 0:
                    rel_len = abs(cr.nid_length_m - float(clen)) / float(clen)
                    if rel_len > 0.35:
                        continue
                else:
                    rel_len = 0.25 if 150.0 <= cr.nid_length_m <= 600.0 else 0.50
                same_state = 0 if cr.state_norm == c_state else 1
                t_pen = 0 if tier == "tier1_regular_post_satisfactory" else 1
                f_pen = 0 if far_ok else 1
                score = (t_pen, same_state, f_pen, round(rel_len, 3), cr.nid)
                ranked.append((score, cr))
            ranked.sort(key=lambda x: x[0])

            got = 0
            # Test in waves so we hit per_case with minimal ASF calls
            idx = 0
            while got < per_case and idx < min(len(ranked), 40):
                wave = []
                while len(wave) < 10 and idx < min(len(ranked), 40):
                    cr = ranked[idx][1]
                    idx += 1
                    if cr.nid in used_nids:
                        continue
                    if any(
                        haversine_km(float(cr.lat), float(cr.lon), kl, ko) <= MIN_EXCLUSION_KM
                        for kl, ko in kept_coords
                    ):
                        continue
                    wave.append((cr, case))
                if not wave:
                    break
                for res in exe.map(_try_ctrl, wave):
                    if res is None or got >= per_case:
                        continue
                    if res["nid"] in used_nids:
                        continue
                    if any(
                        haversine_km(res["lat"], res["lon"], kl, ko) <= MIN_EXCLUSION_KM
                        for kl, ko in kept_coords
                    ):
                        continue
                    used_nids.add(res["nid"])
                    kept_coords.append((res["lat"], res["lon"]))
                    all_selected.append(res)
                    got += 1
            print(
                f"  case {case['nid']} ({case['stratum']}, {case['orbit']}): "
                f"+{got}/{per_case} controls (total={len(all_selected)})",
                flush=True,
            )
    return all_selected


def run_cohort_builder(
    stage6_dir: Path,
    out_dir: Path,
    max_geotech: int = 60,
    max_hydro: int = 18,
    controls_per_case: int = 5,
    max_workers: int = 6,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    asf_dir = out_dir / "asf_catalog"
    raw_dir.mkdir(parents=True, exist_ok=True)
    asf_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exclusion anchors
    excluded_df = build_excluded_table(stage6_dir / "registry.csv")
    (out_dir / "excluded_sites.json").write_text(
        json.dumps(excluded_df.to_dict(orient="records"), indent=2) + "\n"
    )
    print(f"Loaded {len(excluded_df)} excluded anchor sites.")

    # 2. ASDSO cases
    raw_asdso, asdso_meta = load_asdso_cases(
        raw_dir / "asdso_snapshot.json", stage6_dir / "inc.json"
    )
    cases_screened, screening_log, all_asdso_nids = screen_asdso_dataframe(
        raw_asdso, excluded_df, min_date="2017-01-01"
    )
    screening_log.to_csv(out_dir / "asdso_screening_log.csv", index=False)
    print(
        f"ASDSO source={asdso_meta['source']} total={asdso_meta['records']} | "
        f"screened cases={len(cases_screened)} "
        f"(geotech={(cases_screened['stratum']=='geotech').sum()}, "
        f"hydro={(cases_screened['stratum']=='hydro_overtop').sum()})"
    )

    # 3. Enrich cases with NID length/height
    cases_nid = enrich_cases_with_nid(cases_screened)
    print(f"Cases after NID length >= 135m / null filter: {len(cases_nid)}")

    # Prioritize failures first, then most recent, checking past-only ASF bursts
    geo_df = cases_nid[cases_nid["stratum"] == "geotech"].sort_values(
        ["is_failure", "date", "nid"], ascending=[False, False, True]
    )
    hyd_df = cases_nid[cases_nid["stratum"] == "hydro_overtop"].sort_values(
        ["date", "nid"], ascending=[False, True]
    )

    print("Checking past-only ASF burst margins for candidate cases...", flush=True)
    kept_geo: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for res in exe.map(_process_case_asf, geo_df.to_dict(orient="records")):
            if res is not None:
                kept_geo.append(res)
                if len(kept_geo) >= max_geotech:
                    break
    kept_hyd: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        for res in exe.map(_process_case_asf, hyd_df.to_dict(orient="records")):
            if res is not None:
                kept_hyd.append(res)
                if len(kept_hyd) >= max_hydro:
                    break
    kept_cases = kept_geo + kept_hyd
    print(
        f"Cases passing past-only ASF (margin>=1500m, interior ref): "
        f"geotech={len(kept_geo)}, hydro_overtop={len(kept_hyd)}, total={len(kept_cases)}",
        flush=True,
    )

    # 4. Paginated USACE NID control pool
    print("Fetching paginated USACE NID control pool...", flush=True)
    ctrl_pool = fetch_nid_control_pool(all_asdso_nids, excluded_df)
    ctrl_pool.to_csv(raw_dir / "nid_control_pool.csv", index=False)
    print(f"NID control pool after ASDSO + 5km exclusion: {len(ctrl_pool)}", flush=True)

    # 5. Shortlist verified controls per case with past-only ASF
    kept_ctrls = _shortlist_controls_for_cases(
        kept_cases, ctrl_pool, per_case=controls_per_case, max_workers=max_workers
    )
    print(f"Verified controls passing past-only ASF: {len(kept_ctrls)}", flush=True)

    # 6. Combine, assert zero overlap, save sealed key & blind candidates
    all_rows = kept_cases + kept_ctrls
    full_df = pd.DataFrame(all_rows)
    # Persist non-tabular ASF file dicts keyed by blind_id after shuffling
    blind_df, key_df = build_blind_outputs(full_df, seed=42)
    nid_to_row = {r["nid"]: r for r in all_rows}
    for br, kr in zip(blind_df.itertuples(index=False), key_df.itertuples(index=False)):
        src = nid_to_row[kr.nid]
        (asf_dir / f"{br.blind_id}.json").write_text(
            json.dumps(
                {
                    "blind_id": br.blind_id,
                    "bid": src["bid"],
                    "orbit": src["orbit"],
                    "epsg": int(src["epsg"]),
                    "cutoff_365": src["cutoff_365"],
                    "cutoff_180": src["cutoff_180"],
                    "cutoff_30": src["cutoff_30"],
                    "files": src["files"],
                    "far_files": src["far_files"],
                    "far_start": src["far_start"],
                    "far_end": src["far_end"],
                },
                separators=(",", ":"),
            )
        )

    audit_df = assert_no_overlap(full_df[["nid", "lat", "lon"]], excluded_df, MIN_EXCLUSION_KM)
    audit_df.to_csv(out_dir / "exclusion_audit.csv", index=False)
    # Verify mutual distances inside Stage 7 > 5 km
    coords = full_df[["lat", "lon"]].to_numpy(dtype=float)
    dmat = haversine_matrix_km(coords[:, 0], coords[:, 1], coords[:, 0], coords[:, 1])
    np.fill_diagonal(dmat, np.inf)
    min_pair_km = float(np.min(dmat)) if len(dmat) > 1 else float("inf")
    if min_pair_km <= MIN_EXCLUSION_KM:
        raise ValueError(f"Pairwise separation violation inside Stage 7: {min_pair_km:.3f} km")

    # Save tables
    blind_df.to_csv(out_dir / "blind_candidates.csv", index=False)
    key_df.to_csv(out_dir / "blind_key.csv", index=False)
    drop_big = [c for c in ("files", "far_files") if c in full_df.columns]
    full_df.drop(columns=drop_big).to_csv(out_dir / "candidates_pre_geometry.csv", index=False)

    summary = {
        "asdso_meta": asdso_meta,
        "excluded_anchors": int(len(excluded_df)),
        "min_excl_km": float(audit_df["min_haversine_km"].min()) if not audit_df.empty else None,
        "nid_collisions": int(audit_df["nid_match"].sum()) if not audit_df.empty else 0,
        "min_internal_pair_km": round(min_pair_km, 4),
        "n_blind_candidates": int(len(blind_df)),
        "n_geotech_cases": int((key_df["stratum"] == "geotech").sum()),
        "n_geotech_failures": int(
            ((key_df["stratum"] == "geotech") & (key_df["incident_type"] == "failure")).sum()
        ),
        "n_hydro_cases": int((key_df["stratum"] == "hydro_overtop").sum()),
        "n_controls": int((key_df["stratum"] == "control").sum()),
        "n_controls_tier1": int(
            (key_df["control_verification_tier"] == "tier1_regular_post_satisfactory").sum()
        ),
        "n_controls_far_eligible": int(key_df["far_eligible"].sum()),
        "orbit_counts": blind_df["orbit"].value_counts().to_dict(),
    }
    (out_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage6-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-geotech", type=int, default=60)
    ap.add_argument("--max-hydro", type=int, default=18)
    ap.add_argument("--controls-per-case", type=int, default=5)
    ap.add_argument("--max-workers", type=int, default=6)
    args = ap.parse_args()
    run_cohort_builder(
        stage6_dir=args.stage6_dir,
        out_dir=args.out_dir,
        max_geotech=args.max_geotech,
        max_hydro=args.max_hydro,
        controls_per_case=args.controls_per_case,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
