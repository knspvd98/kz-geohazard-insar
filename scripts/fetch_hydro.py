#!/usr/bin/env python3
"""Step 2: Fetch Channel 1 — Open-Meteo ERA5-Land + GloFAS Flood API for all 49 dams.

Strictly causal: obs_date <= event_date - lead for lead in {1, 7, 30}.
Baseline: [event_date - 1095d, event_date - 31d].
"""
from __future__ import annotations

import os

import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
OUT = WORK_ROOT / "stage12_multiphysics_pilot"
CACHE_DIR = OUT / "cache_hydro"
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
GLOFAS_URL = "https://flood-api.open-meteo.com/v1/flood"

_local = threading.local()
_rate_lock = threading.Lock()
_last_req = [0.0]


def get_session() -> requests.Session:
    if not hasattr(_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "stage12-multiphysics-pilot/1.0 (research)"})
        _local.session = s
    return _local.session


def polite_get(url: str, params: dict, timeout: int = 45, max_retries: int = 6):
    sess = get_session()
    last_err = None
    for attempt in range(max_retries):
        with _rate_lock:
            dt = time.monotonic() - _last_req[0]
            if dt < 0.35:
                time.sleep(0.35 - dt)
            _last_req[0] = time.monotonic()
        try:
            r = sess.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json(), 200, None
            if r.status_code == 429:
                wait = min(30.0, (2.0 ** attempt) * 2.0 + random.uniform(0.5, 2.0))
                time.sleep(wait)
                last_err = f"HTTP 429 (attempt {attempt+1})"
                continue
            if r.status_code >= 500:
                wait = min(20.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.0))
                time.sleep(wait)
                last_err = f"HTTP {r.status_code} (attempt {attempt+1})"
                continue
            return None, r.status_code, r.text[:200]
        except Exception as e:
            wait = min(15.0, (2.0 ** attempt) * 1.0 + random.uniform(0.2, 1.0))
            time.sleep(wait)
            last_err = str(e)[:200]
    return None, 429 if (last_err and "429" in last_err) else -1, last_err


def aggregate_hourly_soil(hourly: dict) -> pd.DataFrame:
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()
    df = pd.DataFrame({
        "date": [t[:10] for t in times],
        "sm_0_7": pd.to_numeric(hourly.get("soil_moisture_0_to_7cm", []), errors="coerce"),
        "sm_28_100": pd.to_numeric(hourly.get("soil_moisture_28_to_100cm", []), errors="coerce"),
        "sm_100_255": pd.to_numeric(hourly.get("soil_moisture_100_to_255cm", []), errors="coerce"),
    })
    agg = df.groupby("date", as_index=False).agg(
        sm_0_7_mean=("sm_0_7", "mean"),
        sm_0_7_max=("sm_0_7", "max"),
        sm_28_100_mean=("sm_28_100", "mean"),
        sm_28_100_max=("sm_28_100", "max"),
        sm_100_255_mean=("sm_100_255", "mean"),
        sm_100_255_max=("sm_100_255", "max"),
    )
    return agg


def fetch_one_site(site_rec: dict) -> dict:
    site = site_rec["site"]
    cache_path = CACHE_DIR / f"{site}.json"
    ev_date = date.fromisoformat(site_rec["incident_date"])
    start_str = (ev_date - timedelta(days=1100)).isoformat()
    end_str = (ev_date - timedelta(days=1)).isoformat()

    if cache_path.exists():
        with open(cache_path) as f:
            cached = json.load(f)
        # Re-check strict causality
        if cached.get("era5_daily_dates"):
            assert max(cached["era5_daily_dates"]) < site_rec["incident_date"], f"Leak in {site} ERA5"
        if cached.get("glofas_dates"):
            assert max(cached["glofas_dates"]) < site_rec["incident_date"], f"Leak in {site} GloFAS"
        if cached.get("era5_ok") and cached.get("glofas_ok"):
            return cached

    lat, lon = site_rec["lat"], site_rec["lon"]
    era5_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_str,
        "end_date": end_str,
        "daily": "precipitation_sum,rain_sum,snowfall_sum,temperature_2m_mean",
        "hourly": "soil_moisture_0_to_7cm,soil_moisture_28_to_100cm,soil_moisture_100_to_255cm",
        "timezone": "UTC",
    }
    era5_json, era5_code, era5_err = polite_get(ERA5_URL, era5_params, timeout=60)

    glofas_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_str,
        "end_date": end_str,
        "daily": "river_discharge",
    }
    glofas_json, glofas_code, glofas_err = polite_get(GLOFAS_URL, glofas_params, timeout=45)

    out = {
        "site": site,
        "incident_date": site_rec["incident_date"],
        "lat": lat,
        "lon": lon,
        "start_date": start_str,
        "end_date": end_str,
        "era5_ok": era5_json is not None,
        "era5_code": era5_code,
        "era5_err": era5_err,
        "glofas_ok": glofas_json is not None,
        "glofas_code": glofas_code,
        "glofas_err": glofas_err,
    }

    if era5_json and "daily" in era5_json:
        d = era5_json["daily"]
        dates = d.get("time", [])
        # Strictly enforce obs_date < event_date
        keep_idx = [i for i, dt in enumerate(dates) if dt < site_rec["incident_date"]]
        assert all(dates[i] < site_rec["incident_date"] for i in keep_idx)
        out["era5_daily_dates"] = [dates[i] for i in keep_idx]
        for col in ["precipitation_sum", "rain_sum", "snowfall_sum", "temperature_2m_mean"]:
            arr = d.get(col, [])
            out[col] = [arr[i] if i < len(arr) else None for i in keep_idx]
        if "hourly" in era5_json:
            sm_df = aggregate_hourly_soil(era5_json["hourly"])
            if not sm_df.empty:
                sm_df = sm_df[sm_df["date"] < site_rec["incident_date"]].sort_values("date")
                out["soil_dates"] = sm_df["date"].tolist()
                for col in ["sm_0_7_mean", "sm_0_7_max", "sm_28_100_mean", "sm_28_100_max", "sm_100_255_mean", "sm_100_255_max"]:
                    out[col] = [None if pd.isna(v) else round(float(v), 5) for v in sm_df[col].tolist()]

    if glofas_json and "daily" in glofas_json:
        gd = glofas_json["daily"]
        gdates = gd.get("time", [])
        keep_g = [i for i, dt in enumerate(gdates) if dt < site_rec["incident_date"]]
        assert all(gdates[i] < site_rec["incident_date"] for i in keep_g)
        out["glofas_dates"] = [gdates[i] for i in keep_g]
        garr = gd.get("river_discharge", [])
        out["river_discharge"] = [garr[i] if i < len(garr) else None for i in keep_g]

    if out["era5_ok"] or out["glofas_ok"]:
        with open(cache_path, "w") as f:
            json.dump(out, f)
    return out


def pct_and_z(val: float, base_arr: np.ndarray) -> tuple[float, float]:
    b = base_arr[np.isfinite(base_arr)]
    if len(b) < 20 or not np.isfinite(val):
        return np.nan, np.nan
    pct = 100.0 * float(np.mean(b <= val))
    mu = float(np.mean(b))
    sd = float(np.std(b, ddof=1))
    if sd < 1e-9:
        z = 0.0
    else:
        z = (float(val) - mu) / sd
    return round(pct, 3), round(z, 4)


def compute_features(cached: dict) -> list[dict]:
    site = cached["site"]
    ev_str = cached["incident_date"]
    ev_date = date.fromisoformat(ev_str)
    b_start = (ev_date - timedelta(days=1095)).isoformat()
    b_end = (ev_date - timedelta(days=31)).isoformat()

    era_df = pd.DataFrame()
    if cached.get("era5_daily_dates"):
        era_df = pd.DataFrame({
            "date": cached["era5_daily_dates"],
            "precip": pd.to_numeric(cached["precipitation_sum"], errors="coerce"),
            "rain": pd.to_numeric(cached["rain_sum"], errors="coerce"),
            "snow": pd.to_numeric(cached["snowfall_sum"], errors="coerce"),
            "tmean": pd.to_numeric(cached["temperature_2m_mean"], errors="coerce"),
        }).sort_values("date").reset_index(drop=True)
        # Strictly causal check
        assert (era_df["date"] < ev_str).all()
        era_df["precip_7d"] = era_df["precip"].rolling(7, min_periods=5).sum()
        era_df["precip_30d"] = era_df["precip"].rolling(30, min_periods=20).sum()
        # Snow+rain liquid proxy: rain_sum + positive-temp snowfall (1 cm snow ~ 1 mm SWE approx)
        era_df["snow_pos"] = np.where(era_df["tmean"] > 0.0, era_df["snow"].fillna(0.0), 0.0)
        era_df["snow_rain_1d"] = era_df["rain"].fillna(0.0) + era_df["snow_pos"]
        era_df["snow_rain_7d"] = era_df["snow_rain_1d"].rolling(7, min_periods=5).sum()

    sm_df = pd.DataFrame()
    if cached.get("soil_dates"):
        sm_df = pd.DataFrame({
            "date": cached["soil_dates"],
            "sm_surf_max": pd.to_numeric(cached["sm_0_7_max"], errors="coerce"),
            "sm_deep_max": pd.to_numeric(cached["sm_28_100_max"], errors="coerce"),
            "sm_vdeep_max": pd.to_numeric(cached["sm_100_255_max"], errors="coerce"),
        }).sort_values("date").reset_index(drop=True)
        assert (sm_df["date"] < ev_str).all()
        sm_df["sm_surf_7d_max"] = sm_df["sm_surf_max"].rolling(7, min_periods=5).max()
        sm_df["sm_deep_7d_max"] = sm_df["sm_deep_max"].rolling(7, min_periods=5).max()

    g_df = pd.DataFrame()
    if cached.get("glofas_dates"):
        g_df = pd.DataFrame({
            "date": cached["glofas_dates"],
            "q": pd.to_numeric(cached["river_discharge"], errors="coerce"),
        }).sort_values("date").reset_index(drop=True)
        assert (g_df["date"] < ev_str).all()
        g_df["q_7d_max"] = g_df["q"].rolling(7, min_periods=5).max()

    rows = []
    for lead in (1, 7, 30):
        t_cut = (ev_date - timedelta(days=lead)).isoformat()
        rec = {
            "site": site,
            "lead_days": lead,
            "cutoff_date": t_cut,
            "era5_ok": bool(cached.get("era5_ok")),
            "glofas_ok": bool(cached.get("glofas_ok")),
        }

        if not era_df.empty:
            base = era_df[(era_df["date"] >= b_start) & (era_df["date"] <= b_end)]
            win = era_df[era_df["date"] <= t_cut]
            if not win.empty:
                last = win.iloc[-1]
                assert str(last["date"]) <= t_cut
                r7 = float(last["precip_7d"]) if pd.notna(last["precip_7d"]) else np.nan
                r30 = float(last["precip_30d"]) if pd.notna(last["precip_30d"]) else np.nan
                sr7 = float(last["snow_rain_7d"]) if pd.notna(last["snow_rain_7d"]) else np.nan
                p7, z7 = pct_and_z(r7, base["precip_7d"].to_numpy(dtype=float))
                p30, z30 = pct_and_z(r30, base["precip_30d"].to_numpy(dtype=float))
                rec.update({
                    "rain_7d_mm": round(r7, 2) if np.isfinite(r7) else np.nan,
                    "rain_7d_pct": p7,
                    "rain_7d_z": z7,
                    "rain_30d_mm": round(r30, 2) if np.isfinite(r30) else np.nan,
                    "rain_30d_pct": p30,
                    "rain_30d_z": z30,
                    "snow_rain_7d_mm": round(sr7, 2) if np.isfinite(sr7) else np.nan,
                })

        if not sm_df.empty:
            base = sm_df[(sm_df["date"] >= b_start) & (sm_df["date"] <= b_end)]
            win = sm_df[sm_df["date"] <= t_cut]
            if not win.empty:
                last = win.iloc[-1]
                assert str(last["date"]) <= t_cut
                ss = float(last["sm_surf_7d_max"]) if pd.notna(last["sm_surf_7d_max"]) else np.nan
                sd = float(last["sm_deep_7d_max"]) if pd.notna(last["sm_deep_7d_max"]) else np.nan
                ps, zs = pct_and_z(ss, base["sm_surf_7d_max"].to_numpy(dtype=float))
                pd_, zd = pct_and_z(sd, base["sm_deep_7d_max"].to_numpy(dtype=float))
                rec.update({
                    "soil_surf_7d_max": round(ss, 4) if np.isfinite(ss) else np.nan,
                    "soil_surf_pct": ps,
                    "soil_surf_z": zs,
                    "soil_deep_7d_max": round(sd, 4) if np.isfinite(sd) else np.nan,
                    "soil_deep_pct": pd_,
                    "soil_deep_z": zd,
                })

        if not g_df.empty:
            base = g_df[(g_df["date"] >= b_start) & (g_df["date"] <= b_end)]
            win = g_df[g_df["date"] <= t_cut]
            if not win.empty:
                last = win.iloc[-1]
                assert str(last["date"]) <= t_cut
                q7 = float(last["q_7d_max"]) if pd.notna(last["q_7d_max"]) else np.nan
                bq = base["q_7d_max"].to_numpy(dtype=float)
                bq_f = bq[np.isfinite(bq)]
                pq, zq = pct_and_z(q7, bq)
                med = float(np.median(bq_f)) if len(bq_f) >= 20 else np.nan
                q_ratio = (q7 / med) if (np.isfinite(q7) and np.isfinite(med) and med > 1e-6) else np.nan
                rec.update({
                    "glofas_q7d_max": round(q7, 3) if np.isfinite(q7) else np.nan,
                    "glofas_q7d_pct": pq,
                    "glofas_q7d_z": zq,
                    "glofas_q_ratio": round(q_ratio, 3) if np.isfinite(q_ratio) else np.nan,
                })

        z_max_parts = [rec.get(k) for k in ("rain_7d_z", "rain_30d_z", "soil_deep_z", "glofas_q7d_z")]
        z_max_parts = [float(x) for x in z_max_parts if x is not None and np.isfinite(x)]
        z_mean_parts = [rec.get(k) for k in ("rain_7d_z", "soil_deep_z", "glofas_q7d_z")]
        z_mean_parts = [float(x) for x in z_mean_parts if x is not None and np.isfinite(x)]
        rec["hydro_z_max"] = round(float(np.max(z_max_parts)), 4) if z_max_parts else np.nan
        rec["hydro_z_mean"] = round(float(np.mean(z_mean_parts)), 4) if z_mean_parts else np.nan
        rows.append(rec)
    return rows


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pilot_cohort.json") as f:
        cohort = json.load(f)["sites"]

    results = []
    era5_ok = glofas_ok = err_429 = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_one_site, s): s["site"] for s in cohort}
        for i, fut in enumerate(as_completed(futs), 1):
            site = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                if res["era5_ok"]:
                    era5_ok += 1
                if res["glofas_ok"]:
                    glofas_ok += 1
                if res["era5_code"] == 429 or res["glofas_code"] == 429:
                    err_429 += 1
                if i % 10 == 0 or i == len(cohort):
                    print(f"[{i}/{len(cohort)}] {site}: era5={res['era5_code']} glofas={res['glofas_code']} ({time.monotonic()-t0:.1f}s)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(cohort)}] {site} ERROR: {e}", flush=True)

    all_rows = []
    for res in sorted(results, key=lambda x: x["site"]):
        all_rows.extend(compute_features(res))

    df = pd.DataFrame(all_rows)
    out_csv = OUT / "features_hydro.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nDONE hydro: era5_ok={era5_ok}/{len(cohort)}, glofas_ok={glofas_ok}/{len(cohort)}, 429_sites={err_429}/{len(cohort)}, rows={len(df)} -> {out_csv}")
    if err_429 > 0.20 * len(cohort):
        print("WARNING: STOP TRIGGER — Open-Meteo 429 blocked >20% of sites!")


if __name__ == "__main__":
    main()
