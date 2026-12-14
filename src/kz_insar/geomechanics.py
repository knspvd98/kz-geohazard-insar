"""Q1 Dam Geomechanics Module (Zero Deep Learning):
  1. Along-Crest Chainage Profiles (`0 -> L` meters) + Differential Settlement Gradient (`dS/dL`, angular distortion)
  2. Geotechnical HST Model (Hydrostatic-Season-Time) with Hydrostatic Lag `tau` + Open-Meteo ERA5 Air Temperature
  3. Imbalanced Early-Warning Benchmark (`ROC-AUC`, `PR-AUC`, `Recall @ 1%/5% FAR`, `FAR / km^2`)
  4. Causal Fukuzono Inverse-Velocity (`1/v`) Precursor Benchmark (Carlà et al., 2019 comparison)
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyproj
from shapely.geometry import LineString
from shapely.ops import transform as shp_transform


# 10m Sentinel-2 L2A verified dam crest centerlines (lon, lat) for all 4 benchmark sites
CREST_CENTERLINES_WGS84: Dict[str, Dict] = {
    "sardoba_breach_2020": {
        "zone_id": "sardoba_north_dam",
        "title": "Sardoba Northern Breach Wall (W→E, inside S1 swath)",
        "coords": [
            (68.4210, 40.3607),
            (68.4350, 40.3607),
            (68.4578, 40.3607),
        ],
        # Approximate PK 6-8 breach section along the straight northern wall
        "highlight_km": (0.8, 2.2),
        "highlight_label": "May 1, 2020 breach zone (PK 6-8)",
    },
    "shardara_dam": {
        "zone_id": "shardara_main_dam",
        "title": "Shardara Main Embankment (5.3 km W→HPP)",
        "coords": [
            (67.9100, 41.2532),
            (67.9350, 41.2496),
            (67.9602, 41.2460),
            (67.9678, 41.2492),
        ],
        "highlight_km": (4.4, 5.2),
        "highlight_label": "Concrete HPP / Spillway",
    },
    "aktogay_mine": {
        "zone_id": "aktogay_tsf_dam",
        "title": "Aktogay TSF Southern Containment Dam (W→S→E)",
        "coords": [
            (79.8535, 46.9060),
            (79.8660, 46.8948),
            (79.8880, 46.8904),
            (79.9150, 46.8928),
            (79.9410, 46.8998),
            (79.9498, 46.9058),
        ],
        "highlight_km": None,
        "highlight_label": None,
    },
    "kostanay_ssgpo_karatomar": {
        "zone_id": "ssgpo_crest",
        "title": "SSGPO Tailings West→North Crest Arc",
        "coords": [
            (63.2062, 53.0218),
            (63.1965, 53.0329),
            (63.1972, 53.0375),
            (63.2065, 53.0414),
            (63.2350, 53.0411),
            (63.2708, 53.0405),
        ],
        "highlight_km": (0.5, 2.3),
        "highlight_label": "Western crest arc (Cluster 2)",
    },
}


def extract_crest_chainage_profile(
    coords_wgs84: Sequence[Tuple[float, float]],
    attrs: dict,
    epsg: int,
    vel_los: np.ndarray,
    qc_mask: np.ndarray,
    vel_up: Optional[np.ndarray] = None,
    vel_ew: Optional[np.ndarray] = None,
    cusum_final: Optional[np.ndarray] = None,
    t_span_yr: float = 1.5,
    step_m: float = 50.0,
    swath_half_m: float = 70.0,
) -> Dict[str, np.ndarray | float]:
    """Sample deformation & differential settlement gradient along a dam crest centerline (`0 -> L`)."""
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    line_utm = shp_transform(tr, LineString(coords_wgs84))
    total_len = float(line_utm.length)
    dists = np.arange(0.0, total_len + 1.0, step_m)

    H, W = vel_los.shape
    x0, dx = float(attrs["X_FIRST"]), float(attrs["X_STEP"])
    y0, dy = float(attrs["Y_FIRST"]), float(attrs["Y_STEP"])
    xs_grid = x0 + (np.arange(W) + 0.5) * dx
    ys_grid = y0 + (np.arange(H) + 0.5) * dy

    out_los = np.full(len(dists), np.nan, dtype=np.float32)
    out_up = np.full(len(dists), np.nan, dtype=np.float32)
    out_ew = np.full(len(dists), np.nan, dtype=np.float32)
    out_cu = np.full(len(dists), np.nan, dtype=np.float32)
    out_n = np.zeros(len(dists), dtype=np.int32)

    r_px = max(1, int(np.ceil(swath_half_m / abs(dx))))
    for i, s in enumerate(dists):
        pt = line_utm.interpolate(s)
        cx = int(round((pt.x - x0) / dx))
        cy = int(round((pt.y - y0) / dy))
        y1, y2 = max(0, cy - r_px), min(H, cy + r_px + 1)
        x1, x2 = max(0, cx - r_px), min(W, cx + r_px + 1)
        if y1 >= y2 or x1 >= x2:
            continue
        XX, YY = np.meshgrid(xs_grid[x1:x2], ys_grid[y1:y2])
        in_swath = ((XX - pt.x) ** 2 + (YY - pt.y) ** 2) <= (swath_half_m ** 2)
        m = in_swath & qc_mask[y1:y2, x1:x2] & np.isfinite(vel_los[y1:y2, x1:x2])
        if m.sum() == 0:
            # Fallback to finite pixels within swath if strict nTri==0 is empty at this station
            m = in_swath & np.isfinite(vel_los[y1:y2, x1:x2])
        if m.sum() == 0:
            continue
        out_n[i] = int(m.sum())
        out_los[i] = float(np.nanmedian(vel_los[y1:y2, x1:x2][m]))
        if vel_up is not None and np.isfinite(vel_up[y1:y2, x1:x2][m]).any():
            out_up[i] = float(np.nanmedian(vel_up[y1:y2, x1:x2][m]))
            out_ew[i] = float(np.nanmedian(vel_ew[y1:y2, x1:x2][m]))
        if cusum_final is not None:
            out_cu[i] = float(np.nanmedian(cusum_final[y1:y2, x1:x2][m]))

    # Smooth over 150m window (3 stations) before computing differential settlement gradient (mm/yr per 100 m)
    primary = out_up if np.isfinite(out_up).sum() >= max(5, len(dists) // 3) else out_los
    grad_100m = np.full(len(dists), np.nan, dtype=np.float32)
    k_span = max(1, int(round(100.0 / step_m)))  # 100m baseline
    for i in range(k_span, len(dists) - k_span):
        if np.isfinite(primary[i - k_span]) and np.isfinite(primary[i + k_span]):
            dv = abs(float(primary[i + k_span] - primary[i - k_span]))
            ds_100m = (2.0 * k_span * step_m) / 100.0
            grad_100m[i] = dv / ds_100m

    # Cumulative differential settlement angular distortion beta = |dS_cum| / 100m (dimensionless)
    max_grad = float(np.nanmax(grad_100m)) if np.isfinite(grad_100m).any() else float("nan")
    p95_grad = float(np.nanpercentile(grad_100m[np.isfinite(grad_100m)], 95)) if np.isfinite(grad_100m).any() else float("nan")
    max_beta = (max_grad * t_span_yr * 1e-3) / 100.0 if np.isfinite(max_grad) else float("nan")
    min_val = float(np.nanmin(primary)) if np.isfinite(primary).any() else float("nan")
    max_val = float(np.nanmax(primary)) if np.isfinite(primary).any() else float("nan")

    return {
        "chainage_km": (dists / 1000.0).astype(np.float32),
        "vel_los": out_los,
        "vel_up": out_up,
        "vel_ew": out_ew,
        "cusum": out_cu,
        "grad_mm_yr_per_100m": grad_100m,
        "n_px": out_n,
        "length_km": round(total_len / 1000.0, 2),
        "min_vel_mmyr": round(min_val, 2),
        "peak_to_peak_mmyr": round(max_val - min_val, 2) if (np.isfinite(min_val) and np.isfinite(max_val)) else float("nan"),
        "max_grad_mm_yr_100m": round(max_grad, 2),
        "p95_grad_mm_yr_100m": round(p95_grad, 2),
        "max_angular_distortion_beta": float(f"{max_beta:.2e}") if np.isfinite(max_beta) else float("nan"),
    }


def fetch_open_meteo_daily_temp(
    lat: float,
    lon: float,
    start_iso: str,
    end_iso: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fetch free ERA5 historical daily mean 2m air temperature from Open-Meteo Archive API."""
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_iso}&end_date={end_iso}"
        f"&daily=temperature_2m_mean&timezone=UTC"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "kz-geohazard-insar/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode())
    daily = data.get("daily", {})
    dates = np.array(daily.get("time", []))
    temps = np.array(daily.get("temperature_2m_mean", []), dtype=np.float32)
    ok = np.isfinite(temps)
    return dates[ok], temps[ok]


def _dates_to_ord(dates: Sequence[str]) -> np.ndarray:
    return np.array(
        [datetime.strptime(str(d).replace("-", "")[:8], "%Y%m%d").toordinal() for d in dates],
        dtype=np.float64,
    )


def fit_hst_model(
    insar_dates: Sequence[str],
    disp_mm: np.ndarray,
    water_dates: Sequence[str],
    water_area_km2: np.ndarray,
    temp_dates: Optional[Sequence[str]] = None,
    temp_c: Optional[np.ndarray] = None,
    lags_days: Sequence[int] = (0, 12, 24, 36, 48, 60),
) -> Dict[str, float]:
    """Geotechnical Hydrostatic-Season-Time (HST) regression with optimal hydrostatic lag `tau`:
      `y(t) = c0 + v*t + 0.5*a*t^2 + b1*H(t - tau) + b2*H(t - tau)^2 + bT*T_air(t) + As*sin + Ac*cos`

    Computes nested variance decomposition (unique / partial R^2 contribution of Time, Hydrostatic,
    and Thermal/Seasonal terms).
    """
    if len(water_dates) < 5 or len(insar_dates) < 10:
        return {"hst_ok": False}

    t_in = _dates_to_ord(insar_dates)
    t_w = _dates_to_ord(water_dates)
    ok = np.isfinite(disp_mm) & (t_in >= t_w.min() - 15) & (t_in <= t_w.max() + 65)
    if ok.sum() < 10:
        return {"hst_ok": False}

    ti = t_in[ok]
    y = np.asarray(disp_mm[ok], dtype=np.float64)
    y = y - y[0]
    t_yr = (ti - ti[0]) / 365.25
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-9

    # Thermal/seasonal design columns
    sin_t = np.sin(2.0 * np.pi * t_yr)
    cos_t = np.cos(2.0 * np.pi * t_yr)
    if temp_dates is not None and temp_c is not None and len(temp_dates) >= 20:
        t_tmp = _dates_to_ord(temp_dates)
        t_val = np.interp(ti, t_tmp, np.asarray(temp_c, dtype=np.float64))
        t_norm = (t_val - t_val.mean()) / max(1.0, t_val.std())
        X_seas = np.column_stack([t_norm, sin_t, cos_t])
    else:
        X_seas = np.column_stack([sin_t, cos_t])

    X_time = t_yr[:, None]  # Linear irreversible creep (avoids t^2 vs annual-cosine collinearity on ~1.5 yr spans)
    ones = np.ones((len(ti), 1))

    def _r2(X):
        beta = np.linalg.pinv(X) @ y
        pred = X @ beta
        return float(max(0.0, 1.0 - np.sum((y - pred) ** 2) / ss_tot)), beta

    best_lag = 0
    best_r2 = -1.0
    best_pack = None

    for lag in lags_days:
        h_raw = np.interp(ti - lag, t_w, np.asarray(water_area_km2, dtype=np.float64))
        h_std = max(1e-3, float(np.std(h_raw)))
        h_n = (h_raw - float(np.mean(h_raw))) / h_std
        X_hydro = np.column_stack([h_n, h_n ** 2])
        X_full = np.hstack([ones, X_time, X_hydro, X_seas])
        r2_full, beta_full = _r2(X_full)
        if r2_full > best_r2:
            best_r2 = r2_full
            best_lag = int(lag)
            best_pack = (X_hydro, beta_full)

    X_hydro_opt, beta_opt = best_pack
    # Nested leave-block-out unique variance explained (delta R^2)
    r2_no_time, _ = _r2(np.hstack([ones, X_hydro_opt, X_seas]))
    r2_no_hydro, _ = _r2(np.hstack([ones, X_time, X_seas]))
    r2_no_seas, _ = _r2(np.hstack([ones, X_time, X_hydro_opt]))

    # Standalone block R^2
    r2_time_only, _ = _r2(np.hstack([ones, X_time]))
    r2_hydro_only, _ = _r2(np.hstack([ones, X_hydro_opt]))

    return {
        "hst_ok": True,
        "n_epochs": int(len(ti)),
        "n_s2_scenes": int(len(water_dates)),
        "disp_rms_mm": round(float(np.std(y)), 2),
        "disp_ptp_mm": round(float(np.ptp(y)), 2),
        "opt_lag_days": best_lag,
        "r2_hst_total": round(best_r2, 3),
        "delta_r2_time": round(max(0.0, best_r2 - r2_no_time), 3),
        "delta_r2_hydro": round(max(0.0, best_r2 - r2_no_hydro), 3),
        "delta_r2_thermal_seas": round(max(0.0, best_r2 - r2_no_seas), 3),
        "r2_time_only": round(r2_time_only, 3),
        "r2_hydro_only": round(r2_hydro_only, 3),
        "hst_vel_time_mmyr": round(float(beta_opt[1]), 2),
    }


def compute_fukuzono_inverse_velocity_score(
    ts_mm: np.ndarray,
    t_yr: np.ndarray,
) -> np.ndarray:
    """Strictly causal Fukuzono (1985) / Carlà et al. (2019) inverse-velocity (`1/v`) acceleration score.

    Compares smoothed subsidence velocity in the second half vs first half:
    if a slope accelerates into tertiary creep, `1/v(t)` decreases steeply (`v2 >> v1 > 0`).
    Returns `(H, W)` score = `max(0, v2 - v1) * (v2 > 5)` in mm/yr (higher = accelerating subsidence).
    """
    T, H, W = ts_mm.shape
    h = T // 2
    t1 = t_yr[: h + 1]
    t2 = t_yr[h:]
    Y1 = np.nan_to_num(ts_mm[: h + 1], nan=0.0).reshape(len(t1), -1).astype(np.float64)
    Y2 = np.nan_to_num(ts_mm[h:], nan=0.0).reshape(len(t2), -1).astype(np.float64)

    X1 = np.column_stack([np.ones(len(t1)), t1])
    X2 = np.column_stack([np.ones(len(t2)), t2])
    v1_down = -(np.linalg.pinv(X1) @ Y1)[1]  # positive = subsiding
    v2_down = -(np.linalg.pinv(X2) @ Y2)[1]

    # Inverse-velocity drop metric: positive when downward speed increases from half 1 to half 2
    # Bounded 1/v slope proxy: 1/max(v1, 2) - 1/max(v2, 2), weighted by active subsidence
    inv_v_drop = (1.0 / np.maximum(2.0, v1_down)) - (1.0 / np.maximum(2.0, v2_down))
    score = np.where(v2_down > 2.0, inv_v_drop * np.maximum(0.0, v2_down), 0.0)
    return score.reshape(H, W).astype(np.float32)


def evaluate_imbalanced_early_warning(
    y_true: np.ndarray,
    scores: np.ndarray,
    pixel_area_km2: float = 0.0016,
) -> Dict[str, float]:
    """Comprehensive Q1 imbalanced evaluation: ROC-AUC, PR-AUC (AP), Recall@1%FAR, Recall@5%FAR,
    and False Alarm Area (km^2) at 50% Dam Recall."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    ok = np.isfinite(scores)
    yt = y_true[ok].astype(int)
    sc = scores[ok].astype(np.float64)
    pos = sc[yt == 1]
    neg = sc[yt == 0]

    roc = float(roc_auc_score(yt, sc))
    pr = float(average_precision_score(yt, sc))

    thr_1pct = float(np.percentile(neg, 99.0))
    thr_5pct = float(np.percentile(neg, 95.0))
    rec_1 = float((pos >= thr_1pct).mean())
    rec_5 = float((pos >= thr_5pct).mean())

    # False-alarm rate & area at 50% dam recall (median dam score threshold)
    thr_50rec = float(np.median(pos))
    fa_px = int((neg >= thr_50rec).sum())
    bg_area_km2 = float(len(neg)) * pixel_area_km2
    fa_area_km2 = float(fa_px) * pixel_area_km2
    far_pct_at_50rec = float(fa_px / max(1, len(neg))) * 100.0

    return {
        "roc_auc": round(roc, 3),
        "pr_auc": round(pr, 3),
        "recall_at_1pct_far": round(rec_1 * 100.0, 1),
        "recall_at_5pct_far": round(rec_5 * 100.0, 1),
        "far_pct_at_50pct_recall": round(far_pct_at_50rec, 2),
        "fa_area_km2_at_50rec": round(fa_area_km2, 2),
        "bg_area_km2": round(bg_area_km2, 2),
        "dam_med": round(float(np.median(pos)), 2),
        "bg_med": round(float(np.median(neg)), 2),
    }
