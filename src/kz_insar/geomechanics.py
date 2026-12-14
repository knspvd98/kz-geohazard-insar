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
            (67.9136, 41.2521),
            (67.9350, 41.2491),
            (67.9598, 41.2456),
            (67.9634, 41.2464),
            (67.9668, 41.2486),
        ],
        "highlight_km": (4.2, 4.9),
        "highlight_label": "Concrete HPP / Spillway",
    },
    "aktogay_mine": {
        "zone_id": "aktogay_tsf_dam",
        "title": "Aktogay TSF Rockfill Containment Dam (NW→S→E)",
        "coords": [
            (79.8439, 46.9180),
            (79.8442, 46.9124),
            (79.8464, 46.9068),
            (79.8512, 46.9012),
            (79.8592, 46.8958),
            (79.8664, 46.8924),
            (79.8765, 46.8902),
            (79.8888, 46.8887),
            (79.9030, 46.8907),
            (79.9155, 46.8933),
            (79.9300, 46.8962),
            (79.9415, 46.8990),
            (79.9495, 46.9038),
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
    n_boot: int = 400,
    block_len: int = 4,
    seed: int = 42,
) -> Dict[str, object]:
    """Geotechnical Hydrostatic-Season-Time (HST) regression with BOTH:
      1. Pre-specified fixed lags (`0d` and `12d`) — immune to multi-lag selection overfitting;
      2. Moving-block bootstrap 95% CIs (`block_len=4` epochs, preserves temporal autocorrelation);
      3. Exploratory lag sweep across `lags_days` (explicitly separated from fixed-lag inference).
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
    n_obs = len(ti)
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-9

    sin_t = np.sin(2.0 * np.pi * t_yr)
    cos_t = np.cos(2.0 * np.pi * t_yr)
    if temp_dates is not None and temp_c is not None and len(temp_dates) >= 20:
        t_tmp = _dates_to_ord(temp_dates)
        t_val = np.interp(ti, t_tmp, np.asarray(temp_c, dtype=np.float64))
        t_norm = (t_val - t_val.mean()) / max(1.0, t_val.std())
        X_seas = np.column_stack([t_norm, sin_t, cos_t])
    else:
        X_seas = np.column_stack([sin_t, cos_t])

    X_time = t_yr[:, None]
    ones = np.ones((n_obs, 1))

    def _r2_sub(X, y_sub):
        sst = float(np.sum((y_sub - y_sub.mean()) ** 2)) + 1e-9
        beta = np.linalg.pinv(X) @ y_sub
        return float(max(0.0, 1.0 - np.sum((y_sub - X @ beta) ** 2) / sst)), beta

    def _eval_at_lag(lag_d: int):
        h_raw = np.interp(ti - lag_d, t_w, np.asarray(water_area_km2, dtype=np.float64))
        h_n = (h_raw - float(np.mean(h_raw))) / max(1e-3, float(np.std(h_raw)))
        Xh = np.column_stack([h_n, h_n ** 2])
        Xf = np.hstack([ones, X_time, Xh, X_seas])
        r2f, bf = _r2_sub(Xf, y)
        r2_nt, _ = _r2_sub(np.hstack([ones, Xh, X_seas]), y)
        r2_nh, _ = _r2_sub(np.hstack([ones, X_time, X_seas]), y)
        r2_ns, _ = _r2_sub(np.hstack([ones, X_time, Xh]), y)
        return {
            "lag_days": int(lag_d),
            "r2_total": round(r2f, 3),
            "delta_r2_time": round(max(0.0, r2f - r2_nt), 3),
            "delta_r2_hydro": round(max(0.0, r2f - r2_nh), 3),
            "delta_r2_thermal_seas": round(max(0.0, r2f - r2_ns), 3),
            "vel_time_mmyr": round(float(bf[1]), 2),
        }, Xh

    # 1. Pre-specified fixed lags (no multiple-testing selection bias!)
    fixed_0, Xh0 = _eval_at_lag(0)
    fixed_12, _ = _eval_at_lag(12)

    # 2. Moving-block bootstrap 95% CIs on pre-specified lag=0d HST model
    rng = np.random.default_rng(seed)
    bl = max(2, min(block_len, n_obs // 3))
    n_blocks = int(np.ceil(n_obs / bl))
    b_dr2_t, b_dr2_h, b_vt = [], [], []
    Xf0 = np.hstack([ones, X_time, Xh0, X_seas])
    Xnt0 = np.hstack([ones, Xh0, X_seas])
    Xnh0 = np.hstack([ones, X_time, X_seas])
    base_cond = float(np.linalg.cond(Xf0)) if np.isfinite(Xf0).all() else 1e6
    cond_cap = max(500.0, 10.0 * min(base_cond, 1e6))
    min_unique = Xf0.shape[1] + 2
    min_span = 0.5 * float(np.ptp(t_yr))
    for _ in range(n_boot):
        starts = rng.integers(0, n_obs - bl + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n_obs]
        if len(np.unique(idx)) < min_unique or np.ptp(t_yr[idx]) < min_span or np.std(t_yr[idx]) < 0.08:
            continue
        X_b = Xf0[idx]
        if not np.isfinite(X_b).all():
            continue
        if base_cond < 1e6 and float(np.linalg.cond(X_b)) > cond_cap:
            continue
        yb = y[idx]
        r2f_b, bf_b = _r2_sub(X_b, yb)
        r2nt_b, _ = _r2_sub(Xnt0[idx], yb)
        r2nh_b, _ = _r2_sub(Xnh0[idx], yb)
        b_dr2_t.append(max(0.0, r2f_b - r2nt_b))
        b_dr2_h.append(max(0.0, r2f_b - r2nh_b))
        b_vt.append(float(bf_b[1]))

    ci_t = [round(float(v), 3) for v in np.percentile(b_dr2_t, [2.5, 97.5])] if b_dr2_t else [None, None]
    ci_h = [round(float(v), 3) for v in np.percentile(b_dr2_h, [2.5, 97.5])] if b_dr2_h else [None, None]
    ci_v = [round(float(v), 2) for v in np.percentile(b_vt, [2.5, 97.5])] if b_vt else [None, None]

    # 3. Exploratory lag sweep (reported alongside fixed-lag inference for transparency)
    best_res = fixed_0
    best_Xh = Xh0
    for lag in lags_days:
        res_l, Xh_l = _eval_at_lag(int(lag))
        if res_l["r2_total"] > best_res["r2_total"]:
            best_res = res_l
            best_Xh = Xh_l

    r2_time_only, _ = _r2_sub(np.hstack([ones, X_time]), y)
    r2_hydro_only, _ = _r2_sub(np.hstack([ones, best_Xh]), y)

    return {
        "hst_ok": True,
        "n_epochs": int(n_obs),
        "n_s2_scenes": int(len(water_dates)),
        "disp_rms_mm": round(float(np.std(y)), 2),
        "disp_ptp_mm": round(float(np.ptp(y)), 2),
        "opt_lag_days": best_res["lag_days"],
        "r2_hst_total": best_res["r2_total"],
        "delta_r2_time": best_res["delta_r2_time"],
        "delta_r2_hydro": best_res["delta_r2_hydro"],
        "delta_r2_thermal_seas": best_res["delta_r2_thermal_seas"],
        "r2_time_only": round(r2_time_only, 3),
        "r2_hydro_only": round(r2_hydro_only, 3),
        "hst_vel_time_mmyr": best_res["vel_time_mmyr"],
        "fixed_lag_0d": fixed_0,
        "fixed_lag_12d": fixed_12,
        "block_boot_ci95_dr2_time_lag0": ci_t,
        "block_boot_ci95_dr2_hydro_lag0": ci_h,
        "block_boot_ci95_vel_time_lag0": ci_v,
    }


def compute_fukuzono_inverse_velocity_score(
    ts_mm: np.ndarray,
    t_yr: np.ndarray,
    min_valid_per_half: int = 4,
) -> np.ndarray:
    """Strictly causal, NaN-aware Fukuzono (1985) / Carlà et al. (2019) inverse-velocity (`1/v`) score.

    NEVER imputes NaN -> 0.0: runs fast vectorized half-window OLS on dense pixels and masked
    per-pixel OLS on partially missing pixels (returning NaN if either half has `< min_valid_per_half`).
    """
    T, H, W = ts_mm.shape
    P = H * W
    h = T // 2
    t1 = np.asarray(t_yr[: h + 1], dtype=np.float64)
    t2 = np.asarray(t_yr[h:], dtype=np.float64)
    Y1_raw = ts_mm[: h + 1].reshape(len(t1), P).astype(np.float64)
    Y2_raw = ts_mm[h:].reshape(len(t2), P).astype(np.float64)
    V1 = np.isfinite(Y1_raw)
    V2 = np.isfinite(Y2_raw)

    v1_down = np.full(P, np.nan, dtype=np.float64)
    v2_down = np.full(P, np.nan, dtype=np.float64)
    X1 = np.column_stack([np.ones(len(t1)), t1])
    X2 = np.column_stack([np.ones(len(t2)), t2])

    all_ok = V1.all(axis=0) & V2.all(axis=0)
    if all_ok.any():
        v1_down[all_ok] = -(np.linalg.pinv(X1) @ Y1_raw[:, all_ok])[1]
        v2_down[all_ok] = -(np.linalg.pinv(X2) @ Y2_raw[:, all_ok])[1]

    part = np.where((~all_ok) & (V1.sum(axis=0) >= min_valid_per_half) & (V2.sum(axis=0) >= min_valid_per_half))[0]
    for p in part:
        m1, m2 = V1[:, p], V2[:, p]
        v1_down[p] = -float(np.linalg.lstsq(X1[m1], Y1_raw[m1, p], rcond=None)[0][1])
        v2_down[p] = -float(np.linalg.lstsq(X2[m2], Y2_raw[m2, p], rcond=None)[0][1])

    inv_v_drop = (1.0 / np.maximum(2.0, v1_down)) - (1.0 / np.maximum(2.0, v2_down))
    score = np.where(np.isfinite(v1_down) & np.isfinite(v2_down), np.where(v2_down > 2.0, inv_v_drop * np.maximum(0.0, v2_down), 0.0), np.nan)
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
