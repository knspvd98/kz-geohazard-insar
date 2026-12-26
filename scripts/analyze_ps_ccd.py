"""Stage 13 local forensic analysis & native-res Esri Wayback plotting.

Reads unzipped Kaggle outputs from OUT/kaggle_outputs/{site}/unzipped/,
builds dry downstream slope/spillway vs intact slope zones using Sentinel-2
persistent water mask, computes PS-InSAR & 12d CCD metrics, and writes:
  - OUT/ps_ccd_summary.json
  - OUT/ps_ccd_metrics.csv
  - OUT/figures/ps_ccd_{site}.png
"""

from __future__ import annotations

import os

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import h5py
import numpy as np
import pyproj
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import transform as shp_transform, unary_union
from shapely import contains_xy

WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
OUT = WORK_ROOT / "stage13_ps_ccd_water_dams"
MANIFEST_PATH = WORK_ROOT / "water_dams_forensic" / "phase2" / "phase2_manifest.json"
ENV_DIR = WORK_ROOT / "water_dams_forensic" / "phase2" / "env_data"
IMG_CACHE_META = WORK_ROOT / "water_dams_forensic" / "img_cache" / "wayback_meta.json"
FIG_DIR = OUT / "figures"

SITES = ("edenville_2020", "toddbrook_2019", "swar_chaung_2018")


def _read_ps_nc(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    data: dict[str, np.ndarray] = {}
    attrs: dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        for k in ("x", "y", "vel_los_mmyr", "coherence", "ps_index", "rmse_rad", "dem_err_m"):
            if k in f:
                data[k] = np.asarray(f[k][()])
        for k, v in f.attrs.items():
            if isinstance(v, (bytes, np.bytes_)):
                attrs[k] = v.decode("utf-8", errors="replace")
            elif isinstance(v, np.ndarray) and v.size == 1:
                attrs[k] = v.item()
            else:
                attrs[k] = v
    return data, attrs


def _sample_water_freq(
    s2_npz: dict[str, np.ndarray], xs_utm: np.ndarray, ys_utm: np.ndarray
) -> np.ndarray:
    """Bilinearly interpolate S2 water_freq onto target 1D/2D UTM coordinates."""
    wx = np.asarray(s2_npz["x_utm"], dtype=np.float64)
    wy = np.asarray(s2_npz["y_utm"], dtype=np.float64)
    wf = np.asarray(s2_npz["water_freq"], dtype=np.float32)

    if wy[0] > wy[-1]:
        wy = wy[::-1]
        wf = wf[::-1, :]
    if wx[0] > wx[-1]:
        wx = wx[::-1]
        wf = wf[:, ::-1]

    interp = RegularGridInterpolator(
        (wy, wx), wf, method="linear", bounds_error=False, fill_value=0.0
    )
    if xs_utm.ndim == 1 and ys_utm.ndim == 1 and xs_utm.shape != ys_utm.shape:
        xx, yy = np.meshgrid(xs_utm, ys_utm)
        pts = np.column_stack([yy.ravel(), xx.ravel()])
        return interp(pts).reshape(len(ys_utm), len(xs_utm))
    pts = np.column_stack([ys_utm.ravel(), xs_utm.ravel()])
    return interp(pts).reshape(xs_utm.shape)


def _offset_ribbon(line: LineString, d_near: float, d_far: float, side: str) -> Polygon | MultiPolygon:
    """Build a strip polygon between d_near and d_far on one side of a crest polyline."""
    c_near = line.parallel_offset(d_near, side, join_style=2)
    c_far = line.parallel_offset(d_far, side, join_style=2)
    if c_near.is_empty or c_far.is_empty:
        return Polygon()

    def _to_line(g: Any) -> LineString:
        if isinstance(g, LineString):
            return g
        if hasattr(g, "geoms"):
            parts = [p for p in g.geoms if isinstance(p, LineString) and len(p.coords) >= 2]
            if parts:
                return max(parts, key=lambda p: p.length)
        return LineString()

    l_near = _to_line(c_near)
    l_far = _to_line(c_far)
    if len(l_near.coords) < 2 or len(l_far.coords) < 2:
        return Polygon()

    # Check alignment so near/far don't twist into a bowtie
    p0_n, p1_n = np.array(l_near.coords[0]), np.array(l_near.coords[-1])
    p0_f, p1_f = np.array(l_far.coords[0]), np.array(l_far.coords[-1])
    if np.dot(p1_n - p0_n, p1_f - p0_f) < 0:
        l_far = LineString(list(l_far.coords)[::-1])
    coords = list(l_near.coords) + list(l_far.coords)[::-1]
    poly = Polygon(coords).buffer(0)
    return poly


def _build_zones_utm(
    crest_ll: list[list[float]],
    breach_range: list[int],
    epsg: int,
    s2_npz: dict[str, np.ndarray],
) -> dict[str, Any]:
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    crest_utm = shp_transform(to_utm, LineString(crest_ll))
    coords = list(crest_utm.coords)

    # Determine dry downstream side by sampling S2 water_freq at 25..110 m offsets
    left_poly = _offset_ribbon(crest_utm, 25.0, 110.0, "left")
    right_poly = _offset_ribbon(crest_utm, 25.0, 110.0, "right")

    def _mean_water(poly: Any) -> float:
        if poly.is_empty:
            return 0.0
        minx, miny, maxx, maxy = poly.bounds
        xs = np.linspace(minx, maxx, 40)
        ys = np.linspace(miny, maxy, 40)
        xx, yy = np.meshgrid(xs, ys)
        m = contains_xy(poly, xx, yy)
        if not np.any(m):
            return 0.0
        wf = _sample_water_freq(s2_npz, xx[m], yy[m])
        return float(np.nanmean(wf))

    wf_left = _mean_water(left_poly)
    wf_right = _mean_water(right_poly)
    dry_side = "right" if wf_left >= wf_right else "left"

    # Full dry downstream slope (15-100 m) and crest (±20 m)
    b0, b1 = int(breach_range[0]), int(breach_range[1])
    b0 = max(0, min(b0, len(coords) - 2))
    b1 = max(b0 + 1, min(b1, len(coords) - 1))
    fail_line = LineString(coords[b0 : b1 + 1])

    # Split crest into failure sub-line and intact sub-line(s) minus 25 m buffer
    ds_all = _offset_ribbon(crest_utm, 15.0, 100.0, dry_side)
    fail_zone_buf = fail_line.buffer(25.0, cap_style=2)
    fail_ds = _offset_ribbon(fail_line, 15.0, 100.0, dry_side)
    intact_ds = ds_all.difference(fail_zone_buf).buffer(0)

    crest_band = crest_utm.buffer(20.0, cap_style=2)
    crest_fail = fail_line.buffer(20.0, cap_style=2)
    crest_intact = crest_band.difference(fail_zone_buf).buffer(0)

    return {
        "crest_utm": crest_utm,
        "fail_line_utm": fail_line,
        "dry_side": dry_side,
        "wf_left": round(wf_left, 4),
        "wf_right": round(wf_right, 4),
        "fail_ds": fail_ds,
        "intact_ds": intact_ds,
        "crest_fail": crest_fail,
        "crest_intact": crest_intact,
    }


def _geom_mask_2d(geom: Any, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    if geom.is_empty:
        return np.zeros((len(ys), len(xs)), dtype=bool)
    xx, yy = np.meshgrid(xs, ys)
    return contains_xy(geom, xx, yy)


def _ps_zone_stats(vel: np.ndarray, coh: np.ndarray, psi: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    good = mask & np.isfinite(vel) & (
        (np.isfinite(coh) & (coh >= 0.50)) | (np.isfinite(psi) & (psi >= 1.20))
    )
    vals = vel[good]
    n_ps = int(vals.size)
    if n_ps == 0:
        return {
            "n_ps": 0,
            "vel_med": None,
            "vel_p05": None,
            "vel_p95": None,
            "abs_vel_max": None,
        }
    return {
        "n_ps": n_ps,
        "vel_med": round(float(np.median(vals)), 2),
        "vel_p05": round(float(np.percentile(vals, 5)), 2),
        "vel_p95": round(float(np.percentile(vals, 95)), 2),
        "abs_vel_max": round(float(np.max(np.abs(vals))), 2),
    }


def _safe_z(recent_mean: float | None, base_mean: float | None, base_std: float | None) -> float | None:
    if recent_mean is None or base_mean is None or base_std is None or base_std <= 1e-6:
        return None
    return round((recent_mean - base_mean) / base_std, 2)


def _analyze_orbit(
    site_id: str,
    orb: str,
    event_date: str,
    epsg: int,
    zones: dict[str, Any],
    s2_npz: dict[str, np.ndarray],
    unzip_dir: Path,
) -> dict[str, Any]:
    ps_nc = unzip_dir / f"{site_id}_{orb}_ps_fullres.nc"
    ccd_npz = unzip_dir / f"{site_id}_{orb}_ccd_8m.npz"
    out: dict[str, Any] = {"ps": None, "ccd": None}

    # --- PS-InSAR ---
    if ps_nc.exists():
        ps_data, ps_attrs = _read_ps_nc(ps_nc)
        xs = np.asarray(ps_data["x"], dtype=np.float64)
        ys = np.asarray(ps_data["y"], dtype=np.float64)
        vel = np.asarray(ps_data["vel_los_mmyr"], dtype=np.float32)
        coh = np.asarray(ps_data["coherence"], dtype=np.float32)
        psi = np.asarray(ps_data["ps_index"], dtype=np.float32)
        n_dates = int(ps_attrs.get("n_dates", 0))
        date_start = str(ps_attrs.get("date_start", ""))
        date_end = str(ps_attrs.get("date_end", ""))
        ref_px = int(ps_attrs.get("ref_pixels", 0))

        wf = _sample_water_freq(s2_npz, xs, ys)
        dry = wf < 0.50

        m_fail_ds = _geom_mask_2d(zones["fail_ds"], xs, ys) & dry
        m_intact_ds = _geom_mask_2d(zones["intact_ds"], xs, ys) & dry
        m_crest_fail = _geom_mask_2d(zones["crest_fail"], xs, ys) & dry
        m_crest_intact = _geom_mask_2d(zones["crest_intact"], xs, ys) & dry

        st_fail_ds = _ps_zone_stats(vel, coh, psi, m_fail_ds)
        st_intact_ds = _ps_zone_stats(vel, coh, psi, m_intact_ds)
        st_crest_fail = _ps_zone_stats(vel, coh, psi, m_crest_fail)
        st_crest_intact = _ps_zone_stats(vel, coh, psi, m_crest_intact)

        diff_ds = None
        if st_fail_ds["vel_med"] is not None and st_intact_ds["vel_med"] is not None:
            diff_ds = round(st_fail_ds["vel_med"] - st_intact_ds["vel_med"], 2)
        diff_crest = None
        if st_crest_fail["vel_med"] is not None and st_crest_intact["vel_med"] is not None:
            diff_crest = round(st_crest_fail["vel_med"] - st_crest_intact["vel_med"], 2)

        out["ps"] = {
            "n_dates": n_dates,
            "date_start": date_start,
            "date_end": date_end,
            "ref_pixels": ref_px,
            "fail_ds": st_fail_ds,
            "intact_ds": st_intact_ds,
            "fail_minus_intact_ds": diff_ds,
            "crest_fail": st_crest_fail,
            "crest_intact": st_crest_intact,
            "fail_minus_intact_crest": diff_crest,
        }

    # --- 12d Sequential CCD ---
    if ccd_npz.exists():
        d = np.load(ccd_npz, allow_pickle=True)
        coh_seq = np.asarray(d["coh_seq"], dtype=np.float32)
        rep_dates = [str(x)[:10] for x in d["rep_dates"]]
        ref_dates = [str(x)[:10] for x in d["ref_dates"]]
        dt_days = np.asarray(d["dt_days"], dtype=np.int16)
        xs = np.asarray(d["x_utm"], dtype=np.float64)
        ys = np.asarray(d["y_utm"], dtype=np.float64)

        ev = dt.date.fromisoformat(event_date)
        # Strict causal filter
        keep = np.array([dt.date.fromisoformat(r) < ev for r in rep_dates], dtype=bool)
        coh_seq = coh_seq[keep]
        rep_dates = [r for r, k in zip(rep_dates, keep) if k]
        ref_dates = [r for r, k in zip(ref_dates, keep) if k]
        dt_days = dt_days[keep]

        wf = _sample_water_freq(s2_npz, xs, ys)
        dry = wf < 0.50
        m_fail = _geom_mask_2d(zones["fail_ds"], xs, ys) & dry
        m_intact = _geom_mask_2d(zones["intact_ds"], xs, ys) & dry

        n_t = coh_seq.shape[0]
        coh_fail = np.full(n_t, np.nan, dtype=np.float32)
        coh_intact = np.full(n_t, np.nan, dtype=np.float32)
        for t in range(n_t):
            vf = coh_seq[t][m_fail]
            vi = coh_seq[t][m_intact]
            vf = vf[np.isfinite(vf)]
            vi = vi[np.isfinite(vi)]
            if vf.size >= 3:
                coh_fail[t] = float(np.median(vf))
            if vi.size >= 3:
                coh_intact[t] = float(np.median(vi))
        delta_coh = coh_fail - coh_intact

        days_before = np.array([(ev - dt.date.fromisoformat(r)).days for r in rep_dates], dtype=np.int32)
        base_m = (days_before >= 61) & np.isfinite(delta_coh)
        w60_m = (days_before <= 60) & np.isfinite(delta_coh)
        w30_m = (days_before <= 30) & np.isfinite(delta_coh)
        w14_m = (days_before <= 14) & np.isfinite(delta_coh)

        def _stat(arr: np.ndarray, m: np.ndarray) -> tuple[float | None, float | None, int]:
            v = arr[m]
            v = v[np.isfinite(v)]
            if v.size == 0:
                return None, None, 0
            std = float(np.std(v, ddof=1)) if v.size >= 2 else 0.0
            return round(float(np.mean(v)), 4), round(std, 4), int(v.size)

        b_mean, b_std, b_n = _stat(delta_coh, base_m)
        m60, _, n60 = _stat(delta_coh, w60_m)
        m30, _, n30 = _stat(delta_coh, w30_m)
        m14, _, n14 = _stat(delta_coh, w14_m)

        # Raw slope coherence checks (to see if whole slope dropped before failure)
        raw_fail_base, raw_fail_std, _ = _stat(coh_fail, days_before >= 61)
        raw_fail_30, _, _ = _stat(coh_fail, days_before <= 30)
        raw_fail_14, _, _ = _stat(coh_fail, days_before <= 14)
        raw_int_base, raw_int_std, _ = _stat(coh_intact, days_before >= 61)
        raw_int_30, _, _ = _stat(coh_intact, days_before <= 30)
        raw_int_14, _, _ = _stat(coh_intact, days_before <= 14)

        out["ccd"] = {
            "n_pairs": int(n_t),
            "n_px_fail_dry": int(m_fail.sum()),
            "n_px_intact_dry": int(m_intact.sum()),
            "first_rep_date": rep_dates[0] if rep_dates else None,
            "last_rep_date": rep_dates[-1] if rep_dates else None,
            "base_delta_mean": b_mean,
            "base_delta_std": b_std,
            "base_n": b_n,
            "delta_14d_mean": m14,
            "delta_14d_n": n14,
            "delta_30d_mean": m30,
            "delta_30d_n": n30,
            "delta_60d_mean": m60,
            "delta_60d_n": n60,
            "z_drop_14d": _safe_z(m14, b_mean, b_std),
            "z_drop_30d": _safe_z(m30, b_mean, b_std),
            "z_drop_60d": _safe_z(m60, b_mean, b_std),
            "raw_fail_base_mean": raw_fail_base,
            "raw_fail_30d_mean": raw_fail_30,
            "raw_fail_14d_mean": raw_fail_14,
            "raw_fail_z_30d": _safe_z(raw_fail_30, raw_fail_base, raw_fail_std),
            "raw_fail_z_14d": _safe_z(raw_fail_14, raw_fail_base, raw_fail_std),
            "raw_intact_base_mean": raw_int_base,
            "raw_intact_30d_mean": raw_int_30,
            "raw_intact_14d_mean": raw_int_14,
            "raw_intact_z_30d": _safe_z(raw_int_30, raw_int_base, raw_int_std),
            "raw_intact_z_14d": _safe_z(raw_int_14, raw_int_base, raw_int_std),
            "ts_rep_dates": rep_dates,
            "ts_coh_fail": [None if not np.isfinite(x) else round(float(x), 4) for x in coh_fail],
            "ts_coh_intact": [None if not np.isfinite(x) else round(float(x), 4) for x in coh_intact],
            "ts_delta_coh": [None if not np.isfinite(x) else round(float(x), 4) for x in delta_coh],
        }

    return out


def _plot_geom_merc(ax: plt.Axes, geom: Any, to_merc: Any, **kwargs: Any) -> None:
    if geom.is_empty:
        return
    g_m = shp_transform(to_merc, geom)
    polys = [g_m] if isinstance(g_m, Polygon) else (list(g_m.geoms) if hasattr(g_m, "geoms") else [])
    for p in polys:
        if isinstance(p, Polygon):
            x, y = p.exterior.xy
            ax.plot(x, y, **kwargs)


def _add_scale_bar(ax: plt.Axes, xmin: float, xmax: float, ymin: float, ymax: float, lat_deg: float, meters: float = 200.0) -> None:
    # In EPSG:3857, 1 real meter = 1 / cos(lat) mercator units
    m_to_merc = 1.0 / max(np.cos(np.radians(lat_deg)), 1e-3)
    bar_len = meters * m_to_merc
    w = xmax - xmin
    h = ymax - ymin
    x0 = xmin + 0.05 * w
    y0 = ymin + 0.06 * h
    ax.plot([x0, x0 + bar_len], [y0, y0], color="white", linewidth=3.5, solid_capstyle="butt", zorder=20)
    ax.plot([x0, x0 + bar_len], [y0, y0], color="black", linewidth=1.6, solid_capstyle="butt", zorder=21)
    ax.text(
        x0 + bar_len / 2.0,
        y0 + 0.025 * h,
        f"{int(meters)} m",
        color="white",
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="bottom",
        path_effects=[pe.withStroke(linewidth=2.2, foreground="black")],
        zorder=22,
    )


def _make_site_figure(
    site_id: str,
    site_cfg: dict[str, Any],
    wb_meta: dict[str, Any],
    zones: dict[str, Any],
    s2_npz: dict[str, np.ndarray],
    orb_results: dict[str, dict[str, Any]],
    unzip_dir: Path,
) -> Path:
    epsg = int(site_cfg["epsg"])
    event_date = str(site_cfg["event_date"])
    orbits = [o for o in ("ASC", "DESC") if o in orb_results and orb_results[o]["ps"] is not None]
    n_rows = max(1, len(orbits))

    img = np.asarray(Image.open(wb_meta["png"]).convert("RGB"))
    mb = wb_meta["merc_bounds"]  # [xmin, ymin, xmax, ymax]
    lat_c = float(wb_meta["center_latlon"][0])

    utm_to_merc = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:3857", always_xy=True)
    ll_to_merc = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    # Tight view around crest + downstream zones in Mercator
    crest_m = shp_transform(utm_to_merc.transform, zones["crest_utm"])
    fail_m = shp_transform(utm_to_merc.transform, zones["fail_ds"])
    intact_m = shp_transform(utm_to_merc.transform, zones["intact_ds"])
    all_bounds = unary_union([crest_m, fail_m, intact_m]).bounds
    cx = 0.5 * (all_bounds[0] + all_bounds[2])
    cy = 0.5 * (all_bounds[1] + all_bounds[3])
    span = max(all_bounds[2] - all_bounds[0], all_bounds[3] - all_bounds[1])
    half = max(0.75 * span, 420.0 / max(np.cos(np.radians(lat_c)), 1e-3))
    vx0 = max(mb[0], cx - half)
    vx1 = min(mb[2], cx + half)
    vy0 = max(mb[1], cy - half)
    vy1 = min(mb[3], cy + half)

    fig, axes = plt.subplots(
        n_rows, 3,
        figsize=(17.8, 5.4 * n_rows),
        dpi=200,
        gridspec_kw={"width_ratios": [1.05, 1.05, 1.32], "wspace": 0.40, "hspace": 0.34},
    )
    if n_rows == 1:
        axes = np.array([axes])

    ref_mx, ref_my = ll_to_merc.transform(float(site_cfg["ref_lonlat"][0]), float(site_cfg["ref_lonlat"][1]))
    ev_dt = dt.date.fromisoformat(event_date)

    for row, orb in enumerate(orbits):
        ax_ps, ax_ccd, ax_ts = axes[row]
        ps_nc = unzip_dir / f"{site_id}_{orb}_ps_fullres.nc"
        ccd_npz = unzip_dir / f"{site_id}_{orb}_ccd_8m.npz"

        # --- Panel A: Native Esri RGB + Discrete PS Scatterers ---
        ax_ps.imshow(img, extent=[mb[0], mb[2], mb[1], mb[3]], origin="upper", interpolation="none", zorder=1)
        ps_data_plot, _ = _read_ps_nc(ps_nc)
        xs = np.asarray(ps_data_plot["x"], dtype=np.float64)
        ys = np.asarray(ps_data_plot["y"], dtype=np.float64)
        vel = np.asarray(ps_data_plot["vel_los_mmyr"], dtype=np.float32)
        coh = np.asarray(ps_data_plot["coherence"], dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        pmask = np.isfinite(vel) & np.isfinite(coh) & (coh >= 0.50)
        mx, my = utm_to_merc.transform(xx[pmask], yy[pmask])
        in_view = (mx >= vx0) & (mx <= vx1) & (my >= vy0) & (my <= vy1)
        sc = ax_ps.scatter(
            mx[in_view],
            my[in_view],
            c=vel[pmask][in_view],
            cmap="RdBu_r",
            norm=Normalize(vmin=-20.0, vmax=20.0),
            s=11,
            alpha=0.92,
            edgecolors="black",
            linewidths=0.25,
            zorder=5,
        )
        cx_l, cy_l = crest_m.xy
        ax_ps.plot(cx_l, cy_l, color="#FFE600", linewidth=2.0, zorder=8)
        _plot_geom_merc(ax_ps, zones["fail_ds"], utm_to_merc.transform, color="#FF3B30", linewidth=1.8, zorder=9)
        _plot_geom_merc(ax_ps, zones["intact_ds"], utm_to_merc.transform, color="#00E5FF", linewidth=1.5, linestyle="--", zorder=9)
        if vx0 <= ref_mx <= vx1 and vy0 <= ref_my <= vy1:
            ax_ps.scatter([ref_mx], [ref_my], marker="^", s=70, color="#00FF00", edgecolors="black", linewidths=0.8, zorder=10)
        ax_ps.set_xlim(vx0, vx1)
        ax_ps.set_ylim(vy0, vy1)
        ax_ps.set_xticks([])
        ax_ps.set_yticks([])
        _add_scale_bar(ax_ps, vx0, vx1, vy0, vy1, lat_c, 200.0)
        cbar = fig.colorbar(sc, ax=ax_ps, fraction=0.046, pad=0.025)
        cbar.set_label("PS LOS vel (mm/yr)", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        ps_st = orb_results[orb]["ps"]
        ax_ps.set_title(
            f"{orb} | A. PS-InSAR (coh≥0.50, no Goldstein)\n"
            f"fail n={ps_st['fail_ds']['n_ps']} med={ps_st['fail_ds']['vel_med']} | "
            f"intact n={ps_st['intact_ds']['n_ps']} med={ps_st['intact_ds']['vel_med']}",
            fontsize=8.6,
            fontweight="bold",
        )
        leg_a = [
            Line2D([0], [0], color="#FFE600", lw=2, label="Crest"),
            Line2D([0], [0], color="#FF3B30", lw=1.8, label="Fail/spillway DS"),
            Line2D([0], [0], color="#00E5FF", lw=1.5, ls="--", label="Intact DS"),
        ]
        ax_ps.legend(handles=leg_a, loc="upper right", fontsize=6.5, framealpha=0.78)

        # --- Panel B: Native Esri RGB + Transparent 8 m CCD Anomaly Map ---
        ax_ccd.imshow(img, extent=[mb[0], mb[2], mb[1], mb[3]], origin="upper", interpolation="none", zorder=1)
        if ccd_npz.exists():
            dc = np.load(ccd_npz, allow_pickle=True)
            coh_seq = np.asarray(dc["coh_seq"], dtype=np.float32)
            rep_d = [str(x)[:10] for x in dc["rep_dates"]]
            xc = np.asarray(dc["x_utm"], dtype=np.float64)
            yc = np.asarray(dc["y_utm"], dtype=np.float64)
            db = np.array([(ev_dt - dt.date.fromisoformat(r)).days for r in rep_d], dtype=np.int32)
            m_base = db >= 61
            m_rec = (db > 0) & (db <= 30)
            if np.any(m_base) and np.any(m_rec):
                base_med = np.nanmedian(coh_seq[m_base], axis=0)
                rec_mean = np.nanmean(coh_seq[m_rec], axis=0)
                anom = rec_mean - base_med
                wf_c = _sample_water_freq(s2_npz, xc, yc)
                # Transparent except drops <= -0.10 on dry ground
                show_m = (wf_c < 0.50) & np.isfinite(anom) & (anom <= -0.10)
                anom_plot = np.where(show_m, anom, np.nan)
                # Transform grid bounds to Mercator
                mx0, my0 = utm_to_merc.transform(float(xc.min()), float(yc.min()))
                mx1, my1 = utm_to_merc.transform(float(xc.max()), float(yc.max()))
                if yc[0] > yc[-1]:
                    im_arr = anom_plot
                else:
                    im_arr = anom_plot[::-1, :]
                im_c = ax_ccd.imshow(
                    im_arr,
                    extent=[mx0, mx1, my0, my1],
                    origin="upper",
                    cmap="magma_r",
                    vmin=-0.45,
                    vmax=-0.10,
                    alpha=0.80,
                    interpolation="nearest",
                    zorder=4,
                )
                cbar_b = fig.colorbar(im_c, ax=ax_ccd, fraction=0.046, pad=0.025)
                cbar_b.set_label("Δcoh (last 30d − base med)", fontsize=8)
                cbar_b.ax.tick_params(labelsize=7)
        ax_ccd.plot(cx_l, cy_l, color="#FFE600", linewidth=2.0, zorder=8)
        _plot_geom_merc(ax_ccd, zones["fail_ds"], utm_to_merc.transform, color="#FF3B30", linewidth=1.8, zorder=9)
        _plot_geom_merc(ax_ccd, zones["intact_ds"], utm_to_merc.transform, color="#00E5FF", linewidth=1.5, linestyle="--", zorder=9)
        ax_ccd.set_xlim(vx0, vx1)
        ax_ccd.set_ylim(vy0, vy1)
        ax_ccd.set_xticks([])
        ax_ccd.set_yticks([])
        _add_scale_bar(ax_ccd, vx0, vx1, vy0, vy1, lat_c, 200.0)
        ax_ccd.set_title(
            f"{orb} | B. 8 m 12d CCD Drops (≤ −0.10, dry only)\n"
            f"last 30d mean − baseline median",
            fontsize=8.6,
            fontweight="bold",
        )

        # --- Panel C: 12d CCD Time Series + Δcoh ---
        ccd_st = orb_results[orb]["ccd"]
        if ccd_st is not None and ccd_st["n_pairs"] > 0:
            t_dates = [dt.date.fromisoformat(r) for r in ccd_st["ts_rep_dates"]]
            y_f = np.array([np.nan if v is None else v for v in ccd_st["ts_coh_fail"]], dtype=float)
            y_i = np.array([np.nan if v is None else v for v in ccd_st["ts_coh_intact"]], dtype=float)
            y_d = np.array([np.nan if v is None else v for v in ccd_st["ts_delta_coh"]], dtype=float)

            ax_ts.plot(t_dates, y_f, color="#D62728", lw=1.2, alpha=0.85, label="Fail/spillway DS coh")
            ax_ts.plot(t_dates, y_i, color="#1F77B4", lw=1.2, alpha=0.80, label="Intact DS coh")
            ax_ts.plot(t_dates, y_d, color="#111111", lw=1.4, label="Δcoh = fail − intact")
            if ccd_st["base_delta_mean"] is not None and ccd_st["base_delta_std"] is not None:
                bm = ccd_st["base_delta_mean"]
                bs = ccd_st["base_delta_std"]
                ax_ts.axhline(bm, color="#555555", lw=0.9, ls="--")
                ax_ts.axhspan(bm - 2 * bs, bm + 2 * bs, color="#999999", alpha=0.18, label="Baseline Δcoh ±2σ")
            ax_ts.axvline(ev_dt, color="black", lw=1.8, ls=":", label=f"Event {event_date}")
            ax_ts.set_ylabel("Coherence / Δcoh", fontsize=8.5)
            ax_ts.grid(True, alpha=0.25)
            ax_ts.tick_params(axis="x", rotation=25, labelsize=7.5)
            ax_ts.tick_params(axis="y", labelsize=8)
            ax_ts.legend(loc="best", fontsize=6.8, framealpha=0.85, ncol=2)
            ax_ts.set_title(
                f"{orb} | C. 12d CCD Time Series (n={ccd_st['n_pairs']} pairs)\n"
                f"z_drop: 14d={ccd_st['z_drop_14d']} | 30d={ccd_st['z_drop_30d']} | 60d={ccd_st['z_drop_60d']}",
                fontsize=8.8,
                fontweight="bold",
            )

    fig.suptitle(
        f"Stage 13: {site_cfg['name']} ({site_id}) — Event {event_date} | "
        f"Wayback {wb_meta['wayback_date']} | Dry DS side: {zones['dry_side']}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02 if n_rows == 1 else 1.005,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"ps_ccd_{site_id}.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    wb_all = json.loads(IMG_CACHE_META.read_text())
    summary: dict[str, Any] = {"sites": {}}
    csv_rows: list[dict[str, Any]] = []

    for site_id in SITES:
        unzip_dir = OUT / "kaggle_outputs" / site_id / "unzipped"
        if not unzip_dir.exists():
            print(f"[SKIP] Missing {unzip_dir}")
            continue
        site_cfg = manifest["sites"][site_id]
        s2_npz = dict(np.load(ENV_DIR / f"s2_water_mask_{site_id}.npz", allow_pickle=True))
        zones = _build_zones_utm(
            site_cfg["crest_lonlat"], site_cfg["breach_vertex_range"], int(site_cfg["epsg"]), s2_npz
        )
        print(
            f"\n=== {site_id} ({site_cfg['event_date']}) | dry_side={zones['dry_side']} "
            f"(wf_left={zones['wf_left']}, wf_right={zones['wf_right']}) ==="
        )
        orb_results: dict[str, dict[str, Any]] = {}
        for orb in ("ASC", "DESC"):
            if orb not in site_cfg["orbits"]:
                continue
            r = _analyze_orbit(site_id, orb, site_cfg["event_date"], int(site_cfg["epsg"]), zones, s2_npz, unzip_dir)
            orb_results[orb] = r
            ps = r["ps"] or {}
            ccd = r["ccd"] or {}
            f_ds = ps.get("fail_ds") or {}
            i_ds = ps.get("intact_ds") or {}
            row = {
                "site": site_id,
                "orbit": orb,
                "event_date": site_cfg["event_date"],
                "dry_side": zones["dry_side"],
                "ps_n_dates": ps.get("n_dates"),
                "ps_fail_ds_n": f_ds.get("n_ps"),
                "ps_fail_ds_vel_med": f_ds.get("vel_med"),
                "ps_fail_ds_vel_p05": f_ds.get("vel_p05"),
                "ps_fail_ds_vel_p95": f_ds.get("vel_p95"),
                "ps_fail_ds_abs_max": f_ds.get("abs_vel_max"),
                "ps_intact_ds_n": i_ds.get("n_ps"),
                "ps_intact_ds_vel_med": i_ds.get("vel_med"),
                "ps_diff_ds_med": ps.get("fail_minus_intact_ds"),
                "ps_crest_fail_n": (ps.get("crest_fail") or {}).get("n_ps"),
                "ps_crest_fail_vel_med": (ps.get("crest_fail") or {}).get("vel_med"),
                "ps_crest_intact_n": (ps.get("crest_intact") or {}).get("n_ps"),
                "ps_crest_intact_vel_med": (ps.get("crest_intact") or {}).get("vel_med"),
                "ccd_n_pairs": ccd.get("n_pairs"),
                "ccd_n_px_fail": ccd.get("n_px_fail_dry"),
                "ccd_n_px_intact": ccd.get("n_px_intact_dry"),
                "ccd_base_delta_mean": ccd.get("base_delta_mean"),
                "ccd_base_delta_std": ccd.get("base_delta_std"),
                "ccd_delta_14d": ccd.get("delta_14d_mean"),
                "ccd_delta_30d": ccd.get("delta_30d_mean"),
                "ccd_delta_60d": ccd.get("delta_60d_mean"),
                "ccd_z_drop_14d": ccd.get("z_drop_14d"),
                "ccd_z_drop_30d": ccd.get("z_drop_30d"),
                "ccd_z_drop_60d": ccd.get("z_drop_60d"),
                "ccd_raw_fail_z_14d": ccd.get("raw_fail_z_14d"),
                "ccd_raw_fail_z_30d": ccd.get("raw_fail_z_30d"),
                "ccd_raw_intact_z_14d": ccd.get("raw_intact_z_14d"),
                "ccd_raw_intact_z_30d": ccd.get("raw_intact_z_30d"),
            }
            csv_rows.append(row)
            print(
                f"  [{orb}] PS fail_ds(n={f_ds.get('n_ps')}, med={f_ds.get('vel_med')}) vs "
                f"intact_ds(n={i_ds.get('n_ps')}, med={i_ds.get('vel_med')}) | "
                f"CCD z_drop 14d={ccd.get('z_drop_14d')} 30d={ccd.get('z_drop_30d')} 60d={ccd.get('z_drop_60d')}"
            )

        fig_path = _make_site_figure(site_id, site_cfg, wb_all[site_id], zones, s2_npz, orb_results, unzip_dir)
        print(f"  Saved figure: {fig_path}")
        summary["sites"][site_id] = {
            "event_date": site_cfg["event_date"],
            "dry_side": zones["dry_side"],
            "wf_left": zones["wf_left"],
            "wf_right": zones["wf_right"],
            "figure": str(fig_path),
            "orbits": orb_results,
        }

    (OUT / "ps_ccd_summary.json").write_text(json.dumps(summary, indent=2))
    if csv_rows:
        with open(OUT / "ps_ccd_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    print(f"\nSaved {OUT / 'ps_ccd_summary.json'} and {OUT / 'ps_ccd_metrics.csv'}")


if __name__ == "__main__":
    main()
