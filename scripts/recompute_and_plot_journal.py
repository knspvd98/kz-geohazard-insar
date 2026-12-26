"""Recompute ALL SBAS, PS-InSAR, 12d CCD, and hydro metrics strictly inside the manually verified
dam-body and post-failure breach polygons, and render clean journal-grade figures (Xie-style:
clean light layout, InSAR masked strictly to the dam body, pre/post breach insets, zero clutter)."""

from __future__ import annotations

import json
import os
import math
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import pyproj
from matplotlib.colors import TwoSlopeNorm
from matplotlib.path import Path as MplPath
from PIL import Image
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import transform as shp_transform, unary_union


def _read_nc_var(f: h5py.File, name: str) -> np.ndarray:
    ds = f[name]
    arr = np.asarray(ds[()])
    if arr.dtype.kind == "f":
        fv = ds.attrs.get("_FillValue", None)
        if fv is not None:
            fv_val = float(np.asarray(fv).ravel()[0])
            if np.isfinite(fv_val):
                arr = np.where(arr == fv_val, np.nan, arr)
    return arr


def _read_nc_dates(f: h5py.File) -> list[str]:
    raw = np.asarray(f["date"][()])
    out = []
    for v in raw:
        s = v.decode("utf-8", "ignore") if isinstance(v, (bytes, np.bytes_)) else str(v)
        out.append(s[:10])
    return out

OUT = Path(os.environ.get("KZ_WORK_ROOT", "outputs")) / "large_dams_verified"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

P1_META = json.loads(
    Path(os.environ.get("KZ_WORK_ROOT", "outputs")) / "water_dams_forensic/img_cache/wayback_meta.json".read_text()
)
POST_META = json.loads((OUT / "post_wayback_meta.json").read_text())
HIRES_META = json.loads((OUT / "hires_v2" / "hires_meta.json").read_text())
P2_MAN = json.loads(
    Path(os.environ.get("KZ_WORK_ROOT", "outputs")) / "water_dams_forensic/phase2/phase2_manifest.json".read_text()
)
P2_DIR = Path(os.environ.get("KZ_WORK_ROOT", "outputs")) / "water_dams_forensic/phase2"
S13_DIR = Path(os.environ.get("KZ_WORK_ROOT", "outputs")) / "stage13_ps_ccd_water_dams"

ORIGIN_SHIFT = 20037508.342789244


def lonlat_to_merc(lon: float, lat: float) -> tuple[float, float]:
    mx = lon * ORIGIN_SHIFT / 180.0
    my = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) / (math.pi / 180.0) * ORIGIN_SHIFT / 180.0
    return mx, my


def merc_arr_to_utm(mx_bounds: list[float], epsg: int) -> tuple[float, float, float, float]:
    """Convert merc_bounds [mx0, my0, mx1, my1] to WGS84 then UTM extent."""
    mx0, my0, mx1, my1 = mx_bounds
    to_ll = lambda mx, my: (
        (mx / ORIGIN_SHIFT) * 180.0,
        180.0 / math.pi * (2.0 * math.atan(math.exp((my / ORIGIN_SHIFT) * math.pi)) - math.pi / 2.0),
    )
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    x0, y0 = tr(*to_ll(mx0, my0))
    x1, y1 = tr(*to_ll(mx1, my1))
    return x0, x1, y0, y1


def crop_rgb_merc(meta_entry: dict, target_ll_bbox: list[float]) -> tuple[np.ndarray, list[float]]:
    """Crop native-resolution Esri RGB to target_ll_bbox [lon0, lat0, lon1, lat1]."""
    img = np.asarray(Image.open(meta_entry["png"]).convert("RGB"))
    h, w = img.shape[:2]
    mx0, my0, mx1, my1 = meta_entry["merc_bounds"]
    bx0, by0 = lonlat_to_merc(target_ll_bbox[0], target_ll_bbox[1])
    bx1, by1 = lonlat_to_merc(target_ll_bbox[2], target_ll_bbox[3])
    px0 = max(0, int(round((bx0 - mx0) / (mx1 - mx0) * w)))
    px1 = min(w, int(round((bx1 - mx0) / (mx1 - mx0) * w)))
    py0 = max(0, int(round((my1 - by1) / (my1 - my0) * h)))
    py1 = min(h, int(round((my1 - by0) / (my1 - my0) * h)))
    cm_x0 = mx0 + (px0 / w) * (mx1 - mx0)
    cm_x1 = mx0 + (px1 / w) * (mx1 - mx0)
    cm_y1 = my1 - (py0 / h) * (my1 - my0)
    cm_y0 = my1 - (py1 / h) * (my1 - my0)
    return img[py0:py1, px0:px1], [cm_x0, cm_y0, cm_x1, cm_y1]


def poly_mask(geom: Any, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    out = np.zeros(len(pts), dtype=bool)
    polys = []
    if geom.geom_type == "Polygon":
        polys = [geom]
    elif hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if g.geom_type == "Polygon"]
    for pg in polys:
        if pg.is_empty:
            continue
        m = MplPath(np.asarray(pg.exterior.coords)).contains_points(pts)
        for hole in pg.interiors:
            m &= ~MplPath(np.asarray(hole.coords)).contains_points(pts)
        out |= m
    return out.reshape(len(ys), len(xs))


def to_merc_poly(pts_ll: list[list[float]]) -> np.ndarray:
    return np.asarray([lonlat_to_merc(p[0], p[1]) for p in pts_ll])


def grid_ll_merc(xs_utm: np.ndarray, ys_utm: np.ndarray, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D arrays (mx, my) in Web Mercator for UTM grid centers."""
    tr_ll = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True).transform
    xx, yy = np.meshgrid(xs_utm, ys_utm)
    lons, lats = tr_ll(xx, yy)
    mx = lons * ORIGIN_SHIFT / 180.0
    my = np.log(np.tan((90.0 + lats) * math.pi / 360.0)) * ORIGIN_SHIFT / math.pi
    return mx, my


def add_scale_bar_merc(ax: plt.Axes, m_len: float, lat_deg: float, loc: str = "bl", color: str = "white") -> None:
    merc_len = m_len / math.cos(math.radians(lat_deg))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = x1 - x0
    dy = y1 - y0
    bx = x0 + 0.04 * dx if "l" in loc else x1 - 0.04 * dx - merc_len
    by = y0 + 0.055 * dy
    ax.plot([bx, bx + merc_len], [by, by], color="black", lw=4.5, solid_capstyle="butt", zorder=20)
    ax.plot([bx, bx + merc_len], [by, by], color=color, lw=2.3, solid_capstyle="butt", zorder=21)
    lbl = f"{int(m_len)} m" if m_len < 1000 else f"{m_len/1000:.1f} km"
    ax.text(bx + merc_len / 2.0, by + 0.025 * dy, lbl, color=color, fontsize=8, fontweight="bold",
            ha="center", va="bottom", zorder=22,
            bbox=dict(boxstyle="round,pad=0.14", fc="black", ec="none", alpha=0.55))


def sample_crest_profile(
    crest_utm: LineString,
    body_utm: Polygon,
    fail_utm: Polygon,
    xs: np.ndarray,
    ys: np.ndarray,
    vel_a: np.ndarray,
    coh_a: np.ndarray,
    vel_b: np.ndarray | None = None,
    step_m: float = 25.0,
    rad_m: float = 25.0,
) -> pd.DataFrame:
    total_len = crest_utm.length
    s_vals = np.arange(0.0, total_len + 1e-6, step_m)
    xx, yy = np.meshgrid(xs, ys)
    in_body = poly_mask(body_utm, xs, ys)
    in_fail = poly_mask(fail_utm, xs, ys)
    rows = []
    for s in s_vals:
        pt = crest_utm.interpolate(min(s, total_len))
        d = np.hypot(xx - pt.x, yy - pt.y)
        m = (d <= rad_m) & in_body & np.isfinite(vel_a) & np.isfinite(coh_a) & (coh_a >= 0.35)
        m_fail = (d <= max(rad_m, 40.0)) & in_fail & np.isfinite(vel_a) & (coh_a >= 0.35)
        use = m_fail if (fail_utm.distance(pt) <= 15.0 and m_fail.sum() >= 2) else m
        v1 = float(np.nanmedian(vel_a[use])) if use.sum() >= 1 else np.nan
        c1 = float(np.nanmedian(coh_a[use])) if use.sum() >= 1 else np.nan
        v2 = float(np.nanmedian(vel_b[use])) if (vel_b is not None and use.sum() >= 1 and np.isfinite(vel_b[use]).any()) else np.nan
        rows.append({
            "chain_m": round(float(s), 1),
            "vel1": v1,
            "vel2": v2,
            "coh": c1,
            "is_fail": bool(fail_utm.distance(pt) <= 15.0),
            "n_px": int(use.sum()),
        })
    return pd.DataFrame(rows)


def compute_site(sid: str, vp: dict[str, Any]) -> dict[str, Any]:
    epsg = int(vp["epsg"])
    event_date = vp["event_date"]
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    crest_ll = vp["crest_lonlat"]
    body_ll = vp["body_poly_lonlat"]
    fail_list_ll = vp.get("fail_polys_lonlat", [vp["fail_poly_lonlat"]])

    crest_utm = shp_transform(to_utm, LineString(crest_ll))
    body_utm = shp_transform(to_utm, Polygon(body_ll))
    fail_utm = unary_union([shp_transform(to_utm, Polygon(p)) for p in fail_list_ll])
    intact_utm = body_utm.difference(fail_utm.buffer(15.0))

    # Load SBAS (prefer 2D if available)
    u2 = P2_DIR / "kaggle_outputs" / sid / "unzipped"
    has_2d = (u2 / f"{sid}_sbas_2d_12m.nc").exists()
    if has_2d:
        with h5py.File(u2 / f"{sid}_sbas_2d_12m.nc", "r") as ds:
            vel_main = _read_nc_var(ds, "vel_up_mmyr").astype(np.float32)
            vel_sec = _read_nc_var(ds, "vel_ew_mmyr").astype(np.float32)
            coh_main = np.minimum(_read_nc_var(ds, "coh_asc").astype(np.float32),
                                  _read_nc_var(ds, "coh_desc").astype(np.float32))
            disp_main = _read_nc_var(ds, "disp_up_mm").astype(np.float32)
            dates = _read_nc_dates(ds)
            xs = np.asarray(ds["x"][()], dtype=np.float64)
            ys = np.asarray(ds["y"][()], dtype=np.float64)
        vel_label = "Vertical velocity (Up) [mm/yr]"
        sec_label = "East–West velocity (+E) [mm/yr]"
    else:
        with h5py.File(u2 / f"{sid}_ASC_full_12m.nc", "r") as ds:
            vel_main = _read_nc_var(ds, "vel_los_mmyr").astype(np.float32)
            vel_sec = None
            coh_main = _read_nc_var(ds, "mean_coh").astype(np.float32)
            disp_main = _read_nc_var(ds, "disp_los_mm").astype(np.float32)
            dates = _read_nc_dates(ds)
            xs = np.asarray(ds["x"][()], dtype=np.float64)
            ys = np.asarray(ds["y"][()], dtype=np.float64)
        vel_label = "ASC LOS velocity [mm/yr]"
        sec_label = None

    # Load S2 water mask to remove any persistent reservoir edge inside body_poly
    s2m = np.load(P2_DIR / "env_data" / f"s2_water_mask_{sid}.npz")
    wf_src = s2m["water_freq"]
    wx, wy = s2m["x_utm"], s2m["y_utm"]
    ix_w = np.clip(np.searchsorted(wx, xs), 0, len(wx) - 1)
    # wy is descending
    iy_w = np.clip(np.abs(wy[:, None] - ys[None, :]).argmin(axis=0), 0, len(wy) - 1)
    water_on_sbas = wf_src[np.ix_(iy_w, ix_w)]
    dry_mask = ~np.isfinite(water_on_sbas) | (water_on_sbas < 0.50)

    body_mask = poly_mask(body_utm, xs, ys) & dry_mask
    fail_mask = poly_mask(fail_utm, xs, ys) & dry_mask
    intact_mask = poly_mask(intact_utm, xs, ys) & dry_mask if not intact_utm.is_empty else (body_mask & ~fail_mask)
    good_coh = np.isfinite(coh_main) & (coh_main >= 0.35) & np.isfinite(vel_main)

    f_valid = fail_mask & good_coh
    i_valid = intact_mask & good_coh
    b_valid = body_mask & good_coh

    # SBAS summary stats strictly inside verified polygons
    sbas_stats = {
        "has_2d": has_2d,
        "vel_label": vel_label,
        "n_body_px": int(b_valid.sum()),
        "n_fail_px": int(f_valid.sum()),
        "n_intact_px": int(i_valid.sum()),
        "body_coh_med": round(float(np.nanmedian(coh_main[body_mask])), 4) if body_mask.any() else None,
        "fail_coh_med": round(float(np.nanmedian(coh_main[fail_mask])), 4) if fail_mask.any() else None,
        "fail_vel_med": round(float(np.nanmedian(vel_main[f_valid])), 2) if f_valid.any() else None,
        "fail_vel_p10": round(float(np.nanpercentile(vel_main[f_valid], 10)), 2) if f_valid.any() else None,
        "fail_vel_p90": round(float(np.nanpercentile(vel_main[f_valid], 90)), 2) if f_valid.any() else None,
        "intact_vel_med": round(float(np.nanmedian(vel_main[i_valid])), 2) if i_valid.any() else None,
        "intact_vel_p10": round(float(np.nanpercentile(vel_main[i_valid], 10)), 2) if i_valid.any() else None,
        "intact_vel_p90": round(float(np.nanpercentile(vel_main[i_valid], 90)), 2) if i_valid.any() else None,
        "delta_fail_minus_intact": round(
            float(np.nanmedian(vel_main[f_valid]) - np.nanmedian(vel_main[i_valid])), 2
        ) if (f_valid.any() and i_valid.any()) else None,
    }
    if has_2d and vel_sec is not None:
        sbas_stats["fail_ew_med"] = round(float(np.nanmedian(vel_sec[f_valid])), 2) if f_valid.any() else None
        sbas_stats["intact_ew_med"] = round(float(np.nanmedian(vel_sec[i_valid])), 2) if i_valid.any() else None

    ts_fail = np.nanmedian(disp_main[:, f_valid], axis=1) if f_valid.any() else np.full(len(dates), np.nan)
    ts_intact = np.nanmedian(disp_main[:, i_valid], axis=1) if i_valid.any() else np.full(len(dates), np.nan)
    if np.isfinite(ts_fail[0]):
        ts_fail = ts_fail - ts_fail[0]
    if np.isfinite(ts_intact[0]):
        ts_intact = ts_intact - ts_intact[0]

    # PS-InSAR & CCD (Stage 13) inside verified polygons
    ps_stats = {}
    ccd_stats = {}
    ps_pts = None
    ccd_ts = None
    s13_u = S13_DIR / "kaggle_outputs" / sid / "unzipped"
    if (s13_u / f"{sid}_ASC_ps_fullres.nc").exists():
        with h5py.File(s13_u / f"{sid}_ASC_ps_fullres.nc", "r") as dsp:
            px = np.asarray(dsp["x"][()], dtype=np.float64)
            py = np.asarray(dsp["y"][()], dtype=np.float64)
            pv = _read_nc_var(dsp, "vel_los_mmyr").astype(np.float32)
            pc = _read_nc_var(dsp, "coherence").astype(np.float32)
        pb = poly_mask(body_utm, px, py)
        pf = poly_mask(fail_utm, px, py)
        pi = poly_mask(intact_utm, px, py) if not intact_utm.is_empty else (pb & ~pf)
        p_ok = np.isfinite(pv) & np.isfinite(pc) & (pc >= 0.50)
        ps_stats = {
            "orbit": "ASC",
            "n_ps_body": int((pb & p_ok).sum()),
            "n_ps_fail": int((pf & p_ok).sum()),
            "n_ps_intact": int((pi & p_ok).sum()),
            "fail_vel_med": round(float(np.nanmedian(pv[pf & p_ok])), 2) if (pf & p_ok).any() else None,
            "fail_vel_min": round(float(np.nanmin(pv[pf & p_ok])), 2) if (pf & p_ok).any() else None,
            "fail_vel_max": round(float(np.nanmax(pv[pf & p_ok])), 2) if (pf & p_ok).any() else None,
            "intact_vel_med": round(float(np.nanmedian(pv[pi & p_ok])), 2) if (pi & p_ok).any() else None,
            "delta_fail_minus_intact": round(
                float(np.nanmedian(pv[pf & p_ok]) - np.nanmedian(pv[pi & p_ok])), 2
            ) if ((pf & p_ok).any() and (pi & p_ok).any()) else None,
        }
        iy_p, ix_p = np.where(pb & p_ok)
        ps_pts = (px[ix_p], py[iy_p], pv[iy_p, ix_p], pc[iy_p, ix_p])

    if (s13_u / f"{sid}_ASC_ccd_8m.npz").exists():
        cz = np.load(s13_u / f"{sid}_ASC_ccd_8m.npz")
        cx, cy = cz["x_utm"], cz["y_utm"]
        cseq = cz["coh_seq"]
        rep_d = [str(d)[:10] for d in cz["rep_dates"]]
        keep = np.array([d < event_date for d in rep_d])
        cseq = cseq[keep]
        rep_d = [d for d, k in zip(rep_d, keep) if k]
        cb = poly_mask(body_utm, cx, cy)
        cf = poly_mask(fail_utm, cx, cy)
        ci = poly_mask(intact_utm, cx, cy) if not intact_utm.is_empty else (cb & ~cf)
        c_fail_t = np.nanmedian(cseq[:, cf], axis=1) if cf.any() else np.full(len(rep_d), np.nan)
        c_int_t = np.nanmedian(cseq[:, ci], axis=1) if ci.any() else np.full(len(rep_d), np.nan)
        delta_t = c_fail_t - c_int_t
        days_to_ev = np.array([(np.datetime64(event_date) - np.datetime64(d)).astype(int) for d in rep_d])
        base = days_to_ev >= 61
        b_mu, b_sd = float(np.nanmean(delta_t[base])), float(np.nanstd(delta_t[base]))
        def _zd(dmax):
            m = days_to_ev <= dmax
            if not m.any() or b_sd < 1e-6:
                return None
            return round((float(np.nanmean(delta_t[m])) - b_mu) / b_sd, 2)
        ccd_stats = {
            "orbit": "ASC",
            "n_pairs": len(rep_d),
            "last_date": rep_d[-1] if rep_d else None,
            "base_delta_mean": round(b_mu, 4),
            "base_delta_std": round(b_sd, 4),
            "z_drop_14d": _zd(14),
            "z_drop_30d": _zd(30),
            "z_drop_60d": _zd(60),
            "fail_coh_med": round(float(np.nanmedian(c_fail_t)), 3),
            "intact_coh_med": round(float(np.nanmedian(c_int_t)), 3),
        }
        ccd_ts = (rep_d, c_fail_t, c_int_t, delta_t, b_mu, b_sd)

    # Profile along crest
    prof = sample_crest_profile(crest_utm, body_utm, fail_utm, xs, ys, vel_main, coh_main, vel_sec)
    # ERA5
    era = pd.read_csv(P2_DIR / "env_data" / f"era5_{sid}.csv")
    era["date"] = pd.to_datetime(era["date"])
    era = era[era["date"] <= pd.Timestamp(event_date)]
    r30_ev = float(era["precip_30d_mm"].iloc[-1])
    r30_pct = float((era["precip_30d_mm"] <= r30_ev).mean() * 100.0)
    r7_ev = float(era["precipitation_sum"].tail(7).sum())

    return {
        "sid": sid,
        "vp": vp,
        "epsg": epsg,
        "event_date": event_date,
        "sbas_stats": sbas_stats,
        "ps_stats": ps_stats,
        "ccd_stats": ccd_stats,
        "rain": {"r30_ev_mm": round(r30_ev, 1), "r30_pct": round(r30_pct, 1), "r7_ev_mm": round(r7_ev, 1)},
        "era_df": era,
        "dates": dates,
        "ts_fail": ts_fail,
        "ts_intact": ts_intact,
        "prof": prof,
        "grid": (xs, ys, vel_main, vel_sec, coh_main, body_mask, fail_mask),
        "ps_pts": ps_pts,
        "ccd_ts": ccd_ts,
    }


def plot_journal_figure(res: dict[str, Any], cfg_plot: dict[str, Any]) -> Path:
    sid = res["sid"]
    vp = res["vp"]
    epsg = res["epsg"]
    ev_dt = pd.Timestamp(res["event_date"])
    lat_c = np.mean([p[1] for p in vp["crest_lonlat"]])

    # Load clean light journal style
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    fig = plt.figure(figsize=(14.5, 9.2), dpi=220, facecolor="white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.05, 0.95],
                           hspace=0.30, wspace=0.22, left=0.055, right=0.96, top=0.89, bottom=0.07)

    # Panel A: Pre-failure native Esri RGB + CLEAN dam-body-ONLY SBAS velocity (Xie-style!)
    axA = fig.add_subplot(gs[0, 0])
    pre_crop, pre_mb = crop_rgb_merc(cfg_plot["pre_meta"], cfg_plot["map_bbox"])
    axA.imshow(pre_crop, extent=[pre_mb[0], pre_mb[2], pre_mb[1], pre_mb[3]], interpolation="nearest", zorder=1)

    xs, ys, vel_main, vel_sec, coh_main, body_mask, fail_mask = res["grid"]
    mx_g, my_g = grid_ll_merc(xs, ys, epsg)
    vmax = cfg_plot["vmax"]
    v_show = np.where(body_mask & np.isfinite(vel_main) & (coh_main >= 0.35), vel_main, np.nan)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = axA.pcolormesh(mx_g, my_g, v_show, cmap="RdBu", norm=norm, alpha=0.88, shading="auto", zorder=3)

    # Overlay discrete PS points if available (small crisp dots inside dam body ONLY)
    if res["ps_pts"] is not None and len(res["ps_pts"][0]) > 0:
        tr_ll = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True).transform
        px, py, pv, _ = res["ps_pts"]
        plons, plats = tr_ll(px, py)
        pmx = plons * ORIGIN_SHIFT / 180.0
        pmy = np.log(np.tan((90.0 + plats) * math.pi / 360.0)) * ORIGIN_SHIFT / math.pi
        axA.scatter(pmx, pmy, c=pv, cmap="RdBu", norm=norm, s=11, edgecolors="black", linewidths=0.35, zorder=5,
                    label=f"PS scatterers (n={len(pv)})")

    b_m = to_merc_poly(vp["body_poly_lonlat"] + [vp["body_poly_lonlat"][0]])
    f_list_m = [to_merc_poly(fp + [fp[0]]) for fp in vp.get("fail_polys_lonlat", [vp["fail_poly_lonlat"]])]
    axA.plot(b_m[:, 0], b_m[:, 1], color="#111111", lw=1.1, ls="-", zorder=6, label="Dam body")
    for fi, f_m in enumerate(f_list_m):
        axA.plot(f_m[:, 0], f_m[:, 1], color="#d50000", lw=2.0, zorder=7,
                 label=("Failure/breach zone" if fi == 0 else None))
    if "spillway_poly_lonlat" in vp:
        s_m = to_merc_poly(vp["spillway_poly_lonlat"] + [vp["spillway_poly_lonlat"][0]])
        axA.plot(s_m[:, 0], s_m[:, 1], color="#ff9100", lw=1.6, ls="--", zorder=7,
                 label=cfg_plot.get("spillway_label", "Concrete spillway"))

    # Reference anchor
    ref_ll = P2_MAN["sites"][sid]["ref_lonlat"]
    rmx, rmy = lonlat_to_merc(*ref_ll)
    if pre_mb[0] <= rmx <= pre_mb[2] and pre_mb[1] <= rmy <= pre_mb[3]:
        axA.scatter([rmx], [rmy], marker="s", s=55, fc="#ffd600", ec="black", lw=1.0, zorder=8, label="Ref anchor")

    axA.set_xlim(pre_mb[0], pre_mb[2]); axA.set_ylim(pre_mb[1], pre_mb[3])
    axA.set_xticks([]); axA.set_yticks([])
    axA.set_aspect("equal")
    add_scale_bar_merc(axA, cfg_plot["scale_m"], lat_c, loc="bl")
    cb = fig.colorbar(im, ax=axA, fraction=0.04, pad=0.015)
    cb.set_label(res["sbas_stats"]["vel_label"], fontsize=8.5)
    axA.set_title(f"A. Pre-failure ({cfg_plot['pre_label']}) — Dam Body InSAR", fontweight="bold", fontsize=9.8)
    axA.legend(loc=cfg_plot.get("legend_loc", "upper right"), fontsize=6.8, framealpha=0.90)

    # Panel B: POST-failure zoom inset proving exact breach geometry!
    axB = fig.add_subplot(gs[0, 1])
    post_crop, post_mb = crop_rgb_merc(cfg_plot["post_meta"], cfg_plot["post_bbox"])
    axB.imshow(post_crop, extent=[post_mb[0], post_mb[2], post_mb[1], post_mb[3]], interpolation="nearest")
    for fi, f_m in enumerate(f_list_m):
        axB.plot(f_m[:, 0], f_m[:, 1], color="#ff1744", lw=2.2, zorder=6,
                 label=("Verified breach/failure zone" if fi == 0 else None))
    axB.plot(b_m[:, 0], b_m[:, 1], color="#00e5ff", lw=1.0, ls="--", zorder=5, label="Dam body (pre-failure)")
    if "spillway_poly_lonlat" in vp:
        s_m = to_merc_poly(vp["spillway_poly_lonlat"] + [vp["spillway_poly_lonlat"][0]])
        axB.plot(s_m[:, 0], s_m[:, 1], color="#ff9100", lw=1.6, ls="--", zorder=6,
                 label=cfg_plot.get("spillway_label", "Concrete spillway"))
    axB.set_xlim(post_mb[0], post_mb[2]); axB.set_ylim(post_mb[1], post_mb[3])
    axB.set_aspect("equal")
    add_scale_bar_merc(axB, cfg_plot["post_scale_m"], lat_c, loc="bl")
    axB.set_title(f"B. Post-failure ({cfg_plot['post_label']})", fontweight="bold", fontsize=9.8)
    axB.legend(loc=cfg_plot.get("post_legend_loc", "upper right"), fontsize=7.0, framealpha=0.88)
    axB.set_xticks([]); axB.set_yticks([])

    # Panel C: Along-crest deformation profile with verified failure zone(s) + landmark labels
    axC = fig.add_subplot(gs[1, 0])
    pf = res["prof"]
    # Shade all contiguous failure spans
    spans = []
    if "fail_spans_m" in cfg_plot:
        spans = cfg_plot["fail_spans_m"]
    else:
        in_s = False
        s0 = 0.0
        prev = 0.0
        for _, r in pf.iterrows():
            if r["is_fail"] and not in_s:
                s0 = float(r["chain_m"]); in_s = True
            elif not r["is_fail"] and in_s:
                spans.append((s0, prev)); in_s = False
            prev = float(r["chain_m"])
        if in_s:
            spans.append((s0, prev))
    for si, (fs0, fs1) in enumerate(spans):
        axC.axvspan(fs0, fs1, color="#ffebee", alpha=0.95, zorder=0,
                    label=("Verified failure/breach zone" if si == 0 else None))
        axC.axvline(fs0, color="#d50000", lw=0.9, ls="--", alpha=0.7)
        axC.axvline(fs1, color="#d50000", lw=0.9, ls="--", alpha=0.7)
    axC.axhline(0, color="#666666", lw=0.8, ls=":")
    axC.plot(pf["chain_m"], pf["vel1"], "-o", color="#1565c0", ms=3.2, lw=1.4, label=res["sbas_stats"]["vel_label"], zorder=3)
    if res["sbas_stats"]["has_2d"]:
        axC.plot(pf["chain_m"], pf["vel2"], "-s", color="#ef6c00", ms=2.6, lw=1.1, alpha=0.9, label="EW velocity (+E) [mm/yr]", zorder=2)
    axC.set_xlabel("Distance along dam crest [m]")
    axC.set_ylabel("Velocity [mm/yr]")
    axC.grid(True, alpha=0.25)

    axC2 = axC.twinx()
    axC2.plot(pf["chain_m"], pf["coh"], color="#2e7d32", lw=1.0, ls=":", alpha=0.75, label="Coherence")
    axC2.set_ylim(0, 1.0)
    axC2.set_ylabel("Mean coherence", color="#2e7d32")
    axC2.tick_params(axis="y", labelcolor="#2e7d32")

    for lx, ltxt in cfg_plot.get("landmarks", []):
        axC.text(lx, 0.96, ltxt, transform=axC.get_xaxis_transform(), ha="center", va="top",
                 fontsize=7, color="#333333", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cccccc", alpha=0.88))

    l1, lb1 = axC.get_legend_handles_labels()
    l2, lb2 = axC2.get_legend_handles_labels()
    axC.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.0, framealpha=0.9)
    axC.set_title("C. Along-Crest Profile (Dam Body Only, coh ≥ 0.35)", fontweight="bold")

    # Panel D: Time series (TRUE failure zone vs intact dam body) + ERA5 30d rain (+ CCD inset info)
    axD = fig.add_subplot(gs[1, 1])
    dts = pd.to_datetime(res["dates"])
    era = res["era_df"]
    axD_r = axD.twinx()
    axD_r.fill_between(era["date"], 0, era["precip_30d_mm"], color="#90caf9", alpha=0.35, label="ERA5 30d rain [mm]", zorder=0)
    axD_r.set_ylabel("ERA5 30-day rain [mm]", color="#1565c0")
    axD_r.tick_params(axis="y", labelcolor="#1565c0")
    axD.set_zorder(axD_r.get_zorder() + 1)
    axD.patch.set_visible(False)

    axD.axhline(0, color="#666666", lw=0.7, ls=":")
    axD.plot(dts, res["ts_intact"], color="#37474f", lw=1.35, label=f"Intact body (n={res['sbas_stats']['n_intact_px']} px)")
    axD.plot(dts, res["ts_fail"], color="#c62828", lw=1.65, marker="o", ms=2.4,
             label=f"Failure zone (n={res['sbas_stats']['n_fail_px']} px)")
    axD.axvline(ev_dt, color="#111111", lw=1.5, ls="--", label=f"Failure ({res['event_date']})")
    axD.set_ylabel("Cumulative displacement [mm]")
    axD.grid(True, alpha=0.22)
    axD.tick_params(axis="x", rotation=20)

    # Compact factual stats box (never print raw None!)
    def _fmt(v, unit=""):
        return "—" if v is None else f"{v}{unit}"
    st = res["sbas_stats"]
    ps = res["ps_stats"]
    cc = res["ccd_stats"]
    lines = [
        f"SBAS fail med: {_fmt(st['fail_vel_med'], ' mm/yr')} (intact: {_fmt(st['intact_vel_med'])})",
        f"Δ (fail − intact): {_fmt(st['delta_fail_minus_intact'], ' mm/yr')}",
    ]
    if ps:
        lines.append(f"PS (no Goldstein): fail n={ps['n_ps_fail']} ({_fmt(ps['fail_vel_med'])}) | intact n={ps['n_ps_intact']} ({_fmt(ps['intact_vel_med'])})")
    if cc:
        lines.append(f"12d CCD z_drop: 14d={_fmt(cc['z_drop_14d'])} | 30d={_fmt(cc['z_drop_30d'])}")
    lines.append(f"ERA5 30d rain at event: {res['rain']['r30_ev_mm']} mm ({res['rain']['r30_pct']}%)")
    axD.text(0.02, 0.03, "\n".join(lines), transform=axD.transAxes, fontsize=7.0, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.92))

    h1, lb1 = axD.get_legend_handles_labels()
    h2, lb2 = axD_r.get_legend_handles_labels()
    axD.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.0, framealpha=0.9)
    axD.set_title("D. Pre-Failure Displacement & Hydrological Load", fontweight="bold")

    fig.suptitle(f"{cfg_plot['title']}  |  Failure: {res['event_date']}  |  Manually Verified Geometry",
                 fontsize=11.4, fontweight="bold", y=0.955)
    out_png = FIG / f"fig_{sid}_journal.png"
    fig.savefig(out_png, dpi=220, facecolor="white")
    plt.close(fig)
    return out_png


def main() -> None:
    verified = json.loads((OUT / "verified_polygons.json").read_text())
    swa_post_key = sorted(k for k in POST_META if k.startswith("swa_dam_post_"))[-1]

    plot_cfgs = {
        "edenville_2020": {
            "title": "Edenville Dam (Wixom Lake, MI, USA) — SE East Embankment Static Liquefaction",
            "pre_meta": HIRES_META["edenville_full_pre_wb"],
            "pre_label": "WB 2020-04-29, z=17",
            "post_meta": HIRES_META["edenville_se_post_wb"],
            "post_label": "WB 2021-06-09, z=18",
            "map_bbox": [-84.3982, 43.8112, -84.3735, 43.8190],
            "post_bbox": [-84.3788, 43.8116, -84.3738, 43.8162],
            "vmax": 15.0, "scale_m": 250, "post_scale_m": 100,
            "legend_loc": "upper right",
            "post_legend_loc": "upper right",
            "spillway_label": "Tittabawassee spillway (intact)",
            "landmarks": [(585, "Tobacco\nspillway"), (760, "M-30"), (1540, "Tittabawassee\nspillway"), (1800, "SE breach")],
        },
        "toddbrook_2019": {
            "title": "Toddbrook Reservoir Dam (UK) — Auxiliary Stepped Spillway Collapse",
            "pre_meta": HIRES_META["toddbrook_pre_wb_z19"],
            "pre_label": "WB 2019-07-17, z=19",
            "post_meta": HIRES_META["toddbrook_post2020_wb_z19"],
            "post_label": "WB 2020-04-29 shadow-free, z=19",
            "map_bbox": [-1.9912, 53.3254, -1.9877, 53.3280],
            "post_bbox": [-1.9912, 53.3254, -1.9877, 53.3280],
            "vmax": 15.0, "scale_m": 100, "post_scale_m": 50,
            "legend_loc": "upper right",
            "post_legend_loc": "upper left",
            "landmarks": [(165, "1970 stepped\nconcrete spillway")],
        },
        "swar_chaung_2018": {
            "title": "Swa Dam / Swar Chaung (Myanmar) — Duck-Bill Spillway Collapse",
            "pre_meta": HIRES_META["swar_full_pre_wb_z17"],
            "pre_label": "WB 2018-08-15, z=17",
            "post_meta": HIRES_META["swar_sp_post_gsat"],
            "post_label": "Google Sat post-breach, z=18",
            "map_bbox": [96.1972, 19.1930, 96.2082, 19.2084],
            "post_bbox": [96.1981, 19.2036, 96.2032, 19.2084],
            "vmax": 18.0, "scale_m": 250, "post_scale_m": 100,
            "legend_loc": "center left",
            "post_legend_loc": "upper right",
            "landmarks": [(350, "Duck-bill\nspillway"), (1680, "Outlet")],
        },
        "spencer_2019": {
            "title": "Spencer Dam (Niobrara River, NE, USA) — Two Overtopping Earthen Dike Breaches",
            "pre_meta": HIRES_META["spencer_pre_wb"],
            "pre_label": "WB 2019-03-13, z=17",
            "post_meta": HIRES_META["spencer_post_gsat"],
            "post_label": "Google Sat post-breach, z=17",
            "map_bbox": [-98.6648, 42.8006, -98.6546, 42.8104],
            "post_bbox": [-98.6648, 42.8006, -98.6546, 42.8104],
            "vmax": 20.0, "scale_m": 250, "post_scale_m": 250,
            "legend_loc": "upper left",
            "post_legend_loc": "upper left",
            "spillway_label": "Concrete spillway (survived)",
            "landmarks": [(400, "South main\ndike breach"), (875, "North dike\nbreach"), (1055, "Spillway\n(intact)")],
        },
    }

    summary = {}
    rows = []
    for sid in ("edenville_2020", "toddbrook_2019", "swar_chaung_2018", "spencer_2019"):
        res = compute_site(sid, verified[sid])
        png = plot_journal_figure(res, plot_cfgs[sid])
        summary[sid] = {
            "event_date": res["event_date"],
            "note": verified[sid]["note"],
            "sbas": res["sbas_stats"],
            "ps_insar": res["ps_stats"],
            "ccd_12d": res["ccd_stats"],
            "rain": res["rain"],
            "figure": str(png),
        }
        rows.append({
            "site": sid,
            "event_date": res["event_date"],
            "mode_2d": res["sbas_stats"]["has_2d"],
            "n_body_px": res["sbas_stats"]["n_body_px"],
            "n_fail_px": res["sbas_stats"]["n_fail_px"],
            "body_coh_med": res["sbas_stats"]["body_coh_med"],
            "sbas_fail_med_mmyr": res["sbas_stats"]["fail_vel_med"],
            "sbas_intact_med_mmyr": res["sbas_stats"]["intact_vel_med"],
            "sbas_delta_mmyr": res["sbas_stats"]["delta_fail_minus_intact"],
            "ps_fail_n": res["ps_stats"].get("n_ps_fail"),
            "ps_fail_med": res["ps_stats"].get("fail_vel_med"),
            "ps_intact_n": res["ps_stats"].get("n_ps_intact"),
            "ps_intact_med": res["ps_stats"].get("intact_vel_med"),
            "ccd_z_drop_14d": res["ccd_stats"].get("z_drop_14d"),
            "ccd_z_drop_30d": res["ccd_stats"].get("z_drop_30d"),
            "rain_30d_ev_mm": res["rain"]["r30_ev_mm"],
            "rain_30d_pct": res["rain"]["r30_pct"],
        })
        pf_fail = res["prof"][res["prof"]["is_fail"]]
        fspan = (float(pf_fail["chain_m"].min()), float(pf_fail["chain_m"].max())) if len(pf_fail) else None
        print(f"=== {sid} (crest_len={res['prof']['chain_m'].max():.0f}m, fail_span={fspan}) ===")
        print("  SBAS:", res["sbas_stats"])
        print("  PS:  ", res["ps_stats"])
        print("  CCD: ", res["ccd_stats"])
        print("  FIG: ", png.name)

    pd.DataFrame(rows).to_csv(OUT / "verified_metrics.csv", index=False)
    (OUT / "verified_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved verified_metrics.csv & verified_summary.json in {OUT}")


if __name__ == "__main__":
    main()
