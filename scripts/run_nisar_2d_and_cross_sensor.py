"""2026 NISAR L-Band 2D SBAS (Aktogay ASC+DESC) & Cross-Sensor 2D (Kostanay S1 DESC + NISAR ASC).

Closes two major 2026 scientific questions at 0 HyP3 credits:
  1. Aktogay (2D L-band vs 2D C-band + IPS Cal/Val):
     - Compares `RAW + linear`, `RAW + quadratic`, `(UNW - IPS) + linear`, `(UNW - IPS) + quadratic`
       referenced strictly to broad natural steppe (resolving industrial-target IPS referencing bias).
     - Streams BOTH `NISAR DESC 135` (13 pairs) and `NISAR ASC 170` (12 pairs) to build a true
       2D L-band (`Up-Down` + `East-West`) cumulative displacement field and cross-check it against
       Sentinel-1 2D (`ASC+DESC`) on Aktogay TSF Dam & Open Pit.
  2. Kostanay (Cross-Sensor 2D solving ESA's 1D-only Sentinel-1 coverage!):
     - Streams `NISAR ASC Path 84` (13 pairs, Jun-Dec 2026) over Kostanay SSGPO + Karatomar,
       runs SBAS + quadratic deramp, and combines `Sentinel-1 DESC P166` + `NISAR ASC 84`
       into cross-sensor 2D (`Up-Down` + `East-West`) to test whether SSGPO's western crest arc
       is vertical consolidation vs westward horizontal sliding.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import asf_search as asf
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.ndimage import zoom
from shapely.geometry import shape as shp_shape
from shapely.ops import transform as shp_transform

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kz_insar.auth import get_earthdata_auth
from kz_insar.network import decompose_asc_desc_2d
from kz_insar.streaming import HTTPRangeFile

RAD_TO_MM = 238.4 / (4.0 * np.pi)  # NISAR L-band ~238.4 mm wavelength


def parse_nisar_dates(fname: str) -> Optional[Tuple[str, str]]:
    m = re.findall(r"(\d{8})T\d{6}", fname)
    if len(m) >= 4:
        return m[0], m[2]
    if len(m) >= 2:
        return m[0], m[1]
    return None


def stream_nisar_track(
    point_wkt: str,
    bbox_wgs84: Tuple[float, float, float, float],
    track: int,
    flight_dir: str,
    session,
    max_pairs: int = 16,
) -> Dict:
    """Search & stream all unique date pairs of one NISAR GUNW track over bbox_wgs84."""
    res = asf.search(
        dataset="NISAR",
        processingLevel="GUNW",
        intersectsWith=point_wkt,
        start="2026-06-01",
        end="2026-12-15",
        maxResults=150,
    )
    cand = [
        r for r in res
        if r.properties.get("pathNumber") == track
        and str(r.properties.get("flightDirection", "")).upper().startswith(flight_dir.upper()[:3])
    ]
    by_pair: Dict[Tuple[str, str], object] = {}
    for r in cand:
        fn = r.properties["fileName"]
        p = parse_nisar_dates(fn)
        if p and (p not in by_pair or fn > by_pair[p].properties["fileName"]):
            by_pair[p] = r

    sorted_pairs = sorted(by_pair.keys())[:max_pairs]
    print(f"  [NISAR {flight_dir} P{track}] unique pairs: {len(sorted_pairs)}")
    crops, used_pairs = [], []
    ref_shape, ref_meta = None, None
    base = "science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram"

    for p in sorted_pairs:
        url = by_pair[p].properties["url"]
        try:
            rf = HTTPRangeFile(url, session=session, block_size=2 * 1024 * 1024, max_blocks=24)
            with h5py.File(rf, "r") as h5:
                pol = "HH" if f"{base}/HH" in h5 else [k for k in h5[base].keys() if k in ("HH", "VV", "HV", "VH")][0]
                grp = h5[f"{base}/{pol}"]
                epsg = int(grp["projection"][()])
                xs = grp["xCoordinates"][:]
                ys = grp["yCoordinates"][:]
                tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
                x0, y0 = tr.transform(bbox_wgs84[0], bbox_wgs84[1])
                x1, y1 = tr.transform(bbox_wgs84[2], bbox_wgs84[3])
                ix = np.where((xs >= min(x0, x1)) & (xs <= max(x0, x1)))[0]
                iy = np.where((ys >= min(y0, y1)) & (ys <= max(y0, y1)))[0]
                if len(ix) < 20 or len(iy) < 20:
                    continue
                ix0, ix1, iy0, iy1 = int(ix[0]), int(ix[-1]) + 1, int(iy[0]), int(iy[-1]) + 1
                unw = grp["unwrappedPhase"][iy0:iy1, ix0:ix1].astype(np.float32)
                coh = grp["coherenceMagnitude"][iy0:iy1, ix0:ix1].astype(np.float32)
                cc = grp["connectedComponents"][iy0:iy1, ix0:ix1].astype(np.uint16)
                ips = grp["ionospherePhaseScreen"][iy0:iy1, ix0:ix1].astype(np.float32) if "ionospherePhaseScreen" in grp else np.full_like(unw, np.nan)
                c = {"epsg": epsg, "x": xs[ix0:ix1], "y": ys[iy0:iy1], "unw": unw, "coh": coh, "cc": cc, "ips": ips}
            if ref_shape is None:
                ref_shape = c["unw"].shape
                ref_meta = {k: c[k] for k in ("epsg", "x", "y")}
            elif c["unw"].shape != ref_shape:
                for k in ("unw", "coh", "ips"):
                    c[k] = zoom(np.nan_to_num(c[k], nan=0.0), (ref_shape[0] / c[k].shape[0], ref_shape[1] / c[k].shape[1]), order=1)
                c["cc"] = zoom(c["cc"], (ref_shape[0] / c["cc"].shape[0], ref_shape[1] / c["cc"].shape[1]), order=0)
            crops.append(c)
            used_pairs.append(p)
        except Exception as ex:
            print(f"    [WARN] {p} skipped: {ex}")

    unw_s = np.where(np.stack([c["cc"] for c in crops]) > 0, np.stack([c["unw"] for c in crops]), np.nan)
    ips_s = np.stack([c["ips"] for c in crops])
    coh_s = np.stack([c["coh"] for c in crops])
    xs_n, ys_n = ref_meta["x"], ref_meta["y"]
    dx_n, dy_n = abs(float(xs_n[1] - xs_n[0])), abs(float(ys_n[1] - ys_n[0]))
    tf_n = rasterio.transform.from_origin(float(xs_n.min()) - 0.5 * dx_n, float(ys_n.max()) + 0.5 * dy_n, dx_n, dy_n)
    return {
        "pairs": used_pairs,
        "unw": unw_s,
        "ips": ips_s,
        "coh": coh_s,
        "shape": ref_shape,
        "epsg": ref_meta["epsg"],
        "tf": tf_n,
    }


def invert_sbas(pairs: List[Tuple[str, str]], phase_rad: np.ndarray, coh: np.ndarray, ref_mask: np.ndarray) -> Tuple[List[str], np.ndarray]:
    dates = sorted(set([p[0] for p in pairs] + [p[1] for p in pairs]))
    d2i = {d: i for i, d in enumerate(dates)}
    M, H, W = phase_rad.shape
    N = len(dates)

    ref_s = phase_rad.copy()
    for m in range(M):
        rm = ref_mask & np.isfinite(ref_s[m]) & (coh[m] >= 0.35)
        if rm.sum() >= 20:
            ref_s[m] -= float(np.nanmedian(ref_s[m][rm]))
        elif np.isfinite(ref_s[m]).any():
            ref_s[m] -= float(np.nanmedian(ref_s[m]))

    A = np.zeros((M, N - 1), dtype=np.float64)
    for m, (d1, d2) in enumerate(pairs):
        i1, i2 = d2i[d1], d2i[d2]
        if i1 > 0:
            A[m, i1 - 1] = -1.0
        if i2 > 0:
            A[m, i2 - 1] = 1.0

    P = H * W
    valid = np.isfinite(ref_s) & (coh >= 0.20)
    Y = np.nan_to_num(ref_s, nan=0.0).reshape(M, P).astype(np.float64)
    V = valid.reshape(M, P)
    Wmat = np.where(valid, np.clip(coh, 0.05, 1.0) ** 2, 0.0).reshape(M, P).astype(np.float64)

    ts = np.full((N, H, W), np.nan, dtype=np.float32)
    ts[0] = 0.0
    r_full = int(np.linalg.matrix_rank(A))
    all_ok = V.all(axis=0)
    if all_ok.any():
        ts[1:].reshape(N - 1, P)[:, all_ok] = (np.linalg.pinv(A) @ Y[:, all_ok]).astype(np.float32)
    ts_flat = ts[1:].reshape(N - 1, P)
    for p in np.where((~all_ok) & (V.sum(axis=0) >= max(3, r_full)))[0]:
        vm = V[:, p]
        Ap = A[vm]
        if np.linalg.matrix_rank(Ap) < r_full:
            continue
        wp = np.sqrt(Wmat[vm, p])
        sol, *_ = np.linalg.lstsq(Ap * wp[:, None], Y[vm, p] * wp, rcond=None)
        ts_flat[:, p] = sol.astype(np.float32)
    return dates, ts * RAD_TO_MM


def deramp_2d(img: np.ndarray, mask: np.ndarray, order: int = 2) -> np.ndarray:
    H, W = img.shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    m = mask & np.isfinite(img)
    if m.sum() < 40:
        return img.copy()
    cols = [np.ones(m.sum()), xx[m], yy[m]]
    if order >= 2:
        cols += [xx[m] ** 2, xx[m] * yy[m], yy[m] ** 2]
    A = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(A, img[m], rcond=None)
    surf = c[0] + c[1] * xx + c[2] * yy
    if order >= 2:
        surf = surf + c[3] * (xx ** 2) + c[4] * (xx * yy) + c[5] * (yy ** 2)
    return (img - surf).astype(np.float32)


def rasterize_aoi(gj_path: Path, epsg: int, tf, shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    feats = json.loads(gj_path.read_text())["features"]
    return {
        f["properties"]["id"]: rasterize([(shp_transform(tr, shp_shape(f["geometry"])), 1)], out_shape=shape, transform=tf, fill=0, all_touched=False).astype(bool)
        for f in feats
    }


def reproj_to(src_arr, src_tf, src_epsg, dst_tf, dst_epsg, dst_shape):
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=src_arr.astype(np.float32), destination=dst,
        src_transform=src_tf, src_crs=f"EPSG:{src_epsg}",
        dst_transform=dst_tf, dst_crs=f"EPSG:{dst_epsg}",
        resampling=Resampling.bilinear, dst_nodata=np.nan,
    )
    return dst


def nearest_idx(dates: List[str], target: str) -> int:
    t0 = datetime.strptime(target, "%Y%m%d").toordinal()
    return int(np.argmin([abs(datetime.strptime(d, "%Y%m%d").toordinal() - t0) for d in dates]))


def load_s1_window_cum(site_dir: Path, orbit: str, d_start: str, d_end: str) -> Dict:
    mdir = site_dir / orbit / "mintpy"
    ts_p = sorted(mdir.glob("timeseries_*demErr.h5"))[-1]
    with h5py.File(ts_p, "r") as f:
        ts = f["timeseries"][:].astype(np.float32) * 1000.0
        dates = [d.decode() if isinstance(d, bytes) else str(d) for d in f["date"][:]]
        att = dict(f.attrs)
    with h5py.File(mdir / "temporalCoherence.h5", "r") as f:
        tc = f[list(f.keys())[0]][:].astype(np.float32)
    with h5py.File(mdir / "inputs/geometryGeo.h5", "r") as f:
        inc = f["incidenceAngle"][:].astype(np.float32)
        az = f["azimuthAngle"][:].astype(np.float32)
    i0, i1 = nearest_idx(dates, d_start), nearest_idx(dates, d_end)
    dt_yr = max(0.1, (datetime.strptime(dates[i1], "%Y%m%d") - datetime.strptime(dates[i0], "%Y%m%d")).days / 365.25)
    epsg = int(att.get("EPSG", 32641))
    if not (32601 <= epsg <= 32760):
        uz = str(att.get("UTM_ZONE", "41N")).upper()
        epsg = 32600 + int(uz[:-1])
    tf = rasterio.transform.from_origin(float(att["X_FIRST"]), float(att["Y_FIRST"]), abs(float(att["X_STEP"])), abs(float(att["Y_STEP"])))
    return {
        "cum_mm": ts[i1] - ts[i0],
        "tcoh": tc,
        "inc": inc,
        "az": az,
        "tf": tf,
        "epsg": epsg,
        "dates": [dates[i0], dates[i1]],
        "dt_yr": dt_yr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aktogay-dir", required=True)
    ap.add_argument("--kostanay-dir", required=True)
    ap.add_argument("--out-dir", default="/kaggle/working/physics_audit_outputs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    u, p = get_earthdata_auth()
    sess = asf.ASFSession().auth_with_creds(u, p)

    report = {}

    # =========================================================================
    # PART A: AKTOGAY 2D L-BAND (NISAR ASC 170 + DESC 135) & IPS CAL/VAL FIX
    # =========================================================================
    print("\n================ PART A: AKTOGAY 2D L-BAND (ASC 170 + DESC 135) ================")
    ak_bbox = (79.82, 46.84, 80.16, 47.08)
    ak_d = stream_nisar_track("POINT(79.99 46.97)", ak_bbox, 135, "DESC", sess)
    ak_a = stream_nisar_track("POINT(79.99 46.97)", ak_bbox, 170, "ASC", sess)

    m_ak = rasterize_aoi(REPO_ROOT / "aoi/aktogay_2026.geojson", ak_d["epsg"], ak_d["tf"], ak_d["shape"])
    steppe_ak = m_ak["aktogay_natural_ctrl"]
    tsf_ak = m_ak["aktogay_tsf_dam"]
    pit_ak = m_ak["aktogay_open_pit"]
    bg_ak = (np.nanmean(ak_d["coh"], axis=0) >= 0.55) & (~tsf_ak) & (~pit_ak) & (~m_ak["aktogay_tsf_beach"])

    # Invert DESC 135 (RAW and UNW-IPS) referenced to natural steppe!
    d_dates, ts_d_raw = invert_sbas(ak_d["pairs"], ak_d["unw"], ak_d["coh"], steppe_ak)
    _, ts_d_ips = invert_sbas(ak_d["pairs"], np.where(np.isfinite(ak_d["ips"]), ak_d["unw"] - ak_d["ips"], ak_d["unw"]), ak_d["coh"], steppe_ak)
    # Invert ASC 170 (RAW) referenced to natural steppe on ASC grid, then reproject to DESC grid
    m_ak_a = rasterize_aoi(REPO_ROOT / "aoi/aktogay_2026.geojson", ak_a["epsg"], ak_a["tf"], ak_a["shape"])
    a_dates, ts_a_raw = invert_sbas(ak_a["pairs"], ak_a["unw"], ak_a["coh"], m_ak_a["aktogay_natural_ctrl"])

    # Load S1 DESC overlapping window & reproject to NISAR DESC grid
    s1_ak_d = load_s1_window_cum(Path(args.aktogay_dir), "DESC", d_dates[0], d_dates[-1])
    s1_cum_d = reproj_to(s1_ak_d["cum_mm"], s1_ak_d["tf"], s1_ak_d["epsg"], ak_d["tf"], ak_d["epsg"], ak_d["shape"])
    s1_tc_d = reproj_to(s1_ak_d["tcoh"], s1_ak_d["tf"], s1_ak_d["epsg"], ak_d["tf"], ak_d["epsg"], ak_d["shape"])
    s1_cum_d -= float(np.nanmedian(s1_cum_d[steppe_ak & np.isfinite(s1_cum_d)]))

    # NISAR GUNW LOS sign (-1 = subsidence matches MintPy negative)
    d_raw_lin = deramp_2d(-(ts_d_raw[-1] - ts_d_raw[0]), bg_ak, order=1)
    d_raw_q = deramp_2d(-(ts_d_raw[-1] - ts_d_raw[0]), bg_ak, order=2)
    d_ips_lin = deramp_2d(-(ts_d_ips[-1] - ts_d_ips[0]), bg_ak, order=1)
    d_ips_q = deramp_2d(-(ts_d_ips[-1] - ts_d_ips[0]), bg_ak, order=2)
    for arr in (d_raw_lin, d_raw_q, d_ips_lin, d_ips_q):
        arr -= float(np.nanmedian(arr[steppe_ak & np.isfinite(arr)]))

    # Cal/Val comparison table (steppe-referenced, linear vs quadratic!)
    v_ak = (s1_tc_d >= 0.75) & np.isfinite(s1_cum_d) & np.isfinite(d_raw_q) & np.isfinite(d_ips_q) & (np.abs(d_ips_q) < 80)
    calval = {}
    for lbl, mm in [("Full scene", v_ak), ("Active |S1|>10mm", v_ak & (np.abs(s1_cum_d) > 10)), ("TSF Dam", v_ak & tsf_ak)]:
        y = s1_cum_d[mm]
        calval[lbl] = {}
        print(f"  [Cal/Val {lbl} n={mm.sum()}]")
        for nm, est in [("Zero", np.zeros_like(y)), ("RAW+lin", d_raw_lin[mm]), ("RAW+quad", d_raw_q[mm]), ("IPS+lin", d_ips_lin[mm]), ("IPS+quad", d_ips_q[mm])]:
            mae = float(np.mean(np.abs(est - y)))
            rmse = float(np.sqrt(np.mean((est - y) ** 2)))
            r = float(np.corrcoef(est, y)[0, 1]) if np.std(est) > 1e-6 else 0.0
            calval[lbl][nm] = {"mae": round(mae, 2), "rmse": round(rmse, 2), "r": round(r, 3), "med": round(float(np.median(est)), 2)}
            print(f"    {nm:10s}: MAE={mae:5.2f} | RMSE={rmse:5.2f} | r={r:+.3f} | med={np.median(est):+6.2f} (S1={np.median(y):+6.2f})")

    # Build 2D L-band (ASC 170 + DESC 135, both RAW+quad, scaled to mm/yr over exact NISAR span)
    bg_ak_a = (np.nanmean(ak_a["coh"], axis=0) >= 0.55) & (~m_ak_a["aktogay_tsf_dam"]) & (~m_ak_a["aktogay_open_pit"]) & (~m_ak_a["aktogay_tsf_beach"])
    a_raw_q_own = deramp_2d(-(ts_a_raw[-1] - ts_a_raw[0]), bg_ak_a, order=2)
    a_raw_q_own -= float(np.nanmedian(a_raw_q_own[m_ak_a["aktogay_natural_ctrl"] & np.isfinite(a_raw_q_own)]))
    a_raw_q = reproj_to(a_raw_q_own, ak_a["tf"], ak_a["epsg"], ak_d["tf"], ak_d["epsg"], ak_d["shape"])

    dt_d_yr = (datetime.strptime(d_dates[-1], "%Y%m%d") - datetime.strptime(d_dates[0], "%Y%m%d")).days / 365.25
    dt_a_yr = (datetime.strptime(a_dates[-1], "%Y%m%d") - datetime.strptime(a_dates[0], "%Y%m%d")).days / 365.25
    # Verify ASC LOS sign against TSF Dam (subsidence must be negative on both ASC & DESC)
    if np.nanmedian(a_raw_q[tsf_ak & np.isfinite(a_raw_q)]) > 2.0:
        a_raw_q = -a_raw_q
    ni_up, ni_ew = decompose_asc_desc_2d(a_raw_q / dt_a_yr, d_raw_q / dt_d_yr, inc_asc_deg=38.0, inc_desc_deg=38.0, az_asc_deg=100.0, az_desc_deg=-100.0)

    # Compare 2D NISAR against 2D Sentinel-1 velocity_2d.h5!
    with h5py.File(Path(args.aktogay_dir) / "2d_sbas/velocity_2d.h5", "r") as f:
        s1_vu_40 = f["vel_up_mm_yr"][:].astype(np.float32)
        s1_ve_40 = f["vel_ew_mm_yr"][:].astype(np.float32)
    s1_vu_80 = reproj_to(s1_vu_40, s1_ak_d["tf"], s1_ak_d["epsg"], ak_d["tf"], ak_d["epsg"], ak_d["shape"])
    s1_ve_80 = reproj_to(s1_ve_40, s1_ak_d["tf"], s1_ak_d["epsg"], ak_d["tf"], ak_d["epsg"], ak_d["shape"])
    s1_vu_80 -= float(np.nanmedian(s1_vu_80[steppe_ak & np.isfinite(s1_vu_80)]))
    s1_ve_80 -= float(np.nanmedian(s1_ve_80[steppe_ak & np.isfinite(s1_ve_80)]))

    ak_2d_stats = {}
    print("\n  [Aktogay 2D L-band (ASC 170 + DESC 135) vs 2D Sentinel-1 (mm/yr)]")
    for zid in ("aktogay_tsf_dam", "aktogay_open_pit", "aktogay_plant_ctrl", "aktogay_natural_ctrl"):
        zm = m_ak[zid] & np.isfinite(ni_up) & np.isfinite(s1_vu_80)
        if zm.sum() < 10:
            continue
        ak_2d_stats[zid] = {
            "n_px": int(zm.sum()),
            "nisar_up_mmyr": round(float(np.nanmedian(ni_up[zm])), 2),
            "nisar_ew_mmyr": round(float(np.nanmedian(ni_ew[zm])), 2),
            "s1_up_mmyr": round(float(np.nanmedian(s1_vu_80[zm])), 2),
            "s1_ew_mmyr": round(float(np.nanmedian(s1_ve_80[zm])), 2),
        }
        st = ak_2d_stats[zid]
        print(f"    {zid:22s}: NISAR 2D=({st['nisar_up_mmyr']:+6.2f} Up, {st['nisar_ew_mmyr']:+6.2f} EW) | "
              f"S1 2D=({st['s1_up_mmyr']:+6.2f} Up, {st['s1_ew_mmyr']:+6.2f} EW)")
    report["aktogay_calval"] = calval
    report["aktogay_2d_nisar_vs_s1"] = ak_2d_stats

    # =========================================================================
    # PART B: KOSTANAY CROSS-SENSOR 2D (S1 DESC P166 + NISAR ASC 84!)
    # =========================================================================
    print("\n================ PART B: KOSTANAY CROSS-SENSOR 2D (S1 DESC P166 + NISAR ASC 84) ================")
    ko_bbox = (62.99, 52.87, 63.39, 53.10)
    ko_a = stream_nisar_track("POINT(63.22 53.03)", ko_bbox, 84, "ASC", sess)
    m_ko = rasterize_aoi(REPO_ROOT / "aoi/kostanay_stage2.geojson", ko_a["epsg"], ko_a["tf"], ko_a["shape"])
    ref_ko = m_ko["ctrl_stable_north"] | m_ko["ctrl_rudny_urban"]
    bg_ko = (np.nanmean(ko_a["coh"], axis=0) >= 0.45) & (~m_ko["ssgpo_beach_pond"]) & (~m_ko["water_ref_karat"]) & (~m_ko["water_ref_ssgpo"])

    ko_dates, ts_ko_a = invert_sbas(ko_a["pairs"], ko_a["unw"], ko_a["coh"], ref_ko)
    ko_a_cum = deramp_2d(-(ts_ko_a[-1] - ts_ko_a[0]), bg_ko, order=2)
    ko_a_cum -= float(np.nanmedian(ko_a_cum[ref_ko & np.isfinite(ko_a_cum)]))
    dt_ko_a_yr = (datetime.strptime(ko_dates[-1], "%Y%m%d") - datetime.strptime(ko_dates[0], "%Y%m%d")).days / 365.25

    # Load Sentinel-1 DESC P166 over the EXACT same Jun-Dec 2026 window!
    s1_ko_d = load_s1_window_cum(Path(args.kostanay_dir), "DESC", ko_dates[0], ko_dates[-1])
    s1_ko_cum = reproj_to(s1_ko_d["cum_mm"], s1_ko_d["tf"], s1_ko_d["epsg"], ko_a["tf"], ko_a["epsg"], ko_a["shape"])
    s1_ko_inc = reproj_to(s1_ko_d["inc"], s1_ko_d["tf"], s1_ko_d["epsg"], ko_a["tf"], ko_a["epsg"], ko_a["shape"])
    s1_ko_az = reproj_to(s1_ko_d["az"], s1_ko_d["tf"], s1_ko_d["epsg"], ko_a["tf"], ko_a["epsg"], ko_a["shape"])
    s1_ko_cum -= float(np.nanmedian(s1_ko_cum[ref_ko & np.isfinite(s1_ko_cum)]))

    # Cross-sensor 2D decomposition (S1 DESC + NISAR ASC) in cumulative mm over Jun-Dec 2026!
    ko_up_cum, ko_ew_cum = decompose_asc_desc_2d(
        ko_a_cum, s1_ko_cum,
        inc_asc_deg=38.0, inc_desc_deg=np.nan_to_num(s1_ko_inc, nan=39.0),
        az_asc_deg=100.0, az_desc_deg=np.nan_to_num(s1_ko_az, nan=-100.0),
    )

    # Also build western-crest-arc sub-mask (lon < 63.215) to isolate Cluster 2!
    H_k, W_k = ko_a["shape"]
    tr_k = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{ko_a['epsg']}", always_xy=True)
    x_cut, _ = tr_k.transform(63.215, 53.033)
    xs_k = ko_a["tf"].c + np.arange(W_k) * ko_a["tf"].a
    west_arc_m = m_ko["ssgpo_crest"] & (xs_k[None, :] <= x_cut)

    ko_stats = {"window": [ko_dates[0], ko_dates[-1]], "s1_window": s1_ko_d["dates"], "zones": {}}
    print(f"  [Kostanay Cross-Sensor 2D (Jun-Dec 2026 cumulative mm, S1={s1_ko_d['dates']}, NISAR ASC={ko_dates[0]}..{ko_dates[-1]})]")
    for zid, zm in [
        ("ssgpo_west_arc_cluster2", west_arc_m),
        ("ssgpo_crest", m_ko["ssgpo_crest"]),
        ("ssgpo_slope", m_ko["ssgpo_slope"]),
        ("karatomarskoe_dam", m_ko["karatomarskoe_dam"]),
        ("ctrl_rudny_urban", m_ko["ctrl_rudny_urban"]),
        ("ctrl_stable_north", m_ko["ctrl_stable_north"]),
    ]:
        ok = zm & np.isfinite(ko_up_cum) & np.isfinite(s1_ko_cum)
        if ok.sum() < 5:
            continue
        ko_stats["zones"][zid] = {
            "n_px": int(ok.sum()),
            "s1_desc_mm": round(float(np.nanmedian(s1_ko_cum[ok])), 2),
            "nisar_asc_mm": round(float(np.nanmedian(ko_a_cum[ok])), 2),
            "cross_2d_up_mm": round(float(np.nanmedian(ko_up_cum[ok])), 2),
            "cross_2d_ew_mm": round(float(np.nanmedian(ko_ew_cum[ok])), 2),
            "nisar_winter_coh": round(float(np.nanmedian(ko_a["coh"][-2:, ok])), 3),
        }
        st = ko_stats["zones"][zid]
        print(f"    {zid:24s} (n={st['n_px']:3d}): S1_DESC={st['s1_desc_mm']:+5.2f} | NISAR_ASC={st['nisar_asc_mm']:+5.2f} => "
              f"2D=({st['cross_2d_up_mm']:+5.2f} Up, {st['cross_2d_ew_mm']:+5.2f} EW mm) | winter_coh={st['nisar_winter_coh']:.3f}")
    report["kostanay_cross_sensor_2d"] = ko_stats

    (out_dir / "nisar_2d_cross_sensor_benchmark.json").write_text(json.dumps(report, indent=2))

    # Build 300-DPI 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    im0 = axes[0, 0].imshow(d_raw_q, cmap="RdBu", vmin=-25, vmax=25)
    axes[0, 0].set_title(f"A. Aktogay NISAR DESC RAW+Quad (r={calval['Active |S1|>10mm']['RAW+quad']['r']:+.3f} vs S1)", fontweight="bold", fontsize=9.5)
    plt.colorbar(im0, ax=axes[0, 0], shrink=0.8, label="mm")

    im1 = axes[0, 1].imshow(ni_up, cmap="RdBu", vmin=-40, vmax=40)
    axes[0, 1].set_title("B. Aktogay Pure-NISAR 2D Vertical Up-Down (ASC 170 + DESC 135, mm/yr)", fontweight="bold", fontsize=9.5)
    plt.colorbar(im1, ax=axes[0, 1], shrink=0.8, label="mm/yr")

    im2 = axes[1, 0].imshow(ko_up_cum, cmap="RdBu", vmin=-20, vmax=20)
    axes[1, 0].set_title("C. Kostanay Cross-Sensor 2D Vertical Up-Down (S1 DESC + NISAR ASC, mm)", fontweight="bold", fontsize=9.5)
    plt.colorbar(im2, ax=axes[1, 0], shrink=0.8, label="mm")

    im3 = axes[1, 1].imshow(ko_ew_cum, cmap="RdBu", vmin=-20, vmax=20)
    axes[1, 1].set_title("D. Kostanay Cross-Sensor 2D East-West (S1 DESC + NISAR ASC, mm)", fontweight="bold", fontsize=9.5)
    plt.colorbar(im3, ax=axes[1, 1], shrink=0.8, label="mm")

    plt.tight_layout()
    plt.savefig(out_dir / "fig_nisar_2d_and_kostanay_cross.png", dpi=300)
    plt.close()
    print(f"\nSaved 2D NISAR & Cross-Sensor 2D outputs to {out_dir}")


if __name__ == "__main__":
    main()
