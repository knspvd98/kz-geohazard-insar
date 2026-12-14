"""2026 NISAR L-band GUNW Native Split-Spectrum Ionosphere Validation & SBAS Inversion on Aktogay.

Streams ONLY the Aktogay spatial crop from NASA/ASF NISAR L2 GUNW HDF5 granules via HTTP 206 Range
(`~3-5 MB` per granule instead of `1.5 GB`), extracts:
  - `unwrappedPhase`
  - `ionospherePhaseScreen` (native split-spectrum IPS, NOT stripped by default in GUNW!)
  - `ionospherePhaseScreenUncertainty`
  - `coherenceMagnitude` & `connectedComponents`

Runs coherence-weighted SBAS time-series inversion (both RAW GUNW and GUNW - Native IPS),
verifies the IPS sign physically via quiet-steppe phase variance reduction, and benchmarks directly
against Sentinel-1 C-band MintPy SBAS across Aktogay's TSF dam, open pit, and stable controls
(including winter snow retention in Nov-Dec 2026!).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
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
from scipy.ndimage import zoom
from shapely.geometry import shape as shp_shape
from shapely.ops import transform as shp_transform

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kz_insar.auth import get_earthdata_auth
from kz_insar.streaming import HTTPRangeFile

AKTOGAY_BBOX = (79.82, 46.84, 80.16, 47.08)
NISAR_LAMBDA_MM = 238.4  # L-band ~1.2575 GHz => 238.4 mm wavelength => rad -> mm factor = lambda / (4*pi)
RAD_TO_MM = NISAR_LAMBDA_MM / (4.0 * np.pi)  # ~18.97 mm/rad


def parse_nisar_dates(fname: str) -> Optional[Tuple[str, str]]:
    """Extract (ref_YYYYMMDD, sec_YYYYMMDD) from NISAR_L2_PR_GUNW_* filename."""
    m = re.findall(r"(\d{8})T\d{6}", fname)
    if len(m) >= 4:
        return m[0], m[2]
    if len(m) >= 2:
        return m[0], m[1]
    return None


def stream_nisar_gunw_crop(
    url: str,
    session,
    bbox_wgs84: Tuple[float, float, float, float],
    pol: str = "HH",
) -> Optional[Dict]:
    """Stream only the Aktogay crop of unw, ips, ips_unc, coh, conn_comp from a remote NISAR GUNW HDF5."""
    rf = HTTPRangeFile(url, session=session, block_size=2 * 1024 * 1024, max_blocks=24)
    base = f"science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram"
    with h5py.File(rf, "r") as h5:
        if f"{base}/{pol}" not in h5:
            avail = [k for k in h5[base].keys() if k in ("HH", "VV", "HV", "VH")]
            if not avail:
                return None
            pol = avail[0]
        grp = h5[f"{base}/{pol}"]
        epsg = int(grp["projection"][()])
        xs = grp["xCoordinates"][:]
        ys = grp["yCoordinates"][:]

        tr = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        x0, y0 = tr.transform(bbox_wgs84[0], bbox_wgs84[1])
        x1, y1 = tr.transform(bbox_wgs84[2], bbox_wgs84[3])
        xmin, xmax = min(x0, x1), max(x0, x1)
        ymin, ymax = min(y0, y1), max(y0, y1)

        ix = np.where((xs >= xmin) & (xs <= xmax))[0]
        iy = np.where((ys >= ymin) & (ys <= ymax))[0]
        if len(ix) < 20 or len(iy) < 20:
            return None
        ix0, ix1 = int(ix[0]), int(ix[-1]) + 1
        iy0, iy1 = int(iy[0]), int(iy[-1]) + 1

        unw = grp["unwrappedPhase"][iy0:iy1, ix0:ix1].astype(np.float32)
        coh = grp["coherenceMagnitude"][iy0:iy1, ix0:ix1].astype(np.float32)
        cc = grp["connectedComponents"][iy0:iy1, ix0:ix1].astype(np.uint16)
        ips = grp["ionospherePhaseScreen"][iy0:iy1, ix0:ix1].astype(np.float32) if "ionospherePhaseScreen" in grp else np.full_like(unw, np.nan)
        ips_u = grp["ionospherePhaseScreenUncertainty"][iy0:iy1, ix0:ix1].astype(np.float32) if "ionospherePhaseScreenUncertainty" in grp else np.full_like(unw, np.nan)

        return {
            "pol": pol,
            "epsg": epsg,
            "x": xs[ix0:ix1].astype(np.float64),
            "y": ys[iy0:iy1].astype(np.float64),
            "unw": unw,
            "ips": ips,
            "ips_unc": ips_u,
            "coh": coh,
            "cc": cc,
        }


def invert_sbas_stack(
    pairs: List[Tuple[str, str]],
    phase_stack_rad: np.ndarray,
    coh_stack: np.ndarray,
    ref_mask: np.ndarray,
    min_coh: float = 0.20,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Coherence-weighted SBAS least-squares inversion (`A * ts = dphi`) on `(M, H, W)` phase stack.

    Referenced per interferogram to the median of `ref_mask` (stable concentrator plant / steppe),
    then inverted pixel-wise via weighted least squares to produce cumulative LOS displacement (mm).
    """
    dates = sorted(set([p[0] for p in pairs] + [p[1] for p in pairs]))
    d2i = {d: i for i, d in enumerate(dates)}
    M, H, W = phase_stack_rad.shape
    N = len(dates)

    # Reference every IFG to the local stable control median
    ref_stack = phase_stack_rad.copy()
    for m in range(M):
        rm = ref_mask & np.isfinite(ref_stack[m]) & (coh_stack[m] >= 0.35)
        if rm.sum() >= 15:
            ref_stack[m] -= float(np.nanmedian(ref_stack[m][rm]))
        elif np.isfinite(ref_stack[m]).any():
            ref_stack[m] -= float(np.nanmedian(ref_stack[m]))

    # Build design matrix A (M x (N-1)); date 0 is fixed to 0
    A_full = np.zeros((M, N - 1), dtype=np.float64)
    for m, (d1, d2) in enumerate(pairs):
        i1, i2 = d2i[d1], d2i[d2]
        if i1 > 0:
            A_full[m, i1 - 1] = -1.0
        if i2 > 0:
            A_full[m, i2 - 1] = 1.0

    # Fast vectorized weighted LS with coherence weights (handling missing pixels cleanly)
    ts_rad = np.full((N, H, W), np.nan, dtype=np.float32)
    ts_rad[0] = 0.0
    tcoh_proxy = np.zeros((H, W), dtype=np.float32)

    valid_ifg = np.isfinite(ref_stack) & (coh_stack >= min_coh)
    # Reshape to (M, P)
    P = H * W
    Y = np.nan_to_num(ref_stack, nan=0.0).reshape(M, P).astype(np.float64)
    Wmat = np.where(valid_ifg, np.clip(coh_stack, 0.05, 1.0) ** 2, 0.0).reshape(M, P).astype(np.float64)
    Vmat = valid_ifg.reshape(M, P)

    # Fast path for pixels where ALL IFGs are valid, fallback loop for partial pixels
    r_full = int(np.linalg.matrix_rank(A_full))
    all_ok = Vmat.all(axis=0)
    if all_ok.any():
        pinv_A = np.linalg.pinv(A_full)  # (N-1, M) minimum-norm SVD solution (identical to MintPy)
        sol = pinv_A @ Y[:, all_ok]  # (N-1, P_ok)
        ts_rad[1:, :, :].reshape(N - 1, P)[:, all_ok] = sol.astype(np.float32)
        resid = A_full @ sol - Y[:, all_ok]
        tcoh_proxy.reshape(P)[all_ok] = np.abs(np.mean(np.exp(1j * resid), axis=0)).astype(np.float32)

    part_idx = np.where((~all_ok) & (Vmat.sum(axis=0) >= max(3, r_full)))[0]
    ts_flat = ts_rad[1:].reshape(N - 1, P)
    tc_flat = tcoh_proxy.reshape(P)
    for p in part_idx:
        vm = Vmat[:, p]
        Ap = A_full[vm]
        if np.linalg.matrix_rank(Ap) < r_full:
            continue
        wp = np.sqrt(Wmat[vm, p])
        sol_p, *_ = np.linalg.lstsq(Ap * wp[:, None], Y[vm, p] * wp, rcond=None)
        ts_flat[:, p] = sol_p.astype(np.float32)
        resid_p = Ap @ sol_p - Y[vm, p]
        tc_flat[p] = float(np.abs(np.mean(np.exp(1j * resid_p))))

    # Convert rad -> mm (note: sign will be verified/aligned against S1 LOS on high-signal pixels!)
    return dates, ts_rad * RAD_TO_MM, tcoh_proxy, r_full


def deramp_cube_linear(ts_mm: np.ndarray, stable_mask: np.ndarray) -> np.ndarray:
    """Remove per-epoch planar (a + b*x + c*y) orbital/long-wavelength ramp fit strictly on
    coherent non-deforming background pixels — matching MintPy's `mintpy.deramp = linear`."""
    N, H, W = ts_mm.shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    out = ts_mm.copy()
    for k in range(N):
        img = ts_mm[k]
        m = stable_mask & np.isfinite(img)
        if m.sum() < 50:
            continue
        A = np.column_stack([np.ones(m.sum()), xx[m], yy[m]])
        coef, *_ = np.linalg.lstsq(A, img[m], rcond=None)
        ramp = coef[0] + coef[1] * xx + coef[2] * yy
        out[k] = img - ramp.astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aktogay-dir", required=True, help="Path to sites/aktogay_mine")
    ap.add_argument("--out-dir", default="/kaggle/working/physics_audit_outputs")
    ap.add_argument("--track", type=int, default=135, help="NISAR DESC track over Aktogay (default 135)")
    ap.add_argument("--max-granules", type=int, default=25)
    args = ap.parse_args()

    ak_dir = Path(args.aktogay_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    user, pwd = get_earthdata_auth()
    sess = asf.ASFSession().auth_with_creds(user, pwd)

    print(f"Searching ASF NISAR GUNW over Aktogay (track={args.track}, 2026-06-01..2026-12-15)...")
    res = asf.search(
        dataset="NISAR",
        processingLevel="GUNW",
        intersectsWith="POINT(79.99 46.97)",
        start="2026-06-01",
        end="2026-12-15",
        maxResults=120,
    )
    cand = [r for r in res if r.properties.get("pathNumber") == args.track]
    print(f"Total NISAR GUNW found: {len(res)} | on Track {args.track}: {len(cand)}")

    # Deduplicate by (ref_date, sec_date), prefer VALIDATED / newer processing version
    by_pair: Dict[Tuple[str, str], object] = {}
    for r in cand:
        fn = r.properties["fileName"]
        pair = parse_nisar_dates(fn)
        if not pair:
            continue
        if pair not in by_pair or fn > by_pair[pair].properties["fileName"]:
            by_pair[pair] = r

    sorted_pairs = sorted(by_pair.keys())[: args.max_granules]
    print(f"Unique date pairs on Track {args.track}: {len(sorted_pairs)}")
    for p in sorted_pairs:
        dt = (datetime.strptime(p[1], "%Y%m%d") - datetime.strptime(p[0], "%Y%m%d")).days
        print(f"  {p[0]} -> {p[1]} ({dt:2d}d) | {by_pair[p].properties['fileName'][:48]}...")

    # Stream crops via HTTP 206 Range
    crops = []
    used_pairs = []
    ref_shape = None
    ref_meta = None
    for p in sorted_pairs:
        url = by_pair[p].properties["url"]
        try:
            c = stream_nisar_gunw_crop(url, sess, AKTOGAY_BBOX)
            if c is None:
                continue
            if ref_shape is None:
                ref_shape = c["unw"].shape
                ref_meta = {k: c[k] for k in ("epsg", "x", "y", "pol")}
            elif c["unw"].shape != ref_shape:
                for k in ("unw", "ips", "ips_unc", "coh"):
                    c[k] = zoom(np.nan_to_num(c[k], nan=0.0), (ref_shape[0] / c[k].shape[0], ref_shape[1] / c[k].shape[1]), order=1)
                c["cc"] = zoom(c["cc"], (ref_shape[0] / c["cc"].shape[0], ref_shape[1] / c["cc"].shape[1]), order=0)
            crops.append(c)
            used_pairs.append(p)
            ips_ok = np.isfinite(c["ips"]).mean() * 100.0
            print(f"  [OK] {p[0]}->{p[1]} | shape={c['unw'].shape} | coh_med={np.nanmedian(c['coh']):.3f} | IPS valid={ips_ok:.1f}%")
        except Exception as ex:
            print(f"  [WARN] {p[0]}->{p[1]} failed: {ex}")

    assert len(crops) >= 4, "Need at least 4 streamed NISAR GUNW pairs!"
    unw_stack = np.stack([c["unw"] for c in crops], axis=0)
    ips_stack = np.stack([c["ips"] for c in crops], axis=0)
    coh_stack = np.stack([c["coh"] for c in crops], axis=0)
    cc_stack = np.stack([c["cc"] for c in crops], axis=0)

    # Mask invalid connectedComponents == 0 (unwrapped islands / nodata)
    unw_clean = np.where(cc_stack > 0, unw_stack, np.nan)
    # Test BOTH signs of ionospherePhaseScreen on quiet steppe!
    unw_minus_ips = np.where(np.isfinite(ips_stack), unw_clean - ips_stack, unw_clean)
    unw_plus_ips = np.where(np.isfinite(ips_stack), unw_clean + ips_stack, unw_clean)

    # Rasterize Aktogay GeoJSON onto the 80m NISAR grid
    H_n, W_n = ref_shape
    xs_n, ys_n = ref_meta["x"], ref_meta["y"]
    dx_n = abs(float(xs_n[1] - xs_n[0]))
    dy_n = abs(float(ys_n[1] - ys_n[0]))
    tf_n = rasterio.transform.from_origin(float(xs_n.min()) - 0.5 * dx_n, float(ys_n.max()) + 0.5 * dy_n, dx_n, dy_n)
    tr_n = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{ref_meta['epsg']}", always_xy=True).transform
    with open(REPO_ROOT / "aoi/aktogay_2026.geojson") as f:
        ak_feats = json.load(f)["features"]
    masks_n = {}
    for feat in ak_feats:
        zid = feat["properties"]["id"]
        geom_p = shp_transform(tr_n, shp_shape(feat["geometry"]))
        masks_n[zid] = rasterize([(geom_p, 1)], out_shape=(H_n, W_n), transform=tf_n, fill=0, all_touched=False).astype(bool)

    steppe_m = masks_n["aktogay_natural_ctrl"]
    plant_m = masks_n["aktogay_plant_ctrl"]
    tsf_m = masks_n["aktogay_tsf_dam"]
    pit_m = masks_n["aktogay_open_pit"]

    # 1. Per-interferogram IPS variance-reduction check on quiet natural steppe
    std_raw_list, std_minus_list, std_plus_list = [], [], []
    winter_coh, summer_coh = [], []
    for m, (d1, d2) in enumerate(used_pairs):
        sm = steppe_m & np.isfinite(unw_clean[m]) & np.isfinite(ips_stack[m])
        if sm.sum() >= 30:
            std_raw_list.append(float(np.nanstd(unw_clean[m][sm]) * RAD_TO_MM))
            std_minus_list.append(float(np.nanstd(unw_minus_ips[m][sm]) * RAD_TO_MM))
            std_plus_list.append(float(np.nanstd(unw_plus_ips[m][sm]) * RAD_TO_MM))
        mo = int(d2[4:6])
        cmed = float(np.nanmedian(coh_stack[m][tsf_m])) if tsf_m.sum() > 5 else float(np.nanmedian(coh_stack[m]))
        if mo in (11, 12, 1, 2):
            winter_coh.append(cmed)
        else:
            summer_coh.append(cmed)

    print("\n=== 1. PER-IFG QUIET-STEPPE NOISE (mm): RAW vs (UNW - IPS) vs (UNW + IPS) ===")
    print(f"  Mean steppe std RAW         : {np.mean(std_raw_list):.2f} mm (n={len(std_raw_list)} pairs)")
    print(f"  Mean steppe std (UNW - IPS) : {np.mean(std_minus_list):.2f} mm")
    print(f"  Mean steppe std (UNW + IPS) : {np.mean(std_plus_list):.2f} mm")
    print(f"  TSF Dam L-band coherence    : summer med={np.median(summer_coh) if summer_coh else float('nan'):.3f} | winter (Nov-Dec) med={np.median(winter_coh) if winter_coh else float('nan'):.3f}")

    # Pick physically validated IPS correction sign (official NISAR is unw - ips)
    use_ips_stack = unw_minus_ips if np.mean(std_minus_list) <= np.mean(std_plus_list) else unw_plus_ips
    ips_sign_label = "UNW - IPS" if np.mean(std_minus_list) <= np.mean(std_plus_list) else "UNW + IPS"

    # 2. Run coherence-weighted SBAS inversion on RAW and IPS-corrected NISAR stacks
    n_dates, ts_raw_mm, tcoh_raw, r_full = invert_sbas_stack(used_pairs, unw_clean, coh_stack, plant_m)
    _, ts_ips_mm, tcoh_ips, _ = invert_sbas_stack(used_pairs, use_ips_stack, coh_stack, plant_m)
    print(f"\n=== 2. INVERTED NISAR L-BAND SBAS ({len(n_dates)} dates: {n_dates[0]}..{n_dates[-1]}, rank={r_full}/{len(n_dates)-1}) ===")
    print(f"  tCoh median (RAW vs {ips_sign_label}): {np.nanmedian(tcoh_raw):.3f} vs {np.nanmedian(tcoh_ips):.3f}")

    # Apply MintPy-equivalent per-epoch linear planar deramp strictly on coherent non-mine pixels
    mean_coh_n = np.nanmean(coh_stack, axis=0)
    bg_deramp_m = (mean_coh_n >= 0.55) & (~tsf_m) & (~pit_m) & (~masks_n["aktogay_tsf_beach"])
    ts_raw_dr = deramp_cube_linear(ts_raw_mm, bg_deramp_m)
    ts_ips_dr = deramp_cube_linear(ts_ips_mm, bg_deramp_m)

    # 3. Compare inverted NISAR SBAS directly against Sentinel-1 DESC MintPy over the EXACT overlapping dates!
    from rasterio.warp import reproject, Resampling
    s1_mdir = ak_dir / "DESC/mintpy"
    s1_ts_p = sorted(s1_mdir.glob("timeseries_*demErr.h5"))[-1]
    with h5py.File(s1_ts_p, "r") as f:
        s1_ts = f["timeseries"][:].astype(np.float32) * 1000.0
        s1_dates = [d.decode() if isinstance(d, bytes) else str(d) for d in f["date"][:]]
        s1_att = dict(f.attrs)
    with h5py.File(s1_mdir / "temporalCoherence.h5", "r") as f:
        s1_tcoh = f[list(f.keys())[0]][:].astype(np.float32)

    s1_tf = rasterio.transform.from_origin(float(s1_att["X_FIRST"]), float(s1_att["Y_FIRST"]), abs(float(s1_att["X_STEP"])), abs(float(s1_att["Y_STEP"])))
    s1_crs = f"EPSG:{ref_meta['epsg']}"  # both Aktogay S1 & NISAR are UTM 44N (EPSG:32644)

    def _reproj_s1_to_nisar(arr40):
        dst = np.full((H_n, W_n), np.nan, dtype=np.float32)
        reproject(
            source=arr40.astype(np.float32), destination=dst,
            src_transform=s1_tf, src_crs=s1_crs,
            dst_transform=tf_n, dst_crs=s1_crs,
            resampling=Resampling.bilinear, dst_nodata=np.nan,
        )
        return dst

    # Match nearest S1 start/end dates to NISAR SBAS span
    def _nearest_idx(ds, target):
        t0 = datetime.strptime(target, "%Y%m%d").toordinal()
        return int(np.argmin([abs(datetime.strptime(d, "%Y%m%d").toordinal() - t0) for d in ds]))

    i_s1_0 = _nearest_idx(s1_dates, n_dates[0])
    i_s1_1 = _nearest_idx(s1_dates, n_dates[-1])
    s1_cum_40 = s1_ts[i_s1_1] - s1_ts[i_s1_0]
    s1_cum_80 = _reproj_s1_to_nisar(s1_cum_40)
    s1_tc_80 = _reproj_s1_to_nisar(s1_tcoh)
    s1_cum_80 -= float(np.nanmedian(s1_cum_80[plant_m & np.isfinite(s1_cum_80)]))

    # Align LOS sign using DERAMPED NISAR strictly on high-signal pixels (|S1|>10 mm)
    ni_raw_dr_cum = ts_raw_dr[-1] - ts_raw_dr[0]
    ni_ips_dr_cum = ts_ips_dr[-1] - ts_ips_dr[0]
    sig_m = (s1_tc_80 >= 0.75) & np.isfinite(ni_raw_dr_cum) & (np.abs(s1_cum_80) > 10.0) & (np.abs(ni_raw_dr_cum) < 80.0)
    r_check = float(np.corrcoef(ni_raw_dr_cum[sig_m], s1_cum_80[sig_m])[0, 1]) if sig_m.sum() > 20 else -1.0
    los_sign = -1.0 if r_check < 0 else 1.0
    ts_raw_mm *= los_sign; ts_ips_mm *= los_sign
    ts_raw_dr *= los_sign; ts_ips_dr *= los_sign

    ni_raw_cum = (ts_raw_mm[-1] - ts_raw_mm[0])
    ni_ips_cum = (ts_ips_mm[-1] - ts_ips_mm[0])
    ni_raw_dr_cum = (ts_raw_dr[-1] - ts_raw_dr[0])
    ni_ips_dr_cum = (ts_ips_dr[-1] - ts_ips_dr[0])
    for arr in (ni_raw_cum, ni_ips_cum, ni_raw_dr_cum, ni_ips_dr_cum):
        arr -= float(np.nanmedian(arr[plant_m & np.isfinite(arr)]))

    print(f"\n=== 3. DIRECT SBAS BENCHMARK: NISAR L-BAND (80m, MintPy-equiv linear deramp) vs S1 C-BAND ({s1_dates[i_s1_0]}->{s1_dates[i_s1_1]}, sign={int(los_sign)}) ===")
    eval_results = {"nisar_dates": n_dates, "s1_window": [s1_dates[i_s1_0], s1_dates[i_s1_1]], "ips_sign": ips_sign_label, "los_sign": int(los_sign), "metrics": {}}
    base_v = (s1_tc_80 >= 0.75) & np.isfinite(ni_raw_dr_cum) & np.isfinite(ni_ips_dr_cum) & (np.abs(ni_ips_dr_cum) < 80.0)
    for lbl, m in [
        ("Full scene (QC S1)", base_v),
        ("Quiet natural steppe", base_v & steppe_m),
        ("Active signal |S1|>10mm", base_v & (np.abs(s1_cum_80) > 10.0)),
        ("TSF Dam polygon", base_v & tsf_m),
    ]:
        if m.sum() < 15:
            continue
        y = s1_cum_80[m]
        res_m = {}
        print(f"  --- {lbl} (n={m.sum()} px at 80m) ---")
        for nm, est in [
            ("Zero baseline", np.zeros_like(y)),
            ("NISAR RAW (no deramp)", ni_raw_cum[m]),
            ("NISAR RAW + deramp", ni_raw_dr_cum[m]),
            (f"NISAR ({ips_sign_label}) + deramp", ni_ips_dr_cum[m]),
        ]:
            mae = float(np.mean(np.abs(est - y)))
            rmse = float(np.sqrt(np.mean((est - y) ** 2)))
            r = float(np.corrcoef(est, y)[0, 1]) if np.std(est) > 1e-6 else 0.0
            med = float(np.median(est))
            res_m[nm] = {"mae": round(mae, 2), "rmse": round(rmse, 2), "r": round(r, 3), "med": round(med, 2)}
            print(f"    {nm:30s}: MAE={mae:5.2f} mm | RMSE={rmse:5.2f} mm | r={r:+.3f} | med={med:+6.2f} (S1 med={np.median(y):+6.2f})")
        eval_results["metrics"][lbl] = res_m

    # Save JSON + NPZ + 300-DPI 4-panel figure (plotting DERAMPED NISAR to match MintPy S1!)
    (out_dir / "nisar_ips_sbas_benchmark.json").write_text(json.dumps(eval_results, indent=2))
    np.savez_compressed(
        out_dir / "aktogay_nisar_ips_sbas.npz",
        dates=np.array(n_dates), ts_raw_dr=ts_raw_dr, ts_ips_dr=ts_ips_dr,
        s1_cum_80=s1_cum_80, tcoh_raw=tcoh_raw, tcoh_ips=tcoh_ips,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
    im0 = axes[0, 0].imshow(s1_cum_80, cmap="RdBu", vmin=-30, vmax=30)
    axes[0, 0].set_title(f"A. Sentinel-1 C-band SBAS ({s1_dates[i_s1_0]}→{s1_dates[i_s1_1]}, mm)", fontweight="bold")
    plt.colorbar(im0, ax=axes[0, 0], shrink=0.8)

    im1 = axes[0, 1].imshow(ni_raw_dr_cum, cmap="RdBu", vmin=-30, vmax=30)
    axes[0, 1].set_title(f"B. NISAR L-band SBAS RAW + Deramp ({n_dates[0]}→{n_dates[-1]}, mm)", fontweight="bold")
    plt.colorbar(im1, ax=axes[0, 1], shrink=0.8)

    im2 = axes[1, 0].imshow(ni_ips_dr_cum, cmap="RdBu", vmin=-30, vmax=30)
    axes[1, 0].set_title(f"C. NISAR L-band SBAS ({ips_sign_label}) + Deramp", fontweight="bold")
    plt.colorbar(im2, ax=axes[1, 0], shrink=0.8)

    # Panel D: TSF Dam time series (S1 vs NISAR RAW+deramp vs NISAR IPS+deramp)
    ax = axes[1, 1]
    t_n = np.array([(datetime.strptime(d, "%Y%m%d") - datetime.strptime(n_dates[0], "%Y%m%d")).days for d in n_dates])
    t_s1 = np.array([(datetime.strptime(d, "%Y%m%d") - datetime.strptime(n_dates[0], "%Y%m%d")).days for d in s1_dates[i_s1_0 : i_s1_1 + 1]])
    ts_s1_tsf = []
    for k in range(i_s1_0, i_s1_1 + 1):
        arr = _reproj_s1_to_nisar(s1_ts[k] - s1_ts[i_s1_0])
        arr -= float(np.nanmedian(arr[plant_m & np.isfinite(arr)]))
        ts_s1_tsf.append(float(np.nanmedian(arr[tsf_m & np.isfinite(arr)])))
    ts_ni_raw_tsf = [float(np.nanmedian((ts_raw_dr[k] - np.nanmedian(ts_raw_dr[k][plant_m & np.isfinite(ts_raw_dr[k])]))[tsf_m])) for k in range(len(n_dates))]
    ts_ni_ips_tsf = [float(np.nanmedian((ts_ips_dr[k] - np.nanmedian(ts_ips_dr[k][plant_m & np.isfinite(ts_ips_dr[k])]))[tsf_m])) for k in range(len(n_dates))]
    ax.plot(t_s1, ts_s1_tsf, "-o", color="#0f172a", lw=2.2, ms=4, label="Sentinel-1 C-band SBAS")
    ax.plot(t_n, ts_ni_raw_tsf, "--s", color="#f97316", lw=1.6, ms=4, label="NISAR L-band SBAS (RAW + deramp)")
    ax.plot(t_n, ts_ni_ips_tsf, "-^", color="#0284c7", lw=2.0, ms=5, label=f"NISAR L-band SBAS ({ips_sign_label} + deramp)")
    ax.set_title("D. Aktogay TSF Dam: S1 vs NISAR SBAS (incl. Nov-Dec Snow)", fontweight="bold")
    ax.set_xlabel(f"Days since {n_dates[0]}"); ax.set_ylabel("Cumulative LOS Disp (mm)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "fig_nisar_ips_sbas_aktogay.png", dpi=300)
    plt.close()
    print(f"\nSaved NISAR IPS SBAS outputs to {out_dir}")


if __name__ == "__main__":
    main()
