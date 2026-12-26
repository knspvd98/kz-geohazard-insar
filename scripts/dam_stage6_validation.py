"""Reproducible local validation for Stage 6 (6.2 Sol): baseline reproduction,
local signal intensification vs dam-wide peak change, coverage/geometry/pixel
sensitivity, historical localization audit, and missing-window bounds.

Reads existing cached checkpoints without mutating them and writes all outputs
to a dedicated validation directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import binary_erosion
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from shapely import LineString, Point, distance, line_locate_point, points

import dam_stage5 as s5
import dam_stage6 as s6
import dam_stage6_kaggle as k6
from dam_stage5_evaluate import EVENTS
from sardoba_replay import mean_coh


REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_BOOT = 10000
ALL_HORIZONS = (365, 180, 90, 30)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def git_info(repo: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    try:
        head = _run(["rev-parse", "HEAD"])
        branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        status = _run(["status", "--short"])
        return {"head": head, "branch": branch, "dirty_summary": status}
    except Exception as exc:
        return {"head": "unknown", "branch": "unknown", "error": str(exc)}


def validate_axis_and_track(
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    plan_a: dict[str, Any],
    plan_b: dict[str, Any],
) -> None:
    """Verify identical site, orbit, burst, EPSG, and oriented axis between windows."""
    if meta_a["site"] != meta_b["site"]:
        raise ValueError(f"site_mismatch: {meta_a['site']} vs {meta_b['site']}")
    if meta_a["orbit"] != meta_b["orbit"]:
        raise ValueError(
            f"orbit_mismatch for {meta_a['site']}: {meta_a['orbit']} vs {meta_b['orbit']}"
        )
    if plan_a["bid"] != plan_b["bid"]:
        raise ValueError(
            f"burst_mismatch for {meta_a['site']}: {plan_a['bid']} vs {plan_b['bid']}"
        )
    if int(plan_a["epsg"]) != int(plan_b["epsg"]):
        raise ValueError(
            f"epsg_mismatch for {meta_a['site']}: {plan_a['epsg']} vs {plan_b['epsg']}"
        )
    ax_a = np.asarray(plan_a["axis"], dtype=float)
    ax_b = np.asarray(plan_b["axis"], dtype=float)
    if ax_a.shape != ax_b.shape:
        raise ValueError(f"axis_shape_mismatch for {meta_a['site']}")
    if not np.allclose(ax_a, ax_b, atol=1e-6):
        if np.allclose(ax_a, ax_b[::-1], atol=1e-6):
            raise ValueError(f"axis_direction_reversed for {meta_a['site']}")
        raise ValueError(f"axis_coords_mismatch for {meta_a['site']}")


def compute_profile_from_arrays(
    xy: np.ndarray,
    coh: np.ndarray,
    rate: np.ndarray,
    axis: LineString,
    mask: np.ndarray,
    *,
    width: float = 25.0,
    step: float = 5.0,
    max_dist: float = 10.0,
    min_coh: float = 0.4,
    grid_offset: float = 0.0,
    rain: float | None = None,
) -> pd.DataFrame:
    """Profile builder matching dam_stage6.profile with configurable offset/corridor."""
    pts = points(xy)
    along = line_locate_point(axis, pts)
    good = (
        np.asarray(mask, dtype=bool)
        & (distance(axis, pts) <= max_dist)
        & (coh >= min_coh)
        & np.isfinite(rate)
    )
    a, v = along[good], rate[good]
    order = np.argsort(a)
    a, v = a[order], v[order]
    start_c = 1.5 * width + grid_offset
    end_c = axis.length - 1.5 * width + 0.01
    rows = []
    if start_c <= end_c:
        for c in np.arange(start_c, end_c, step):
            k = np.searchsorted(a, c + np.array([-1.5, -0.5, 0.5, 1.5]) * width)
            if np.diff(k).min() < 2:
                continue
            l, m, r = [float(np.median(v[i:j])) for i, j in zip(k, k[1:])]
            rows.append((float(c), l, m, r, int(np.diff(k).min())))
    if len(rows) < 3:
        raise ValueError("insufficient_dry_cells")
    f = pd.DataFrame(rows, columns=["center", "left", "middle", "right", "min_pixels"])
    f["velocity"] = f.middle.abs()
    f["differential"] = (f.right - f.left).abs() / 2.0
    f["curvature"] = (f.middle - (f.left + f.right) / 2.0).abs()
    f["spatial_contrast"] = (f.differential + f.curvature) / 2.0
    f["combined"] = (f.velocity + f.differential + f.curvature) / 3.0
    f["wet"] = np.nan if rain is None else f.combined * (1.0 + rain)
    f["random"] = 0.5
    return f


def dry_mask_for_xy(xy: np.ndarray, plan_entry: dict[str, Any], *, erode: int = 0) -> np.ndarray:
    grid = np.asarray(plan_entry["dry"], dtype=bool)
    if erode > 0:
        grid = binary_erosion(grid, iterations=erode)
    i = np.floor((xy[:, 0] - plan_entry["origin"][0]) / 3.0).astype(int)
    j = np.floor((plan_entry["origin"][1] - xy[:, 1]) / 3.0).astype(int)
    dry = np.zeros(len(xy), dtype=bool)
    ok = (i >= 0) & (i < grid.shape[1]) & (j >= 0) & (j < grid.shape[0])
    dry[ok] = grid[j[ok], i[ok]]
    return dry


def validate_window_npz(
    path: Path,
    site: str,
    lead: int,
    plan_entry: dict[str, Any],
    allowed_sigs: set[str],
) -> tuple[dict[str, Any], pd.DataFrame | None, dict[str, Any] | None]:
    """Audit a single NPZ window against plan, dates, edges, and stored profile."""
    key = f"{site}_{lead}.npz"
    win = plan_entry["windows"][str(lead)]
    cutoff = win["stop"]
    inv: dict[str, Any] = {
        "site": site,
        "lead": lead,
        "key": key,
        "cutoff": cutoff,
        "orbit": plan_entry["orbit"],
        "bid": plan_entry["bid"],
        "source_path": str(path) if path.exists() else "",
        "sha256": "",
        "signature": "",
        "signature_valid": False,
        "status": "missing",
        "usable": False,
        "exclusion_reason": "missing_checkpoint",
        "n_dates": np.nan,
        "first_date": "",
        "last_date": "",
        "span_days": np.nan,
        "last_age_days": np.nan,
        "n_pairs": np.nan,
        "future_date_violation": False,
        "dates_match_plan": False,
        "edges_valid": False,
        "profile_summary_match": False,
        "profile_repro_max_abs_diff": np.nan,
        "n_ref_connected": np.nan,
        "n_bg_connected": np.nan,
        "corridor_coh_median": np.nan,
        "centers": np.nan,
        "supported_m": np.nan,
    }
    if not path.exists():
        return inv, None, None

    raw_bytes = path.read_bytes()
    inv["sha256"] = sha256_bytes(raw_bytes)
    with np.load(path, allow_pickle=False) as npz:
        row = json.loads(str(npz["result"]))
        inv["signature"] = row.get("signature", "")
        inv["signature_valid"] = inv["signature"] in allowed_sigs
        inv["status"] = row.get("status", "unknown")

        if row.get("site") != site or int(row.get("lead", -1)) != lead:
            raise ValueError(f"key_metadata_mismatch in {key}: {row}")
        if row.get("cutoff") != cutoff:
            raise ValueError(f"cutoff_mismatch in {key}: {row.get('cutoff')} vs {cutoff}")

        if inv["status"] == "catalog_gap":
            inv["exclusion_reason"] = "catalog_gap"
            return inv, None, None

        dates = npz["dates"].astype("datetime64[D]")
        edges = npz["edges"]
        pair_los = npz["pair_los"]
        pair_coh = npz["pair_coh"]
        pair_xy = npz["pair_xy"]
        ref = npz["ref"].astype(bool)
        bg = npz["bg"].astype(bool)
        corridor = npz["corridor"].astype(bool)

        stop_dt = np.datetime64(cutoff)
        start_dt = stop_dt - np.timedelta64(179, "D")
        expected_dates = np.array(
            [
                d
                for d in sorted(plan_entry["files"])
                if start_dt <= np.datetime64(d) <= stop_dt
            ],
            dtype="datetime64[D]",
        )
        inv["n_dates"] = int(len(dates))
        inv["first_date"] = str(dates[0])
        inv["last_date"] = str(dates[-1])
        inv["span_days"] = int((dates[-1] - dates[0]) / np.timedelta64(1, "D"))
        inv["last_age_days"] = int((stop_dt - dates[-1]) / np.timedelta64(1, "D"))
        inv["n_pairs"] = int(len(edges))
        inv["future_date_violation"] = bool(dates.max() > stop_dt)
        if inv["future_date_violation"]:
            raise ValueError(f"future_date_violation in {key}: max={dates.max()} > {cutoff}")
        inv["dates_match_plan"] = bool(np.array_equal(dates, expected_dates))
        inv["edges_valid"] = bool(
            edges.ndim == 2
            and edges.shape[1] == 2
            and edges.min() >= 0
            and edges.max() < len(dates)
            and pair_los.shape == pair_coh.shape
            and len(edges) == len(pair_los)
        )

        # Re-solve SBAS from raw cached pairs to check connectivity & exact reproduction
        track = {
            "dates": dates,
            "edges": edges,
            "pair_los": pair_los,
            "pair_coh": pair_coh,
            "pair_xy": pair_xy,
            "bg": bg,
            "ref": ref,
            "corridor": corridor,
        }
        coh_all = mean_coh(pair_coh)
        inv["corridor_coh_median"] = float(np.nanmedian(coh_all[corridor]))
        sol = None
        try:
            sol = s5.solve(track, str(start_dt), cutoff)
            # Count connected ref & bg pixels matching s5.solve checks
            ref_coh = ref & (coh_all >= 0.45)
            bg_coh = bg & (coh_all >= 0.45)
            inv["n_ref_connected"] = int(ref_coh.sum())
            inv["n_bg_connected"] = int(bg_coh.sum())
        except ValueError as exc:
            inv["exclusion_reason"] = str(exc)

        if inv["status"] != "ok":
            inv["exclusion_reason"] = inv["status"]
            return inv, None, {"row": row, "sol": sol, "track": track}

        stored_prof = pd.DataFrame.from_records(npz["profile"])
        if "spatial_contrast" not in stored_prof.columns:
            stored_prof["spatial_contrast"] = (
                stored_prof["differential"] + stored_prof["curvature"]
            ) / 2.0
        re_sum = s6.summary(stored_prof)
        inv["profile_summary_match"] = all(
            np.isclose(val, row[fld], rtol=1e-6, atol=1e-6)
            for fld, val in re_sum.items()
        )
        inv["centers"] = int(len(stored_prof))
        inv["supported_m"] = float(re_sum["supported_m"])

        if sol is not None:
            axis = LineString(plan_entry["axis"])
            dry = dry_mask_for_xy(sol["xy"], plan_entry, erode=0)
            re_prof = compute_profile_from_arrays(
                sol["xy"], sol["coh"], sol["rate"], axis, dry, rain=win["rain"]
            )
            cols_cmp = [
                "center",
                "left",
                "middle",
                "right",
                "min_pixels",
                "velocity",
                "differential",
                "curvature",
                "combined",
                "wet",
                "random",
            ]
            if len(re_prof) == len(stored_prof) and np.allclose(
                re_prof["center"], stored_prof["center"]
            ):
                inv["profile_repro_max_abs_diff"] = float(
                    np.nanmax(
                        np.abs(
                            re_prof[cols_cmp].to_numpy(float)
                            - stored_prof[cols_cmp].to_numpy(float)
                        )
                    )
                )
            else:
                inv["profile_repro_max_abs_diff"] = np.inf

        inv["usable"] = bool(
            inv["signature_valid"]
            and inv["dates_match_plan"]
            and inv["edges_valid"]
            and inv["profile_summary_match"]
            and not inv["future_date_violation"]
            and inv["n_dates"] >= 4
            and inv["span_days"] >= 30
            and inv["last_age_days"] <= 36
        )
        inv["exclusion_reason"] = "" if inv["usable"] else "validation_failed"
        return inv, stored_prof, {"row": row, "sol": sol}


def _argmax_ties(centers: np.ndarray, values: np.ndarray, tol: float = 1e-12) -> tuple[float, list[float]]:
    vmax = float(np.max(values))
    ties = [float(c) for c, v in zip(centers, values) if abs(float(v) - vmax) <= tol]
    return vmax, ties


def _min_distance_sets(a: list[float], b: list[float]) -> float:
    return float(min(abs(x - y) for x in a for y in b))


def compute_local_change(
    prof_early: pd.DataFrame,
    prof_late: pd.DataFrame,
    *,
    min_common: int = 3,
    early_label: str = "365",
    late_label: str = "30",
) -> dict[str, Any]:
    """Compare early and late profiles strictly on physical coordinate `center`."""
    e = prof_early.copy()
    l = prof_late.copy()
    for df_ in (e, l):
        if df_["center"].duplicated().any():
            raise ValueError("duplicate_center_in_profile")
        if "spatial_contrast" not in df_.columns:
            df_["spatial_contrast"] = (df_["differential"] + df_["curvature"]) / 2.0

    e_idx = e.set_index("center").sort_index()
    l_idx = l.set_index("center").sort_index()
    common = e_idx.index.intersection(l_idx.index).sort_values()
    union = e_idx.index.union(l_idx.index)
    n_e, n_l, n_c = len(e_idx), len(l_idx), len(common)
    out: dict[str, Any] = {
        f"n_centers_{early_label}": n_e,
        f"n_centers_{late_label}": n_l,
        "n_common_centers": n_c,
        "intersection_fraction": float(n_c / len(union)) if len(union) else 0.0,
        "n_gaps_common": int((np.diff(common.to_numpy(float)) > 5.01).sum()) if n_c > 1 else 0,
        "status": "ok" if n_c >= min_common else "insufficient_common_centers",
    }
    if n_c < min_common:
        return out

    centers = common.to_numpy(float)
    ce = e_idx.loc[common, "combined"].to_numpy(float)
    cl = l_idx.loc[common, "combined"].to_numpy(float)
    ve = e_idx.loc[common, "velocity"].to_numpy(float)
    vl = l_idx.loc[common, "velocity"].to_numpy(float)
    de = e_idx.loc[common, "differential"].to_numpy(float)
    dl = l_idx.loc[common, "differential"].to_numpy(float)
    ke = e_idx.loc[common, "curvature"].to_numpy(float)
    kl = l_idx.loc[common, "curvature"].to_numpy(float)
    se = e_idx.loc[common, "spatial_contrast"].to_numpy(float)
    sl = l_idx.loc[common, "spatial_contrast"].to_numpy(float)

    diff_c = cl - ce
    diff_v = vl - ve
    diff_d = dl - de
    diff_k = kl - ke
    diff_s = sl - se

    d_local, d_local_ties = _argmax_ties(centers, diff_c)
    c_late_max, c_late_ties = _argmax_ties(centers, cl)
    c_early_max, c_early_ties = _argmax_ties(centers, ce)
    d_peak = c_late_max - c_early_max
    if d_local < d_peak - 1e-12:
        raise AssertionError(f"Mathematical identity violated: D_local={d_local} < D_peak={d_peak}")

    first_idx = int(np.where(centers == d_local_ties[0])[0][0])
    d_local_vel, d_local_vel_ties = _argmax_ties(centers, diff_v)
    v_late_max, v_late_ties = _argmax_ties(centers, vl)
    v_early_max, v_early_ties = _argmax_ties(centers, ve)
    d_peak_vel = v_late_max - v_early_max

    d_local_diff, _ = _argmax_ties(centers, diff_d)
    d_local_curv, _ = _argmax_ties(centers, diff_k)
    d_local_spatial, _ = _argmax_ties(centers, diff_s)
    d_peak_spatial = float(np.max(sl) - np.max(se))

    # Extra contrast growth beyond velocity growth at the same center
    # C = (V + D + K) / 3 = V/3 + 2/3 * spatial_contrast -> excess = dC - dV/3 = (2/3) * d_spatial
    # Also evaluate (C_late - V_late) vs (C_early - V_early) and d_local - d_local_vel
    out.update(
        {
            "d_local": d_local,
            "d_local_m": d_local_ties[0],
            "d_local_ties_m": ";".join(f"{x:.1f}" for x in d_local_ties),
            "d_local_n_ties": len(d_local_ties),
            "c_early_at_dlocal": float(ce[first_idx]),
            "c_late_at_dlocal": float(cl[first_idx]),
            "d_peak": d_peak,
            "c_late_S": c_late_max,
            "c_early_S": c_early_max,
            "peak_late_m": c_late_ties[0],
            "peak_late_ties_m": ";".join(f"{x:.1f}" for x in c_late_ties),
            "peak_early_m": c_early_ties[0],
            "peak_early_ties_m": ";".join(f"{x:.1f}" for x in c_early_ties),
            "peak_shift_m": _min_distance_sets(c_late_ties, c_early_ties),
            "same_peak_position": bool(set(c_late_ties) & set(c_early_ties)),
            "d_local_ge_d_peak": bool(d_local >= d_peak - 1e-12),
            "d_local_vel": d_local_vel,
            "d_local_vel_m": d_local_vel_ties[0],
            "d_peak_vel": d_peak_vel,
            "v_late_S": v_late_max,
            "v_early_S": v_early_max,
            "v_peak_shift_m": _min_distance_sets(v_late_ties, v_early_ties),
            "d_local_diff": d_local_diff,
            "d_local_curv": d_local_curv,
            "d_local_spatial": d_local_spatial,
            "d_peak_spatial": d_peak_spatial,
            "spatial_late_S": float(np.max(sl)),
            "spatial_early_S": float(np.max(se)),
            "c_late_full": float(l_idx["combined"].max()),
            "v_late_full": float(l_idx["velocity"].max()),
            "c_early_full": float(e_idx["combined"].max()),
            "v_early_full": float(e_idx["velocity"].max()),
            "supported_m_common": float(
                25.0 + np.minimum(np.diff(centers), 25.0).sum()
            ),
        }
    )
    return out


def select_equal_centers(centers: np.ndarray, k: int = 3) -> np.ndarray:
    """Deterministic pre-label selection of k centers along axis (first, mid, last for k=3)."""
    c = np.sort(np.asarray(centers, dtype=float))
    if len(c) < k:
        raise ValueError("insufficient_centers_for_equal_k")
    if k == 3:
        idx = [0, len(c) // 2, len(c) - 1]
    else:
        idx = np.rint(np.linspace(0, len(c) - 1, k)).astype(int).tolist()
    return c[idx]


def select_non_overlapping_centers(centers: np.ndarray, min_spacing: float) -> np.ndarray:
    """Greedy left-to-right selection ensuring spacing >= min_spacing."""
    c = np.sort(np.asarray(centers, dtype=float))
    picked: list[float] = []
    for x in c:
        if not picked or (x - picked[-1]) >= min_spacing - 1e-9:
            picked.append(float(x))
    return np.asarray(picked, dtype=float)


def common_dry_pixel_profiles(
    sol_early: dict[str, Any],
    sol_late: dict[str, Any],
    plan_entry: dict[str, Any],
    *,
    width: float = 25.0,
    max_dist: float = 10.0,
    min_coh: float = 0.4,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Recompute early & late profiles on the exact intersection of valid dry pixels."""
    xy_e, xy_l = sol_early["xy"], sol_late["xy"]
    if xy_e.shape == xy_l.shape and np.allclose(xy_e, xy_l, atol=1e-6):
        idx_e = np.arange(len(xy_e))
        idx_l = np.arange(len(xy_l))
    else:
        # Match by rounded cm coordinates
        map_e = {(round(float(x), 3), round(float(y), 3)): i for i, (x, y) in enumerate(xy_e)}
        pairs_idx = [
            (map_e[key], j)
            for j, (x, y) in enumerate(xy_l)
            if (key := (round(float(x), 3), round(float(y), 3))) in map_e
        ]
        if not pairs_idx:
            raise ValueError("no_common_pixels")
        idx_e = np.array([p[0] for p in pairs_idx], dtype=int)
        idx_l = np.array([p[1] for p in pairs_idx], dtype=int)

    xy = xy_e[idx_e]
    axis = LineString(plan_entry["axis"])
    dry = dry_mask_for_xy(xy, plan_entry, erode=0)
    near = distance(axis, points(xy)) <= max_dist
    ok_e = dry & near & (sol_early["coh"][idx_e] >= min_coh) & np.isfinite(sol_early["rate"][idx_e])
    ok_l = dry & near & (sol_late["coh"][idx_l] >= min_coh) & np.isfinite(sol_late["rate"][idx_l])
    common_ok = ok_e & ok_l
    stats = {
        "n_valid_pixels_early": int(ok_e.sum()),
        "n_valid_pixels_late": int(ok_l.sum()),
        "n_common_valid_pixels": int(common_ok.sum()),
    }
    p_early = compute_profile_from_arrays(
        xy,
        sol_early["coh"][idx_e],
        sol_early["rate"][idx_e],
        axis,
        common_ok,
        width=width,
        max_dist=max_dist,
        min_coh=min_coh,
    )
    p_late = compute_profile_from_arrays(
        xy,
        sol_late["coh"][idx_l],
        sol_late["rate"][idx_l],
        axis,
        common_ok,
        width=width,
        max_dist=max_dist,
        min_coh=min_coh,
    )
    return p_early, p_late, stats


def average_precision_grouped(y: np.ndarray, x: np.ndarray) -> float:
    """Average precision grouping tied scores (exact match to dam_stage6.metrics)."""
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    p = int(y.sum())
    if p == 0 or p == len(y):
        return float("nan")
    order = np.argsort(-x, kind="mergesort")
    xs = x[order]
    ys = y[order]
    # Group boundaries where score changes
    change = np.r_[np.flatnonzero(xs[1:] != xs[:-1]), len(xs) - 1]
    cum_tp = np.cumsum(ys)
    tp_at = cum_tp[change]
    n_at = change + 1
    prev_tp = np.r_[0, tp_at[:-1]]
    added_tp = tp_at - prev_tp
    return float(np.sum((added_tp / p) * (tp_at / n_at)))


def roc_auc_exact(y: np.ndarray, x: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    p = int(y.sum())
    n = len(y) - p
    if p == 0 or n == 0:
        return float("nan")
    return float((rankdata(x)[y == 1].sum() - p * (p + 1) / 2.0) / (p * n))


def paired_bootstrap_metrics(
    df: pd.DataFrame,
    label_col: str,
    methods: list[str],
    comparisons: list[tuple[str, str]],
    *,
    cohort_name: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified bootstrap by dam with identical indices across all methods."""
    sub = df.dropna(subset=[label_col, *methods]).copy()
    y = sub[label_col].to_numpy(dtype=int)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    p, n = len(pos_idx), len(neg_idx)
    if p == 0 or n == 0:
        raise ValueError("both classes required for bootstrap")

    rng = np.random.default_rng(seed)
    idx_p = rng.integers(p, size=(n_boot, p))
    idx_n = rng.integers(n, size=(n_boot, n))
    boot_y = np.concatenate([np.ones(p, dtype=int), np.zeros(n, dtype=int)])

    boot_auc: dict[str, np.ndarray] = {}
    boot_ap: dict[str, np.ndarray] = {}
    point_rows = []
    baseline_ap = p / (p + n)

    for m in methods:
        x = sub[m].to_numpy(dtype=float)
        xp = x[pos_idx]
        xn = x[neg_idx]
        pt_auc = roc_auc_exact(y, x)
        pt_ap = average_precision_grouped(y, x)

        # Vectorized ROC-AUC across 10,000 resamples
        u = xp[idx_p][:, :, None]
        v = xn[idx_n][:, None, :]
        aucs = ((u > v) + 0.5 * (u == v)).mean(axis=(1, 2))
        boot_auc[m] = aucs

        # AP across 10,000 resamples
        bx = np.concatenate([xp[idx_p], xn[idx_n]], axis=1)
        aps = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            aps[b] = average_precision_grouped(boot_y, bx[b])
        boot_ap[m] = aps

        # Leave-one-dam-out sensitivity (all dams and cases only)
        lodo_all = []
        lodo_cases = []
        for i in range(len(y)):
            yi = np.delete(y, i)
            xi = np.delete(x, i)
            if yi.sum() > 0 and (len(yi) - yi.sum()) > 0:
                a_i = roc_auc_exact(yi, xi)
                lodo_all.append(a_i)
                if y[i] == 1:
                    lodo_cases.append(a_i)

        point_rows.append(
            {
                "cohort": cohort_name,
                "method": m,
                "n": p + n,
                "positives": p,
                "controls": n,
                "baseline_ap": baseline_ap,
                "roc_auc": pt_auc,
                "auc_ci_lo": float(np.quantile(aucs, 0.025)),
                "auc_ci_hi": float(np.quantile(aucs, 0.975)),
                "average_precision": pt_ap,
                "ap_ci_lo": float(np.quantile(aps, 0.025)),
                "ap_ci_hi": float(np.quantile(aps, 0.975)),
                "median_case": float(np.median(xp)),
                "iqr_case": float(np.subtract(*np.percentile(xp, [75, 25]))),
                "median_control": float(np.median(xn)),
                "iqr_control": float(np.subtract(*np.percentile(xn, [75, 25]))),
                "lodo_all_auc_min": float(np.min(lodo_all)),
                "lodo_all_auc_max": float(np.max(lodo_all)),
                "lodo_case_auc_min": float(np.min(lodo_cases)),
                "lodo_case_auc_max": float(np.max(lodo_cases)),
            }
        )

    comp_rows = []
    for m_a, m_b in comparisons:
        if m_a not in boot_auc or m_b not in boot_auc:
            continue
        xa = sub[m_a].to_numpy(dtype=float)
        xb = sub[m_b].to_numpy(dtype=float)
        d_auc_pt = roc_auc_exact(y, xa) - roc_auc_exact(y, xb)
        d_ap_pt = average_precision_grouped(y, xa) - average_precision_grouped(y, xb)
        d_auc = boot_auc[m_a] - boot_auc[m_b]
        d_ap = boot_ap[m_a] - boot_ap[m_b]
        lodo_da = []
        lodo_case_da = []
        for i in range(len(y)):
            yi = np.delete(y, i)
            if yi.sum() > 0 and (len(yi) - yi.sum()) > 0:
                da_i = roc_auc_exact(yi, np.delete(xa, i)) - roc_auc_exact(yi, np.delete(xb, i))
                lodo_da.append(da_i)
                if y[i] == 1:
                    lodo_case_da.append(da_i)
        comp_rows.append(
            {
                "cohort": cohort_name,
                "method_a": m_a,
                "method_b": m_b,
                "n": p + n,
                "positives": p,
                "controls": n,
                "delta_roc_auc": d_auc_pt,
                "delta_auc_ci_lo": float(np.quantile(d_auc, 0.025)),
                "delta_auc_ci_hi": float(np.quantile(d_auc, 0.975)),
                "prob_delta_auc_gt_0": float((d_auc > 0).mean()),
                "delta_ap": d_ap_pt,
                "delta_ap_ci_lo": float(np.quantile(d_ap, 0.025)),
                "delta_ap_ci_hi": float(np.quantile(d_ap, 0.975)),
                "lodo_all_delta_auc_min": float(np.min(lodo_da)),
                "lodo_all_delta_auc_max": float(np.max(lodo_da)),
                "lodo_case_delta_auc_min": float(np.min(lodo_case_da)),
                "lodo_case_delta_auc_max": float(np.max(lodo_case_da)),
            }
        )

    return pd.DataFrame(point_rows), pd.DataFrame(comp_rows)


def budget_at_k(y: np.ndarray, x: np.ndarray, k: int) -> dict[str, float]:
    """Exact expected, min, and max cases found at budget k handling boundary ties."""
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    n = len(y)
    p = int(y.sum())
    if not (1 <= k <= n):
        raise ValueError(f"Invalid budget k={k} for n={n}")

    # Sort descending by score; inspect score value at position k-1 (0-indexed)
    vals = np.sort(x)[::-1]
    thresh = vals[k - 1]
    strict_mask = x > thresh
    tie_mask = x == thresh

    n_strict = int(strict_mask.sum())
    c_strict = int(y[strict_mask].sum())
    rem = k - n_strict
    n_tie = int(tie_mask.sum())
    c_tie = int(y[tie_mask].sum())

    expected_cases = c_strict + rem * (c_tie / n_tie)
    min_cases = c_strict + max(0, rem - (n_tie - c_tie))
    max_cases = c_strict + min(rem, c_tie)
    return {
        "expected_cases": float(expected_cases),
        "min_cases": float(min_cases),
        "max_cases": float(max_cases),
        "recall": float(expected_cases / p) if p > 0 else float("nan"),
        "missed_cases": float(p - expected_cases),
        "expected_controls": float(k - expected_cases),
        "boundary_tie_size": int(n_tie),
    }


def inspection_budget_curve(
    df: pd.DataFrame,
    label_col: str,
    methods: list[str],
    *,
    cohort_name: str,
    vel_col: str = "v30_S",
    c30_col: str = "c30_S",
) -> pd.DataFrame:
    sub = df.dropna(subset=[label_col, *methods]).copy()
    y = sub[label_col].to_numpy(dtype=int)
    n = len(y)
    p = int(y.sum())

    vel_exp = {k: budget_at_k(y, sub[vel_col].to_numpy(float), k)["expected_cases"] for k in range(1, n + 1)} if vel_col in sub else {}
    c30_exp = {k: budget_at_k(y, sub[c30_col].to_numpy(float), k)["expected_cases"] for k in range(1, n + 1)} if c30_col in sub else {}

    rows = []
    for m in methods:
        x = sub[m].to_numpy(dtype=float)
        for k in range(1, n + 1):
            b = budget_at_k(y, x, k)
            rows.append(
                {
                    "cohort": cohort_name,
                    "method": m,
                    "n": n,
                    "positives": p,
                    "k": k,
                    "highlight_k": k in (3, 5, 10),
                    **b,
                    "delta_cases_vs_velocity": (
                        b["expected_cases"] - vel_exp[k] if k in vel_exp else np.nan
                    ),
                    "delta_cases_vs_c30": (
                        b["expected_cases"] - c30_exp[k] if k in c30_exp else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def missing_dam_bounds(
    known_df: pd.DataFrame,
    label_col: str,
    method: str,
    n_missing_cases: int,
    n_missing_controls: int,
    *,
    scenario_name: str,
    budget_ks: tuple[int, ...] = (3, 5, 10),
) -> dict[str, Any]:
    """Best-case and worst-case AUC/AP/budget bounds preserving known ranks."""
    sub = known_df.dropna(subset=[label_col, method]).copy()
    y = sub[label_col].to_numpy(dtype=int)
    x = sub[method].to_numpy(dtype=float)
    hi = float(np.max(x)) + 100.0
    lo = float(np.min(x)) - 100.0

    # Best case: missing cases strictly above all known, missing controls strictly below all known
    y_best = np.concatenate([y, np.ones(n_missing_cases, int), np.zeros(n_missing_controls, int)])
    x_best = np.concatenate(
        [
            x,
            np.linspace(hi + 1.0, hi + n_missing_cases, n_missing_cases) if n_missing_cases else np.array([]),
            np.linspace(lo - n_missing_controls, lo - 1.0, n_missing_controls) if n_missing_controls else np.array([]),
        ]
    )
    # Worst case: missing cases strictly below all known, missing controls strictly above all known
    y_worst = np.concatenate([y, np.ones(n_missing_cases, int), np.zeros(n_missing_controls, int)])
    x_worst = np.concatenate(
        [
            x,
            np.linspace(lo - n_missing_cases, lo - 1.0, n_missing_cases) if n_missing_cases else np.array([]),
            np.linspace(hi + 1.0, hi + n_missing_controls, n_missing_controls) if n_missing_controls else np.array([]),
        ]
    )

    out: dict[str, Any] = {
        "scenario": scenario_name,
        "method": method,
        "n_known": len(y),
        "known_cases": int(y.sum()),
        "known_controls": int((y == 0).sum()),
        "missing_cases": n_missing_cases,
        "missing_controls": n_missing_controls,
        "n_total": len(y_best),
        "total_cases": int(y_best.sum()),
        "total_controls": int((y_best == 0).sum()),
        "observed_roc_auc": roc_auc_exact(y, x),
        "worst_roc_auc": roc_auc_exact(y_worst, x_worst),
        "best_roc_auc": roc_auc_exact(y_best, x_best),
        "observed_ap": average_precision_grouped(y, x),
        "worst_ap": average_precision_grouped(y_worst, x_worst),
        "best_ap": average_precision_grouped(y_best, x_best),
    }
    for k in budget_ks:
        if k <= len(y):
            out[f"obs_cases_k{k}"] = budget_at_k(y, x, k)["expected_cases"]
        if k <= len(y_best):
            out[f"worst_cases_k{k}"] = budget_at_k(y_worst, x_worst, k)["min_cases"]
            out[f"best_cases_k{k}"] = budget_at_k(y_best, x_best, k)["max_cases"]
    return out


def missing_delta_bounds(
    known_df: pd.DataFrame,
    label_col: str,
    method_a: str,
    method_b: str,
    n_missing_cases: int,
    n_missing_controls: int,
    *,
    scenario_name: str,
) -> dict[str, Any]:
    """Extreme bounds on ROC-AUC(A) - ROC-AUC(B) when missing dams take opposite extremes."""
    ba = missing_dam_bounds(
        known_df, label_col, method_a, n_missing_cases, n_missing_controls, scenario_name=scenario_name
    )
    bb = missing_dam_bounds(
        known_df, label_col, method_b, n_missing_cases, n_missing_controls, scenario_name=scenario_name
    )
    return {
        "scenario": scenario_name,
        "method": f"{method_a} - {method_b}",
        "n_known": ba["n_known"],
        "known_cases": ba["known_cases"],
        "known_controls": ba["known_controls"],
        "missing_cases": n_missing_cases,
        "missing_controls": n_missing_controls,
        "n_total": ba["n_total"],
        "total_cases": ba["total_cases"],
        "total_controls": ba["total_controls"],
        "observed_roc_auc": ba["observed_roc_auc"] - bb["observed_roc_auc"],
        "worst_roc_auc": ba["worst_roc_auc"] - bb["best_roc_auc"],
        "best_roc_auc": ba["best_roc_auc"] - bb["worst_roc_auc"],
        "observed_ap": ba["observed_ap"] - bb["observed_ap"],
        "worst_ap": ba["worst_ap"] - bb["best_ap"],
        "best_ap": ba["best_ap"] - bb["worst_ap"],
    }


def audit_geometries_35(
    plan: dict[str, Any],
    registry_df: pd.DataFrame,
    admission_df: pd.DataFrame,
    stage6_dir: Path,
    profiles_30: dict[str, pd.DataFrame],
    local_scores: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Audit all 35 dam axes, static dry masks, water proximity, and peak water risk."""
    refined = pd.read_csv(stage6_dir / "geometry_refined.csv").set_index("site")
    adm = admission_df.set_index("site")
    reg = registry_df.set_index("site")

    # Visual notes from dam_stage6/geometry.png inspection (index-verified)
    visual_notes = {
        "VT00308": "Road/bridge crosses embankment; wooded flanks; narrow crest strip",
        "NE01629": "Geometry reviewed (NAIP+3DEP+3xS2); aerial crest strip (-3m shift from DEM ridge); dry embankment",
        "MT03847": "Open terrain earth embankment; clear crest and water boundary",
        "VA029077": "Short wooded dam (121 m); dense canopy on flanks; narrow water margin",
        "MA03514": "Very short dam (89 m) surrounded by dense forest; high tree/water edge risk",
        "LA00009": "Geometry reviewed (NAIP+3DEP+3xS2); highway embankment guide; 50 m bridge segment (98-148 m) masked",
        "GA01563": "Curved shoreline embankment with wooded flanks and cove",
        "VA133005": "Very short wooded dam (91 m) adjacent to wetland/water; high mixed-pixel risk",
        "AZ00059": "Arid/dry sediment basin embankment; no open water in NAIP/S2",
        "OH02490": "Roadway along crest; wooded banks; missing SAR windows (burst 077_163486_IW1 bbox miss)",
        "AR01217": "Geometry reviewed (NAIP+3DEP+3xS2); clear open embankment (-5m shift to crest ridge)",
        "AL83001": "Curved road-topped saddle dike along reservoir; clear crest",
        "CT00465": "Short straight embankment bordering reservoir and woodland",
        "CA00156": "Open earth embankment with cleared downstream slope; clear crest",
        "IA02870": "Agricultural watershed earth dam; grass crest, clear water boundary",
        "AR01539": "Curved reservoir embankment with road/residential edge",
        "CT00435": "Straight embankment with spillway/wooded abutment",
        "CA00307": "Short curved dam; partial high-reflectance/bright shoreline",
        "CT00050": "Straight reservoir embankment with forested downstream face",
        "CT00003": "Long reservoir embankment bordering water and trees",
        "CA00443": "Large rockfill/earth dam in open canyon; bare slope, clear crest",
        "SC83011": "Cleared wide earth dike with road along crest",
        "SC83025": "Long road-topped dike (564 m) with cleared grass/paved surface",
        "CA00867": "Straight bare/grass embankment; clear water boundary",
        "IA00985": "Agricultural dry/small-pool watershed dam; SAR ref failed at burst edge (365d)",
        "AZ00074": "Arid flood-retarding earth embankment; no permanent pool",
        "AZ00173": "Arid flood-retarding embankment near suburban edge; no permanent pool",
        "LA00030": "Curved grass saddle dike with forested toe",
        "AR01195": "Straight wooded/grass watershed dam",
        "AR01415": "Curved watershed dam; wooded downstream slope",
        "AZ00167": "Arid flood-retarding earth embankment; no permanent pool",
        "NE01036": "Straight reservoir embankment along large open water body",
        "SC00529": "Cleared saddle dike with reservoir on north and forest on south",
        "IA02134": "Agricultural watershed embankment; grass crest",
        "IA01131": "Reservoir dam with wooded abutments and clear crest",
    }

    rows = []
    for site in sorted(plan):
        p = plan[site]
        axis = LineString(p["axis"])
        dry_grid = np.asarray(p["dry"], dtype=bool)
        x0, y0 = p["origin"]
        xs = x0 + 3.0 * (np.arange(dry_grid.shape[1]) + 0.5)
        ys = y0 - 3.0 * (np.arange(dry_grid.shape[0]) + 0.5)
        xx, yy = np.meshgrid(xs, ys)
        cell_xy = np.c_[xx.ravel(), yy.ravel()]
        cell_d = distance(axis, points(cell_xy))
        corridor_10 = cell_d <= 10.0
        corridor_15 = cell_d <= 15.0
        dry_flat = dry_grid.ravel()
        dry_frac_10m = float(dry_flat[corridor_10].mean()) if corridor_10.any() else np.nan
        dry_frac_15m = float(dry_flat[corridor_15].mean()) if corridor_15.any() else np.nan
        wet_cells = cell_xy[~dry_flat]
        min_dist_water_m = float(distance(axis, points(wet_cells)).min()) if len(wet_cells) else np.inf

        # Check water fraction around C30 peak and D_local peak (15 m radius)
        def _peak_water_frac(center_m: float | None) -> float:
            if center_m is None or not np.isfinite(center_m):
                return np.nan
            pt = axis.interpolate(float(center_m))
            near_pk = np.hypot(cell_xy[:, 0] - pt.x, cell_xy[:, 1] - pt.y) <= 15.0
            return float((~dry_flat[near_pk]).mean()) if near_pk.any() else np.nan

        c30_pk = (
            float(profiles_30[site].loc[profiles_30[site]["combined"].idxmax(), "center"])
            if site in profiles_30
            else None
        )
        dloc_pk = local_scores.get(site, {}).get("d_local_m")
        naip_id = str(adm.loc[site, "NAIP"]) if site in adm.index else p.get("image", "")
        naip_date = naip_id.split("_")[6][:8] if len(naip_id.split("_")) > 6 else ""
        s2_id = str(adm.loc[site, "Sentinel2"]) if site in adm.index else ""
        s2_date = s2_id.split("_")[2][:8] if len(s2_id.split("_")) > 2 else ""

        is_ref = site in refined.index
        water_risk = (
            "high"
            if (dry_frac_10m < 0.70 or min_dist_water_m <= 3.0)
            else ("moderate" if dry_frac_10m < 0.90 or min_dist_water_m <= 6.0 else "low")
        )
        crest_reliability = (
            "reviewed_3dep_s2"
            if is_ref
            else (
                "low_short_or_wooded"
                if (axis.length < 130 or dry_frac_10m < 0.75)
                else "unreviewed_naip_trace"
            )
        )
        rows.append(
            {
                "site": site,
                "dam_name": str(reg.loc[site, "dam_name"]) if site in reg.index else "",
                "incident_or_ref_date": str(reg.loc[site, "date"]) if site in reg.index else "",
                "mechanism": str(reg.loc[site, "incident_mech_1"]) if site in reg.index and pd.notna(reg.loc[site, "incident_mech_1"]) else "",
                "axis_length_m": float(axis.length),
                "naip_scene": naip_id,
                "naip_date": naip_date,
                "s2_scene": s2_id,
                "s2_date": s2_date,
                "geometry_reviewed": is_ref,
                "axis_dry_fraction_plan": float(adm.loc[site, "dry_fraction"]) if site in adm.index else np.nan,
                "corridor_10m_dry_fraction": dry_frac_10m,
                "corridor_15m_dry_fraction": dry_frac_15m,
                "min_dist_axis_to_masked_m": min_dist_water_m,
                "peak_c30_m": c30_pk if c30_pk is not None else np.nan,
                "peak_c30_water_frac_15m": _peak_water_frac(c30_pk),
                "peak_dlocal_m": dloc_pk if dloc_pk is not None else np.nan,
                "peak_dlocal_water_frac_15m": _peak_water_frac(dloc_pk),
                "water_contamination_risk": water_risk,
                "crest_reliability": crest_reliability,
                "unavailable_checks": "no_field_survey_or_dynamic_shoreline;no_3dep_review"
                if not is_ref
                else "no_field_survey_or_dynamic_shoreline;3dep_tile_date_unknown",
                "visual_notes": visual_notes.get(site, ""),
            }
        )
    return pd.DataFrame(rows)


def audit_historical_localization(
    downloads_dir: Path,
    stage6_dir: Path,
    stage5_dir: Path,
    vorosh_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Section 5 audit: Sardoba (G2, C7600, C8650 on project & optical axes)
    and Voroshilov (winter2022/2023 + crest2023 + GPR alignment).
    """
    rows = []
    meta_notes: dict[str, Any] = {
        "retrospective_atmospheric_caveat": (
            "Cached pair archives for Sardoba (sardoba_absolute_pairs.npz) and Voroshilov "
            "(dam_transfer.zip, vorosh_crest (3).zip) apply trend2d atmospheric detrending on the "
            "full multi-year/seasonal stack before pair extraction; only pair subsetting and SBAS "
            "inversion are strictly causal at each cutoff."
        )
    }

    # --- 1. SARDOBA ---
    sardoba_proj_axis, epsg_s, _, _ = s5.geometry("sardoba", 2019)
    opt_df = pd.read_csv(REPO_ROOT / "aoi/sardoba_stage3/axis_optical.csv")
    opt_axis = LineString(opt_df[["east_m", "north_m"]].to_numpy(float))
    targets_df = pd.read_csv(REPO_ROOT / "aoi/sardoba_stage3/axis_targets.csv").set_index("target")

    # Verify geographic transfer between optical axis and project axis
    transfer_check = {}
    sardoba_targets = {}
    for tname in ("G2", "C7600", "C8650"):
        tr = targets_df.loc[tname]
        pt = Point(float(tr["east_m"]), float(tr["north_m"]))
        s_opt = float(opt_axis.project(pt))
        s_proj = float(sardoba_proj_axis.project(pt))
        err_opt = float(opt_axis.distance(pt))
        err_proj = float(sardoba_proj_axis.distance(pt))
        # Compare with EVENTS["sardoba"] lon/lat for G2
        ev_lon, ev_lat = EVENTS["sardoba"][1], EVENTS["sardoba"][2]
        ev_pt = Point(*Transformer.from_crs(4326, epsg_s, always_xy=True).transform(ev_lon, ev_lat))
        transfer_check[tname] = {
            "east_m": float(tr["east_m"]),
            "north_m": float(tr["north_m"]),
            "optical_waterline_m": float(tr["waterline_m"]),
            "s_on_optical_axis_m": s_opt,
            "dist_to_optical_axis_m": err_opt,
            "s_on_project_axis_m": s_proj,
            "dist_to_project_axis_m": err_proj,
            "dist_to_stage5_event_pt_m": float(pt.distance(ev_pt)) if tname == "G2" else np.nan,
        }
        sardoba_targets[tname] = {"s_proj": s_proj, "s_opt": s_opt}
    meta_notes["sardoba_axis_transfer"] = transfer_check

    # Load Sardoba cached pairs and optical mask
    sardoba_optical = [
        dict(np.load(stage5_dir / "inputs" / f"s5sardoba_20160808_{k}.npz"))
        for k in ("B03", "B08", "SCL")
    ]
    with np.load(downloads_dir / "sardoba_absolute_pairs.npz", allow_pickle=False) as cache:
        sardoba_tracks = {o: s5.track_from_sardoba(cache, o) for o in ("ASC", "DESC")}

    sardoba_event = np.datetime64(EVENTS["sardoba"][0])

    def _eval_localization(
        site: str,
        source: str,
        axis_kind: str,
        orbit: str,
        lead: int,
        cutoff: str,
        target_name: str,
        target_m: float,
        f: pd.DataFrame | None,
        status: str,
        width: float = 25.0,
        coord_uncertainties: tuple[float, ...] = (12.5, 25.0, 50.0),
        is_post_hoc: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "site": site,
            "source": source,
            "axis_kind": axis_kind,
            "orbit": orbit,
            "lead": lead,
            "cutoff": cutoff,
            "target_name": target_name,
            "target_m": target_m,
            "status": status,
            "is_post_hoc": is_post_hoc,
            "n_centers": int(len(f)) if f is not None else 0,
            "target_supported": False,
            "nearest_center_dist_m": np.nan,
            "random_hit_prob": np.nan,
            "combined_max_m": np.nan,
            "combined_error_m": np.nan,
            "combined_outcome": "unavailable",
            "combined_target_rank": np.nan,
            "combined_target_pct": np.nan,
            "velocity_max_m": np.nan,
            "velocity_error_m": np.nan,
            "velocity_outcome": "unavailable",
            "velocity_target_rank": np.nan,
            "velocity_target_pct": np.nan,
            "note": note,
        }
        if f is None or len(f) == 0 or status != "ok":
            for u in coord_uncertainties:
                rec[f"combined_hit_u{int(u)}m"] = False
                rec[f"velocity_hit_u{int(u)}m"] = False
            return rec

        dists = np.abs(f["center"].to_numpy(float) - target_m)
        rec["nearest_center_dist_m"] = float(dists.min())
        in_target = dists <= width / 2.0
        rec["target_supported"] = bool(in_target.any())
        rec["random_hit_prob"] = float(in_target.mean())

        for m in ("combined", "velocity"):
            pick = f.loc[f[m].idxmax()]
            err = float(abs(float(pick["center"]) - target_m))
            rec[f"{m}_max_m"] = float(pick["center"])
            rec[f"{m}_error_m"] = err
            if not rec["target_supported"]:
                rec[f"{m}_outcome"] = "unavailable"
            else:
                rec[f"{m}_outcome"] = "hit" if err <= width / 2.0 else "miss"
                # Rank of best supported center covering target (1 = highest)
                best_tgt_val = float(f.loc[in_target, m].max())
                rank = int((f[m] > best_tgt_val).sum()) + 1
                rec[f"{m}_target_rank"] = rank
                rec[f"{m}_target_pct"] = float((f[m] <= best_tgt_val).mean() * 100.0)
            for u in coord_uncertainties:
                rec[f"{m}_hit_u{int(u)}m"] = bool(rec["target_supported"] and err <= u)
        return rec

    # Build shifted (+40 m normal) project axis for post-hoc reproduction check
    sardoba_proj_plus40 = sardoba_proj_axis.offset_curve(40.0)

    for lead in ALL_HORIZONS:
        stop = sardoba_event - lead * s5.DAYS
        start = stop - 179 * s5.DAYS
        for orbit in ("ASC", "DESC"):
            sol = None
            sol_status = "ok"
            try:
                sol = s5.solve(sardoba_tracks[orbit], str(start), str(stop))
                if stop - sol["dates"][-1] > 36 * s5.DAYS:
                    sol_status = "stale"
                    sol = None
            except ValueError as exc:
                sol_status = str(exc)

            mask = s5.land_mask(sardoba_optical, sol["xy"]) if sol is not None else None
            # 1a. Original project axis (stage5_axes.json)
            f_proj = None
            st_proj = sol_status
            if sol is not None:
                try:
                    f_proj = s6.profile(sol, sardoba_proj_axis, mask)
                except ValueError as exc:
                    st_proj = str(exc)
            for tname in ("G2", "C7600", "C8650"):
                rows.append(
                    _eval_localization(
                        "sardoba", "sardoba_absolute_pairs", "project_axis_stage6",
                        orbit, lead, str(stop), tname, sardoba_targets[tname]["s_proj"],
                        f_proj, st_proj,
                        note="Original Stage 6 project axis (dist G2->axis = 47.6 m)" if tname == "G2" else "Control site transferred to project axis",
                    )
                )

            # 1b. Independent optical shoreline axis (aoi/sardoba_stage3/axis_optical.csv)
            f_opt = None
            st_opt = sol_status
            if sol is not None:
                try:
                    f_opt = s6.profile(sol, opt_axis, mask)
                except ValueError as exc:
                    st_opt = str(exc)
            for tname in ("G2", "C7600", "C8650"):
                rows.append(
                    _eval_localization(
                        "sardoba", "sardoba_absolute_pairs", "optical_shoreline_axis",
                        orbit, lead, str(stop), tname, sardoba_targets[tname]["s_opt"],
                        f_opt, st_opt,
                        note="Independent pre-breach optical shoreline axis (sardoba_stage3/axis_optical.csv)",
                    )
                )

            # 1c. Post-hoc +40 m offset (30d only, explicitly flagged post-hoc)
            if lead == 30 and sol is not None:
                try:
                    f_p40 = s6.profile(sol, sardoba_proj_plus40, mask)
                    g2_pt = Point(float(targets_df.loc["G2", "east_m"]), float(targets_df.loc["G2", "north_m"]))
                    t_p40 = float(sardoba_proj_plus40.project(g2_pt))
                    rows.append(
                        _eval_localization(
                            "sardoba", "sardoba_absolute_pairs", "project_axis_plus40m_posthoc",
                            orbit, lead, str(stop), "G2", t_p40,
                            f_p40, "ok", is_post_hoc=True,
                            note="POST-HOC exploratory +40m normal shift; not an independent confirmation",
                        )
                    )
                except ValueError:
                    pass

    # --- 2. VOROSHILOV ---
    vorosh_axis, epsg_v, _, _ = s5.geometry("vorosh", 2023)
    ev_v_lon, ev_v_lat = EVENTS["vorosh"][1], EVENTS["vorosh"][2]
    v_target_pt = Point(*Transformer.from_crs(4326, epsg_v, always_xy=True).transform(ev_v_lon, ev_v_lat))
    v_target_m = float(vorosh_axis.project(v_target_pt))
    v_target_dist_m = float(vorosh_axis.distance(v_target_pt))

    # Map Voroshilov GPR lines & breach zone from vorosh_final/geometry.geojson onto common vorosh_axis
    v_gj = json.loads((vorosh_dir / "geometry.geojson").read_text())
    to_utm_v = Transformer.from_crs(4326, epsg_v, always_xy=True)
    gpr_intervals = {}
    for feat in v_gj["features"]:
        nm = feat["properties"].get("name")
        if feat["geometry"]["type"] == "LineString" and nm in ("056", "063", "042", "043", "breach", "west", "east", "crest"):
            coords = [to_utm_v.transform(lon, lat) for lon, lat in feat["geometry"]["coordinates"]]
            projs = [float(vorosh_axis.project(Point(x, y))) for x, y in coords]
            dists_ax = [float(vorosh_axis.distance(Point(x, y))) for x, y in coords]
            gpr_intervals[nm] = {
                "start_m": float(min(projs)),
                "end_m": float(max(projs)),
                "length_along_axis_m": float(max(projs) - min(projs)),
                "max_perp_dist_m": float(max(dists_ax)),
            }
    meta_notes["vorosh_target_m"] = v_target_m
    meta_notes["vorosh_target_dist_to_axis_m"] = v_target_dist_m
    meta_notes["vorosh_gpr_on_common_axis"] = gpr_intervals

    vorosh_optical = [
        dict(np.load(stage5_dir / "inputs" / f"vorosh_20200828_{k}.npz"))
        for k in ("B03", "B08", "SCL")
    ]
    v_groups: dict[str, dict[str, dict[str, Any]]] = {}
    with zipfile.ZipFile(downloads_dir / "dam_transfer_merged/dam_transfer.zip") as z:
        v_plan = pd.read_csv(z.open("inputs/orbits.csv")).query("site=='vorosh'")
        for year, part in v_plan.groupby("year"):
            if year in (2022, 2023):
                v_groups[f"winter{year}"] = {
                    r.orbit: s5.stack(z, r.cache) for r in part.itertuples()
                }
    with zipfile.ZipFile(downloads_dir / "vorosh_crest (3).zip") as z:
        v_groups["crest2023"] = {
            o: s5.stack(z, f"blocks/2023_{o}.npz") for o in ("ASC", "DESC")
        }

    vorosh_event = np.datetime64(EVENTS["vorosh"][0])
    for src_key, tracks in v_groups.items():
        for lead in ALL_HORIZONS:
            stop = vorosh_event - lead * s5.DAYS
            start = stop - 179 * s5.DAYS
            for orbit, tr in tracks.items():
                if tr["dates"].max() < start or tr["dates"].min() > stop:
                    continue
                f_v = None
                st_v = "ok"
                last_str = ""
                try:
                    sol = s5.solve(tr, str(start), str(stop))
                    last_str = str(sol["dates"][-1])
                    if stop - sol["dates"][-1] > 36 * s5.DAYS:
                        raise ValueError("stale")
                    f_v = s6.profile(sol, vorosh_axis, s5.land_mask(vorosh_optical, sol["xy"]))
                except ValueError as exc:
                    st_v = str(exc)
                rows.append(
                    _eval_localization(
                        "vorosh", src_key, "crest_axis_stage5",
                        orbit, lead, str(stop), "breach_center", v_target_m,
                        f_v, st_v,
                        coord_uncertainties=(5.0, 12.5, 25.0),
                        note=f"last={last_str}; GPR wet zones span both flanks (056/063 west, 042/043 east)",
                    )
                )

    return pd.DataFrame(rows), meta_notes


def audit_missing_windows(
    plan: dict[str, Any],
    checkpoints_dir: Path,
    stage6_dir: Path,
    registry_df: pd.DataFrame,
) -> dict[str, Any]:
    """Separate diagnostic audit for OH02490 (4 missing) and IA00985 (3 missing + 365d QC fail)."""
    diag: dict[str, Any] = {}

    # OH02490
    oh_idx = int(registry_df.index[registry_df.site == "OH02490"][0])
    oh_cat = pd.read_csv(stage6_dir / f"raw/{oh_idx}.csv")
    oh_bursts = (
        oh_cat.groupby(["bid", "orbit"])
        .agg(n_dates=("date", "nunique"), first=("date", "min"), last=("date", "max"))
        .reset_index()
        .to_dict("records")
    )
    diag["OH02490"] = {
        "role": "case",
        "registry_index": oh_idx,
        "selected_bid": plan["OH02490"]["bid"],
        "orbit": plan["OH02490"]["orbit"],
        "epsg": plan["OH02490"]["epsg"],
        "crop_lonlat": plan["OH02490"]["crop"],
        "ref_lonlat": plan["OH02490"]["ref"],
        "n_planned_files": len(plan["OH02490"]["files"]),
        "missing_windows": [f"OH02490_{h}.npz" for h in ALL_HORIZONS],
        "catalog_bursts": oh_bursts,
        "known_failure_mode": (
            "ASF/insardev transform reported empty intersection between burst 077_163486_IW1 "
            "and crop bbox. Verify one reference scene, real valid footprint, axis order, "
            "and dam/ref coverage before downloading full series; adjacent burst 077_163487_IW1 "
            "has identical 43 dates and is a candidate for a separate versioned run."
        ),
    }

    # IA00985
    ia_idx = int(registry_df.index[registry_df.site == "IA00985"][0])
    ia_cat = pd.read_csv(stage6_dir / f"raw/{ia_idx}.csv")
    ia_bursts = (
        ia_cat.groupby(["bid", "orbit"])
        .agg(n_dates=("date", "nunique"), first=("date", "min"), last=("date", "max"))
        .reset_index()
        .to_dict("records")
    )
    ia_diag: dict[str, Any] = {
        "role": "control",
        "registry_index": ia_idx,
        "selected_bid": plan["IA00985"]["bid"],
        "orbit": plan["IA00985"]["orbit"],
        "epsg": plan["IA00985"]["epsg"],
        "crop_lonlat": plan["IA00985"]["crop"],
        "ref_lonlat": plan["IA00985"]["ref"],
        "n_planned_files": len(plan["IA00985"]["files"]),
        "missing_windows": ["IA00985_180.npz", "IA00985_90.npz", "IA00985_30.npz"],
        "saved_failed_window": "IA00985_365.npz (insufficient_reference; do NOT overwrite/recompute under current QC)",
        "catalog_bursts": ia_bursts,
    }
    ia_p = checkpoints_dir / "IA00985_365.npz"
    if ia_p.exists():
        with np.load(ia_p, allow_pickle=False) as a:
            pair_los = a["pair_los"]
            pair_coh = a["pair_coh"]
            edges = a["edges"]
            ref = a["ref"].astype(bool)
            bg = a["bg"].astype(bool)
            cor = a["corridor"].astype(bool)
            xy = a["pair_xy"]
            dates = a["dates"]
            coh = mean_coh(pair_coh)
            ref_ok = ref & (coh >= 0.45)
            per_pair_ref = np.isfinite(pair_los[:, ref_ok]).sum(axis=1)
            dry = dry_mask_for_xy(xy, plan["IA00985"], erode=0)
            axis = LineString(plan["IA00985"]["axis"])
            d_ax = distance(axis, points(xy))
            adj = csr_matrix(
                (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                shape=(len(dates), len(dates)),
            )
            n_comp, _ = connected_components(adj + adj.T, directed=False)
            # Spatial extent of finite pixels vs ref region
            fin_all_pairs = np.isfinite(pair_los).all(axis=0)
            ia_diag["raw_365_audit"] = {
                "n_dates": int(len(dates)),
                "n_pairs": int(len(edges)),
                "graph_connected_components": int(n_comp),
                "n_pixels_total": int(len(xy)),
                "n_ref_pixels": int(ref.sum()),
                "n_bg_pixels": int(bg.sum()),
                "n_corridor_pixels": int(cor.sum()),
                "finite_frac_overall": float(np.isfinite(pair_los).mean()),
                "finite_frac_ref": float(np.isfinite(pair_los[:, ref]).mean()),
                "finite_frac_bg": float(np.isfinite(pair_los[:, bg]).mean()),
                "finite_frac_corridor": float(np.isfinite(pair_los[:, cor]).mean()),
                "ref_coh_ge_045": int(ref_ok.sum()),
                "ref_per_pair_finite_min": int(per_pair_ref.min()) if len(per_pair_ref) else 0,
                "ref_per_pair_finite_median": float(np.median(per_pair_ref)) if len(per_pair_ref) else 0.0,
                "bg_coh_ge_045_all_finite": int((bg & (coh >= 0.45) & fin_all_pairs).sum()),
                "corridor_10m_dry_coh_ge_040": int((dry & (d_ax <= 10.0) & (coh >= 0.40)).sum()),
                "ref_xy_bounds": [
                    float(xy[ref, 0].min()), float(xy[ref, 1].min()),
                    float(xy[ref, 0].max()), float(xy[ref, 1].max()),
                ],
                "finite_xy_bounds": [
                    float(xy[fin_all_pairs, 0].min()), float(xy[fin_all_pairs, 1].min()),
                    float(xy[fin_all_pairs, 0].max()), float(xy[fin_all_pairs, 1].max()),
                ],
                "diagnosis": (
                    "Burst 136_290214_IW3 valid footprint cuts across the NW corner of the crop where the "
                    "automatic reference circle (lon-0.008, lat+0.005) sits: only 2.5% of ref pixels are finite "
                    "(min 6 finite ref pixels in worst pair < 15 threshold). Meanwhile the dam corridor is 100% "
                    "finite (58 dry pixels <=10m with coh>=0.40), SBAS graph has 1 component, and 5,487 background "
                    "pixels are all-finite with coh>=0.45. Thus IA00985_365 is a valid scientific QC failure under "
                    "the frozen reference rule; recovering 180/90/30 will likely encounter the same burst-edge ref "
                    "clipping unless a separate versioned alternative dry reference or burst 063_133418_IW1 is used."
                ),
            }
    diag["IA00985"] = ia_diag
    return diag


def make_figures(
    out_dir: Path,
    inv_df: pd.DataFrame,
    site_df: pd.DataFrame,
    budget_df: pd.DataFrame,
    profiles_map: dict[tuple[str, int], pd.DataFrame],
    loc_df: pd.DataFrame,
    loc_meta: dict[str, Any],
    plan: dict[str, Any],
    checkpoints_dir: Path,
) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # --- Fig 1: Availability matrix (35 dams x 4 horizons) ---
    labels_ord = (
        site_df[["site", "case"]]
        .sort_values(["case", "site"], ascending=[False, True])
        .reset_index(drop=True)
    )
    sites_ord = labels_ord["site"].tolist()
    mat = np.zeros((len(sites_ord), 4), dtype=int)
    ann = [["" for _ in range(4)] for _ in range(len(sites_ord))]
    inv_lu = inv_df.set_index(["site", "lead"])
    for r, s in enumerate(sites_ord):
        for c, h in enumerate(ALL_HORIZONS):
            row = inv_lu.loc[(s, h)]
            if row["usable"]:
                mat[r, c] = 2
                ann[r][c] = f"{int(row['centers'])}"
            elif row["status"] == "missing":
                mat[r, c] = 0
                ann[r][c] = "miss"
            else:
                mat[r, c] = 1
                ann[r][c] = "QC fail"
    fig, ax = plt.subplots(figsize=(6.8, 9.5), layout="constrained")
    cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#d95f02", "#2b8cbe"])
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
    for r in range(len(sites_ord)):
        for c in range(4):
            ax.text(
                c, r, ann[r][c], ha="center", va="center",
                fontsize=7.5, color="white" if mat[r, c] == 2 else "black",
            )
    ax.axhline(9.5, color="black", lw=1.5)
    ylabels = [
        f"{s} ({'case' if c == 1 else 'ctrl'})"
        for s, c in zip(labels_ord["site"], labels_ord["case"])
    ]
    ax.set_yticks(range(len(sites_ord)), ylabels, fontsize=7.5)
    ax.set_xticks(range(4), [f"{h}d" for h in ALL_HORIZONS])
    ax.set_title("Stage 6 Window Availability & Supported Centers (35 US Dams)")
    ax.set_xlabel("Horizon before cutoff (number = supported 5 m centers)")
    p1 = fig_dir / "fig1_availability_matrix.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1.name)

    # --- Fig 2: Local vs Peak distributions & individual trajectories ---
    valid = site_df[site_df["local_status"] == "ok"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")

    ax = axes[0]
    metrics_plot = [("d_local", "D_local"), ("d_peak", "D_peak"), ("d_local_vel", "D_local(vel)"), ("c30_S", "C30 (S)"), ("v30_S", "Vel30 (S)")]
    positions = np.arange(len(metrics_plot))
    rng_j = np.random.default_rng(42)
    for i, (col, lbl) in enumerate(metrics_plot):
        for grp, offset, colr, mk, glbl in [(1, -0.16, "#b2182b", "o", "Cases (n=9)"), (0, 0.16, "#2166ac", "s", "Controls (n=24)")]:
            vals = valid.loc[valid["case"] == grp, col].to_numpy(float)
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            ax.plot([i + offset, i + offset], [q25, q75], color=colr, lw=2.2)
            ax.scatter(
                i + offset + rng_j.uniform(-0.05, 0.05, size=len(vals)),
                vals, s=18, alpha=0.55, color=colr, marker=mk,
                label=glbl if i == 0 else None,
            )
            ax.scatter([i + offset], [med], s=55, color=colr, edgecolor="white", zorder=5, marker="D")
    ax.axhline(0, color="#666", lw=0.8, ls="--")
    ax.set_xticks(positions, [x[1] for x in metrics_plot])
    ax.set_ylabel("LOS rate / change [mm/yr]")
    ax.set_title("Distributions on Common Centers S (median + IQR)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    x_h = np.array([365, 180, 90, 30])
    for grp, colr, alpha, lw, glbl in [(0, "#4393c3", 0.25, 0.9, "Controls (indiv.)"), (1, "#b2182b", 0.55, 1.2, "Cases (indiv.)")]:
        sub = valid[valid["case"] == grp]
        curves = []
        for r in sub.itertuples():
            vals = np.array([r.retro_c365, r.retro_c180, r.retro_c90, r.retro_c30], dtype=float)
            curves.append(vals)
            ax.plot(x_h, vals, color=colr, alpha=alpha, lw=lw)
        med_curve = np.nanmedian(np.vstack(curves), axis=0)
        ax.plot(
            x_h, med_curve, color=colr, lw=2.6, marker="o",
            label=f"{'Cases' if grp == 1 else 'Controls'} median (retrospective s*_30)",
        )
    ax.invert_xaxis()
    ax.set_xticks(x_h, ["365d", "180d", "90d", "30d"])
    ax.set_xlabel("Horizon before cutoff")
    ax.set_ylabel("Combined score C(s*_30) [mm/yr]")
    ax.set_title("Retrospective Trajectories at 30d Peak-Growth Center s*_30")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.2)

    p2 = fig_dir / "fig2_local_vs_peak_trajectories.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2.name)

    # --- Fig 3: Equal-budget inspection curve ---
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    styles = [
        ("c30_S", "C30 (baseline combined)", "#b2182b", "-", 2.2),
        ("v30_S", "Velocity 30d", "#4d4d4d", "--", 1.7),
        ("d_local", "D_local (C30 - C365 same center)", "#1b7837", "-", 2.2),
        ("d_peak", "D_peak (max C30 - max C365)", "#762a83", "-.", 1.7),
        ("d_local_vel", "D_local_vel (v30 - v365)", "#e08214", ":", 1.7),
        ("random", "Random / constant", "#999999", "--", 1.1),
    ]
    b_main = budget_df[budget_df["cohort"] == "us_33_common_365_30"]
    for m, lbl, colr, ls, lw in styles:
        g = b_main[b_main["method"] == m].sort_values("k")
        if g.empty:
            continue
        ax.plot(g["k"], g["expected_cases"], label=lbl, color=colr, ls=ls, lw=lw)
        if m in ("c30_S", "d_local"):
            ax.fill_between(g["k"], g["min_cases"], g["max_cases"], color=colr, alpha=0.12)
    for kv in (3, 5, 10):
        ax.axvline(kv, color="#cccccc", ls=":", lw=1.0)
        ax.text(kv + 0.3, 0.25, f"k={kv}", fontsize=7.5, color="#555")
    ax.set_xlim(1, 33)
    ax.set_ylim(0, 9.3)
    ax.set_xlabel("Inspection budget k (dams inspected out of 33)")
    ax.set_ylabel("Expected registered cases found (out of 9)")
    ax.set_title("Equal-Budget Case Recovery Curve (33 Complete US Dams)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.2)
    p3 = fig_dir / "fig3_inspection_budget.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3.name)

    # --- Fig 4: Profiles C365 vs C30 for all 9 available case dams ---
    cases_ok = valid[valid["case"] == 1].sort_values("site")
    fig, axes = plt.subplots(3, 3, figsize=(12.0, 8.8), layout="constrained")
    for ax, r in zip(axes.ravel(), cases_ok.itertuples()):
        p365 = profiles_map[(r.site, 365)].sort_values("center")
        p30 = profiles_map[(r.site, 30)].sort_values("center")
        # Insert NaN breaks where gap > 5 m
        def _plot_broken(df_p, col, color, label, ls="-"):
            c = df_p["center"].to_numpy(float)
            v = df_p[col].to_numpy(float)
            cx, vx = [], []
            for i in range(len(c)):
                if i > 0 and c[i] - c[i - 1] > 5.01:
                    cx.append(np.nan)
                    vx.append(np.nan)
                cx.append(c[i])
                vx.append(v[i])
            ax.plot(cx, vx, color=color, ls=ls, lw=1.5, label=label)

        _plot_broken(p365, "combined", "#2166ac", "C365", "--")
        _plot_broken(p30, "combined", "#b2182b", "C30", "-")
        ax.axvline(r.d_local_m, color="#1b7837", ls=":", lw=1.2, label="s* (D_local)")
        ax.axhline(20.0, color="#999999", ls=":", lw=0.8)
        ax.set_title(
            f"{r.site} | C30={r.c30_S:.1f}, D_loc={r.d_local:+.1f}, D_pk={r.d_peak:+.1f}",
            fontsize=8.5,
        )
        ax.set_xlabel("Chainage [m]", fontsize=8)
        ax.set_ylabel("C [mm/yr]", fontsize=8)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Case Dams (n=9): C365 vs C30 Along Dam Axis (gaps shown as breaks)", fontsize=11)
    p4 = fig_dir / "fig4_profiles_cases.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    saved.append(p4.name)

    # --- Fig 5: Historical localization summary (Sardoba + Voroshilov) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    ax = axes[0]
    s_sub = loc_df[(loc_df["site"] == "sardoba") & (~loc_df["is_post_hoc"]) & (loc_df["target_name"] == "G2")]
    # Show availability & nearest center distance by axis_kind and horizon
    for idx_k, (ak, lbl, colr, mk) in enumerate([
        ("project_axis_stage6", "Project axis (Stage 6)", "#b2182b", "o"),
        ("optical_shoreline_axis", "Optical shoreline axis", "#2166ac", "s"),
    ]):
        for o_i, orb in enumerate(("ASC", "DESC")):
            g = s_sub[(s_sub["axis_kind"] == ak) & (s_sub["orbit"] == orb)].sort_values("lead")
            ls = "-" if orb == "ASC" else "--"
            ax.plot(
                g["lead"], g["nearest_center_dist_m"], marker=mk, ls=ls, color=colr,
                label=f"{lbl} ({orb})",
            )
    ax.axhline(12.5, color="#1b7837", ls=":", lw=1.2, label="Support radius (12.5 m)")
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xticks([365, 180, 90, 30], ["365d", "180d", "90d", "30d"])
    ax.set_xlabel("Horizon before May 1, 2020 breach")
    ax.set_ylabel("Distance from G2 to nearest supported center [m]")
    ax.set_title("Sardoba G2 Target Support: Project vs Optical Axis")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.2)

    ax = axes[1]
    v_gpr = loc_meta.get("vorosh_gpr_on_common_axis", {})
    y_pos = 0
    for nm, colr in [("056", "#386cb0"), ("063", "#7fc97f"), ("breach", "#b2182b"), ("042", "#fdc086"), ("043", "#beaed4")]:
        if nm in v_gpr:
            seg = v_gpr[nm]
            ax.barh(y_pos, seg["end_m"] - seg["start_m"], left=seg["start_m"], height=0.55, color=colr, alpha=0.8)
            if seg["end_m"] < 80.0:
                ax.text(seg["start_m"] - 2, y_pos, f"{nm} ({seg['start_m']:.0f}–{seg['end_m']:.0f} m)", va="center", ha="right", fontsize=7.5)
            else:
                ax.text(seg["end_m"] + 2, y_pos, f"{nm} ({seg['start_m']:.0f}–{seg['end_m']:.0f} m)", va="center", ha="left", fontsize=7.5)
            y_pos += 1
    v_ok = loc_df[(loc_df["site"] == "vorosh") & (loc_df["status"] == "ok")]
    for r in v_ok.itertuples():
        ax.barh(y_pos, 25.0, left=r.combined_max_m - 12.5, height=0.45, color="#252525", alpha=0.75)
        ax.text(
            r.combined_max_m + 14.5, y_pos,
            f"{r.source} {r.lead}d {r.orbit}: {r.combined_outcome} (err={r.combined_error_m:.1f}m)",
            va="center", fontsize=7.5,
        )
        y_pos += 1
    ax.axvline(loc_meta["vorosh_target_m"], color="#b2182b", ls="--", lw=1.3, label="Mapped breach center")
    ax.axvspan(loc_meta["vorosh_target_m"] - 12.5, loc_meta["vorosh_target_m"] + 12.5, color="#b2182b", alpha=0.12)
    ax.set_yticks([])
    ax.set_xlim(-22, 225)
    ax.set_xlabel("Chainage along Voroshilov crest axis [m]")
    ax.set_title("Voroshilov: GPR Profiles, Breach Zone & Stage 6 Peaks (no 30d window)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.grid(axis="x", alpha=0.2)

    p5 = fig_dir / "fig5_historical_localization.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    saved.append(p5.name)

    # --- Fig 6: IA00985_365 spatial diagnostic ---
    ia_p = checkpoints_dir / "IA00985_365.npz"
    if ia_p.exists():
        with np.load(ia_p, allow_pickle=False) as a:
            xy = a["pair_xy"]
            fin = np.isfinite(a["pair_los"]).all(axis=0)
            ref = a["ref"].astype(bool)
            cor = a["corridor"].astype(bool)
            bg = a["bg"].astype(bool)
        fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
        ax.scatter(xy[bg & ~fin, 0], xy[bg & ~fin, 1], s=2, c="#d9d9d9", label="BG NaN (outside burst)")
        ax.scatter(xy[bg & fin, 0], xy[bg & fin, 1], s=2, c="#9ecae1", label="BG all-finite")
        ax.scatter(xy[ref & ~fin, 0], xy[ref & ~fin, 1], s=4, c="#fb6a4a", label="Ref NaN (burst edge)")
        ax.scatter(xy[ref & fin, 0], xy[ref & fin, 1], s=6, c="#a50f15", label="Ref all-finite (6–57 px)")
        ax.scatter(xy[cor & fin, 0], xy[cor & fin, 1], s=4, c="#238b45", label="Corridor all-finite (100%)")
        ax_ls = LineString(plan["IA00985"]["axis"])
        ax.plot(*ax_ls.xy, color="black", lw=2.0, label="Dam axis")
        ax.set_aspect("equal")
        ax.set_xlabel("UTM Easting [m] (EPSG:32615)")
        ax.set_ylabel("UTM Northing [m]")
        ax.set_title("IA00985 (365d, 136_290214_IW3): Reference Clipped by Burst Edge")
        ax.legend(frameon=False, fontsize=7.5, markerscale=2.0, loc="lower left")
        ax.ticklabel_format(style="plain", useOffset=False)
        p6 = fig_dir / "fig6_ia00985_diagnostic.png"
        fig.savefig(p6, dpi=160)
        plt.close(fig)
        saved.append(p6.name)

    return saved


def run_validation(
    checkpoints_dir: Path,
    stage6_dir: Path,
    stage5_dir: Path,
    vorosh_dir: Path,
    downloads_dir: Path,
    out_dir: Path,
    prelim_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = json.loads(k6.PLAN.read_text())
    labels = pd.read_csv(s6.DATA / "labels.csv")
    registry_df = pd.read_csv(stage6_dir / "registry.csv")
    admission_df = pd.read_csv(stage6_dir / "admission.csv")

    sig = k6.signature()
    legacy = k6.LEGACY_SIGNATURES.get(sig, ())
    allowed_sigs = {sig, *legacy}

    # --- Step 1: Audit all 35 x 4 = 140 windows (no mutation of checkpoints_dir) ---
    inv_rows = []
    profiles_map: dict[tuple[str, int], pd.DataFrame] = {}
    solved_map: dict[tuple[str, int], dict[str, Any]] = {}
    meta_map: dict[tuple[str, int], dict[str, Any]] = {}
    all_profiles_list = []

    # Check Downloads archives for any version conflicts against checkpoints_dir
    archive_conflicts = []
    ck_hashes = {p.name: sha256_file(p) for p in sorted(checkpoints_dir.glob("*.npz"))}
    for zname in (
        "dam_stage6_part1 (1).zip",
        "dam_stage6_part1 (2).zip",
        "dam_stage6_part2 (1).zip",
        "dam_stage6_part3 (1).zip",
        "dam_stage6_pilot_AR01217.zip",
    ):
        zp = downloads_dir / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for member in z.namelist():
                if not member.endswith(".npz"):
                    continue
                bn = Path(member).name
                h = sha256_bytes(z.read(member))
                if bn not in ck_hashes or ck_hashes[bn] != h:
                    archive_conflicts.append({"archive": zname, "member": bn, "hash": h})

    for site in sorted(plan):
        for lead in ALL_HORIZONS:
            p = checkpoints_dir / f"{site}_{lead}.npz"
            inv, prof, extra = validate_window_npz(p, site, lead, plan[site], allowed_sigs)
            inv_rows.append(inv)
            if extra is not None:
                meta_map[(site, lead)] = extra["row"]
                if extra.get("sol") is not None:
                    solved_map[(site, lead)] = extra["sol"]
            if prof is not None and inv["usable"]:
                profiles_map[(site, lead)] = prof
                all_profiles_list.append(
                    prof.assign(site=site, lead=lead, orbit=plan[site]["orbit"], bid=plan[site]["bid"])
                )

    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(out_dir / "inventory.csv", index=False)

    profiles_df = pd.concat(all_profiles_list, ignore_index=True)
    profiles_df.to_csv(out_dir / "profiles.csv.gz", index=False, compression="gzip")

    # --- Step 2: Reproduce baseline Stage 6 table without changes (before labels enter new scores) ---
    base_rows = []
    for (site, lead), prof in sorted(profiles_map.items()):
        s_row = s6.summary(prof)
        base_rows.append({"site": site, "lead": lead, **s_row})
    base_scores_df = pd.DataFrame(base_rows)
    repro_metrics_df = s6.evaluate(base_scores_df, labels)

    # Compare against preliminary_metrics.csv if provided
    repro_diff_max = np.nan
    if prelim_dir is not None and (prelim_dir / "preliminary_metrics.csv").exists():
        prev_m = pd.read_csv(prelim_dir / "preliminary_metrics.csv")
        m_cmp = repro_metrics_df.merge(prev_m, on=["lead", "method"], suffixes=("_repro", "_prev"))
        num_cols = ["roc_auc", "average_precision", "case_flag_rate", "control_flag_rate"]
        diffs = [
            np.nanmax(np.abs(m_cmp[f"{c}_repro"] - m_cmp[f"{c}_prev"]))
            for c in num_cols
        ]
        repro_diff_max = float(np.nanmax(diffs))

    # --- Step 3: Build blind site-level score table (NO labels attached yet) ---
    site_rows = []
    cov_rows = []
    for site in sorted(plan):
        p_entry = plan[site]
        inv_site = inv_df[inv_df["site"] == site].set_index("lead")
        row: dict[str, Any] = {
            "site": site,
            "orbit": p_entry["orbit"],
            "bid": p_entry["bid"],
            "epsg": p_entry["epsg"],
            "axis_length_m": float(LineString(p_entry["axis"]).length),
            "n_usable_horizons": int(inv_site["usable"].sum()),
        }
        for h in ALL_HORIZONS:
            row[f"status_{h}"] = str(inv_site.loc[h, "status"])
            row[f"centers_{h}"] = inv_site.loc[h, "centers"]
            row[f"supported_m_{h}"] = inv_site.loc[h, "supported_m"]
            row[f"last_age_{h}"] = inv_site.loc[h, "last_age_days"]
            row[f"coh_med_{h}"] = inv_site.loc[h, "corridor_coh_median"]
            row[f"n_ref_{h}"] = inv_site.loc[h, "n_ref_connected"]
            row[f"n_bg_{h}"] = inv_site.loc[h, "n_bg_connected"]
            if (site, h) in profiles_map:
                pf = profiles_map[(site, h)]
                row[f"c{h}_full"] = float(pf["combined"].max())
                row[f"v{h}_full"] = float(pf["velocity"].max())
                row[f"diff{h}_full"] = float(pf["differential"].max())
                row[f"curv{h}_full"] = float(pf["curvature"].max())
                row[f"wet{h}_full"] = float(pf["wet"].max())
                row[f"min_px_min_{h}"] = int(pf["min_pixels"].min())
                row[f"min_px_med_{h}"] = float(pf["min_pixels"].median())

        # Verify track & axis identity across all usable horizons for this dam
        usable_hs = [h for h in ALL_HORIZONS if (site, h) in profiles_map]
        for h_other in usable_hs[1:]:
            validate_axis_and_track(
                meta_map[(site, usable_hs[0])],
                meta_map[(site, h_other)],
                p_entry,
                p_entry,
            )

        # Primary 365 -> 30 local vs peak comparison
        if (site, 365) in profiles_map and (site, 30) in profiles_map:
            lc = compute_local_change(profiles_map[(site, 365)], profiles_map[(site, 30)])
            row["local_status"] = lc["status"]
            row.update({k: v for k, v in lc.items() if k != "status"})
            if lc["status"] == "ok":
                row["c30_S"] = lc["c_late_S"]
                row["v30_S"] = lc["v_late_S"]
                row["c365_S"] = lc["c_early_S"]
                row["v365_S"] = lc["v_early_S"]
            # Retrospective trajectory at 30d d_local center (clearly marked retrospective)
            s_star = lc.get("d_local_m")
            for h in ALL_HORIZONS:
                if s_star is not None and (site, h) in profiles_map:
                    pf = profiles_map[(site, h)].set_index("center")
                    row[f"retro_c{h}"] = float(pf.loc[s_star, "combined"]) if s_star in pf.index else np.nan
                    row[f"retro_v{h}"] = float(pf.loc[s_star, "velocity"]) if s_star in pf.index else np.nan
                else:
                    row[f"retro_c{h}"] = np.nan
                    row[f"retro_v{h}"] = np.nan
        else:
            row["local_status"] = (
                "missing_365_or_30"
                if inv_site.loc[365, "status"] == "missing" or inv_site.loc[30, "status"] == "missing"
                else f"unusable_365:{inv_site.loc[365, 'status']}_30:{inv_site.loc[30, 'status']}"
            )
            for h in ALL_HORIZONS:
                row[f"retro_c{h}"] = np.nan
                row[f"retro_v{h}"] = np.nan

        # Causal early-detection local growth at intermediate horizons 180d and 90d (re-selecting s* causally!)
        for h_int in (180, 90):
            if (site, 365) in profiles_map and (site, h_int) in profiles_map:
                lc_h = compute_local_change(
                    profiles_map[(site, 365)], profiles_map[(site, h_int)], late_label=str(h_int)
                )
                row[f"d_local_{h_int}"] = lc_h.get("d_local", np.nan)
                row[f"d_peak_{h_int}"] = lc_h.get("d_peak", np.nan)
                row[f"d_local_vel_{h_int}"] = lc_h.get("d_local_vel", np.nan)
                row[f"c{h_int}_S"] = lc_h.get("c_late_S", np.nan)
                row[f"v{h_int}_S"] = lc_h.get("v_late_S", np.nan)
            else:
                row[f"d_local_{h_int}"] = np.nan
                row[f"d_peak_{h_int}"] = np.nan
                row[f"d_local_vel_{h_int}"] = np.nan
                row[f"c{h_int}_S"] = np.nan
                row[f"v{h_int}_S"] = np.nan

        # Common intersection across ALL 4 horizons
        if all((site, h) in profiles_map for h in ALL_HORIZONS):
            c_all4 = profiles_map[(site, 365)]["center"]
            for h in (180, 90, 30):
                c_all4 = pd.Index(c_all4).intersection(profiles_map[(site, h)]["center"])
            row["n_common_all4"] = int(len(c_all4))
            if len(c_all4) >= 3:
                p365_4 = profiles_map[(site, 365)][profiles_map[(site, 365)]["center"].isin(c_all4)]
                p30_4 = profiles_map[(site, 30)][profiles_map[(site, 30)]["center"].isin(c_all4)]
                lc4 = compute_local_change(p365_4, p30_4)
                row["d_local_all4"] = lc4.get("d_local", np.nan)
                row["d_peak_all4"] = lc4.get("d_peak", np.nan)
                row["c30_all4"] = lc4.get("c_late_S", np.nan)
                row["v30_all4"] = lc4.get("v_late_S", np.nan)
            else:
                row["d_local_all4"] = row["d_peak_all4"] = row["c30_all4"] = row["v30_all4"] = np.nan
        else:
            row["n_common_all4"] = 0
            row["d_local_all4"] = row["d_peak_all4"] = row["c30_all4"] = row["v30_all4"] = np.nan

        # --- Sensitivity variants computed BLIND before attaching labels ---
        # A. Common dry pixels (re-profile on identical dry pixel set across 365d & 30d)
        if (site, 365) in solved_map and (site, 30) in solved_map and row["local_status"] == "ok":
            try:
                pe_cp, pl_cp, px_stats = common_dry_pixel_profiles(
                    solved_map[(site, 365)], solved_map[(site, 30)], p_entry
                )
                lc_cp = compute_local_change(pe_cp, pl_cp)
                row.update(px_stats)
                row["d_local_common_px"] = lc_cp.get("d_local", np.nan)
                row["d_peak_common_px"] = lc_cp.get("d_peak", np.nan)
                row["c30_common_px"] = lc_cp.get("c_late_S", np.nan)
                row["v30_common_px"] = lc_cp.get("v_late_S", np.nan)
                row["n_centers_common_px"] = lc_cp.get("n_common_centers", 0)
            except ValueError:
                row["d_local_common_px"] = row["d_peak_common_px"] = np.nan
                row["c30_common_px"] = row["v30_common_px"] = np.nan
                row["n_centers_common_px"] = 0
        else:
            row["n_valid_pixels_early"] = np.nan
            row["n_valid_pixels_late"] = np.nan
            row["n_common_valid_pixels"] = np.nan
            row["d_local_common_px"] = row["d_peak_common_px"] = np.nan
            row["c30_common_px"] = row["v30_common_px"] = np.nan
            row["n_centers_common_px"] = 0

        # B. Equal center count (k=3: first, mid, last; k=5 evenly spaced)
        if row["local_status"] == "ok":
            p365 = profiles_map[(site, 365)]
            p30 = profiles_map[(site, 30)]
            common_c = np.sort(np.intersect1d(p365["center"].to_numpy(float), p30["center"].to_numpy(float)))
            for k_eq in (3, 5):
                if len(common_c) >= k_eq:
                    sel_c = select_equal_centers(common_c, k=k_eq)
                    lc_eq = compute_local_change(
                        p365[p365["center"].isin(sel_c)],
                        p30[p30["center"].isin(sel_c)],
                        min_common=k_eq,
                    )
                    row[f"d_local_eq{k_eq}"] = lc_eq["d_local"]
                    row[f"d_peak_eq{k_eq}"] = lc_eq["d_peak"]
                    row[f"c30_eq{k_eq}"] = lc_eq["c_late_S"]
                    row[f"v30_eq{k_eq}"] = lc_eq["v_late_S"]
                else:
                    row[f"d_local_eq{k_eq}"] = row[f"d_peak_eq{k_eq}"] = np.nan
                    row[f"c30_eq{k_eq}"] = row[f"v30_eq{k_eq}"] = np.nan

            # C. Non-overlapping centers (25m non-overlapping middle cells; 75m fully non-overlapping 3-cell stencils)
            for sp in (25, 75):
                sel_sp = select_non_overlapping_centers(common_c, float(sp))
                row[f"n_nonoverlap_{sp}m"] = len(sel_sp)
                if len(sel_sp) >= 2:
                    lc_sp = compute_local_change(
                        p365[p365["center"].isin(sel_sp)],
                        p30[p30["center"].isin(sel_sp)],
                        min_common=2,
                    )
                    row[f"d_local_no{sp}m"] = lc_sp["d_local"]
                    row[f"d_peak_no{sp}m"] = lc_sp["d_peak"]
                    row[f"c30_no{sp}m"] = lc_sp["c_late_S"]
                    row[f"v30_no{sp}m"] = lc_sp["v_late_S"]
                else:
                    row[f"d_local_no{sp}m"] = row[f"d_peak_no{sp}m"] = np.nan
                    row[f"c30_no{sp}m"] = row[f"v30_no{sp}m"] = np.nan

            # D. Grid-offset shifts (+1, +2, +3, +4 m) and stricter dry mask (erode=1 -> 3m water buffer; corridor <=6m)
            axis = LineString(p_entry["axis"])
            sol365, sol30 = solved_map[(site, 365)], solved_map[(site, 30)]
            dry0_365 = dry_mask_for_xy(sol365["xy"], p_entry, erode=0)
            dry0_30 = dry_mask_for_xy(sol30["xy"], p_entry, erode=0)
            for off in (1, 2, 3, 4):
                try:
                    pe_o = compute_profile_from_arrays(
                        sol365["xy"], sol365["coh"], sol365["rate"], axis, dry0_365, grid_offset=float(off)
                    )
                    pl_o = compute_profile_from_arrays(
                        sol30["xy"], sol30["coh"], sol30["rate"], axis, dry0_30, grid_offset=float(off)
                    )
                    lc_o = compute_local_change(pe_o, pl_o)
                    row[f"d_local_off{off}"] = lc_o.get("d_local", np.nan)
                    row[f"d_peak_off{off}"] = lc_o.get("d_peak", np.nan)
                    row[f"c30_off{off}"] = lc_o.get("c_late_S", np.nan)
                except ValueError:
                    row[f"d_local_off{off}"] = row[f"d_peak_off{off}"] = row[f"c30_off{off}"] = np.nan

            # Pre-specified geometry/mask sensitivity applied equally to both groups:
            # (i) 3m water erosion buffer (erode=1)
            dry1_365 = dry_mask_for_xy(sol365["xy"], p_entry, erode=1)
            dry1_30 = dry_mask_for_xy(sol30["xy"], p_entry, erode=1)
            try:
                pe_er = compute_profile_from_arrays(sol365["xy"], sol365["coh"], sol365["rate"], axis, dry1_365)
                pl_er = compute_profile_from_arrays(sol30["xy"], sol30["coh"], sol30["rate"], axis, dry1_30)
                lc_er = compute_local_change(pe_er, pl_er)
                row["d_local_erode3m"] = lc_er.get("d_local", np.nan)
                row["d_peak_erode3m"] = lc_er.get("d_peak", np.nan)
                row["c30_erode3m"] = lc_er.get("c_late_S", np.nan)
                row["v30_erode3m"] = lc_er.get("v_late_S", np.nan)
            except ValueError:
                row["d_local_erode3m"] = row["d_peak_erode3m"] = row["c30_erode3m"] = row["v30_erode3m"] = np.nan

            # (ii) Tighter corridor (<= 6 m from axis instead of 10 m)
            try:
                pe_6 = compute_profile_from_arrays(sol365["xy"], sol365["coh"], sol365["rate"], axis, dry0_365, max_dist=6.0)
                pl_6 = compute_profile_from_arrays(sol30["xy"], sol30["coh"], sol30["rate"], axis, dry0_30, max_dist=6.0)
                lc_6 = compute_local_change(pe_6, pl_6)
                row["d_local_cor6m"] = lc_6.get("d_local", np.nan)
                row["d_peak_cor6m"] = lc_6.get("d_peak", np.nan)
                row["c30_cor6m"] = lc_6.get("c_late_S", np.nan)
                row["v30_cor6m"] = lc_6.get("v_late_S", np.nan)
            except ValueError:
                row["d_local_cor6m"] = row["d_peak_cor6m"] = row["c30_cor6m"] = row["v30_cor6m"] = np.nan

        row["random"] = 0.5
        site_rows.append(row)

    # Blind score table complete; NOW join geometry audit and outcome labels ONLY for evaluation
    blind_df = pd.DataFrame(site_rows)
    profiles_30_only = {s: pf for (s, h), pf in profiles_map.items() if h == 30}
    local_scores_lu = {
        r["site"]: r for r in site_rows if r.get("local_status") == "ok"
    }
    geom_df = audit_geometries_35(
        plan, registry_df, admission_df, stage6_dir, profiles_30_only, local_scores_lu
    )
    cov_df = blind_df[
        [
            "site", "orbit", "bid", "axis_length_m", "n_usable_horizons", "local_status",
            "centers_365", "centers_180", "centers_90", "centers_30",
            "n_common_centers", "intersection_fraction", "n_gaps_common", "supported_m_common",
            "n_common_all4", "n_valid_pixels_early", "n_valid_pixels_late", "n_common_valid_pixels",
            "n_centers_common_px", "min_px_min_365", "min_px_med_365", "min_px_min_30", "min_px_med_30",
            "coh_med_365", "coh_med_30", "last_age_365", "last_age_30",
            "n_ref_365", "n_ref_30", "n_bg_365", "n_bg_30",
        ]
    ].merge(geom_df, on=["site", "axis_length_m"], how="left", validate="one_to_one")
    cov_df.to_csv(out_dir / "coverage.csv", index=False)

    # Attach labels for evaluation
    site_df = blind_df.merge(labels, on="site", validate="one_to_one")
    site_df.to_csv(out_dir / "site_scores.csv", index=False)

    # --- Step 4: Statistical evaluation (metrics.csv, inspection_budget.csv, sensitivity.csv) ---
    ok33 = site_df[site_df["local_status"] == "ok"].copy()

    # 4a. Baseline reproduction on all 4 horizons with shared bootstrap indices per horizon
    metric_tables = []
    comp_tables = []
    for h in ALL_HORIZONS:
        sub_h = base_scores_df[base_scores_df["lead"] == h].merge(labels, on="site", validate="one_to_one")
        pt_h, cp_h = paired_bootstrap_metrics(
            sub_h, "case",
            ["velocity", "differential", "curvature", "combined", "wet", "random"],
            [
                ("combined", "velocity"),
                ("differential", "velocity"),
                ("curvature", "velocity"),
                ("wet", "velocity"),
                ("wet", "combined"),
            ],
            cohort_name=f"baseline_{h}d",
        )
        # Add threshold 20 mm/yr flag rates for baseline compatibility
        for m in ("velocity", "differential", "curvature", "combined", "wet"):
            c_flag = float((sub_h.loc[sub_h["case"] == 1, m] >= s6.LIMIT).mean())
            n_flag = float((sub_h.loc[sub_h["case"] == 0, m] >= s6.LIMIT).mean())
            pt_h.loc[pt_h["method"] == m, "case_flag_rate_20"] = c_flag
            pt_h.loc[pt_h["method"] == m, "control_flag_rate_20"] = n_flag
            pt_h.loc[pt_h["method"] == m, "case_flags_20"] = int((sub_h.loc[sub_h["case"] == 1, m] >= s6.LIMIT).sum())
            pt_h.loc[pt_h["method"] == m, "control_flags_20"] = int((sub_h.loc[sub_h["case"] == 0, m] >= s6.LIMIT).sum())
        metric_tables.append(pt_h)
        comp_tables.append(cp_h)

    # 4b. Main new analysis on the exact same 33 dams & common centers S (365 -> 30)
    main_methods = [
        "d_local", "d_peak", "d_local_vel", "d_peak_vel",
        "d_local_diff", "d_local_curv", "d_local_spatial", "d_peak_spatial",
        "c30_S", "v30_S", "c365_S", "v365_S", "c30_full", "v30_full",
        "d_local_180", "d_peak_180", "d_local_90", "d_peak_90",
        "d_local_all4", "d_peak_all4", "random",
    ]
    main_comps = [
        ("d_local", "d_peak"),
        ("d_local", "c30_S"),
        ("d_local", "v30_S"),
        ("d_local", "d_local_vel"),
        ("d_local_spatial", "d_local_vel"),
        ("d_peak", "c30_S"),
        ("d_peak", "v30_S"),
        ("c30_S", "v30_S"),
        ("d_local_180", "d_peak_180"),
        ("d_local_90", "d_peak_90"),
        ("d_local_all4", "d_peak_all4"),
    ]
    pt_main, cp_main = paired_bootstrap_metrics(
        ok33, "case", main_methods, main_comps, cohort_name="us_33_common_365_30"
    )
    metric_tables.append(pt_main)
    comp_tables.append(cp_main)

    metrics_pt_df = pd.concat(metric_tables, ignore_index=True)
    metrics_cp_df = pd.concat(comp_tables, ignore_index=True)
    # Combine point metrics and paired comparisons cleanly into metrics.csv
    metrics_pt_df["row_type"] = "method"
    metrics_cp_df["row_type"] = "paired_diff"
    metrics_all_df = pd.concat([metrics_pt_df, metrics_cp_df], ignore_index=True)
    metrics_all_df.to_csv(out_dir / "metrics.csv", index=False)

    # 4c. Equal-budget inspection curve (k=1..33)
    budget_df = inspection_budget_curve(
        ok33, "case",
        ["c30_S", "v30_S", "d_local", "d_peak", "d_local_vel", "d_local_spatial", "wet30_full", "random"],
        cohort_name="us_33_common_365_30",
    )
    budget_df.to_csv(out_dir / "inspection_budget.csv", index=False)

    # 4d. Sensitivity table (common pixels, equal k=3/5, non-overlapping 25m/75m, grid offsets, mask erosion, corridor <=6m, low-water-risk subset)
    sens_rows = []
    sens_specs = [
        ("baseline_common_centers_S", ok33, ["d_local", "d_peak", "c30_S", "v30_S"]),
        ("common_dry_pixels", ok33.dropna(subset=["d_local_common_px"]), ["d_local_common_px", "d_peak_common_px", "c30_common_px", "v30_common_px"]),
        ("equal_3_centers_first_mid_last", ok33.dropna(subset=["d_local_eq3"]), ["d_local_eq3", "d_peak_eq3", "c30_eq3", "v30_eq3"]),
        ("equal_5_centers_spaced", ok33.dropna(subset=["d_local_eq5"]), ["d_local_eq5", "d_peak_eq5", "c30_eq5", "v30_eq5"]),
        ("non_overlapping_25m", ok33.dropna(subset=["d_local_no25m"]), ["d_local_no25m", "d_peak_no25m", "c30_no25m", "v30_no25m"]),
        ("non_overlapping_75m", ok33.dropna(subset=["d_local_no75m"]), ["d_local_no75m", "d_peak_no75m", "c30_no75m", "v30_no75m"]),
        ("grid_offset_plus1m", ok33.dropna(subset=["d_local_off1"]), ["d_local_off1", "d_peak_off1", "c30_off1"]),
        ("grid_offset_plus2m", ok33.dropna(subset=["d_local_off2"]), ["d_local_off2", "d_peak_off2", "c30_off2"]),
        ("grid_offset_plus3m", ok33.dropna(subset=["d_local_off3"]), ["d_local_off3", "d_peak_off3", "c30_off3"]),
        ("grid_offset_plus4m", ok33.dropna(subset=["d_local_off4"]), ["d_local_off4", "d_peak_off4", "c30_off4"]),
        ("mask_water_erode_3m", ok33.dropna(subset=["d_local_erode3m"]), ["d_local_erode3m", "d_peak_erode3m", "c30_erode3m", "v30_erode3m"]),
        ("corridor_tight_6m", ok33.dropna(subset=["d_local_cor6m"]), ["d_local_cor6m", "d_peak_cor6m", "c30_cor6m", "v30_cor6m"]),
    ]
    # Also add geometry-reliability subset: exclude high water-contamination risk sites equally in both groups
    low_mod_sites = set(cov_df.loc[cov_df["water_contamination_risk"] != "high", "site"])
    sens_specs.append(
        ("exclude_high_water_risk_sites", ok33[ok33["site"].isin(low_mod_sites)], ["d_local", "d_peak", "c30_S", "v30_S"])
    )
    # Exclude shortest dams (<130 m) equally in both groups
    long_sites = set(cov_df.loc[cov_df["axis_length_m"] >= 130.0, "site"])
    sens_specs.append(
        ("axis_length_ge_130m", ok33[ok33["site"].isin(long_sites)], ["d_local", "d_peak", "c30_S", "v30_S"])
    )

    for variant, sub_v, cols_v in sens_specs:
        if sub_v["case"].nunique() < 2:
            sens_rows.append(
                {
                    "variant": variant,
                    "n": len(sub_v),
                    "positives": int(sub_v["case"].sum()),
                    "controls": int((sub_v["case"] == 0).sum()),
                    "lost_cases": 9 - int(sub_v["case"].sum()),
                    "lost_controls": 24 - int((sub_v["case"] == 0).sum()),
                    "status": "insufficient_class",
                }
            )
            continue
        pt_v, cp_v = paired_bootstrap_metrics(
            sub_v, "case", cols_v, [(cols_v[0], cols_v[1])], cohort_name=variant, n_boot=2000
        )
        dloc_row = pt_v.iloc[0]
        dpk_row = pt_v.iloc[1]
        c30_row = pt_v.iloc[2] if len(pt_v) > 2 else None
        v30_row = pt_v.iloc[3] if len(pt_v) > 3 else None
        diff_row = cp_v.iloc[0]
        sens_rows.append(
            {
                "variant": variant,
                "n": int(dloc_row["n"]),
                "positives": int(dloc_row["positives"]),
                "controls": int(dloc_row["controls"]),
                "lost_cases": 9 - int(dloc_row["positives"]),
                "lost_controls": 24 - int(dloc_row["controls"]),
                "status": "ok",
                "d_local_auc": float(dloc_row["roc_auc"]),
                "d_local_ap": float(dloc_row["average_precision"]),
                "d_peak_auc": float(dpk_row["roc_auc"]),
                "d_peak_ap": float(dpk_row["average_precision"]),
                "delta_dlocal_minus_dpeak_auc": float(diff_row["delta_roc_auc"]),
                "delta_auc_ci_lo": float(diff_row["delta_auc_ci_lo"]),
                "delta_auc_ci_hi": float(diff_row["delta_auc_ci_hi"]),
                "c30_auc": float(c30_row["roc_auc"]) if c30_row is not None else np.nan,
                "c30_ap": float(c30_row["average_precision"]) if c30_row is not None else np.nan,
                "v30_auc": float(v30_row["roc_auc"]) if v30_row is not None else np.nan,
            }
        )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "sensitivity.csv", index=False)

    # --- Step 5: Missing dam bounds (Section 7) ---
    mb_rows = []
    # 5a. Baseline 30d test: 1 missing case (OH02490) + 1 missing control (IA00985)
    for m in ("c30_S", "v30_S", "wet30_full"):
        mb_rows.append(missing_dam_bounds(ok33, "case", m, 1, 1, scenario_name="baseline_30d_all35_1case_1ctrl"))
    mb_rows.append(missing_delta_bounds(ok33, "case", "c30_S", "v30_S", 1, 1, scenario_name="baseline_30d_all35_1case_1ctrl"))

    # 5b. D_local / D_peak after recovering the 7 missing windows (IA00985_365 stays insufficient_reference -> only OH02490 can join -> +1 case, 0 controls -> 34 dams)
    for m in ("d_local", "d_peak", "d_local_vel", "c30_S", "v30_S"):
        mb_rows.append(missing_dam_bounds(ok33, "case", m, 1, 0, scenario_name="d_local_after_7_recovery_34dams_1case_0ctrl"))
    mb_rows.append(missing_delta_bounds(ok33, "case", "d_local", "d_peak", 1, 0, scenario_name="d_local_after_7_recovery_34dams_1case_0ctrl"))
    mb_rows.append(missing_delta_bounds(ok33, "case", "d_local", "c30_S", 1, 0, scenario_name="d_local_after_7_recovery_34dams_1case_0ctrl"))

    # 5c. Hypothetical full 35 dams (if IA00985 also got a valid 365d under an alternative reference -> +1 case, +1 control)
    for m in ("d_local", "d_peak", "d_local_vel"):
        mb_rows.append(missing_dam_bounds(ok33, "case", m, 1, 1, scenario_name="d_local_hypothetical_35dams_1case_1ctrl"))
    mb_rows.append(missing_delta_bounds(ok33, "case", "d_local", "d_peak", 1, 1, scenario_name="d_local_hypothetical_35dams_1case_1ctrl"))

    mb_df = pd.DataFrame(mb_rows)
    mb_df.to_csv(out_dir / "missing_bounds.csv", index=False)

    # --- Step 6: Case-by-case review table (Section 6) ---
    cr = site_df.merge(
        cov_df[
            [
                "site", "dam_name", "incident_or_ref_date", "mechanism",
                "corridor_10m_dry_fraction", "min_dist_axis_to_masked_m",
                "water_contamination_risk", "crest_reliability", "visual_notes",
            ]
        ],
        on="site",
        how="left",
    )
    for col, rname in [
        ("c30_S", "rank_c30"),
        ("v30_S", "rank_v30"),
        ("d_local", "rank_d_local"),
        ("d_peak", "rank_d_peak"),
        ("d_local_vel", "rank_d_local_vel"),
    ]:
        cr[rname] = cr[col].rank(ascending=False, method="min")

    def _flag_cat(r):
        if r["local_status"] != "ok":
            return "abstained_missing_or_qc"
        flagged = r["c30_S"] >= s6.LIMIT
        if r["case"] == 1:
            return "case_flagged_20" if flagged else "case_missed_20"
        return "control_flagged_20" if flagged else "control_not_flagged_20"

    cr["baseline_30d_category"] = cr.apply(_flag_cat, axis=1)
    cr["in_top5_c30"] = cr["rank_c30"] <= 5
    cr["in_top5_d_local"] = cr["rank_d_local"] <= 5
    cr["in_top5_d_peak"] = cr["rank_d_peak"] <= 5
    cr["confidence_grade"] = np.where(
        cr["local_status"] != "ok",
        "unavailable",
        np.where(
            (cr["water_contamination_risk"] == "high") | (cr["axis_length_m"] < 130.0),
            "low",
            np.where(cr["crest_reliability"] == "reviewed_3dep_s2", "moderate_reviewed", "moderate_unreviewed"),
        ),
    )
    cr_cols = [
        "site", "dam_name", "case", "incident_or_ref_date", "mechanism",
        "local_status", "baseline_30d_category", "confidence_grade",
        "axis_length_m", "n_common_centers", "supported_m_common",
        "coh_med_365", "coh_med_30", "last_age_30",
        "c365_S", "c30_S", "v30_S", "d_local", "d_peak", "d_local_vel",
        "d_local_m", "peak_early_m", "peak_late_m", "peak_shift_m", "same_peak_position",
        "retro_c365", "retro_c180", "retro_c90", "retro_c30",
        "rank_c30", "rank_v30", "rank_d_local", "rank_d_peak", "rank_d_local_vel",
        "in_top5_c30", "in_top5_d_local", "in_top5_d_peak",
        "water_contamination_risk", "crest_reliability", "visual_notes",
    ]
    cr = cr[cr_cols].sort_values(["case", "rank_c30", "site"], ascending=[False, True, True])
    cr.to_csv(out_dir / "case_review.csv", index=False)

    # --- Step 7: Historical localization audit (Section 5) ---
    loc_df, loc_meta = audit_historical_localization(downloads_dir, stage6_dir, stage5_dir, vorosh_dir)
    loc_df.to_csv(out_dir / "localization.csv", index=False)

    # --- Step 8: Separate missing-window diagnostics (Section 7) ---
    missing_diag = audit_missing_windows(plan, checkpoints_dir, stage6_dir, registry_df)

    # --- Step 9: Figures ---
    fig_names = make_figures(
        out_dir, inv_df, site_df, budget_df, profiles_map, loc_df, loc_meta, plan, checkpoints_dir
    )

    # --- Step 10: Run manifest ---
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "git": git_info(REPO_ROOT),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "seed": SEED,
        "bootstrap_iterations": N_BOOT,
        "stage6_signature": sig,
        "legacy_signatures": list(legacy),
        "inputs": {
            "checkpoints_dir": str(checkpoints_dir),
            "stage6_dir": str(stage6_dir),
            "stage5_dir": str(stage5_dir),
            "vorosh_dir": str(vorosh_dir),
            "downloads_dir": str(downloads_dir),
            "plan_sha256": sha256_file(k6.PLAN),
            "labels_sha256": sha256_file(s6.DATA / "labels.csv"),
            "protocol_sha256": sha256_file(s6.DATA / "protocol.md"),
        },
        "inventory_counts": {
            "expected_windows": int(len(inv_df)),
            "saved_windows": int((inv_df["status"] != "missing").sum()),
            "usable_windows": int(inv_df["usable"].sum()),
            "missing_windows": int((inv_df["status"] == "missing").sum()),
            "qc_failed_windows": int(((inv_df["status"] != "missing") & (~inv_df["usable"])).sum()),
            "complete_4horizon_dams": int((site_df["n_usable_horizons"] == 4).sum()),
            "complete_cases": int(((site_df["n_usable_horizons"] == 4) & (site_df["case"] == 1)).sum()),
            "complete_controls": int(((site_df["n_usable_horizons"] == 4) & (site_df["case"] == 0)).sum()),
            "archive_conflicts_vs_checkpoints": archive_conflicts,
            "max_profile_repro_abs_diff": float(inv_df["profile_repro_max_abs_diff"].max()),
            "max_prelim_metrics_abs_diff": repro_diff_max,
        },
        "historical_localization_meta": loc_meta,
        "missing_windows_diagnostics": missing_diag,
        "figures": fig_names,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def package_validation_zip(out_dir: Path) -> Path:
    """Create compact dam_stage6_validation.zip without raw stacks or secrets."""
    zip_path = out_dir / "dam_stage6_validation.zip"
    tmp_path = zip_path.with_suffix(".part")
    include_files = [
        "inventory.csv",
        "coverage.csv",
        "profiles.csv.gz",
        "site_scores.csv",
        "metrics.csv",
        "inspection_budget.csv",
        "sensitivity.csv",
        "missing_bounds.csv",
        "case_review.csv",
        "localization.csv",
        "run_manifest.json",
        "report.md",
        "external_protocol.md",
        "HANDOFF.md",
    ]
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in include_files:
            p = out_dir / name
            if p.is_file():
                zf.write(p, arcname=name)
        fig_dir = out_dir / "figures"
        if fig_dir.is_dir():
            for fp in sorted(fig_dir.glob("*.png")):
                zf.write(fp, arcname=f"figures/{fp.name}")
    tmp_path.replace(zip_path)
    return zip_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_w = Path("outputs")
    p = argparse.ArgumentParser(description="Stage 6.2 Sol local validation pipeline")
    p.add_argument("--checkpoints", type=Path, default=default_w / "dam_stage6_results/checkpoints")
    p.add_argument("--prelim-dir", type=Path, default=default_w / "dam_stage6_results")
    p.add_argument("--stage6-dir", type=Path, default=default_w / "dam_stage6")
    p.add_argument("--stage5-dir", type=Path, default=default_w / "dam_stage5")
    p.add_argument("--vorosh-dir", type=Path, default=default_w / "vorosh_final")
    p.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    p.add_argument("--out-dir", type=Path, default=default_w / "dam_stage6_validation")
    p.add_argument("--no-zip", action="store_true", help="Skip building dam_stage6_validation.zip")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    m = run_validation(
        checkpoints_dir=args.checkpoints,
        stage6_dir=args.stage6_dir,
        stage5_dir=args.stage5_dir,
        vorosh_dir=args.vorosh_dir,
        downloads_dir=args.downloads,
        out_dir=args.out_dir,
        prelim_dir=args.prelim_dir,
    )
    if not args.no_zip:
        zp = package_validation_zip(args.out_dir)
        m["validation_zip"] = str(zp)
    print(json.dumps(m["inventory_counts"], indent=2))


if __name__ == "__main__":
    main()
