"""Stage 11 Step 1 (Tasks 1c, 2c, 3a): Synthetic Epoch-Drop Stress Test & LOO Audit of 7 Confirmed Failures.

Re-solves SBAS strictly using frozen Stage 5/6 functions (read-only import).
Writes:
  - epoch_drop_stress_test.csv
  - epoch_drop_stress_test_summary.csv
  - confirmed_failures_7_loo.csv
"""

from __future__ import annotations

import os

import gzip
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString

import dam_stage5 as s5
import dam_stage6 as s6
import dam_stage7_evaluate as ev
import dam_stage7_sbas as s7s

R = Path(__file__).resolve().parent.parent
W = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
W_OUT = W / "dam_stage11_sbas_variance"

COHORT_DIR = W / "dam_stage7_results" / "cohort_checkpoints"
LABELS_CSV = R / "aoi" / "transfer" / "stage7" / "labels.csv"
PLAN_GZ = R / "aoi" / "transfer" / "stage7" / "plan.json.gz"
AUDIT_CSV = W / "dam_stage8_lite" / "case_audit_34.csv"
if not AUDIT_CSV.exists():
    AUDIT_CSV = R / "results/stage11_sbas_variance/case_audit_34.csv"

DAYS = np.timedelta64(1, "D")


def causal_gamma(dates: np.ndarray, edges: np.ndarray) -> tuple[float, float, float, int]:
    d = np.asarray(dates, dtype="datetime64[D]")
    e = np.asarray(edges, dtype=int)
    n = len(d)
    if n < 4 or len(e) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    t_yr = (d - d[0]) / DAYS / 365.25
    tc = t_yr - t_yr.mean()
    s_tt = float(tc @ tc)
    if s_tt <= 0:
        return float("nan"), float("nan"), float("nan"), 0
    c = tc / s_tt
    ge = 1.0 / math.sqrt(s_tt)
    G = np.zeros((len(e), n), dtype=float)
    G[np.arange(len(e)), e[:, 0]] = -1.0
    G[np.arange(len(e)), e[:, 1]] = 1.0
    GtG = G.T @ G
    n_comp, _ = connected_components((np.abs(GtG) > 0).astype(int), directed=False)
    gp = math.sqrt(max(float(c @ (np.linalg.pinv(GtG, rcond=1e-12) @ c)), 0.0))
    gc = math.sqrt(ge**2 + gp**2)
    return ge, gp, gc, int(n_comp)


def subset_track_by_epoch_idx(track: dict[str, Any], keep_idx: np.ndarray) -> dict[str, Any] | None:
    """Subset track to keep_idx epochs and surviving edges."""
    keep_idx = np.sort(np.asarray(keep_idx, dtype=int))
    mask = np.zeros(len(track["dates"]), dtype=bool)
    mask[keep_idx] = True
    edges = track["edges"]
    pair_mask = mask[edges].all(axis=1)
    if not pair_mask.any():
        return None
    used_edges = edges[pair_mask]
    uniq = np.unique(used_edges)
    if len(uniq) < 4:
        return None
    remap_edges = np.searchsorted(uniq, used_edges)
    return {
        "dates": track["dates"][uniq],
        "edges": remap_edges,
        "pair_coh": track["pair_coh"][pair_mask],
        "pair_los": track["pair_los"][pair_mask],
        "pair_xy": track["pair_xy"],
        "ref": track["ref"],
        "bg": track["bg"],
        "corridor": track["corridor"],
    }


def solve_and_score_against_base(
    track_sub: dict[str, Any],
    site_plan: dict[str, Any],
    pf_base: pd.DataFrame,
    g_base: tuple[float, float, float],
) -> dict[str, Any] | None:
    """Solve SBAS on track_sub using frozen Stage 5/6 functions and score vs pf_base."""
    axis = LineString(site_plan["axis"])
    d_min = str(track_sub["dates"].min())
    d_max = str(track_sub["dates"].max())
    try:
        sol = s5.solve(track_sub, d_min, d_max, project_plane=True)
        dry = s7s.apply_dry_mask(sol["xy"], site_plan)
        pf_cur = s6.profile(sol, axis, dry, width=s7s.CELL_WIDTH_M)
    except Exception:
        return None
    pf_cur["spatial_contrast"] = (pf_cur["differential"] + pf_cur["curvature"]) / 2.0
    ge_t, gp_t, gc_t, n_comp = causal_gamma(sol["dates"], sol["edges"])
    if not np.isfinite(gc_t) or n_comp != 1:
        return None

    ft = pf_cur.copy()
    fb = pf_base.copy()
    if "spatial_contrast" not in fb.columns:
        fb["spatial_contrast"] = (fb["differential"] + fb["curvature"]) / 2.0
    ft["ck"] = ft["center"].round(3)
    fb["ck"] = fb["center"].round(3)
    common = ft.merge(fb, on="ck", suffixes=("_t", "_b")).sort_values("ck")
    if len(common) < 3:
        return None
    ck = common["ck"].to_numpy(dtype=float)
    sc_t = common["spatial_contrast_t"].to_numpy(dtype=float)
    sc_b = common["spatial_contrast_b"].to_numpy(dtype=float)
    ge_b, _, gc_b = g_base

    d_m0 = sc_t - sc_b
    d_m1 = (sc_t / ge_t) - (sc_b / ge_b)
    d_m2 = (sc_t / gc_t) - (sc_b / gc_b)
    d_m3 = d_m0 / math.sqrt(gc_t**2 + gc_b**2)

    i0 = int(np.argmax(d_m0))
    i2 = int(np.argmax(d_m2))
    return {
        "n_epochs": int(len(sol["dates"])),
        "n_pairs": int(sol["n_pairs"]),
        "n_common": int(len(common)),
        "gamma_epoch": float(ge_t),
        "gamma_pair": float(gp_t),
        "gamma_comb": float(gc_t),
        "sc_max": float(pf_cur["spatial_contrast"].max()),
        "M0_raw": float(d_m0[i0]),
        "M0_raw_ck": float(ck[i0]),
        "M1_norm_diff_epoch": float(d_m1.max()),
        "M2_norm_diff_comb": float(d_m2[i2]),
        "M2_norm_diff_comb_ck": float(ck[i2]),
        "M3_student_quad": float(d_m3.max()),
        "c30_full": float(pf_cur["combined"].max()),
    }


def main() -> None:
    W_OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads(gzip.decompress(PLAN_GZ.read_bytes()).decode())
    labels = pd.read_csv(LABELS_CSV)
    audit = pd.read_csv(AUDIT_CSV)
    far_tbl = pd.read_csv(W_OUT / "method_comparison_auc_far.csv")

    # Read exact FAR thresholds dynamically from Step 1 table
    def _get_thr(method: str, target_far: int) -> float:
        r = far_tbl[(far_tbl["method"] == method) & (far_tbl["target_far"] == target_far)]
        return float(r["thr_unconf"].iloc[0])

    thr_m0_f20 = _get_thr("M0_raw", 20)
    thr_m0_f10 = _get_thr("M0_raw", 10)
    thr_m2_f20 = _get_thr("M2_norm_diff_comb", 20)
    thr_m2_f10 = _get_thr("M2_norm_diff_comb", 10)
    print(f"Using FAR thresholds: M0@20={thr_m0_f20:.3f}, M0@10={thr_m0_f10:.3f}, M2@20={thr_m2_f20:.3f}, M2@10={thr_m2_f10:.3f}")

    # Identify target sites:
    # (a) ALL primary_geotech controls (for synthetic epoch-drop stress test)
    # (b) ALL 7 confirmed_operational_failure sites + S7_0253 (Pilot Grove) for LOO audit
    pg_gids = set(labels.loc[labels["stratum"] == "geotech", "matched_group_id"])
    ctrl_sites = set(labels.loc[labels["matched_group_id"].isin(pg_gids) & (labels["case"] == 0), "site"])
    fail_sites = set(audit.loc[audit["audit_class"] == "confirmed_operational_failure", "site"])
    loo_sites = fail_sites | {"S7_0253"}  # include Pilot Grove as reference defect
    need_sites = ctrl_sites | loo_sites

    print(f"Loading 30d/365d raw checkpoints for {len(ctrl_sites)} controls + {len(loo_sites)} LOO sites...")
    tracks_30: dict[str, dict[str, Any]] = {}
    pf_365: dict[str, pd.DataFrame] = {}
    g_365: dict[str, tuple[float, float, float]] = {}

    for fname, raw in ev._iter_npz_blobs(COHORT_DIR):
        # Fast filter by filename prefix before decompressing if possible
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            meta = json.loads(str(a["result"]))
            site = str(meta["site"])
            tag = str(meta["tag"])
            if site not in need_sites or tag not in ("30", "365"):
                continue
            if str(meta["status"]) != "ok" or "dates" not in a.files or "edges" not in a.files:
                continue
            cutoff = str(meta["cutoff"])
            dates = a["dates"].astype("datetime64[D]")
            if len(dates) and str(dates.max()) > cutoff:
                continue
            if tag == "365":
                pdf = pd.DataFrame.from_records(a["profile"])
                pdf["spatial_contrast"] = (pdf["differential"] + pdf["curvature"]) / 2.0
                pf_365[site] = pdf
                ge, gp, gc, _ = causal_gamma(dates, a["edges"])
                g_365[site] = (ge, gp, gc)
            elif tag == "30":
                tracks_30[site] = {
                    "dates": dates,
                    "edges": a["edges"].astype(int),
                    "pair_coh": a["pair_coh"],
                    "pair_los": a["pair_los"],
                    "pair_xy": a["pair_xy"],
                    "ref": a["ref"].astype(bool),
                    "bg": a["bg"].astype(bool),
                    "corridor": a["corridor"].astype(bool),
                }

    # --- PART A: Synthetic Epoch-Drop Stress Test (15 -> 12 -> 10) on controls with epochs_30 >= 15 ---
    eligible_ctrl = sorted([s for s in ctrl_sites if s in tracks_30 and s in pf_365 and len(tracks_30[s]["dates"]) >= 15])
    print(f"Eligible primary_geotech controls with >=15 epochs in 30d window: {len(eligible_ctrl)}")
    rng = np.random.default_rng(42)
    drop_rows = []
    n_draws = 3
    for i, site in enumerate(eligible_ctrl):
        tr = tracks_30[site]
        n_full = len(tr["dates"])
        # Solve full 15-epoch baseline (or keep exact if n_full==15)
        full_idx = np.arange(n_full)
        if n_full > 15:
            full_idx = np.sort(rng.choice(n_full, size=15, replace=False))
            tr_full = subset_track_by_epoch_idx(tr, full_idx)
        else:
            tr_full = tr
        if tr_full is None:
            continue
        res_full = solve_and_score_against_base(tr_full, plan[site], pf_365[site], g_365[site])
        if res_full is None or res_full["n_epochs"] != 15:
            continue
        drop_rows.append({"site": site, "target_k": 15, "draw": 0, **res_full})

        for k in (12, 10):
            for draw in range(n_draws):
                # Keep drawing up to 10 times until connected & solvable
                res_sub = None
                for _ in range(10):
                    keep = np.sort(rng.choice(res_full["n_epochs"], size=k, replace=False))
                    tr_sub = subset_track_by_epoch_idx(tr_full, keep)
                    if tr_sub is None or len(tr_sub["dates"]) != k:
                        continue
                    res_sub = solve_and_score_against_base(tr_sub, plan[site], pf_365[site], g_365[site])
                    if res_sub is not None and res_sub["n_epochs"] == k:
                        break
                    res_sub = None
                if res_sub is not None:
                    drop_rows.append({"site": site, "target_k": k, "draw": draw, **res_sub})

    drop_df = pd.DataFrame(drop_rows)
    drop_df.to_csv(W_OUT / "epoch_drop_stress_test.csv", index=False)

    # Summarize stress test (per-dam median across draws compared to target_k=15)
    base15 = drop_df[drop_df["target_k"] == 15].set_index("site")
    sum_rows = []
    metrics = ["sc_max", "M0_raw", "M1_norm_diff_epoch", "M2_norm_diff_comb", "M3_student_quad", "c30_full"]
    for k in (12, 10):
        dk = drop_df[drop_df["target_k"] == k].groupby("site")[metrics + ["gamma_epoch", "gamma_comb"]].median()
        common_sites = base15.index.intersection(dk.index)
        for m in metrics:
            diff = dk.loc[common_sites, m] - base15.loc[common_sites, m]
            pct = 100.0 * diff / np.maximum(np.abs(base15.loc[common_sites, m]), 1e-6)
            sum_rows.append(
                {
                    "drop_to_k": k,
                    "n_dams": int(len(common_sites)),
                    "metric": m,
                    "med_base15": round(float(base15.loc[common_sites, m].median()), 4),
                    "med_drop_k": round(float(dk.loc[common_sites, m].median()), 4),
                    "med_delta": round(float(diff.median()), 4),
                    "iqr_delta_lo": round(float(diff.quantile(0.25)), 4),
                    "iqr_delta_hi": round(float(diff.quantile(0.75)), 4),
                    "med_pct_change": round(float(pct.median()), 2),
                    "frac_increased": round(float((diff > 0).mean()), 4),
                    "n_increased": int((diff > 0).sum()),
                }
            )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(W_OUT / "epoch_drop_stress_test_summary.csv", index=False)
    print("\n--- SYNTHETIC EPOCH-DROP STRESS TEST SUMMARY (15 -> 12 -> 10) ---")
    print(sum_df.to_string(index=False))

    # --- PART B: Leave-One-Epoch-Out (LOO) Audit of 7 Confirmed Failures + Pilot Grove ---
    print("\n--- LOO EPOCH-DROP AUDIT (7 CONFIRMED FAILURES + PILOT GROVE S7_0253) ---")
    loo_rows = []
    for site in sorted(loo_sites):
        tr = tracks_30[site]
        nm = str(audit.loc[audit["site"] == site, "dam_name"].iloc[0])
        ac = str(audit.loc[audit["site"] == site, "audit_class"].iloc[0])
        full_res = solve_and_score_against_base(tr, plan[site], pf_365[site], g_365[site])
        assert full_res is not None, f"Failed full solve for {site}"
        n_ep = len(tr["dates"])
        ck_full_m0 = full_res["M0_raw_ck"]
        ck_full_m2 = full_res["M2_norm_diff_comb_ck"]

        n_ok = 0
        within_30m_m0 = 0
        above_f20_m0 = 0
        above_f10_m0 = 0
        within_30m_m2 = 0
        above_f20_m2 = 0
        above_f10_m2 = 0
        m0_vals, m2_vals = [], []
        for drop_i in range(n_ep):
            keep = np.delete(np.arange(n_ep), drop_i)
            tr_sub = subset_track_by_epoch_idx(tr, keep)
            if tr_sub is None:
                continue
            rs = solve_and_score_against_base(tr_sub, plan[site], pf_365[site], g_365[site])
            if rs is None:
                continue
            n_ok += 1
            m0_vals.append(rs["M0_raw"])
            m2_vals.append(rs["M2_norm_diff_comb"])
            if abs(rs["M0_raw_ck"] - ck_full_m0) <= 30.0:
                within_30m_m0 += 1
            if rs["M0_raw"] >= thr_m0_f20:
                above_f20_m0 += 1
            if rs["M0_raw"] >= thr_m0_f10:
                above_f10_m0 += 1
            if abs(rs["M2_norm_diff_comb_ck"] - ck_full_m2) <= 30.0:
                within_30m_m2 += 1
            if rs["M2_norm_diff_comb"] >= thr_m2_f20:
                above_f20_m2 += 1
            if rs["M2_norm_diff_comb"] >= thr_m2_f10:
                above_f10_m2 += 1

        loo_rows.append(
            {
                "site": site,
                "dam_name": nm,
                "audit_class": ac,
                "epochs_30": n_ep,
                "loo_solved": n_ok,
                "M0_full": round(full_res["M0_raw"], 3),
                "M0_peak_m": round(ck_full_m0, 1),
                "M0_loo_med": round(float(np.median(m0_vals)), 3) if m0_vals else np.nan,
                "M0_loo_min": round(float(np.min(m0_vals)), 3) if m0_vals else np.nan,
                "M0_loo_max": round(float(np.max(m0_vals)), 3) if m0_vals else np.nan,
                "M0_within_30m": f"{within_30m_m0}/{n_ok}",
                "M0_above_FAR20": f"{above_f20_m0}/{n_ok}",
                "M0_above_FAR10": f"{above_f10_m0}/{n_ok}",
                "M2_full": round(full_res["M2_norm_diff_comb"], 3),
                "M2_peak_m": round(ck_full_m2, 1),
                "M2_loo_med": round(float(np.median(m2_vals)), 3) if m2_vals else np.nan,
                "M2_loo_min": round(float(np.min(m2_vals)), 3) if m2_vals else np.nan,
                "M2_loo_max": round(float(np.max(m2_vals)), 3) if m2_vals else np.nan,
                "M2_within_30m": f"{within_30m_m2}/{n_ok}",
                "M2_above_FAR20": f"{above_f20_m2}/{n_ok}",
                "M2_above_FAR10": f"{above_f10_m2}/{n_ok}",
            }
        )

    loo_df = pd.DataFrame(loo_rows)
    loo_df.to_csv(W_OUT / "confirmed_failures_7_loo.csv", index=False)
    print(loo_df.to_string(index=False))


if __name__ == "__main__":
    main()
