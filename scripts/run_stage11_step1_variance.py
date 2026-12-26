"""Stage 11 Step 1 (Tasks 1, 2, 4): Causal SBAS Variance Correction & FAR/Sensitivity Audit.

Strictly read-only on Stage 7 caches and frozen Stage 6/7 repo scripts.
Writes all outputs to dam_stage11_sbas_variance/.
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

import dam_stage7_evaluate as ev

R = Path(__file__).resolve().parent.parent
W = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
W_OUT = W / "dam_stage11_sbas_variance"

COHORT_DIR = W / "dam_stage7_results" / "cohort_checkpoints"
FAR_DIR = W / "dam_stage7_results" / "far_checkpoints"
LABELS_CSV = R / "aoi" / "transfer" / "stage7" / "labels.csv"
PLAN_GZ = R / "aoi" / "transfer" / "stage7" / "plan.json.gz"
AUDIT_CSV = W / "dam_stage8_lite" / "case_audit_34.csv"
if not AUDIT_CSV.exists():
    AUDIT_CSV = R / "results/stage11_sbas_variance/case_audit_34.csv"

DAYS = np.timedelta64(1, "D")


def causal_sbas_gamma(dates: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    """Compute causal theoretical SBAS slope uncertainty factors from (dates, edges) only.

    - gamma_epoch = 1 / sqrt(sum((t_yr - mean(t_yr))^2))  [yr^-1]
    - gamma_pair  = sqrt(c^T (G^T G)^+ c)                 [yr^-1]
    - gamma_comb  = sqrt(gamma_epoch^2 + gamma_pair^2)    [yr^-1]
    """
    d = np.asarray(dates, dtype="datetime64[D]")
    e = np.asarray(edges, dtype=int)
    n = len(d)
    if n < 4 or e.ndim != 2 or len(e) == 0:
        return {
            "n_epochs": int(n),
            "n_pairs": int(len(e)) if e.ndim == 2 else 0,
            "n_comp": 0,
            "span_days": float((d.max() - d.min()) / DAYS) if n >= 2 else 0.0,
            "gamma_epoch": float("nan"),
            "gamma_pair": float("nan"),
            "gamma_comb": float("nan"),
            "gamma_comb_a025": float("nan"),
        }
    t_yr = (d - d[0]) / DAYS / 365.25
    tc = t_yr - t_yr.mean()
    s_tt = float(tc @ tc)
    if s_tt <= 0:
        return {
            "n_epochs": int(n),
            "n_pairs": int(len(e)),
            "n_comp": 0,
            "span_days": 0.0,
            "gamma_epoch": float("nan"),
            "gamma_pair": float("nan"),
            "gamma_comb": float("nan"),
            "gamma_comb_a025": float("nan"),
        }
    c = tc / s_tt
    gamma_epoch = 1.0 / math.sqrt(s_tt)

    # Pair-incidence matrix G: (n_pairs, n_epochs)
    m = len(e)
    G = np.zeros((m, n), dtype=float)
    rows = np.arange(m)
    G[rows, e[:, 0]] = -1.0
    G[rows, e[:, 1]] = 1.0
    GtG = G.T @ G
    adj = (np.abs(GtG) > 0).astype(int)
    n_comp, _ = connected_components(adj, directed=False)
    GtG_pinv = np.linalg.pinv(GtG, rcond=1e-12)
    var_pair = float(c @ (GtG_pinv @ c))
    gamma_pair = math.sqrt(max(var_pair, 0.0))
    gamma_comb = math.sqrt(gamma_epoch**2 + gamma_pair**2)
    gamma_comb_a025 = math.sqrt(gamma_epoch**2 + 0.25 * gamma_pair**2)
    return {
        "n_epochs": int(n),
        "n_pairs": int(m),
        "n_comp": int(n_comp),
        "span_days": float((d.max() - d.min()) / DAYS),
        "gamma_epoch": gamma_epoch,
        "gamma_pair": gamma_pair,
        "gamma_comb": gamma_comb,
        "gamma_comb_a025": gamma_comb_a025,
    }


def compute_window_pair_scores(
    pf_t: pd.DataFrame,
    pf_b: pd.DataFrame,
    g_t: dict[str, float],
    g_b: dict[str, float],
) -> dict[str, Any] | None:
    """Compute M0..M4 metrics on common crest centers between target and baseline windows."""
    ft = pf_t.copy()
    fb = pf_b.copy()
    if "spatial_contrast" not in ft.columns:
        ft["spatial_contrast"] = (ft["differential"] + ft["curvature"]) / 2.0
    if "spatial_contrast" not in fb.columns:
        fb["spatial_contrast"] = (fb["differential"] + fb["curvature"]) / 2.0
    ft["ck"] = ft["center"].round(3)
    fb["ck"] = fb["center"].round(3)
    common = ft.merge(fb, on="ck", suffixes=("_t", "_b")).sort_values("ck").reset_index(drop=True)
    if len(common) < 3:
        return None
    ck = common["ck"].to_numpy(dtype=float)
    sc_t = common["spatial_contrast_t"].to_numpy(dtype=float)
    sc_b = common["spatial_contrast_b"].to_numpy(dtype=float)
    n_st = len(common)
    ev_m = math.sqrt(2.0 * math.log(max(n_st, 2)))

    ge_t, ge_b = g_t["gamma_epoch"], g_b["gamma_epoch"]
    gc_t, gc_b = g_t["gamma_comb"], g_b["gamma_comb"]
    ga_t, ga_b = g_t["gamma_comb_a025"], g_b["gamma_comb_a025"]

    d_m0 = sc_t - sc_b
    d_m1 = (sc_t / ge_t) - (sc_b / ge_b)
    d_m2 = (sc_t / gc_t) - (sc_b / gc_b)
    d_m2a = (sc_t / ga_t) - (sc_b / ga_b)
    d_m3 = d_m0 / math.sqrt(gc_t**2 + gc_b**2)

    i0 = int(np.argmax(d_m0))
    i1 = int(np.argmax(d_m1))
    i2 = int(np.argmax(d_m2))
    i2a = int(np.argmax(d_m2a))
    i3 = int(np.argmax(d_m3))

    return {
        "n_common": int(n_st),
        "ev_m": float(ev_m),
        "M0_raw": float(d_m0[i0]),
        "M0_raw_ck": float(ck[i0]),
        "M1_norm_diff_epoch": float(d_m1[i1]),
        "M1_norm_diff_epoch_ck": float(ck[i1]),
        "M2_norm_diff_comb": float(d_m2[i2]),
        "M2_norm_diff_comb_ck": float(ck[i2]),
        "M2a_norm_diff_comb_a025": float(d_m2a[i2a]),
        "M2a_norm_diff_comb_a025_ck": float(ck[i2a]),
        "M3_student_quad": float(d_m3[i3]),
        "M3_student_quad_ck": float(ck[i3]),
        "M4_norm_diff_comb_ev": float(d_m2[i2] / ev_m),
        "M4_norm_diff_comb_ev_ck": float(ck[i2]),
        "epochs_t": int(g_t["n_epochs"]),
        "epochs_b": int(g_b["n_epochs"]),
        "min_epochs": int(min(g_t["n_epochs"], g_b["n_epochs"])),
        "pairs_t": int(g_t["n_pairs"]),
        "pairs_b": int(g_b["n_pairs"]),
        "span_days_t": float(g_t["span_days"]),
        "span_days_b": float(g_b["span_days"]),
        "gamma_epoch_t": float(ge_t),
        "gamma_epoch_b": float(ge_b),
        "gamma_pair_t": float(g_t["gamma_pair"]),
        "gamma_pair_b": float(g_b["gamma_pair"]),
        "gamma_comb_t": float(gc_t),
        "gamma_comb_b": float(gc_b),
        "sc_t_max": float(ft["spatial_contrast"].max()),
        "sc_b_max": float(fb["spatial_contrast"].max()),
        "c30_full": float(ft["combined"].max()),
        "v30_full": float(ft["velocity"].max()),
    }


def eval_far_rate_fast(
    df_pairs: pd.DataFrame,
    metric: str,
    threshold: float,
    confirm_2win: bool = False,
    center_col: str | None = None,
    center_tol_m: float = 50.0,
    gap_days: int = 90,
    n_boot: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    site_eps = []
    site_dys = []
    ep_starts = []
    total_eval = 0
    total_alert = 0
    for site, g in df_pairs.groupby("site"):
        g = g[g[metric].notna()].sort_values("k").reset_index(drop=True)
        if g.empty:
            continue
        if not confirm_2win:
            vals = g[metric].to_numpy(dtype=float)
            alerted = (vals >= threshold).tolist()
            cutoffs = g["cutoff_t"].tolist()
            idxs = list(range(len(g)))
            n_eval = len(g)
        else:
            ks = g["k"].to_numpy(dtype=int)
            ts = pd.to_datetime(g["cutoff_t"])
            vals = g[metric].to_numpy(dtype=float)
            cks = g[center_col].to_numpy(dtype=float) if center_col else None
            alerted = []
            cutoffs = []
            idxs = []
            for i in range(1, len(g)):
                if ks[i] - ks[i - 1] != 1:
                    continue
                if (ts.iloc[i] - ts.iloc[i - 1]).days > 45:
                    continue
                cond = (vals[i] >= threshold) and (vals[i - 1] >= threshold)
                if cond and cks is not None:
                    cond = bool(abs(cks[i] - cks[i - 1]) <= center_tol_m)
                alerted.append(bool(cond))
                cutoffs.append(g["cutoff_t"].iloc[i])
                idxs.append(i)
            n_eval = len(cutoffs)
            if n_eval == 0:
                continue
        eps = ev.cluster_alert_episodes(cutoffs, alerted, gap_days=gap_days)
        site_eps.append(len(eps))
        site_dys.append(n_eval * (30.0 / 365.25))
        total_eval += n_eval
        total_alert += int(sum(alerted))
        if eps:
            cutoff_to_row = {cutoffs[j]: g.iloc[idxs[j]] for j in range(len(cutoffs))}
            for ep_start in eps:
                # ep_start may be tuple (start, end) or str depending on ev.cluster_alert_episodes
                st = ep_start["start"] if isinstance(ep_start, dict) else (ep_start[0] if isinstance(ep_start, (tuple, list)) else ep_start)
                r = cutoff_to_row.get(st)
                if r is not None:
                    ep_starts.append(
                        {
                            "site": site,
                            "k": int(r["k"]),
                            "cutoff_t": str(r["cutoff_t"]),
                            "score": float(r[metric]),
                            "epochs_t": int(r["epochs_t"]),
                            "epochs_b": int(r["epochs_b"]),
                            "min_epochs": int(r["min_epochs"]),
                            "gamma_epoch_t": float(r["gamma_epoch_t"]),
                            "gamma_pair_t": float(r["gamma_pair_t"]),
                            "gamma_comb_t": float(r["gamma_comb_t"]),
                            "span_days_t": float(r["span_days_t"]),
                        }
                    )

    dy = float(np.sum(site_dys))
    tot_ep = int(np.sum(site_eps))
    rate = 100.0 * tot_ep / dy if dy > 0 else float("nan")
    lo = hi = float("nan")
    if n_boot > 0 and len(site_dys) > 0:
        rate, lo, hi = ev.dam_clustered_far_bootstrap(
            np.array(site_eps, dtype=float),
            np.array(site_dys, dtype=float),
            n_boot=n_boot,
            seed=seed,
        )
    return {
        "n_controls": len(site_dys),
        "n_eval_windows": int(total_eval),
        "n_alert_windows": int(total_alert),
        "observed_dam_years": round(dy, 2),
        "total_episodes": tot_ep,
        "far_rate": float(rate),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "episodes": ep_starts,
    }


def find_threshold_for_target_far(
    df_pairs: pd.DataFrame, metric: str, target_far: float, confirm_2win: bool = False,
    center_col: str | None = None, center_tol_m: float = 50.0, gap_days: int = 90,
) -> tuple[float, dict[str, Any]]:
    vals = np.sort(df_pairs[metric].dropna().to_numpy(dtype=float))
    if len(vals) == 0:
        return float("nan"), {}
    # Pre-group once into numpy arrays (100x faster than repeated pandas groupby)
    groups = []
    dy_tot = 0.0
    for site, g in df_pairs.groupby("site"):
        g = g[g[metric].notna()].sort_values("k")
        if g.empty:
            continue
        v = g[metric].to_numpy(dtype=float)
        t_days = (pd.to_datetime(g["cutoff_t"]).to_numpy(dtype="datetime64[D]") - np.datetime64("2015-01-01")) / DAYS
        if not confirm_2win:
            groups.append((v, t_days))
            dy_tot += len(v) * (30.0 / 365.25)
        else:
            ks = g["k"].to_numpy(dtype=int)
            cks = g[center_col].to_numpy(dtype=float) if center_col else None
            idx_prev, idx_curr, td_c, ok_ck = [], [], [], []
            for i in range(1, len(g)):
                if ks[i] - ks[i - 1] != 1 or (t_days[i] - t_days[i - 1]) > 45:
                    continue
                idx_prev.append(i - 1)
                idx_curr.append(i)
                td_c.append(t_days[i])
                ok_ck.append(True if cks is None else (abs(cks[i] - cks[i - 1]) <= center_tol_m))
            if td_c:
                groups.append((v, np.array(idx_prev), np.array(idx_curr), np.array(td_c), np.array(ok_ck, dtype=bool)))
                dy_tot += len(td_c) * (30.0 / 365.25)

    def _fast_rate(thr: float) -> float:
        tot_ep = 0
        if not confirm_2win:
            for v, td in groups:
                hit_td = td[v >= thr]
                if len(hit_td) == 0:
                    continue
                tot_ep += 1 + int(np.sum(np.diff(hit_td) > gap_days))
        else:
            for v, ip, ic, td_c, ok_ck in groups:
                cond = (v[ic] >= thr) & (v[ip] >= thr) & ok_ck
                hit_td = td_c[cond]
                if len(hit_td) == 0:
                    continue
                tot_ep += 1 + int(np.sum(np.diff(hit_td) > gap_days))
        return 100.0 * tot_ep / dy_tot if dy_tot > 0 else float("nan")

    qgrid = np.unique(np.concatenate([np.quantile(vals, np.linspace(0.50, 0.995, 220)), vals[-min(180, len(vals)):]]))
    best_t = float(qgrid[-1])
    best_diff = float("inf")
    best_rate = float("nan")
    for t in qgrid:
        r = _fast_rate(float(t))
        d = abs(r - target_far)
        if d < best_diff - 1e-9 or (abs(d - best_diff) <= 1e-9 and t > best_t):
            best_diff = d
            best_t = float(t)
            best_rate = r
    return best_t, {"far_rate": best_rate}


def main() -> None:
    W_OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads(gzip.decompress(PLAN_GZ.read_bytes()).decode())
    labels = pd.read_csv(LABELS_CSV)
    audit = pd.read_csv(AUDIT_CSV)

    # 1) Load cohort checkpoints & compute causal gammas
    print("1) Loading cohort checkpoints (148 dams x 30/180/365)...")
    coh_prof: dict[tuple[str, str], pd.DataFrame] = {}
    coh_gamma: dict[tuple[str, str], dict[str, float]] = {}
    coh_dates_info: dict[str, dict[str, Any]] = {}
    for fname, raw in ev._iter_npz_blobs(COHORT_DIR):
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            row = json.loads(str(a["result"]))
            site = str(row["site"])
            tag = str(row["tag"])
            cutoff = str(row["cutoff"])
            dates = a["dates"] if "dates" in a.files else np.array([], dtype="datetime64[D]")
            if len(dates) and str(dates.max()) > cutoff:
                continue
            if str(row["status"]) != "ok" or "profile" not in a.files:
                continue
            edges = a["edges"] if "edges" in a.files else np.zeros((0, 2), dtype=int)
            pdf = pd.DataFrame.from_records(a["profile"])
            pdf["spatial_contrast"] = (pdf["differential"] + pdf["curvature"]) / 2.0
            coh_prof[(site, tag)] = pdf
            coh_gamma[(site, tag)] = causal_sbas_gamma(dates, edges)
            if site not in coh_dates_info:
                coh_dates_info[site] = {"min_date": str(dates.min()), "max_date": str(dates.max()), "tags": []}
            else:
                coh_dates_info[site]["min_date"] = min(coh_dates_info[site]["min_date"], str(dates.min()))
                coh_dates_info[site]["max_date"] = max(coh_dates_info[site]["max_date"], str(dates.max()))
            coh_dates_info[site]["tags"].append((tag, str(dates.min()), str(dates.max()), int(len(dates))))

    # Build cohort pairwise table (t=30 vs b=365)
    coh_rows = []
    for site in sorted(plan.keys()):
        pt, pb = coh_prof.get((site, "30")), coh_prof.get((site, "365"))
        if pt is None or pb is None:
            coh_rows.append({"site": site, "usable": False})
            continue
        m = compute_window_pair_scores(pt, pb, coh_gamma[(site, "30")], coh_gamma[(site, "365")])
        if m is None:
            coh_rows.append({"site": site, "usable": False})
            continue
        m["site"] = site
        m["usable"] = True
        m["orbit"] = plan[site]["orbit"]
        m["crest_length_m"] = float(plan[site].get("crest_length_m", np.nan))
        m["abstain_ge13"] = bool(m["min_epochs"] < 13)
        coh_rows.append(m)

    coh_df = pd.DataFrame(coh_rows).merge(labels, on="site", validate="one_to_one")
    coh_df = coh_df.merge(audit[["site", "dam_name", "audit_class"]], on="site", how="left")
    coh_df.to_csv(W_OUT / "cohort_variance_features.csv", index=False)

    u_coh = coh_df[coh_df["usable"].astype(bool)].copy()
    u_coh["abstain_ge13"] = u_coh["abstain_ge13"].astype(bool)
    print(f"   Usable cohort dams: {len(u_coh)} / {len(coh_df)}")
    print(f"   Cohort n_comp > 1: t30={(coh_df['usable'] & (coh_df['site'].map(lambda s: coh_gamma.get((s,'30'),{}).get('n_comp',1)) > 1)).sum()}, b365={(coh_df['usable'] & (coh_df['site'].map(lambda s: coh_gamma.get((s,'365'),{}).get('n_comp',1)) > 1)).sum()}")
    print(f"   Cohort min_epochs < 13: {int(u_coh['abstain_ge13'].sum())}/{len(u_coh)} ({100*u_coh['abstain_ge13'].mean():.1f}%)")
    print(f"   Cohort gamma_epoch_t median={u_coh['gamma_epoch_t'].median():.3f} [min={u_coh['gamma_epoch_t'].min():.3f}, max={u_coh['gamma_epoch_t'].max():.3f}]")
    print(f"   Cohort gamma_pair_t  median={u_coh['gamma_pair_t'].median():.3f} [min={u_coh['gamma_pair_t'].min():.3f}, max={u_coh['gamma_pair_t'].max():.3f}]")
    print(f"   Cohort gamma_comb_t  median={u_coh['gamma_comb_t'].median():.3f} [min={u_coh['gamma_comb_t'].min():.3f}, max={u_coh['gamma_comb_t'].max():.3f}]")

    # 2) Load FAR checkpoints & compute causal gammas
    print("\n2) Loading FAR checkpoints (109 controls)...")
    ctrl_set = set(labels.loc[labels["case"] == 0, "site"])
    far_wins: dict[tuple[str, int], dict[str, Any]] = {}
    far_site_span: dict[str, dict[str, Any]] = {}
    for fname, raw in ev._iter_npz_blobs(FAR_DIR):
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            meta = json.loads(str(a["result"]))
            site = str(meta["site"])
            if site not in ctrl_set:
                continue
            dates = a["dates"] if "dates" in a.files else np.array([], dtype="datetime64[D]")
            cutoff = str(meta["cutoff"])
            if len(dates) and str(dates.max()) > cutoff:
                continue
            if str(meta["status"]) != "ok" or "profile" not in a.files:
                continue
            tag = str(meta["tag"])
            k = int(tag.split("_")[1])
            edges = a["edges"] if "edges" in a.files else np.zeros((0, 2), dtype=int)
            pdf = pd.DataFrame.from_records(a["profile"])
            pdf["spatial_contrast"] = (pdf["differential"] + pdf["curvature"]) / 2.0
            g = causal_sbas_gamma(dates, edges)
            far_wins[(site, k)] = {
                "site": site,
                "k": k,
                "cutoff": cutoff,
                "dates_min": str(dates.min()),
                "dates_max": str(dates.max()),
                "profile": pdf,
                "gamma": g,
            }
            if site not in far_site_span:
                far_site_span[site] = {"min_d": str(dates.min()), "max_d": str(dates.max()), "all_dates": set(map(str, dates)), "n_wins": 0}
            else:
                far_site_span[site]["min_d"] = min(far_site_span[site]["min_d"], str(dates.min()))
                far_site_span[site]["max_d"] = max(far_site_span[site]["max_d"], str(dates.max()))
                far_site_span[site]["all_dates"].update(map(str, dates))
            far_site_span[site]["n_wins"] += 1

    print(f"   Loaded FAR windows: {len(far_wins)} across {len(far_site_span)} controls")

    def build_far_pairs(lag: int) -> pd.DataFrame:
        rows = []
        for site in sorted({s for s, _ in far_wins}):
            for k in range(lag + 1, 25):
                wt, wb = far_wins.get((site, k)), far_wins.get((site, k - lag))
                if wt is None or wb is None:
                    continue
                m = compute_window_pair_scores(wt["profile"], wb["profile"], wt["gamma"], wb["gamma"])
                if m is None:
                    continue
                m["site"] = site
                m["k"] = k
                m["k_base"] = k - lag
                m["lag"] = lag
                m["cutoff_t"] = wt["cutoff"]
                m["cutoff_b"] = wb["cutoff"]
                m["abstain_ge13"] = bool(m["min_epochs"] < 13)
                rows.append(m)
        return pd.DataFrame(rows)

    far11 = build_far_pairs(11)
    far12 = build_far_pairs(12)
    far11.to_csv(W_OUT / "far_variance_pairs_lag11.csv", index=False)
    print(f"   Built lag=11 pairs: {len(far11)} (abstain<13: {int(far11['abstain_ge13'].sum())} = {100*far11['abstain_ge13'].mean():.1f}%)")
    print(f"   Built lag=12 pairs: {len(far12)} (abstain<13: {int(far12['abstain_ge13'].sum())} = {100*far12['abstain_ge13'].mean():.1f}%)")

    # 3) Baseline reproduction check & FAR episode missing-epoch audit
    pg_gids = set(u_coh.loc[u_coh["stratum"] == "geotech", "matched_group_id"])
    pg = u_coh[u_coh["matched_group_id"].isin(pg_gids)].copy()
    pg_ctrl_p95 = float(np.quantile(pg.loc[pg["case"] == 0, "M0_raw"], 0.95))
    print(f"\n3) Baseline reproduction check (M0_raw):")
    print(f"   primary_geotech n={len(pg)} (pos={int(pg['case'].sum())}, neg={int((pg['case']==0).sum())})")
    print(f"   ctrl_p95 (cohort M0_raw) = {pg_ctrl_p95:.4f} mm/yr")
    print(f"   far11 p95 (rolling M0_raw) = {float(np.quantile(far11['M0_raw'], 0.95)):.4f} mm/yr")

    # Audit FAR episodes for M0_raw at ctrl_p95 (13.72), at 20.10, and at FAR=20
    audit_ep_rows = []
    for lbl, thr in [
        ("ctrl_p95_cohort_13.72", pg_ctrl_p95),
        ("far11_p95_rolling", float(np.quantile(far11["M0_raw"], 0.95))),
        ("ref_20.10", 20.10),
    ]:
        res = eval_far_rate_fast(far11, "M0_raw", thr, confirm_2win=False, n_boot=5000, seed=42)
        eps = pd.DataFrame(res["episodes"])
        n_ep = len(eps)
        n_cur_le12 = int((eps["epochs_t"] <= 12).sum()) if n_ep else 0
        n_min_le12 = int((eps["min_epochs"] <= 12).sum()) if n_ep else 0
        audit_ep_rows.append(
            {
                "rule": lbl,
                "metric": "M0_raw",
                "threshold": round(thr, 4),
                "total_episodes": n_ep,
                "far_rate": round(res["far_rate"], 2),
                "ci_lo": round(res["ci_lo"], 2),
                "ci_hi": round(res["ci_hi"], 2),
                "ep_epochs_cur_le12": n_cur_le12,
                "frac_cur_le12": round(n_cur_le12 / n_ep, 4) if n_ep else 0.0,
                "ep_min_epochs_le12": n_min_le12,
                "frac_min_le12": round(n_min_le12 / n_ep, 4) if n_ep else 0.0,
                "med_epochs_cur": float(eps["epochs_t"].median()) if n_ep else float("nan"),
                "med_min_epochs": float(eps["min_epochs"].median()) if n_ep else float("nan"),
            }
        )
    # Also at target FAR=20 for M0_raw
    t20_m0, _ = find_threshold_for_target_far(far11, "M0_raw", 20.0, confirm_2win=False)
    res20 = eval_far_rate_fast(far11, "M0_raw", t20_m0, confirm_2win=False, n_boot=5000, seed=42)
    eps20 = pd.DataFrame(res20["episodes"])
    audit_ep_rows.append(
        {
            "rule": "target_FAR_20",
            "metric": "M0_raw",
            "threshold": round(t20_m0, 4),
            "total_episodes": len(eps20),
            "far_rate": round(res20["far_rate"], 2),
            "ci_lo": round(res20["ci_lo"], 2),
            "ci_hi": round(res20["ci_hi"], 2),
            "ep_epochs_cur_le12": int((eps20["epochs_t"] <= 12).sum()) if len(eps20) else 0,
            "frac_cur_le12": round(float((eps20["epochs_t"] <= 12).mean()), 4) if len(eps20) else 0.0,
            "ep_min_epochs_le12": int((eps20["min_epochs"] <= 12).sum()) if len(eps20) else 0,
            "frac_min_le12": round(float((eps20["min_epochs"] <= 12).mean()), 4) if len(eps20) else 0.0,
            "med_epochs_cur": float(eps20["epochs_t"].median()) if len(eps20) else float("nan"),
            "med_min_epochs": float(eps20["min_epochs"].median()) if len(eps20) else float("nan"),
        }
    )
    # Compare window-level epochs_t <= 12 alert odds ratio at FAR=20 & ctrl_p95
    far_ep_df = pd.DataFrame(audit_ep_rows)
    far_ep_df.to_csv(W_OUT / "far_episode_audit.csv", index=False)
    print("\n   FAR Missing-Epoch Episode Audit (lag=11):")
    print(far_ep_df.to_string(index=False))

    # Window-level enrichment check
    for lbl, thr in [("ctrl_p95_13.72", pg_ctrl_p95), ("target_FAR_20", t20_m0)]:
        al = far11["M0_raw"] >= thr
        le12 = far11["min_epochs"] <= 12
        r_le12 = float(al[le12].mean()) if le12.any() else float("nan")
        r_ge13 = float(al[~le12].mean()) if (~le12).any() else float("nan")
        print(f"   Window alert rate [{lbl}]: min_ep<=12: {int(al[le12].sum())}/{int(le12.sum())} ({100*r_le12:.2f}%) vs min_ep>=13: {int(al[~le12].sum())}/{int((~le12).sum())} ({100*r_ge13:.2f}%) | ratio={r_le12/r_ge13 if r_ge13>0 else np.inf:.2f}x")

    # 4) Evaluate M0..M5 ROC-AUC + 95% stratified bootstrap CI (5,000 resamples, seed=42)
    print("\n4) Evaluating M0..M5 ROC-AUC (5,000 stratified bootstrap, seed=42)...")
    s_clean = set(audit.loc[audit["audit_class"].isin({"confirmed_operational_failure", "confirmed_operational_defect"}), "site"])
    s_fail = set(audit.loc[audit["audit_class"] == "confirmed_operational_failure", "site"])
    s_def = set(audit.loc[audit["audit_class"] == "confirmed_operational_defect", "site"])

    def _matched(sites: set[str]) -> pd.DataFrame:
        gids = set(u_coh.loc[u_coh["site"].isin(sites), "matched_group_id"])
        return u_coh[u_coh["matched_group_id"].isin(gids)].copy()

    hy_gids = set(u_coh.loc[u_coh["stratum"] == "hydro_overtop", "matched_group_id"])
    subsets = {
        "geotech_all_132": pg,
        "clean_operational_108": _matched(s_clean),
        "confirmed_failures_7_matched": _matched(s_fail),
        "confirmed_failures_7_all98ctrl": u_coh[u_coh["site"].isin(s_fail) | (u_coh["matched_group_id"].isin(pg_gids) & (u_coh["case"] == 0))].copy(),
        "defects_21_matched": _matched(s_def),
        "hydro_overtop_4_matched": u_coh[u_coh["matched_group_id"].isin(hy_gids)].copy(),
    }

    methods_spec = [
        ("M0_raw", "M0_raw", False),
        ("M1_norm_diff_epoch", "M1_norm_diff_epoch", False),
        ("M2_norm_diff_comb", "M2_norm_diff_comb", False),
        ("M2a_norm_diff_comb_a025", "M2a_norm_diff_comb_a025", False),
        ("M3_student_quad", "M3_student_quad", False),
        ("M4_norm_diff_comb_ev", "M4_norm_diff_comb_ev", False),
        ("M5_abstain_ge13_M0", "M0_raw", True),
        ("M5_abstain_ge13_M2", "M2_norm_diff_comb", True),
    ]

    auc_rows = []
    for sname, sdf in subsets.items():
        for mname, col, abst in methods_spec:
            d = sdf[~sdf["abstain_ge13"]].copy() if abst else sdf.copy()
            abst_pct = 100.0 * (1.0 - len(d) / len(sdf)) if len(sdf) else 0.0
            if d["case"].nunique() < 2:
                continue
            y = d["case"].to_numpy(dtype=int)
            arr = d[col].to_numpy(dtype=float)
            boot = ev._stratified_bootstrap(y, {mname: arr}, n_boot=5000, seed=42)
            auc, ap = ev.auc_ap(y, arr)
            auc_rows.append(
                {
                    "subset": sname,
                    "method": mname,
                    "n": int(len(d)),
                    "pos": int(y.sum()),
                    "neg": int((y == 0).sum()),
                    "abstain_pct": round(abst_pct, 1),
                    "roc_auc": round(auc, 4),
                    "auc_ci_lo": round(float(np.percentile(boot[mname]["auc"], 2.5)), 4),
                    "auc_ci_hi": round(float(np.percentile(boot[mname]["auc"], 97.5)), 4),
                    "ap": round(ap, 4),
                }
            )
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(W_OUT / "method_comparison_auc.csv", index=False)

    print("\n   ROC-AUC summary (key subsets):")
    show = auc_df[auc_df["subset"].isin(["geotech_all_132", "clean_operational_108", "confirmed_failures_7_matched", "confirmed_failures_7_all98ctrl"])]
    print(show.to_string(index=False))

    # 5) Sensitivity at Target Operational FAR = 1, 5, 10, 20 ep/100 dy (unconfirmed & 2-window confirmed)
    print("\n5) Evaluating Sensitivity at Target Operational FAR = 1, 5, 10, 20 ep/100 dy (lag=11)...")
    far_sens_rows = []
    geo_pos_all = pg[pg["case"] == 1]
    fail_pos_all = pg[pg["site"].isin(s_fail)]

    for mname, col, abst in methods_spec:
        f_df = far11[~far11["abstain_ge13"]].copy() if abst else far11.copy()
        gp = geo_pos_all[~geo_pos_all["abstain_ge13"]] if abst else geo_pos_all
        fp = fail_pos_all[~fail_pos_all["abstain_ge13"]] if abst else fail_pos_all
        abst_far_pct = 100.0 * (1.0 - len(f_df) / len(far11))
        ck_col = f"{col}_ck"

        for target in (1, 5, 10, 20):
            # Unconfirmed
            thr_u, res_u = find_threshold_for_target_far(f_df, col, float(target), confirm_2win=False)
            res_u_b = eval_far_rate_fast(f_df, col, thr_u, confirm_2win=False, n_boot=5000, seed=42)
            gh_u = int((gp[col] >= thr_u).sum())
            fh_u = int((fp[col] >= thr_u).sum())
            # 2-window confirmed (50 m tolerance)
            thr_c, _ = find_threshold_for_target_far(f_df, col, float(target), confirm_2win=True, center_col=ck_col)
            res_c_b = eval_far_rate_fast(f_df, col, thr_c, confirm_2win=True, center_col=ck_col, n_boot=5000, seed=42)
            gh_c = int((gp[col] >= thr_c).sum())
            fh_c = int((fp[col] >= thr_c).sum())

            far_sens_rows.append(
                {
                    "method": mname,
                    "abstain_far_pct": round(abst_far_pct, 1),
                    "target_far": target,
                    "thr_unconf": round(thr_u, 4),
                    "actual_far_unconf": round(res_u_b["far_rate"], 2),
                    "far_unconf_ci_lo": round(res_u_b["ci_lo"], 2),
                    "far_unconf_ci_hi": round(res_u_b["ci_hi"], 2),
                    "geo_hits_unconf": f"{gh_u}/{len(gp)}",
                    "geo_sens_unconf": round(gh_u / len(gp), 4) if len(gp) else 0.0,
                    "fail_hits_unconf": f"{fh_u}/{len(fp)}",
                    "fail_sens_unconf": round(fh_u / len(fp), 4) if len(fp) else 0.0,
                    "thr_2win": round(thr_c, 4),
                    "actual_far_2win": round(res_c_b["far_rate"], 2),
                    "geo_hits_2win": f"{gh_c}/{len(gp)}",
                    "fail_hits_2win": f"{fh_c}/{len(fp)}",
                }
            )

    far_sens_df = pd.DataFrame(far_sens_rows)
    far_sens_df.to_csv(W_OUT / "method_comparison_auc_far.csv", index=False)
    print(far_sens_df[["method", "abstain_far_pct", "target_far", "actual_far_unconf", "geo_hits_unconf", "fail_hits_unconf", "actual_far_2win", "geo_hits_2win", "fail_hits_2win"]].to_string(index=False))

    # 6) Exact FAR at 1/7, 2/7, 3/7, 4/7 confirmed failures detected (unconfirmed & 2-window)
    print("\n6) Exact FAR at k/7 confirmed failures detected (k=1..4, unconfirmed):")
    k7_rows = []
    for mname, col, abst in methods_spec:
        f_df = far11[~far11["abstain_ge13"]].copy() if abst else far11.copy()
        fp = fail_pos_all[~fail_pos_all["abstain_ge13"]] if abst else fail_pos_all
        fvals = np.sort(fp[col].to_numpy(dtype=float))[::-1]
        for k in (1, 2, 3, 4):
            if k > len(fvals):
                continue
            thr = float(fvals[k - 1])
            ru = eval_far_rate_fast(f_df, col, thr, confirm_2win=False, n_boot=5000, seed=42)
            r2 = eval_far_rate_fast(f_df, col, thr, confirm_2win=True, center_col=f"{col}_ck", n_boot=5000, seed=42)
            k7_rows.append(
                {
                    "method": mname,
                    "k_of_7": f"{k}/{len(fp)}",
                    "threshold": round(thr, 4),
                    "far_unconf": round(ru["far_rate"], 2),
                    "ci_lo": round(ru["ci_lo"], 2),
                    "ci_hi": round(ru["ci_hi"], 2),
                    "far_2win": round(r2["far_rate"], 2),
                    "far_2win_ci_lo": round(r2["ci_lo"], 2),
                    "far_2win_ci_hi": round(r2["ci_hi"], 2),
                }
            )
    k7_df = pd.DataFrame(k7_rows)
    k7_df.to_csv(W_OUT / "far_at_k_of_7_failures.csv", index=False)
    print(k7_df.to_string(index=False))

    # 7) Step 2 Data Readiness check (controls in far_checkpoints vs 7 confirmed failures)
    print("\n7) Step 2 (2-3 yr HST model) Data Readiness Check:")
    f_spans = [
        (pd.Timestamp(v["max_d"]) - pd.Timestamp(v["min_d"])).days
        for v in far_site_span.values()
    ]
    f_neps = [len(v["all_dates"]) for v in far_site_span.values()]
    print(f"   Controls in far_checkpoints: n={len(far_site_span)} | span days med={np.median(f_spans):.0f} [min={np.min(f_spans)}, max={np.max(f_spans)}] | unique epochs med={np.median(f_neps):.0f} [min={np.min(f_neps)}, max={np.max(f_neps)}]")
    print("   7 confirmed failures in cohort_checkpoints (ONLY 30/180/365 cutoffs, NO rolling FAR stack):")
    for s in sorted(s_fail):
        inf = coh_dates_info.get(s, {})
        nm = audit.loc[audit["site"] == s, "dam_name"].iloc[0]
        tags_str = ", ".join([f"{t}:{mn}..{mx}({ne}ep)" for t, mn, mx, ne in sorted(inf.get("tags", []))])
        print(f"     {s} ({nm}): {tags_str}")


if __name__ == "__main__":
    main()
