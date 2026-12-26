"""Zero-leakage Stage 7 statistical evaluation and operational FAR audit.

Strictly enforces two-pass separation:
  Pass A: Audit checkpoints and write site_scores.csv (with SHA-256) WITHOUT loading labels.csv.
  Pass B: Join labels.csv and compute stratified/clustered bootstrap metrics, equal-budget
          inspection capture, extreme missing bounds, sensitivity strata, and episode-clustered FAR.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, rankdata

import dam_stage6 as s6
import dam_stage7_sbas as s7

METHODS = (
    "c30_fixed_M",
    "c30_full",
    "d_local_spatial",
    "v30_fixed_M",
    "v30_full",
    "d_local",
    "d_peak",
    "wet30_fixed_M",
    "random",
)


def auc_ap(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Compute ROC-AUC and average precision using numpy + scipy only (no sklearn)."""
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    p = int(y.sum())
    n = len(y) - p
    if p == 0 or n == 0:
        return float("nan"), float("nan")
    auc = float((rankdata(x)[y == 1].sum() - p * (p + 1) / 2.0) / (p * n))
    tp = fp = 0
    ap = 0.0
    for sc in sorted(set(x.tolist()), reverse=True):
        a = y[x == sc]
        pos = int(a.sum())
        tp += pos
        fp += len(a) - pos
        if pos:
            ap += (pos / p) * (tp / (tp + fp))
    return auc, float(ap)


def cluster_alert_episodes(dates: list[str], alerted: list[bool], gap_days: int = 90) -> list[dict[str, Any]]:
    """Group consecutive alert dates into episodes separated by > gap_days."""
    pts = sorted(pd.Timestamp(d) for d, a in zip(dates, alerted) if a)
    if not pts:
        return []
    episodes = []
    start = prev = pts[0]
    count = 1
    for dt in pts[1:]:
        if (dt - prev).days <= gap_days:
            prev = dt
            count += 1
        else:
            episodes.append({"start": start.strftime("%Y-%m-%d"), "end": prev.strftime("%Y-%m-%d"), "n_windows": count})
            start = prev = dt
            count = 1
    episodes.append({"start": start.strftime("%Y-%m-%d"), "end": prev.strftime("%Y-%m-%d"), "n_windows": count})
    return episodes


def dam_clustered_far_bootstrap(
    site_episodes: np.ndarray,
    site_dam_years: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute alerts per 100 dam-years and 95% dam-clustered bootstrap CI."""
    ep = np.asarray(site_episodes, dtype=float)
    dy = np.asarray(site_dam_years, dtype=float)
    total_dy = float(dy.sum())
    if len(ep) == 0 or total_dy <= 0:
        return float("nan"), float("nan"), float("nan")
    point = float(100.0 * ep.sum() / total_dy)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ep), size=(n_boot, len(ep)))
    boot_dy = dy[idx].sum(axis=1)
    boot_ep = ep[idx].sum(axis=1)
    valid = boot_dy > 0
    rates = 100.0 * boot_ep[valid] / boot_dy[valid]
    return point, float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def budget_capture(y: np.ndarray, x: np.ndarray, k: int) -> dict[str, Any]:
    """Exact cases captured at top-k fleet budget with hypergeometric expectation & tie bounds."""
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    n = len(y)
    p = int(y.sum())
    k = max(0, min(k, n))
    rand_exp = (k * p / n) if n else 0.0
    if k == 0 or p == 0:
        return {"n": n, "p": p, "k": k, "min_hits": 0, "max_hits": 0, "exp_hits": 0.0, "random_exp": rand_exp}
    # Strict descending order threshold at rank k
    thr = np.sort(x)[::-1][k - 1]
    above = y[x > thr]
    tied = y[x == thr]
    need = k - len(above)
    hits_above = int(above.sum())
    t_pos = int(tied.sum())
    t_neg = len(tied) - t_pos
    min_h = hits_above + max(0, need - t_neg)
    max_h = hits_above + min(need, t_pos)
    exp_h = hits_above + (need * t_pos / len(tied) if len(tied) else 0.0)
    return {
        "n": n,
        "p": p,
        "k": k,
        "min_hits": int(min_h),
        "max_hits": int(max_h),
        "exp_hits": float(exp_h),
        "random_exp": float(rand_exp),
    }


def missing_delta_auc_bounds(
    y_obs: np.ndarray,
    a_obs: np.ndarray,
    b_obs: np.ndarray,
    n_miss_pos: int,
    n_miss_neg: int,
) -> tuple[float, float]:
    """Extreme adversarial bounds for ΔAUC(a - b) given missing positive/negative counts."""
    y_full = np.concatenate([np.asarray(y_obs, int), np.ones(n_miss_pos, int), np.zeros(n_miss_neg, int)])
    a_lo, a_hi = float(np.nanmin(a_obs)), float(np.nanmax(a_obs))
    b_lo, b_hi = float(np.nanmin(b_obs)), float(np.nanmax(b_obs))
    span_a = max(1.0, a_hi - a_lo)
    span_b = max(1.0, b_hi - b_lo)

    # Worst case for (a - b): missing pos get worst a / best b; missing neg get best a / worst b
    a_worst = np.concatenate([a_obs, np.full(n_miss_pos, a_lo - span_a), np.full(n_miss_neg, a_hi + span_a)])
    b_best = np.concatenate([b_obs, np.full(n_miss_pos, b_hi + span_b), np.full(n_miss_neg, b_lo - span_b)])
    d_min = auc_ap(y_full, a_worst)[0] - auc_ap(y_full, b_best)[0]

    # Best case for (a - b)
    a_best = np.concatenate([a_obs, np.full(n_miss_pos, a_hi + span_a), np.full(n_miss_neg, a_lo - span_a)])
    b_worst = np.concatenate([b_obs, np.full(n_miss_pos, b_lo - span_b), np.full(n_miss_neg, b_hi + span_b)])
    d_max = auc_ap(y_full, a_best)[0] - auc_ap(y_full, b_worst)[0]
    return float(d_min), float(d_max)


def _iter_npz_blobs(root_dir: Path):
    """Yield (filename, bytes) from loose .npz and .zip archives without mutating source."""
    if not root_dir.exists():
        return
    seen: set[str] = set()
    for p in sorted(root_dir.rglob("*.npz")):
        seen.add(p.name)
        yield p.name, p.read_bytes()
    for zpath in sorted(root_dir.rglob("*.zip")):
        try:
            with ZipFile(zpath) as z:
                for name in sorted(z.namelist()):
                    bn = Path(name).name
                    if bn.endswith(".npz") and bn not in seen:
                        seen.add(bn)
                        yield bn, z.read(name)
        except BadZipFile:
            continue


def compute_blind_site_scores(
    cohort_dir: Path, plan: dict[str, Any], expected_sig: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pass A: Audit cohort checkpoints and compute blind scores WITHOUT reading labels.csv."""
    inv_rows = []
    profiles: dict[tuple[str, str], pd.DataFrame] = {}
    meta_rows: dict[tuple[str, str], dict[str, Any]] = {}

    for fname, raw in _iter_npz_blobs(cohort_dir):
        sha = hashlib.sha256(raw).hexdigest()
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                row = json.loads(str(a["result"]))
                site = str(row["site"])
                tag = str(row["tag"])
                cutoff = str(row["cutoff"])
                status = str(row["status"])
                dates = a["dates"] if "dates" in a.files else np.array([], dtype="datetime64[D]")
                max_date = str(dates.max()) if len(dates) else ""
                future_leak = bool(max_date and max_date > cutoff)
                sig_ok = True if expected_sig is None else (row.get("signature") == expected_sig)
                inv_rows.append(
                    {
                        "file": fname,
                        "site": site,
                        "tag": tag,
                        "status": status,
                        "cutoff": cutoff,
                        "max_date": max_date,
                        "future_leak": future_leak,
                        "sig_ok": sig_ok,
                        "epochs": int(len(dates)),
                        "sha256": sha[:16],
                    }
                )
                if future_leak or not sig_ok or status != "ok":
                    continue
                if "profile" in a.files:
                    pdf = pd.DataFrame.from_records(a["profile"])
                    pdf["spatial_contrast"] = (pdf["differential"] + pdf["curvature"]) / 2.0
                    profiles[(site, tag)] = pdf
                    meta_rows[(site, tag)] = row
        except Exception as e:
            inv_rows.append({"file": fname, "site": "", "tag": "", "status": f"corrupt:{type(e).__name__}", "cutoff": "", "max_date": "", "future_leak": False, "sig_ok": False, "epochs": 0, "sha256": sha[:16]})

    inv_df = pd.DataFrame(inv_rows)
    score_rows = []
    for site in sorted(plan.keys()):
        p30 = profiles.get((site, "30"))
        p365 = profiles.get((site, "365"))
        if p30 is None or p365 is None:
            score_rows.append({"site": site, "usable": False, "crest_length_m": float(plan[site].get("crest_length_m", np.nan)), "open_crest_fraction": float(plan[site].get("open_crest_fraction", np.nan)), "orbit": plan[site]["orbit"]})
            continue
        f30 = p30.copy()
        f365 = p365.copy()
        f30["ck"] = f30["center"].round(3)
        f365["ck"] = f365["center"].round(3)
        common = f30.merge(f365, on="ck", suffixes=("_30", "_365"))
        if len(common) < 3:
            score_rows.append({"site": site, "usable": False, "crest_length_m": float(plan[site].get("crest_length_m", np.nan)), "open_crest_fraction": float(plan[site].get("open_crest_fraction", np.nan)), "orbit": plan[site]["orbit"]})
            continue
        fm30 = s7.profile_fixed_M(f30, m_target=6, width=25.0)
        d_local = float((common["combined_30"] - common["combined_365"]).max())
        d_peak = float(common["combined_30"].max() - common["combined_365"].max())
        d_local_spatial = float((common["spatial_contrast_30"] - common["spatial_contrast_365"]).max())
        score_rows.append(
            {
                "site": site,
                "usable": True,
                "fixed_m_ok": bool(fm30["fixed_m_ok"]),
                "c30_fixed_M": fm30["c_fixed_M"],
                "v30_fixed_M": fm30["v_fixed_M"],
                "wet30_fixed_M": fm30["wet_fixed_M"],
                "sc30_fixed_M": fm30["sc_fixed_M"],
                "c30_full": float(f30["combined"].max()),
                "v30_full": float(f30["velocity"].max()),
                "d_local": d_local,
                "d_peak": d_peak,
                "d_local_spatial": d_local_spatial,
                "random": 0.5,
                "n_common_centers": int(len(common)),
                "crest_length_m": float(plan[site].get("crest_length_m", np.nan)),
                "open_crest_fraction": float(plan[site].get("open_crest_fraction", np.nan)),
                "orbit": plan[site]["orbit"],
                "epochs_30": int(meta_rows[(site, "30")].get("epochs", 0)),
                "epochs_365": int(meta_rows[(site, "365")].get("epochs", 0)),
            }
        )
    return pd.DataFrame(score_rows), inv_df


def _stratified_bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    out = {m: {"auc": np.empty(n_boot), "ap": np.empty(n_boot)} for m in scores}
    for b in range(n_boot):
        ip = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        in_ = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([ip, in_])
        yb = y[idx]
        for m, arr in scores.items():
            a, ap = auc_ap(yb, arr[idx])
            out[m]["auc"][b] = a
            out[m]["ap"][b] = ap
    return out


def evaluate_stratum(name: str, df: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    usable = df[df["usable"]].copy()
    if usable["case"].nunique() < 2:
        return [], [], []
    y = usable["case"].to_numpy(dtype=int)
    valid_methods = [m for m in METHODS if m in usable.columns and usable[m].notna().all()]
    scores = {m: usable[m].to_numpy(dtype=float) for m in valid_methods}
    boot = _stratified_bootstrap(y, scores, n_boot=n_boot, seed=seed)

    m_rows = []
    for m in valid_methods:
        auc, ap = auc_ap(y, scores[m])
        m_rows.append(
            {
                "stratum": name,
                "method": m,
                "n": int(len(usable)),
                "pos": int(y.sum()),
                "neg": int((y == 0).sum()),
                "roc_auc": round(auc, 4),
                "auc_ci_lo": round(float(np.percentile(boot[m]["auc"], 2.5)), 4),
                "auc_ci_hi": round(float(np.percentile(boot[m]["auc"], 97.5)), 4),
                "ap": round(ap, 4),
                "ap_ci_lo": round(float(np.percentile(boot[m]["ap"], 2.5)), 4),
                "ap_ci_hi": round(float(np.percentile(boot[m]["ap"], 97.5)), 4),
            }
        )

    p_rows = []
    pairs = [
        ("c30_fixed_M", "v30_fixed_M"),
        ("c30_full", "v30_full"),
        ("d_local_spatial", "d_local"),
        ("d_local", "d_peak"),
        ("c30_fixed_M", "d_local_spatial"),
    ]
    for a, b in pairs:
        if a not in boot or b not in boot:
            continue
        da = auc_ap(y, scores[a])[0] - auc_ap(y, scores[b])[0]
        diff = boot[a]["auc"] - boot[b]["auc"]
        p_rows.append(
            {
                "stratum": name,
                "comparison": f"{a} - {b}",
                "delta_auc": round(float(da), 4),
                "ci_lo": round(float(np.percentile(diff, 2.5)), 4),
                "ci_hi": round(float(np.percentile(diff, 97.5)), 4),
                "prob_gt_0": round(float((diff > 0).mean()), 4),
            }
        )

    b_rows = []
    for frac in (0.10, 0.20):
        k = max(1, int(round(frac * len(usable))))
        for m in valid_methods:
            res = budget_capture(y, scores[m], k)
            res.update({"stratum": name, "budget_frac": frac, "method": m})
            b_rows.append(res)
    return m_rows, p_rows, b_rows


def evaluate_far(far_dir: Path, protocol: dict[str, Any], labels_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Episode-clustered operational FAR on incident-free Stage 7 controls."""
    thr_map = protocol["frozen_stage6_thresholds"]
    gap_days = int(protocol.get("far_episode_gap_days", 90))
    ctrl_set = set(labels_df.loc[labels_df["case"] == 0, "site"].astype(str).tolist())

    rows = []
    for fname, raw in _iter_npz_blobs(far_dir):
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                meta = json.loads(str(a["result"]))
                site = str(meta["site"])
                if site not in ctrl_set:
                    continue
                dates = a["dates"] if "dates" in a.files else np.array([], dtype="datetime64[D]")
                cutoff = str(meta["cutoff"])
                if len(dates) and str(dates.max()) > cutoff:
                    continue
                def _opt_float(val):
                    return float("nan") if val is None else float(val)

                rows.append(
                    {
                        "site": site,
                        "tag": str(meta["tag"]),
                        "cutoff": cutoff,
                        "month": int(pd.Timestamp(cutoff).month),
                        "status": str(meta["status"]),
                        "c_fixed_M": _opt_float(meta.get("c_fixed_M")),
                        "v_fixed_M": _opt_float(meta.get("v_fixed_M")),
                        "combined": _opt_float(meta.get("combined")),
                    }
                )
        except Exception:
            continue
    win_df = pd.DataFrame(rows)
    if win_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    ep_rows = []
    sum_rows = []
    for method in ("c_fixed_M", "v_fixed_M", "combined"):
        for tname in ("T_high_spec", "T_balanced", "T_legacy_20"):
            T = float(thr_map[tname])
            site_eps = []
            site_dys = []
            for site, g in win_df.groupby("site"):
                ok = g[(g["status"] == "ok") & g[method].notna()].sort_values("cutoff")
                if ok.empty:
                    continue
                eps = cluster_alert_episodes(ok["cutoff"].tolist(), (ok[method] >= T).tolist(), gap_days=gap_days)
                site_eps.append(len(eps))
                site_dys.append(len(ok) * (30.0 / 365.25))
                for e in eps:
                    ep_rows.append({"method": method, "threshold_name": tname, "threshold": T, "site": site, **e})
            rate, lo, hi = dam_clustered_far_bootstrap(
                np.array(site_eps), np.array(site_dys), n_boot=int(protocol.get("n_boot", 10000)), seed=int(protocol.get("seed", 42))
            )
            sum_rows.append(
                {
                    "method": method,
                    "threshold_name": tname,
                    "threshold_mmyr": T,
                    "n_controls": len(site_dys),
                    "observed_dam_years": round(float(np.sum(site_dys)), 2),
                    "total_episodes": int(np.sum(site_eps)),
                    "alerts_per_100_dam_years": round(rate, 2),
                    "ci_lo": round(lo, 2),
                    "ci_hi": round(hi, 2),
                }
            )
    seasonal = (
        win_df.assign(is_ok=win_df["status"] == "ok", alert_hs=(win_df["status"] == "ok") & (win_df["c_fixed_M"] >= float(thr_map["T_high_spec"])))
        .groupby("month", as_index=False)
        .agg(n_windows=("cutoff", "count"), abstained_rate=("is_ok", lambda s: round(1.0 - float(s.mean()), 4)), alert_rate_hs=("alert_hs", lambda s: round(float(s.mean()), 4)))
    )
    return pd.DataFrame(ep_rows), pd.DataFrame(sum_rows), seasonal


def run_evaluation(
    stage7_repo_dir: Path,
    results_dir: Path,
    out_dir: Path,
    expected_sig: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    import gzip

    plan_gz = stage7_repo_dir / "plan.json.gz"
    plan = (
        json.loads(gzip.decompress(plan_gz.read_bytes()).decode())
        if plan_gz.exists()
        else json.loads((stage7_repo_dir / "plan.json").read_text())
    )
    protocol = json.loads((stage7_repo_dir / "protocol.json").read_text())
    n_boot = int(protocol.get("n_boot", 10000))
    seed = int(protocol.get("seed", 42))

    # PASS A: Strictly blind scoring (labels.csv NOT loaded yet!)
    scores_df, inv_df = compute_blind_site_scores(results_dir / "cohort_checkpoints", plan, expected_sig=expected_sig)
    inv_df.to_csv(out_dir / "inventory.csv", index=False)
    scores_path = out_dir / "site_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    scores_sha = hashlib.sha256(scores_path.read_bytes()).hexdigest()
    print(f"Pass A complete: site_scores.csv SHA-256 = {scores_sha}")

    # PASS B: Join labels.csv ONLY after site_scores.csv is sealed on disk
    labels_df = pd.read_csv(stage7_repo_dir / "labels.csv")
    merged = scores_df.merge(labels_df, on="site", validate="one_to_one")

    # Balance audit
    geo_m = merged[merged["stratum"] == "geotech"]
    geo_c = merged[merged["matched_group_id"].isin(geo_m["matched_group_id"]) & (merged["case"] == 0)]
    u_geo = geo_m[geo_m["usable"]]
    u_ctr = geo_c[geo_c["usable"]]
    bal_rows = []
    for col in ("crest_length_m", "open_crest_fraction", "epochs_30", "epochs_365"):
        if col in u_geo.columns and len(u_geo) and len(u_ctr):
            bal_rows.append(
                {
                    "variable": col,
                    "geotech_median": round(float(u_geo[col].median()), 3),
                    "control_median": round(float(u_ctr[col].median()), 3),
                    "ks_p": round(float(ks_2samp(u_geo[col].dropna(), u_ctr[col].dropna()).pvalue), 4),
                    "mwu_p": round(float(mannwhitneyu(u_geo[col].dropna(), u_ctr[col].dropna()).pvalue), 4),
                }
            )
    pd.DataFrame(bal_rows).to_csv(out_dir / "balance_audit.csv", index=False)

    # Primary & secondary strata
    strata_defs = {
        "primary_geotech": merged[merged["matched_group_id"].isin(geo_m["matched_group_id"])],
        "secondary_hydro_overtop": merged[
            merged["matched_group_id"].isin(merged.loc[merged["stratum"] == "hydro_overtop", "matched_group_id"])
        ],
        "all_combined": merged,
        "primary_geotech_tier1_controls_only": merged[
            (merged["stratum"] == "geotech")
            | (
                merged["matched_group_id"].isin(geo_m["matched_group_id"])
                & (merged["control_verification_tier"] == "tier1_regular_post_satisfactory")
            )
        ],
    }
    all_m, all_p, all_b = [], [], []
    for sname, sdf in strata_defs.items():
        mr, pr, br = evaluate_stratum(sname, sdf, n_boot=n_boot, seed=seed)
        all_m.extend(mr)
        all_p.extend(pr)
        all_b.extend(br)
    pd.DataFrame(all_m).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(all_p).to_csv(out_dir / "paired_diffs.csv", index=False)
    pd.DataFrame(all_b).to_csv(out_dir / "inspection_budget.csv", index=False)

    # Missing bounds on primary geotech
    pg = strata_defs["primary_geotech"]
    pgu = pg[pg["usable"] & pg["c30_fixed_M"].notna() & pg["v30_fixed_M"].notna()]
    pgm = pg[~pg.index.isin(pgu.index)]
    miss_rows = []
    if len(pgu) and pgu["case"].nunique() == 2:
        dmin, dmax = missing_delta_auc_bounds(
            pgu["case"].to_numpy(int),
            pgu["c30_fixed_M"].to_numpy(float),
            pgu["v30_fixed_M"].to_numpy(float),
            int((pgm["case"] == 1).sum()),
            int((pgm["case"] == 0).sum()),
        )
        miss_rows.append(
            {
                "stratum": "primary_geotech",
                "comparison": "c30_fixed_M - v30_fixed_M",
                "n_usable": int(len(pgu)),
                "n_missing_pos": int((pgm["case"] == 1).sum()),
                "n_missing_neg": int((pgm["case"] == 0).sum()),
                "abstained_rate": round(len(pgm) / max(1, len(pg)), 4),
                "delta_auc_min": round(dmin, 4),
                "delta_auc_max": round(dmax, 4),
            }
        )
    pd.DataFrame(miss_rows).to_csv(out_dir / "missing_bounds.csv", index=False)

    # Sensitivity strata on primary geotech
    sens_rows = []
    for label, sub in [
        ("ASC_only", pg[pg["orbit"] == "ASC"]),
        ("DESC_only", pg[pg["orbit"] == "DESC"]),
        ("len_150_250m", pg[pg["crest_length_m"] <= 250.0]),
        ("len_gt_250m", pg[pg["crest_length_m"] > 250.0]),
        ("failure_only", pg[(pg["case"] == 0) | (pg["incident_type"] == "failure")]),
        ("non_failure_only", pg[(pg["case"] == 0) | (pg["incident_type"] == "non-failure")]),
    ]:
        su = sub[sub["usable"] & sub["c30_fixed_M"].notna() & sub["v30_fixed_M"].notna()]
        if len(su) >= 6 and su["case"].nunique() == 2:
            a_c = auc_ap(su["case"], su["c30_fixed_M"])[0]
            a_v = auc_ap(su["case"], su["v30_fixed_M"])[0]
            sens_rows.append({"slice": label, "n": int(len(su)), "pos": int(su["case"].sum()), "c30_fixed_M_auc": round(a_c, 4), "v30_fixed_M_auc": round(a_v, 4), "delta_auc": round(a_c - a_v, 4)})
    pd.DataFrame(sens_rows).to_csv(out_dir / "sensitivity.csv", index=False)

    # Operational FAR
    ep_df, far_df, sea_df = evaluate_far(results_dir / "far_checkpoints", protocol, labels_df)
    ep_df.to_csv(out_dir / "far_episodes.csv", index=False)
    far_df.to_csv(out_dir / "far_summary.csv", index=False)
    sea_df.to_csv(out_dir / "far_seasonality.csv", index=False)

    manifest = {
        "site_scores_sha256": scores_sha,
        "plan_sha256": protocol.get("plan_sha256"),
        "n_planned_sites": int(len(plan)),
        "n_usable_sites": int(scores_df["usable"].sum()),
        "n_future_leaks": int(inv_df["future_leak"].sum()) if not inv_df.empty else 0,
        "n_sig_failures": int((~inv_df["sig_ok"]).sum()) if not inv_df.empty else 0,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage7-repo-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expected-sig", default=None)
    args = ap.parse_args()
    res = run_evaluation(args.stage7_repo_dir, args.results_dir, args.out_dir, expected_sig=args.expected_sig)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
