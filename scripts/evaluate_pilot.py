#!/usr/bin/env python3
"""Step 4: Honest Ablation, LOGO-CV Evaluation & Figures for Stage 12 Pilot."""
from __future__ import annotations

import os

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
OUT = WORK_ROOT / "stage12_multiphysics_pilot"
FIG_DIR = OUT / "figures"

SINGLE_FEATURES = [
    ("InSAR", "M0_raw"),
    ("InSAR", "M2_norm_diff_comb"),
    ("InSAR", "M4_norm_diff_comb_ev"),
    ("Hydro", "rain_7d_pct"),
    ("Hydro", "rain_7d_z"),
    ("Hydro", "rain_30d_pct"),
    ("Hydro", "rain_30d_z"),
    ("Hydro", "soil_surf_pct"),
    ("Hydro", "soil_deep_pct"),
    ("Hydro", "soil_deep_z"),
    ("Hydro", "snow_rain_7d_mm"),
    ("Hydro", "glofas_q7d_pct"),
    ("Hydro", "glofas_q7d_z"),
    ("Hydro", "glofas_q_ratio"),
    ("Hydro", "hydro_z_max"),
    ("Hydro", "hydro_z_mean"),
    ("S1-RTC", "s1_water_z"),
    ("S1-RTC", "s1_water_surge"),
    ("S1-RTC", "s1_vv_z"),
    ("S1-RTC", "s1_vhvv_contrast_z"),
    ("S2-Seepage", "s2_ndmi_z"),
    ("S2-Seepage", "s2_ndmi_contrast_z"),
    ("S2-Seepage", "s2_ndvi_contrast_z"),
    ("S2-Seepage", "s2_bsi_contrast_z"),
    ("S2-Seepage", "s2_water_z"),
    ("Landsat-LST", "lst_cold_z"),
]

MODEL_SPECS = {
    "InSAR_only": ["M2_norm_diff_comb", "M4_norm_diff_comb_ev"],
    "Hydrology_only": ["hydro_z_max", "rain_7d_pct", "soil_deep_pct", "glofas_q7d_pct"],
    "S1_RTC_only": ["s1_water_z", "s1_vv_z", "s1_vhvv_contrast_z"],
    "S2_Seepage_only": ["s2_ndmi_contrast_z", "s2_ndvi_contrast_z", "s2_bsi_contrast_z"],
    "Multiphysics_Unsup": ["M2_norm_diff_comb", "M4_norm_diff_comb_ev", "hydro_z_max", "s1_water_z", "s1_vv_z", "s2_ndmi_contrast_z"],
    "Multiphysics_LOGOCV_LogReg": [
        "M2_norm_diff_comb", "M4_norm_diff_comb_ev",
        "hydro_z_max", "rain_7d_pct", "soil_deep_pct", "glofas_q7d_pct",
        "s1_water_z", "s1_vv_z", "s1_vhvv_contrast_z",
        "s2_ndmi_contrast_z", "s2_ndvi_contrast_z", "s2_bsi_contrast_z",
    ],
}


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    m = np.isfinite(s) & np.isfinite(y)
    y = y[m].astype(int)
    s = s[m].astype(float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(s)
    sum_pos = float(ranks[y == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    m = np.isfinite(s) & np.isfinite(y)
    y = y[m].astype(int)
    s = s[m].astype(float)
    n_pos = int(y.sum())
    if n_pos == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(prec[ys == 1].sum() / n_pos)


def recall_at_fpr(y: np.ndarray, s: np.ndarray, target_fpr: float) -> float:
    m = np.isfinite(s) & np.isfinite(y)
    y = y[m].astype(int)
    s = s[m].astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # Strict threshold: at most floor(target_fpr * n_neg) negatives strictly >= thr
    k = int(math.floor(target_fpr * len(neg)))
    neg_sorted = np.sort(neg)[::-1]
    if k <= 0:
        thr = neg_sorted[0]
        return float(np.mean(pos > thr))
    thr = neg_sorted[min(k - 1, len(neg_sorted) - 1)]
    # Check tie safety: if FPR at >= thr exceeds target_fpr, switch to > thr
    if np.mean(neg >= thr) <= target_fpr + 1e-12:
        return float(np.mean(pos >= thr))
    return float(np.mean(pos > thr))


def stratified_bootstrap_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    m = np.isfinite(s) & np.isfinite(y)
    y = y[m].astype(int)
    s = s[m].astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        bp = rng.choice(pos, size=len(pos), replace=True)
        bn = rng.choice(neg, size=len(neg), replace=True)
        by = np.concatenate([np.ones(len(bp), dtype=int), np.zeros(len(bn), dtype=int)])
        bs = np.concatenate([bp, bn])
        aucs[i] = roc_auc(by, bs)
    lo, hi = np.nanpercentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, lam: float = 2.0) -> tuple[np.ndarray, float]:
    n, d = X.shape
    w0 = np.zeros(d + 1, dtype=float)
    # Class-balanced weights for 1:3 imbalance
    n_pos = max(1.0, float(y.sum()))
    n_neg = max(1.0, float(n - y.sum()))
    sw = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

    def obj(params):
        w = params[:-1]
        b = params[-1]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -np.mean(sw * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)))
        reg = 0.5 * lam * np.sum(w * w) / n
        diff = sw * (p - y) / n
        gw = X.T @ diff + (lam / n) * w
        gb = float(np.sum(diff))
        return float(loss + reg), np.concatenate([gw, [gb]])

    res = minimize(obj, w0, jac=True, method="L-BFGS-B")
    return res.x[:-1], float(res.x[-1])


def logocv_predict(df: pd.DataFrame, cols: list[str], mode: str = "logreg", lam: float = 3.0) -> np.ndarray:
    y = df["case"].to_numpy(dtype=int)
    groups = df["matched_group_id"].to_numpy()
    X_raw = df[cols].to_numpy(dtype=float)
    preds = np.full(len(df), np.nan, dtype=float)

    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        X_tr = X_raw[tr].copy()
        X_te = X_raw[te].copy()
        y_tr = y[tr]

        # Strictly in-fold median imputation & z-scaling
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        mu = np.nanmean(np.where(np.isfinite(X_tr), X_tr, med), axis=0)
        sd = np.nanstd(np.where(np.isfinite(X_tr), X_tr, med), axis=0, ddof=1)
        sd = np.where(sd > 1e-6, sd, 1.0)

        X_tr_s = (np.where(np.isfinite(X_tr), X_tr, med) - mu) / sd
        X_te_s = (np.where(np.isfinite(X_te), X_te, med) - mu) / sd

        if mode == "unsup":
            # Equal-weight mean of available standardized features (zero fitted weights)
            Z_te = (X_te - mu) / sd
            Z_te = np.clip(Z_te, -5.0, 5.0)
            with np.errstate(all="ignore"):
                preds[te] = np.nanmean(Z_te, axis=1)
        else:
            w, b = fit_l2_logreg(X_tr_s, y_tr, lam=lam)
            preds[te] = X_te_s @ w + b
    return preds


def eval_block(y: np.ndarray, s: np.ndarray, label_meta: dict) -> dict:
    m = np.isfinite(s) & np.isfinite(y)
    auc = roc_auc(y, s)
    lo, hi = stratified_bootstrap_auc_ci(y, s, n_boot=2000, seed=42)
    ap = average_precision(y, s)
    r10 = recall_at_fpr(y, s, 0.10)
    r05 = recall_at_fpr(y, s, 0.05)
    rec = dict(label_meta)
    rec.update({
        "n_valid": int(m.sum()),
        "n_pos": int(y[m].sum()),
        "n_neg": int((1 - y[m]).sum()),
        "auc": round(auc, 4) if np.isfinite(auc) else np.nan,
        "auc_ci_lo": round(lo, 4) if np.isfinite(lo) else np.nan,
        "auc_ci_hi": round(hi, 4) if np.isfinite(hi) else np.nan,
        "ap": round(ap, 4) if np.isfinite(ap) else np.nan,
        "recall_fpr10": round(r10, 4) if np.isfinite(r10) else np.nan,
        "recall_fpr05": round(r05, 4) if np.isfinite(r05) else np.nan,
    })
    return rec


def build_master() -> pd.DataFrame:
    with open(OUT / "pilot_cohort.json") as f:
        sites = json.load(f)["sites"]
    meta_rows = []
    for s in sites:
        ins = s.get("insar", {})
        meta_rows.append({
            "site": s["site"],
            "cohort": s["cohort"],
            "nid": s["nid"],
            "case": s["case"],
            "stratum": s["stratum"],
            "matched_group_id": s["matched_group_id"],
            "incident_date": s["incident_date"],
            "incident_mech_1": s["incident_mech_1"],
            "state": s["state"],
            "country": s["country"],
            "epsg": s["epsg"],
            "crest_length_m": s["crest_length_m"],
            "lon": s["lon"],
            "lat": s["lat"],
            "M0_raw": ins.get("M0_raw"),
            "M2_norm_diff_comb": ins.get("M2_norm_diff_comb"),
            "M4_norm_diff_comb_ev": ins.get("M4_norm_diff_comb_ev"),
            "min_epochs": ins.get("min_epochs"),
        })
    meta_df = pd.DataFrame(meta_rows)
    hydro_df = pd.read_csv(OUT / "features_hydro.csv")
    eo_df = pd.read_csv(OUT / "features_eo.csv")

    if "mask_policy" not in eo_df or not eo_df["mask_policy"].eq("geometry_only_v1").all():
        raise ValueError("Regenerate features_eo.csv with the geometry-only mask")
    keys = ["site", "lead_days", "cutoff_date"]
    merged = hydro_df.merge(eo_df, on=keys, how="outer", validate="one_to_one", indicator=True)
    expected = {
        (s.site, lead, (pd.Timestamp(s.incident_date) - pd.Timedelta(days=lead)).date().isoformat())
        for s in meta_df.itertuples() for lead in (1, 7, 30)
    }
    if (not merged["_merge"].eq("both").all() or len(merged) != len(expected)
            or set(merged[keys].itertuples(index=False, name=None)) != expected):
        raise ValueError("Incomplete or inconsistent pilot features and cutoffs")
    merged = merged.drop(columns="_merge")
    master = meta_df.merge(merged, on="site", how="left")
    master.to_csv(OUT / "pilot_master_features.csv", index=False)
    return master


def mech_bucket(m: str) -> str:
    s = str(m).lower()
    if any(k in s for k in ("piping", "seep", "internal erosion")):
        return "piping/seepage"
    if any(k in s for k in ("overtop", "high", "spillway", "flood")):
        return "overtopping/high_water"
    return "abutment/debris"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    master = build_master()
    us = master[master["cohort"] == "us_44"].copy()
    gl = master[master["cohort"] == "global_5"].copy()

    # Subcohorts of US 44
    geo_gids = set(us[us["stratum"] == "geotech"]["matched_group_id"])
    hyd_gids = set(us[us["stratum"] == "hydro_overtop"]["matched_group_id"])
    subcohorts = {
        "all_11_vs_33": us,
        "geotech_7_vs_21": us[us["matched_group_id"].isin(geo_gids)].copy(),
        "hydro_4_vs_12": us[us["matched_group_id"].isin(hyd_gids)].copy(),
    }

    metrics = []
    # Single-feature metrics
    for lead in (1, 7, 30):
        for sc_name, sc_df in subcohorts.items():
            sub = sc_df[sc_df["lead_days"] == lead].copy()
            y = sub["case"].to_numpy(dtype=int)
            for ch, feat in SINGLE_FEATURES:
                if feat not in sub.columns:
                    continue
                s = sub[feat].to_numpy(dtype=float)
                metrics.append(eval_block(y, s, {
                    "kind": "single_feature",
                    "lead_days": lead,
                    "subcohort": sc_name,
                    "channel": ch,
                    "model_or_feature": feat,
                }))

    # LOGO-CV model ablation
    oof_store = {}
    for lead in (1, 7, 30):
        for sc_name, sc_df in subcohorts.items():
            sub = sc_df[sc_df["lead_days"] == lead].copy().reset_index(drop=True)
            y = sub["case"].to_numpy(dtype=int)
            for mname, cols in MODEL_SPECS.items():
                avail = [c for c in cols if c in sub.columns]
                if not avail:
                    continue
                mode = "unsup" if mname == "Multiphysics_Unsup" else "logreg"
                lam = 3.0 if "Multiphysics" in mname else 1.5
                s = logocv_predict(sub, avail, mode=mode, lam=lam)
                oof_store[(lead, sc_name, mname)] = (sub["site"].tolist(), s)
                metrics.append(eval_block(y, s, {
                    "kind": "logo_cv_model",
                    "lead_days": lead,
                    "subcohort": sc_name,
                    "channel": "LOGO-CV" if mode == "logreg" else "Unsup",
                    "model_or_feature": mname,
                }))

    mdf = pd.DataFrame(metrics)
    mdf.to_csv(OUT / "pilot_ablation_metrics.csv", index=False)

    # Mechanism-stratified breakdown at lead=1 and lead=7 on US 44
    mech_rows = []
    ctrl_us = us[us["case"] == 0]
    for lead in (1, 7, 30):
        c_sub = ctrl_us[ctrl_us["lead_days"] == lead]
        f_sub = us[(us["case"] == 1) & (us["lead_days"] == lead)].copy()
        f_sub["mech_bucket"] = f_sub["incident_mech_1"].map(mech_bucket)
        for mb, g in f_sub.groupby("mech_bucket"):
            row = {"lead_days": lead, "mech_bucket": mb, "n_fail": len(g)}
            for feat in ["M2_norm_diff_comb", "M4_norm_diff_comb_ev", "hydro_z_max", "rain_7d_pct", "soil_deep_pct", "glofas_q7d_pct", "s1_water_z", "s1_vv_z", "s1_vhvv_contrast_z", "s2_ndmi_contrast_z", "s2_ndvi_contrast_z", "s2_bsi_contrast_z"]:
                if feat in g.columns:
                    gv = g[feat].to_numpy(dtype=float)
                    cv = c_sub[feat].to_numpy(dtype=float)
                    cv_f = cv[np.isfinite(cv)]
                    if len(cv_f) >= 5 and np.isfinite(gv).any():
                        row[f"{feat}_med"] = round(float(np.nanmedian(gv)), 3)
                        row[f"{feat}_pct_vs_ctrl"] = round(float(100.0 * np.mean(cv_f <= np.nanmedian(gv))), 1)
            mech_rows.append(row)
    pd.DataFrame(mech_rows).to_csv(OUT / "pilot_mechanism_breakdown.csv", index=False)

    # Global 5 scores & percentile rank vs 33 US controls
    g_rows = []
    key_feats = [
        "M2_norm_diff_comb", "M4_norm_diff_comb_ev",
        "rain_7d_mm", "rain_7d_pct", "rain_30d_mm", "rain_30d_pct",
        "soil_deep_pct", "glofas_q7d_pct", "glofas_q_ratio", "hydro_z_max",
        "s1_water_z", "s1_water_surge", "s1_vv_z", "s1_vhvv_contrast_z",
        "s2_ndmi_z", "s2_ndmi_contrast_z", "s2_ndvi_contrast_z", "s2_bsi_contrast_z",
        "lst_cold_z",
    ]
    for lead in (1, 7, 30):
        c_sub = ctrl_us[ctrl_us["lead_days"] == lead]
        g_sub = gl[gl["lead_days"] == lead]
        for _, r in g_sub.iterrows():
            rec = {
                "site": r["site"],
                "lead_days": lead,
                "incident_date": r["incident_date"],
                "incident_mech_1": r["incident_mech_1"],
            }
            for fk in key_feats:
                v = r.get(fk, np.nan)
                rec[fk] = round(float(v), 4) if (v is not None and pd.notna(v) and np.isfinite(v)) else np.nan
                if fk in c_sub.columns and pd.notna(v) and np.isfinite(v):
                    cv = c_sub[fk].to_numpy(dtype=float)
                    cv = cv[np.isfinite(cv)]
                    if len(cv) >= 5:
                        rec[f"{fk}_ctrl_pct"] = round(100.0 * float(np.mean(cv <= float(v))), 1)
            g_rows.append(rec)
    gdf = pd.DataFrame(g_rows)
    gdf.to_csv(OUT / "pilot_global_5_scores.csv", index=False)

    # ---- Figure 1: Ablation AUC + 95% CI & Recall@FPR=10% ----
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=200)
    models_plot = [
        ("InSAR_only", "InSAR\n(M2+M4)", "#4C566A"),
        ("Hydrology_only", "Hydro\n(ERA5+GloFAS)", "#2E86AB"),
        ("S1_RTC_only", "S1-RTC\n(W/VV/VH)", "#00A896"),
        ("S2_Seepage_only", "S2\n(NDMI/NDVI/BSI)", "#E09F3E"),
        ("Multiphysics_Unsup", "Fusion\n(Unsup)", "#9B2226"),
        ("Multiphysics_LOGOCV_LogReg", "Fusion\n(LOGO LR)", "#6A4C93"),
    ]
    lead_colors = {1: "#1D3557", 7: "#457B9D", 30: "#A8DADC"}
    x = np.arange(len(models_plot))
    w = 0.26

    for col_i, (sc_name, sc_title) in enumerate([("all_11_vs_33", "US All 11 Failures vs 33 Controls"), ("geotech_7_vs_21", "US Geotech 7 vs 21 Matched Controls")]):
        ax_auc = axes[0, col_i]
        ax_rec = axes[1, col_i]
        for li, lead in enumerate((1, 7, 30)):
            aucs, lo_e, hi_e, recs = [], [], [], []
            for mkey, _, _ in models_plot:
                row = mdf[(mdf["kind"] == "logo_cv_model") & (mdf["lead_days"] == lead) & (mdf["subcohort"] == sc_name) & (mdf["model_or_feature"] == mkey)]
                if row.empty:
                    aucs.append(np.nan); lo_e.append(0); hi_e.append(0); recs.append(np.nan)
                else:
                    r = row.iloc[0]
                    aucs.append(r["auc"])
                    lo_e.append(max(0.0, r["auc"] - r["auc_ci_lo"]) if np.isfinite(r["auc_ci_lo"]) else 0.0)
                    hi_e.append(max(0.0, r["auc_ci_hi"] - r["auc"]) if np.isfinite(r["auc_ci_hi"]) else 0.0)
                    recs.append(r["recall_fpr10"])
            offs = x + (li - 1) * w
            ax_auc.bar(offs, aucs, width=w, color=lead_colors[lead], edgecolor="white", linewidth=0.5, label=f"lead = {lead}d", zorder=3)
            ax_auc.errorbar(offs, aucs, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2, zorder=4)
            ax_rec.bar(offs, recs, width=w, color=lead_colors[lead], edgecolor="white", linewidth=0.5, label=f"lead = {lead}d", zorder=3)

        ax_auc.axhline(0.50, color="#C1121F", linestyle="--", linewidth=1.0, zorder=2, label="Random (0.50)")
        ax_auc.axhline(0.55, color="#888888", linestyle=":", linewidth=0.9, zorder=2)
        ax_auc.set_ylim(0.0, 1.08)
        ax_auc.set_xticks(x)
        ax_auc.set_xticklabels([m[1] for m in models_plot], fontsize=7.6)
        ax_auc.set_ylabel("Out-of-Fold ROC-AUC (95% CI)", fontsize=9.5)
        ax_auc.set_title(sc_title, fontsize=11, fontweight="bold")
        ax_auc.grid(axis="y", alpha=0.25, zorder=0)
        if col_i == 0:
            ax_auc.legend(fontsize=8, loc="upper left", ncol=2)

        ax_rec.set_ylim(0.0, 1.05)
        ax_rec.set_xticks(x)
        ax_rec.set_xticklabels([m[1] for m in models_plot], fontsize=7.6)
        ax_rec.set_ylabel("Recall @ FPR ≤ 10%", fontsize=9.5)
        ax_rec.grid(axis="y", alpha=0.25, zorder=0)

    fig.suptitle("Stage 12 Multiphysics Pilot / Retrospective LOGO-CV Ablation (US 44 Matched Dams)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIG_DIR / "pilot_ablation_auc.png", dpi=200)
    plt.close(fig)

    # ---- Figure 2: Heatmap of all 16 real failures (11 US + 5 global) at lead = 1d ----
    lead_hm = 1
    hm_cols = [
        ("rain_7d_z", "Hydro\nRain 7d\n(z)"),
        ("soil_deep_z", "Hydro\nSoil 28-100\n(z)"),
        ("glofas_q7d_z", "Hydro\nGloFAS Q7d\n(z)"),
        ("hydro_z_max", "Hydro\nz_max\n"),
        ("s1_water_z", "S1-RTC\nWater\n(z)"),
        ("s1_vv_z", "S1-RTC\nVV\n(z)"),
        ("s1_vhvv_contrast_z", "S1-RTC\nVH/VV ctr\n(z)"),
        ("s2_ndmi_contrast_z", "S2\nNDMI ctr\n(z)"),
        ("s2_ndvi_contrast_z", "S2\nNDVI ctr\n(z)"),
        ("s2_bsi_contrast_z", "S2\nBSI ctr\n(z)"),
        ("lst_cold_z", "Landsat\nLST cold\n(z)"),
        ("M2_norm_diff_comb", "InSAR\nM2\n"),
        ("M4_norm_diff_comb_ev", "InSAR\nM4\n"),
    ]
    fails_16 = master[(master["case"] == 1) & (master["lead_days"] == lead_hm)].copy()
    fails_16["is_global"] = fails_16["cohort"] == "global_5"
    fails_16 = fails_16.sort_values(["is_global", "stratum", "incident_date"], ascending=[False, True, True]).reset_index(drop=True)

    # Compute percentile rank vs 33 US controls for color comparability (0..100), annotate raw value
    c33 = ctrl_us[ctrl_us["lead_days"] == lead_hm]
    mat_pct = np.full((len(fails_16), len(hm_cols)), np.nan)
    mat_txt = [["" for _ in hm_cols] for _ in range(len(fails_16))]
    for i, r in fails_16.iterrows():
        for j, (col, _) in enumerate(hm_cols):
            val = r.get(col, np.nan)
            if pd.notna(val) and np.isfinite(val):
                mat_txt[i][j] = f"{float(val):.1f}"
                if col in c33.columns:
                    cv = c33[col].to_numpy(dtype=float)
                    cv = cv[np.isfinite(cv)]
                    if len(cv) >= 3:
                        mat_pct[i, j] = 100.0 * float(np.mean(cv <= float(val)))

    fig, ax = plt.subplots(figsize=(14.5, 8.6), dpi=200)
    cmap = plt.cm.RdYlBu_r.copy()
    cmap.set_bad(color="#E5E7EB")
    im = ax.imshow(mat_pct, aspect="auto", cmap=cmap, vmin=0, vmax=100)

    ylabels = []
    for _, r in fails_16.iterrows():
        tag = "GLOBAL" if r["cohort"] == "global_5" else r["stratum"].upper()[:4]
        mech = str(r["incident_mech_1"])[:26]
        ylabels.append(f"[{tag}] {r['site']}  ({r['incident_date']}) — {mech}")

    ax.set_yticks(np.arange(len(fails_16)))
    ax.set_yticklabels(ylabels, fontsize=8.3)
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels([lbl for _, lbl in hm_cols], fontsize=7.6, fontweight="bold")
    ax.axhline(4.5, color="#111111", linewidth=2.0)

    for i in range(len(fails_16)):
        for j in range(len(hm_cols)):
            txt = mat_txt[i][j]
            if not txt:
                ax.text(j, i, "—", ha="center", va="center", fontsize=7.5, color="#6B7280")
            else:
                pv = mat_pct[i, j]
                tc = "white" if (np.isfinite(pv) and (pv >= 82 or pv <= 18)) else "#111111"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.3, color=tc, fontweight="bold" if (np.isfinite(pv) and pv >= 90) else "normal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Percentile rank vs 33 US matched controls (color); cell text = raw value", fontsize=9)
    ax.set_title("Stage 12 Pilot — All 16 Real Dam Failures (5 Global + 11 US) × Physical Channels (lead = 1d, retrospective)", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pilot_heatmap_16_failures.png", dpi=200)
    plt.close(fig)

    # ---- Summary JSON ----
    best_single = (
        mdf[(mdf["kind"] == "single_feature") & (mdf["subcohort"] == "all_11_vs_33")]
        .sort_values(["lead_days", "auc"], ascending=[True, False])
        .groupby("lead_days")
        .head(5)
        .to_dict(orient="records")
    )
    logo_summary = (
        mdf[(mdf["kind"] == "logo_cv_model") & (mdf["subcohort"].isin(["all_11_vs_33", "geotech_7_vs_21"]))]
        .to_dict(orient="records")
    )
    # Check stop trigger: do any NEW channels achieve AUC >= 0.55 at lead=1 and lead=7?
    new_ch = ["Hydro", "S1-RTC", "S2-Seepage", "Landsat-LST"]
    lead1_ok = mdf[(mdf["kind"] == "single_feature") & (mdf["subcohort"] == "all_11_vs_33") & (mdf["channel"].isin(new_ch)) & (mdf["lead_days"] == 1) & (mdf["auc"] >= 0.55)]
    lead7_ok = mdf[(mdf["kind"] == "single_feature") & (mdf["subcohort"] == "all_11_vs_33") & (mdf["channel"].isin(new_ch)) & (mdf["lead_days"] == 7) & (mdf["auc"] >= 0.55)]

    summary = {
        "n_total_sites": int(master["site"].nunique()),
        "n_us_44": int(us["site"].nunique()),
        "n_global_5": int(gl["site"].nunique()),
        "stop_trigger_no_new_channel_ge_055": bool(lead1_ok.empty and lead7_ok.empty),
        "n_new_features_auc_ge_055_lead1": int(len(lead1_ok)),
        "n_new_features_auc_ge_055_lead7": int(len(lead7_ok)),
        "top_single_features_all11": best_single,
        "logo_cv_models": logo_summary,
    }
    with open(OUT / "pilot_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== LOGO-CV SUMMARY (all_11_vs_33) ===")
    print(mdf[(mdf["kind"] == "logo_cv_model") & (mdf["subcohort"] == "all_11_vs_33")][["lead_days", "model_or_feature", "auc", "auc_ci_lo", "auc_ci_hi", "ap", "recall_fpr10", "recall_fpr05"]].to_string(index=False))
    print("\n=== LOGO-CV SUMMARY (geotech_7_vs_21) ===")
    print(mdf[(mdf["kind"] == "logo_cv_model") & (mdf["subcohort"] == "geotech_7_vs_21")][["lead_days", "model_or_feature", "auc", "auc_ci_lo", "auc_ci_hi", "ap", "recall_fpr10", "recall_fpr05"]].to_string(index=False))
    print("\n=== TOP SINGLE FEATURES (all_11_vs_33, lead=1 & 7) ===")
    print(mdf[(mdf["kind"] == "single_feature") & (mdf["subcohort"] == "all_11_vs_33") & (mdf["lead_days"].isin([1, 7]))].sort_values(["lead_days", "auc"], ascending=[True, False]).groupby("lead_days").head(8)[["lead_days", "channel", "model_or_feature", "n_valid", "auc", "auc_ci_lo", "auc_ci_hi", "recall_fpr10"]].to_string(index=False))


if __name__ == "__main__":
    main()
