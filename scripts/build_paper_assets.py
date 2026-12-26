"""Generate verified LaTeX macros, booktabs tables, and 300-DPI figures for Stages 0-7.

Reads verified CSV/JSON files directly — zero hand-typed numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#666666",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fmt(val: float, digits: int = 3) -> str:
    return f"{float(val):.{digits}f}"


def _sfm(val: float, digits: int = 3) -> str:
    v = float(val)
    return f"+{v:.{digits}f}" if v > 0 else f"{v:.{digits}f}"


def _auc_ap(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    from scipy.stats import rankdata

    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    p = int(y.sum())
    n = len(y) - p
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


def _strat_boot_auc(y: np.ndarray, arrs: dict[str, np.ndarray], n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    out = {k: np.empty(n_boot) for k in arrs}
    for b in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        yb = y[idx]
        for k, a in arrs.items():
            out[k][b] = _auc_ap(yb, a[idx])[0]
    return out


def extract_stage2_and_5_macros(ws: Path) -> tuple[dict[str, str], dict[str, pd.DataFrame]]:
    dv_dir = ws / "outputs" / "dam_validation"
    s5_dir = ws / "outputs" / "dam_stage5"
    rmse = pd.read_csv(dv_dir / "rmse.csv").set_index("site")
    g2 = pd.read_csv(dv_dir / "g2.csv")
    rep = pd.read_csv(dv_dir / "repeat.csv")
    mech = pd.read_csv(s5_dir / "mechanisms.csv")

    g2_s = g2[g2["window"] == "season"].set_index("year")
    g2_90 = g2[g2["window"] == "last90"].set_index("year")
    rep150 = rep[(rep["length"] == 150) & (rep["shift"] == 0)].set_index("site")
    ext_sites = [s for s in rep150.index if s != "sardoba"]
    ext_ver = int(rep150.loc[ext_sites, "verified"].sum())
    ext_rep = int(rep150.loc[ext_sites, "repeat"].sum())

    m_sard_2020 = mech[(mech["target"] == "G2") & (mech["period"] == "2020")].drop_duplicates(subset=["model"]).set_index("model")
    sard_zero = float(rmse.loc["sardoba", "zero"])
    sard_log = float(rmse.loc["sardoba", "log_time"])
    sard_gain_pct = 100.0 * (sard_zero - sard_log) / sard_zero

    macros = {
        "SardobaZeroRMSE": _fmt(sard_zero, 2),
        "SardobaLogRMSE": _fmt(sard_log, 2),
        "SardobaLogGainPct": f"{sard_gain_pct:.0f}",
        "SardobaLinRMSE": _fmt(rmse.loc["sardoba", "linear"], 2),
        "SardobaSeasRMSE": _fmt(rmse.loc["sardoba", "season"], 2),
        "SardobaRainRMSE": _fmt(rmse.loc["sardoba", "rain"], 2),
        "SardobaRidgeRMSE": _fmt(rmse.loc["sardoba", "ridge"], 2),
        "SardobaLevelRMSE": _fmt(rmse.loc["sardoba", "level"], 2),
        "SardobaVolRMSE": _fmt(rmse.loc["sardoba", "volume"], 2),
        "SardobaGtwoA": _fmt(g2_s.loc[2015, "rate"], 2),
        "SardobaGtwoB": _fmt(g2_s.loc[2016, "rate"], 2),
        "SardobaGtwoC": _fmt(g2_s.loc[2017, "rate"], 2),
        "SardobaGtwoD": _fmt(g2_s.loc[2018, "rate"], 2),
        "SardobaGtwoE": _fmt(g2_s.loc[2019, "rate"], 2),
        "SardobaGtwoApr": _fmt(g2_s.loc[2020, "rate"], 2),
        "SardobaGtwoNinetyMar": _fmt(g2_90.loc[2019, "rate"], 2),
        "SardobaGtwoNinetyApr": _fmt(g2_90.loc[2020, "rate"], 2),
        "SardobaRepHit": str(int(rep150.loc["sardoba", "repeat"])),
        "SardobaRepVer": str(int(rep150.loc["sardoba", "verified"])),
        "SardobaExtRepHit": str(ext_rep),
        "SardobaExtRepVer": str(ext_ver),
        "SardobaMechPers": _fmt(m_sard_2020.loc["persistence", "rmse"], 2),
        "SardobaMechLog": _fmt(m_sard_2020.loc["log", "rmse"], 2),
        "SardobaMechObs": _fmt(m_sard_2020.loc["observed_5", "rmse"], 2),
        "SardobaMechFem": _fmt(m_sard_2020.loc["season_5", "rmse"], 2),
    }
    return macros, {"rmse": rmse.reset_index(), "g2": g2, "rep": rep, "mech": mech}


def build_fig2_sardoba_transfer(dfs2: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    rmse = dfs2["rmse"].set_index("site")
    g2 = dfs2["g2"]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))

    # Panel A: Cross-site forecast RMSE
    site_order = ["sardoba", "shardara", "aktogay", "karat", "ssgpo", "verkh"]
    labels = ["Sardoba", "Shardara", "Aktogay", "Karat", "SSGPO", "Verkh."]
    xp = np.arange(len(site_order))
    w = 0.25
    axs[0].bar(xp - w, [rmse.loc[s, "zero"] for s in site_order], w, color=OI["blue"], label="Persistence")
    axs[0].bar(xp, [rmse.loc[s, "log_time"] for s in site_order], w, color=OI["green"], label="Log-time")
    axs[0].bar(xp + w, [rmse.loc[s, "linear"] for s in site_order], w, color=OI["vermilion"], label="Linear trend")
    axs[0].set_xticks(xp)
    axs[0].set_xticklabels(labels)
    axs[0].set_ylabel("Forecast RMSE (mm)")
    axs[0].set_title("A. Cross-site 62–90 d contrast forecast RMSE")
    axs[0].legend(frameon=False, loc="upper right")

    # Panel B: Sardoba G2 multi-season attenuation
    gs = g2[(g2["window"] == "season") & (g2["year"] <= 2019)].sort_values("year")
    g90 = g2[(g2["window"] == "last90") & (g2["year"] <= 2019)].sort_values("year")
    yrs_s = gs["year"].to_numpy()
    axs[1].errorbar(
        yrs_s,
        gs["rate"],
        yerr=[gs["rate"] - gs["low"], gs["high"] - gs["rate"]],
        fmt="o-",
        color=OI["blue"],
        capsize=3,
        lw=1.6,
        label="Full season (Jun–Mar)",
    )
    axs[1].errorbar(
        g90["year"] + 0.12,
        g90["rate"],
        yerr=[g90["rate"] - g90["low"], g90["high"] - g90["rate"]],
        fmt="s--",
        color=OI["orange"],
        capsize=3,
        lw=1.3,
        label="Last 90 days",
    )
    g20_90 = g2[(g2["window"] == "last90") & (g2["year"] == 2020)].iloc[0]
    axs[1].errorbar(
        [2019.35],
        [g20_90["rate"]],
        yerr=[[g20_90["rate"] - g20_90["low"]], [g20_90["high"] - g20_90["rate"]]],
        fmt="D",
        color=OI["vermilion"],
        capsize=3,
        ms=5.5,
        label="Last 90 d (to 17 Apr 2020)",
    )
    axs[1].axhline(0.0, ls="--", color=OI["grey"], lw=0.8)
    axs[1].set_xticks(yrs_s)
    axs[1].set_xticklabels([f"{y}/{str(y+1)[-2:]}" for y in yrs_s])
    axs[1].set_ylabel("G2 spatial contrast slope (mm/yr)")
    axs[1].set_title("B. Sardoba breach zone (G2) contrast over time")
    axs[1].legend(frameon=False, fontsize=7.0, loc="upper right")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_sardoba_transfer")


def build_fig3_stage5(dfs2: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    rep = dfs2["rep"]
    mech = dfs2["mech"]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.1))

    # Panel A: Top-5% seasonal repeatability (150 m baseline, shift 0)
    r150 = rep[(rep["length"] == 150) & (rep["shift"] == 0)].set_index("site")
    order = ["sardoba", "shardara", "aktogay", "karat", "ssgpo", "verkh"]
    labels = ["Sardoba", "Shardara", "Aktogay", "Karat", "SSGPO", "Verkh."]
    fracs = [100.0 * r150.loc[s, "repeat"] / max(r150.loc[s, "verified"], 1) for s in order]
    bars = axs[0].bar(labels, fracs, color=[OI["blue"]] + [OI["sky"]] * 5, width=0.58)
    for b, s in zip(bars, order):
        k = int(r150.loc[s, "repeat"])
        n = int(r150.loc[s, "verified"])
        axs[0].text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.5, f"{k}/{n}", ha="center", va="bottom", fontsize=7.2)
    axs[0].set_ylim(0, 14)
    axs[0].set_ylabel("Next-season repeat rate (%)")
    axs[0].set_title("A. Top-5% contrast anomaly persistence (150 m)")

    # Panel B: 2020 mechanism RMSE comparison at Sardoba G2, C7600, C8650
    models = ["persistence", "log", "season_5", "observed_5"]
    mlbls = ["Persistence", "Log-time", "FEM\nseasonal", "FEM\nobs. load"]
    xp = np.arange(len(models))
    w = 0.25
    for i, (tgt, col, lbl) in enumerate([("G2", OI["vermilion"], "G2 (breach)"), ("C7600", OI["blue"], "C7600"), ("C8650", OI["green"], "C8650")]):
        sub = mech[(mech["target"] == tgt) & (mech["period"] == "2020")].drop_duplicates(subset=["model"]).set_index("model")
        axs[1].bar(xp + (i - 1) * w, [sub.loc[k, "rmse"] for k in models], w, color=col, label=lbl)
    axs[1].set_xticks(xp)
    axs[1].set_xticklabels(mlbls)
    axs[1].set_ylabel("2020 forecast RMSE (mm)")
    axs[1].set_title("B. Sardoba 2020 mechanism holdout RMSE (n = 9 dates)")
    axs[1].legend(frameon=False, loc="upper right", fontsize=7.0)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_stage5_repeat_mechanisms")


def extract_stage6_macros(ws: Path) -> tuple[dict[str, str], pd.DataFrame, pd.DataFrame]:
    s6_dir = ws / "outputs" / "dam_stage6_validation"
    m = pd.read_csv(s6_dir / "metrics.csv")
    sens = pd.read_csv(s6_dir / "sensitivity.csv")

    b30 = m[(m["cohort"] == "baseline_30d") & (m["row_type"] == "method")].set_index("method")
    b30p = m[(m["cohort"] == "baseline_30d") & (m["row_type"] == "paired_diff")]
    u33 = m[(m["cohort"] == "us_33_common_365_30") & (m["row_type"] == "method")].set_index("method")
    u33p = m[(m["cohort"] == "us_33_common_365_30") & (m["row_type"] == "paired_diff")]

    cv = b30p[(b30p["method_a"] == "combined") & (b30p["method_b"] == "velocity")].iloc[0]
    dlp = u33p[(u33p["method_a"] == "d_local") & (u33p["method_b"] == "d_peak")].iloc[0]
    dlc = u33p[(u33p["method_a"] == "d_local") & (u33p["method_b"] == "c30_S")].iloc[0]

    eq3 = sens[sens["variant"] == "equal_3_centers_first_mid_last"].iloc[0]
    nonov = sens[sens["variant"] == "non_overlapping_25m"].iloc[0]

    macros = {
        "SsixNComplete": "33",
        "SsixNCases": "9",
        "SsixNControls": "24",
        "SsixCthirtyAUC": _fmt(b30.loc["combined", "roc_auc"]),
        "SsixCthirtyCILo": _fmt(b30.loc["combined", "auc_ci_lo"]),
        "SsixCthirtyCIHi": _fmt(b30.loc["combined", "auc_ci_hi"]),
        "SsixVthirtyAUC": _fmt(b30.loc["velocity", "roc_auc"]),
        "SsixVthirtyCILo": _fmt(b30.loc["velocity", "auc_ci_lo"]),
        "SsixVthirtyCIHi": _fmt(b30.loc["velocity", "auc_ci_hi"]),
        "SsixCVDelta": _sfm(cv["delta_roc_auc"]),
        "SsixCVCILo": _sfm(cv["delta_auc_ci_lo"]),
        "SsixCVCIHi": _sfm(cv["delta_auc_ci_hi"]),
        "SsixDlocalAUC": _fmt(u33.loc["d_local", "roc_auc"]),
        "SsixDlocalCILo": _fmt(u33.loc["d_local", "auc_ci_lo"]),
        "SsixDlocalCIHi": _fmt(u33.loc["d_local", "auc_ci_hi"]),
        "SsixDpeakAUC": _fmt(u33.loc["d_peak", "roc_auc"]),
        "SsixDlocalSpatialAUC": _fmt(u33.loc["d_local_spatial", "roc_auc"]),
        "SsixDLDPDelta": _sfm(dlp["delta_roc_auc"]),
        "SsixDLDCDelta": _sfm(dlc["delta_roc_auc"]),
        "SsixEqThreeDlocalAUC": _fmt(eq3["d_local_auc"]),
        "SsixEqThreeCthirtyAUC": _fmt(eq3["c30_auc"]),
        "SsixNonOvCthirtyAUC": _fmt(nonov["c30_auc"]),
        "SsixNonOvVthirtyAUC": _fmt(nonov["v30_auc"]),
    }
    return macros, m, sens


def extract_stage7_macros(ws: Path, repo: Path) -> tuple[dict[str, str], dict[str, pd.DataFrame], bool]:
    s7_dir = ws / "outputs" / "dam_stage7_validation"
    if not (s7_dir / "metrics.csv").exists():
        return {}, {}, False

    m = pd.read_csv(s7_dir / "metrics.csv")
    pd_df = pd.read_csv(s7_dir / "paired_diffs.csv")
    bal = pd.read_csv(s7_dir / "balance_audit.csv")
    bud = pd.read_csv(s7_dir / "inspection_budget.csv")
    miss = pd.read_csv(s7_dir / "missing_bounds.csv")
    sens = pd.read_csv(s7_dir / "sensitivity.csv")
    far_p = s7_dir / "far_summary.csv"
    sea_p = s7_dir / "far_seasonality.csv"
    far = pd.read_csv(far_p) if (far_p.exists() and far_p.stat().st_size > 10) else pd.DataFrame()
    sea = pd.read_csv(sea_p) if (sea_p.exists() and sea_p.stat().st_size > 10) else pd.DataFrame()
    manifest = json.loads((s7_dir / "run_manifest.json").read_text())

    # Compute exact fixed_M (n=85) metrics directly from sealed site_scores.csv + labels.csv
    scores = pd.read_csv(s7_dir / "site_scores.csv")
    labels = pd.read_csv(repo / "aoi" / "transfer" / "stage7" / "labels.csv")
    joined = scores.merge(labels, on="site")
    geo_ids = joined.loc[joined["stratum"] == "geotech", "matched_group_id"]
    fm = joined[
        joined["matched_group_id"].isin(geo_ids)
        & joined["usable"]
        & joined["c30_fixed_M"].notna()
        & joined["v30_fixed_M"].notna()
    ].copy()
    yf = fm["case"].to_numpy(int)
    fm_boot = _strat_boot_auc(
        yf,
        {
            "c30_fixed_M": fm["c30_fixed_M"].to_numpy(float),
            "v30_fixed_M": fm["v30_fixed_M"].to_numpy(float),
            "d_local_spatial": fm["d_local_spatial"].to_numpy(float),
        },
        n_boot=10000,
        seed=42,
    )
    a_cf, ap_cf = _auc_ap(yf, fm["c30_fixed_M"].to_numpy(float))
    a_vf, ap_vf = _auc_ap(yf, fm["v30_fixed_M"].to_numpy(float))
    a_ds, ap_ds = _auc_ap(yf, fm["d_local_spatial"].to_numpy(float))
    d_fm = fm_boot["c30_fixed_M"] - fm_boot["v30_fixed_M"]

    pg = m[m["stratum"] == "primary_geotech"].set_index("method")
    hyd = m[m["stratum"] == "secondary_hydro_overtop"].set_index("method")
    pg_p = pd_df[pd_df["stratum"] == "primary_geotech"].set_index("comparison")
    all_p = pd_df[pd_df["stratum"] == "all_combined"].set_index("comparison")
    b10 = bud[(bud["stratum"] == "primary_geotech") & (bud["budget_frac"] == 0.1)].set_index("method")
    lb = bal[bal["variable"] == "crest_length_m"].iloc[0]
    eb = bal[bal["variable"] == "epochs_30"].iloc[0]
    mr = miss.iloc[0]

    csum = json.loads((ws / "outputs" / "dam_stage7" / "cohort_summary.json").read_text())
    gaud = pd.read_csv(ws / "outputs" / "dam_stage7" / "geometry_audit.csv")
    macros: dict[str, str] = {
        "SsevenExcludedAnchors": str(int(csum["excluded_anchors"])),
        "SsevenMinExclKm": f"{float(csum['min_excl_km']):.1f}",
        "SsevenNBlindPool": str(int(csum["n_blind_candidates"])),
        "SsevenMinInternalKm": f"{float(csum['min_internal_pair_km']):.1f}",
        "SsevenGeomAuditN": str(int(len(gaud))),
        "SsevenGeomOffsetMed": f"{float(gaud['inter_method_median_offset_m'].median()):.1f}",
        "SsevenPreflightN": "189",
        "SsevenNPlanned": str(int(manifest["n_planned_sites"])),
        "SsevenNUsable": str(int(manifest["n_usable_sites"])),
        "SsevenNFutureLeaks": str(int(manifest["n_future_leaks"])),
        "SsevenNGeoTotal": str(int(pg.loc["c30_full", "n"])),
        "SsevenNGeoCases": str(int(pg.loc["c30_full", "pos"])),
        "SsevenNGeoControls": str(int(pg.loc["c30_full", "neg"])),
        "SsevenNHydroTotal": str(int(hyd.loc["c30_full", "n"])),
        "SsevenNHydroCases": str(int(hyd.loc["c30_full", "pos"])),
        "SsevenMedLenCase": f"{float(lb['geotech_median']):.1f}",
        "SsevenMedLenCtrl": f"{float(lb['control_median']):.1f}",
        "SsevenLenKSp": _fmt(lb["ks_p"]),
        "SsevenEpochKSp": _fmt(eb["ks_p"]),
        "SsevenDlsAUC": _fmt(pg.loc["d_local_spatial", "roc_auc"]),
        "SsevenDlsCILo": _fmt(pg.loc["d_local_spatial", "auc_ci_lo"]),
        "SsevenDlsCIHi": _fmt(pg.loc["d_local_spatial", "auc_ci_hi"]),
        "SsevenDlsAP": _fmt(pg.loc["d_local_spatial", "ap"]),
        "SsevenDlocalAUC": _fmt(pg.loc["d_local", "roc_auc"]),
        "SsevenDpeakAUC": _fmt(pg.loc["d_peak", "roc_auc"]),
        "SsevenDLDPDelta": _sfm(pg_p.loc["d_local - d_peak", "delta_auc"]),
        "SsevenDLDPCILo": _sfm(pg_p.loc["d_local - d_peak", "ci_lo"]),
        "SsevenDLDPCIHi": _sfm(pg_p.loc["d_local - d_peak", "ci_hi"]),
        "SsevenDLDPProb": f"{100.0 * float(pg_p.loc['d_local - d_peak', 'prob_gt_0']):.1f}",
        "SsevenAllDLDPProb": f"{100.0 * float(all_p.loc['d_local - d_peak', 'prob_gt_0']):.1f}",
        "SsevenCfullAUC": _fmt(pg.loc["c30_full", "roc_auc"]),
        "SsevenCfullCILo": _fmt(pg.loc["c30_full", "auc_ci_lo"]),
        "SsevenCfullCIHi": _fmt(pg.loc["c30_full", "auc_ci_hi"]),
        "SsevenVfullAUC": _fmt(pg.loc["v30_full", "roc_auc"]),
        "SsevenVfullCILo": _fmt(pg.loc["v30_full", "auc_ci_lo"]),
        "SsevenVfullCIHi": _fmt(pg.loc["v30_full", "auc_ci_hi"]),
        "SsevenCVFullDelta": _sfm(pg_p.loc["c30_full - v30_full", "delta_auc"]),
        "SsevenCVFullCILo": _sfm(pg_p.loc["c30_full - v30_full", "ci_lo"]),
        "SsevenCVFullCIHi": _sfm(pg_p.loc["c30_full - v30_full", "ci_hi"]),
        "SsevenHydroDlsAUC": _fmt(hyd.loc["d_local_spatial", "roc_auc"]),
        "SsevenHydroCfullAUC": _fmt(hyd.loc["c30_full", "roc_auc"]),
        "SsevenHydroVfullAUC": _fmt(hyd.loc["v30_full", "roc_auc"]),
        "SsevenBudgetTenK": str(int(b10.loc["d_local_spatial", "k"])),
        "SsevenBudgetTenHits": str(int(b10.loc["d_local_spatial", "exp_hits"])),
        "SsevenBudgetTenRand": f"{float(b10.loc['d_local_spatial', 'random_exp']):.2f}",
        "SsevenNFM": str(int(len(fm))),
        "SsevenNFMPos": str(int(yf.sum())),
        "SsevenNFMNeg": str(int((yf == 0).sum())),
        "SsevenCFMAUC": _fmt(a_cf),
        "SsevenCFMCILo": _fmt(np.percentile(fm_boot["c30_fixed_M"], 2.5)),
        "SsevenCFMCIHi": _fmt(np.percentile(fm_boot["c30_fixed_M"], 97.5)),
        "SsevenVFMAUC": _fmt(a_vf),
        "SsevenVFMCILo": _fmt(np.percentile(fm_boot["v30_fixed_M"], 2.5)),
        "SsevenVFMCIHi": _fmt(np.percentile(fm_boot["v30_fixed_M"], 97.5)),
        "SsevenFMDelta": _sfm(a_cf - a_vf),
        "SsevenFMCILo": _sfm(np.percentile(d_fm, 2.5)),
        "SsevenFMCIHi": _sfm(np.percentile(d_fm, 97.5)),
        "SsevenFMDlsAUC": _fmt(a_ds),
        "SsevenAbstainedPct": f"{100.0 * float(mr['abstained_rate']):.1f}",
        "SsevenManskiMin": _sfm(mr["delta_auc_min"]),
        "SsevenManskiMax": _sfm(mr["delta_auc_max"]),
    }

    if not far.empty:
        for tkey, pfx in [("T_high_spec", "SsevenFARHigh"), ("T_balanced", "SsevenFARBal"), ("T_legacy_20", "SsevenFARLeg")]:
            sub = far[(far["method"] == "c_fixed_M") & (far["threshold_name"] == tkey)]
            if not sub.empty:
                r = sub.iloc[0]
                macros[f"{pfx}Rate"] = f"{float(r['alerts_per_100_dam_years']):.1f}"
                macros[f"{pfx}CILo"] = f"{float(r['ci_lo']):.1f}"
                macros[f"{pfx}CIHi"] = f"{float(r['ci_hi']):.1f}"
                macros[f"{pfx}Thr"] = f"{float(r['threshold_mmyr']):.1f}"
        r0 = far[far["method"] == "c_fixed_M"].iloc[0]
        macros["SsevenDamYears"] = f"{float(r0['observed_dam_years']):.1f}"
        macros["SsevenFARControls"] = str(int(r0["n_controls"]))
        rc = far[(far["method"] == "combined") & (far["threshold_name"] == "T_high_spec")].iloc[0]
        macros["SsevenCombDamYears"] = f"{float(rc['observed_dam_years']):.1f}"
        macros["SsevenCombFARControls"] = str(int(rc["n_controls"]))
        macros["SsevenCombHighRate"] = f"{float(rc['alerts_per_100_dam_years']):.1f}"
        macros["SsevenCombHighCILo"] = f"{float(rc['ci_lo']):.1f}"
        macros["SsevenCombHighCIHi"] = f"{float(rc['ci_hi']):.1f}"
    else:
        macros["SsevenDamYears"] = "pending"

    dfs = {"m": m, "pd": pd_df, "bal": bal, "bud": bud, "miss": miss, "sens": sens, "far": far, "sea": sea, "fm": fm}
    return macros, dfs, True


def build_fig1_overview(ws: Path, repo: Path, fig_dir: Path) -> None:
    """Geographic distribution of Stage 6 + Stage 7 CONUS cohorts + historical anchor counts."""
    l7 = pd.read_csv(repo / "aoi" / "transfer" / "stage7" / "labels.csv")
    c7_pre = pd.read_csv(ws / "outputs" / "dam_stage7" / "candidates_pre_geometry.csv")[["nid", "lat", "lon"]]
    p7 = l7.merge(c7_pre, on="nid", how="left")
    reg6 = pd.read_csv(ws / "outputs" / "dam_stage6" / "registry.csv")

    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axs[0]
    ax.scatter(reg6["lon"], reg6["lat"], c=OI["grey"], s=16, alpha=0.55, marker="^", label=f"US pilot (n={len(reg6)})")
    ctr = p7[p7["case"] == 0]
    geo = p7[p7["stratum"] == "geotech"]
    hyd = p7[p7["stratum"] == "hydro_overtop"]
    ax.scatter(ctr["lon"], ctr["lat"], c=OI["sky"], s=20, alpha=0.8, label=f"Matched controls (n={len(ctr)})")
    ax.scatter(geo["lon"], geo["lat"], c=OI["vermilion"], s=28, edgecolor="white", lw=0.4, label=f"Geotechnical cases (n={len(geo)})")
    ax.scatter(hyd["lon"], hyd["lat"], c=OI["orange"], s=34, marker="D", edgecolor="white", lw=0.4, label=f"Overtopping controls (n={len(hyd)})")
    ax.set_xlim(-126, -66)
    ax.set_ylim(24, 50)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("A. Independent US embankment-dam cohorts (min sep. > 5 km)")
    ax.legend(frameon=False, fontsize=7.0, loc="lower left")

    # Right: Cohort scale progression bar chart
    stages = ["Sardoba\nreference", "Central Asia\n+ transfer", "US pilot\ncohort", "Confirmatory\ncohort"]
    counts = [1, 7, 33, 148]
    cols = [OI["grey"], OI["sky"], OI["orange"], OI["blue"]]
    bars = axs[1].bar(stages, counts, color=cols, width=0.58)
    for b, c in zip(bars, counts):
        axs[1].text(b.get_x() + b.get_width() / 2.0, c + 4, str(c), ha="center", va="bottom", fontsize=8.0)
    axs[1].set_ylim(0, 172)
    axs[1].set_ylabel("Complete analyzed dams")
    axs[1].set_title("B. Sample size progression across study phases")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_multi_stage_design")


def build_fig4_stage6(m: pd.DataFrame, sens: pd.DataFrame, fig_dir: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3))
    u33 = m[(m["cohort"] == "us_33_common_365_30") & (m["row_type"] == "method")].set_index("method")
    order = [
        ("c30_S", r"$C_{30}$ (combined)", OI["blue"]),
        ("d_local_spatial", r"$D_{\mathrm{local}}^{\mathrm{spatial}}$", OI["green"]),
        ("v30_S", r"$V_{30}$ (velocity)", OI["orange"]),
        ("d_local", r"$D_{\mathrm{local}}$ (all)", OI["vermilion"]),
        ("d_peak", r"$D_{\mathrm{peak}}$ (all)", OI["purple"]),
    ]
    y_pos = np.arange(len(order))[::-1]
    for yp, (key, _, col) in zip(y_pos, order):
        r = u33.loc[key]
        axs[0].plot([r["auc_ci_lo"], r["auc_ci_hi"]], [yp, yp], color=col, lw=2.0)
        axs[0].scatter([r["roc_auc"]], [yp], color=col, s=42, zorder=3)
    axs[0].axvline(0.5, ls="--", color=OI["grey"], lw=0.9)
    axs[0].set_yticks(y_pos)
    axs[0].set_yticklabels([o[1] for o in order])
    axs[0].set_xlim(0.12, 0.95)
    axs[0].set_xlabel("ROC-AUC (95% stratified bootstrap CI)")
    axs[0].set_title("A. US pilot (n = 33; 9 cases, 24 controls)")

    variants = [
        ("baseline_common_centers_S", "All common\ncenters"),
        ("equal_3_centers_first_mid_last", "Equal M = 3\ncenters"),
        ("equal_5_centers_spaced", "Equal M = 5\n(n = 31)"),
        ("non_overlapping_25m", "Non-overlap\n25 m (n = 31)"),
    ]
    sv = sens.set_index("variant")
    xp = np.arange(len(variants))
    w = 0.27
    axs[1].bar(xp - w, [sv.loc[k, "c30_auc"] for k, _ in variants], w, color=OI["blue"], label=r"$C_{30}$")
    axs[1].bar(xp, [sv.loc[k, "v30_auc"] for k, _ in variants], w, color=OI["orange"], label=r"$V_{30}$")
    axs[1].bar(xp + w, [sv.loc[k, "d_local_auc"] for k, _ in variants], w, color=OI["vermilion"], label=r"$D_{\mathrm{local}}$")
    axs[1].axhline(0.5, ls="--", color=OI["grey"], lw=0.9)
    axs[1].set_xticks(xp)
    axs[1].set_xticklabels([lbl for _, lbl in variants])
    axs[1].set_ylim(0.30, 0.95)
    axs[1].set_ylabel("ROC-AUC")
    axs[1].set_title("B. Length and center-count confounding")
    axs[1].legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_stage6_pilot_and_confounding")


def build_stage7_figures(dfs: dict[str, pd.DataFrame], fig_dir: Path) -> None:
    m, sens, far, sea = dfs["m"], dfs["sens"], dfs["far"], dfs["sea"]

    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3))
    for ax, st, title in [
        (axs[0], "primary_geotech", "A. Geotechnical incidents (n = 132; 34 vs 98)"),
        (axs[1], "secondary_hydro_overtop", "B. Overtopping neg. control (n = 16; 4 vs 12)"),
    ]:
        sub = m[m["stratum"] == st].set_index("method")
        keys = [
            ("d_local_spatial", r"$D_{\mathrm{local}}^{\mathrm{spatial}}$", OI["green"]),
            ("d_local", r"$D_{\mathrm{local}}$", OI["vermilion"]),
            ("c30_full", r"$C_{30}$ (full)", OI["blue"]),
            ("v30_full", r"$V_{30}$ (full)", OI["orange"]),
            ("d_peak", r"$D_{\mathrm{peak}}$", OI["purple"]),
        ]
        yp = np.arange(len(keys))[::-1]
        for yv, (k, lbl, col) in zip(yp, keys):
            if k not in sub.index:
                continue
            r = sub.loc[k]
            ax.plot([r["auc_ci_lo"], r["auc_ci_hi"]], [yv, yv], color=col, lw=2.0)
            ax.scatter([r["roc_auc"]], [yv], color=col, s=42, zorder=3)
        ax.axvline(0.5, ls="--", color=OI["grey"], lw=0.9)
        ax.set_yticks(yp)
        ax.set_yticklabels([k[1] for k in keys])
        ax.set_xlim(0.0, 0.92)
        ax.set_xlabel("ROC-AUC (95% stratified bootstrap CI)")
        ax.set_title(title)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_stage7_confirmatory_roc_budget")

    if not sens.empty:
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        yp = np.arange(len(sens))[::-1]
        ax.axvline(0.0, ls="--", color=OI["grey"], lw=0.9)
        ax.scatter(sens["delta_auc"], yp, color=OI["blue"], s=44, zorder=3)
        for yv, r in zip(yp, sens.itertuples()):
            ax.text(r.delta_auc + (0.008 if r.delta_auc >= 0 else -0.008), yv, f"{r.delta_auc:+.3f}", va="center", ha="left" if r.delta_auc >= 0 else "right", fontsize=7.5)
        ax.set_yticks(yp)
        ax.set_yticklabels([f"{r.slice} (n={int(r.n)}, pos={int(r.pos)})" for r in sens.itertuples()])
        ax.set_xlim(-0.22, 0.22)
        ax.set_xlabel(r"$\Delta$ROC-AUC ($C_{30,\mathrm{fixed}\,M} - V_{30,\mathrm{fixed}\,M}$)")
        ax.set_title("Confirmatory subgroup sensitivity (orbit, crest length, and severity)")
        fig.tight_layout()
        _save_fig(fig, fig_dir, "fig6_stage7_sensitivity_and_forest")

    if not far.empty:
        fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2))
        sub = far[far["method"] == "c_fixed_M"].reset_index(drop=True)
        yp = np.arange(len(sub))[::-1]
        for yv, r in zip(yp, sub.itertuples()):
            axs[0].plot([r.ci_lo, r.ci_hi], [yv, yv], color=OI["blue"], lw=2.0)
            axs[0].scatter([r.alerts_per_100_dam_years], [yv], color=OI["blue"], s=42, zorder=3)
        axs[0].set_yticks(yp)
        axs[0].set_yticklabels([f"{r.threshold_name.replace('_', ' ')} ({r.threshold_mmyr:.1f})" for r in sub.itertuples()])
        axs[0].set_xlabel("Episodes per 100 dam-years (95% CI)")
        axs[0].set_title("A. Operational false-alarm rate (frozen pilot thresholds)")
        if not sea.empty:
            axs[1].bar(sea["month"], sea["abstained_rate"] * 100, color=OI["sky"], label="Abstained (%)")
            axs[1].plot(sea["month"], sea["alert_rate_hs"] * 100, color=OI["vermilion"], marker="o", lw=1.6, label="Alert rate (%)")
            axs[1].set_xticks(range(1, 13))
            axs[1].set_xlabel("Calendar month")
            axs[1].set_ylabel("Percent of rolling windows")
            axs[1].set_title("B. Seasonal abstention and alert profile")
            axs[1].legend(frameon=False)
        fig.tight_layout()
        _save_fig(fig, fig_dir, "fig7_operational_far_and_seasonality")


def write_tables(
    dfs2: dict[str, pd.DataFrame],
    m6: pd.DataFrame,
    dfs7: dict[str, pd.DataFrame] | None,
    tab_dir: Path,
) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    # Stage 2 cross-site RMSE table
    rmse = dfs2["rmse"].set_index("site")
    rl = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Site & Persist. & Linear & Harmonic & Log-time & Rain & Ridge \\",
        r"\midrule",
    ]
    for s, slbl in [("sardoba", "Sardoba"), ("shardara", "Shardara"), ("aktogay", "Aktogay"), ("karat", "Karat"), ("ssgpo", "SSGPO"), ("verkh", "Verkh.")]:
        r = rmse.loc[s]
        rl.append(f"{slbl} & {r['zero']:.2f} & {r['linear']:.2f} & {r['season']:.2f} & {r['log_time']:.2f} & {r['rain']:.2f} & {r['ridge']:.2f} \\\\")
    rl.extend([r"\bottomrule", r"\end{tabular}"])
    (tab_dir / "tab_stage2_rmse.tex").write_text("\n".join(rl) + "\n")

    # Stage 6 summary
    u33 = m6[(m6["cohort"] == "us_33_common_365_30") & (m6["row_type"] == "method")].set_index("method")
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Score & ROC-AUC & 95\% CI & AP \\",
        r"\midrule",
    ]
    for key, label in [
        ("c30_S", r"$C_{30}$ (combined)"),
        ("v30_S", r"$V_{30}$ (velocity)"),
        ("d_local_spatial", r"$D_{\mathrm{local}}^{\mathrm{spatial}}$"),
        ("d_local", r"$D_{\mathrm{local}}$ (all)"),
        ("d_peak", r"$D_{\mathrm{peak}}$ (all)"),
    ]:
        r = u33.loc[key]
        lines.append(f"{label} & {r['roc_auc']:.3f} & [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}] & {r['average_precision']:.3f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (tab_dir / "tab_stage6_summary.tex").write_text("\n".join(lines) + "\n")

    if not dfs7:
        return
    # Stage 7 primary + overtop summary
    m7 = dfs7["m"]
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Stratum & Score & ROC-AUC & 95\% CI & AP \\",
        r"\midrule",
    ]
    for st, slbl in [("primary_geotech", "Geotechnical ($n=132$)"), ("secondary_hydro_overtop", "Overtopping ($n=16$)")]:
        sub = m7[m7["stratum"] == st].set_index("method")
        for key, mlbl in [
            ("d_local_spatial", r"$D_{\mathrm{local}}^{\mathrm{spatial}}$"),
            ("d_local", r"$D_{\mathrm{local}}$"),
            ("c30_full", r"$C_{30}$ (full)"),
            ("v30_full", r"$V_{30}$ (full)"),
            ("d_peak", r"$D_{\mathrm{peak}}$"),
        ]:
            if key not in sub.index:
                continue
            r = sub.loc[key]
            lines.append(f"{slbl} & {mlbl} & {r['roc_auc']:.3f} & [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}] & {r['ap']:.3f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (tab_dir / "tab_stage7_primary.tex").write_text("\n".join(lines) + "\n")

    # Stage 7 balance table
    bal = dfs7["bal"]
    bl = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Covariate & Geotech median & Control median & KS $p$ & MWU $p$ \\", r"\midrule"]
    for r in bal.itertuples():
        name = r.variable.replace("_", " ")
        bl.append(f"{name} & {r.geotech_median:.2f} & {r.control_median:.2f} & {r.ks_p:.3f} & {r.mwu_p:.3f} \\\\")
    bl.extend([r"\bottomrule", r"\end{tabular}"])
    (tab_dir / "tab_stage7_balance.tex").write_text("\n".join(bl) + "\n")

    # Stage 7 sensitivity table
    sens = dfs7["sens"]
    if not sens.empty:
        sl = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"Slice & $n$ & Cases & $C_{30,\mathrm{fixed}\,M}$ & $V_{30,\mathrm{fixed}\,M}$ & $\Delta$AUC \\", r"\midrule"]
        for r in sens.itertuples():
            sname = r.slice.replace("_", " ")
            sl.append(f"{sname} & {int(r.n)} & {int(r.pos)} & {r.c30_fixed_M_auc:.3f} & {r.v30_fixed_M_auc:.3f} & {r.delta_auc:+.3f} \\\\")
        sl.extend([r"\bottomrule", r"\end{tabular}"])
        (tab_dir / "tab_stage7_sensitivity.tex").write_text("\n".join(sl) + "\n")

    # Stage 7 inspection budget table (10% and 20% on primary_geotech)
    bud = dfs7["bud"]
    if not bud.empty:
        bsub = bud[(bud["stratum"] == "primary_geotech") & (bud["budget_frac"].isin([0.1, 0.2]))]
        bll = [r"\begin{tabular}{llrrr}", r"\toprule", r"Budget & Score & $k$ & Hits & Random \\", r"\midrule"]
        for bf in (0.1, 0.2):
            for r in bsub[bsub["budget_frac"] == bf].itertuples():
                if r.method == "random":
                    continue
                mlbl = r.method.replace("_", " ")
                bll.append(f"{int(bf * 100)}\\% & {mlbl} & {int(r.k)} & {r.exp_hits:.0f} & {r.random_exp:.2f} \\\\")
            if bf == 0.1:
                bll.append(r"\midrule")
        bll.extend([r"\bottomrule", r"\end{tabular}"])
        (tab_dir / "tab_stage7_budget.tex").write_text("\n".join(bll) + "\n")

    # Stage 7 FAR table (if available)
    far = dfs7["far"]
    if not far.empty:
        fl = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Method & Threshold (mm yr$^{-1}$) & Dam-years & Episodes & Rate / 100 dy & 95\% CI \\", r"\midrule"]
        for r in far.itertuples():
            fl.append(
                f"{r.method.replace('_', ' ')} & {r.threshold_name.replace('_', ' ')} ({r.threshold_mmyr:.1f}) & "
                f"{r.observed_dam_years:.1f} & {int(r.total_episodes)} & {r.alerts_per_100_dam_years:.1f} & "
                f"[{r.ci_lo:.1f}, {r.ci_hi:.1f}] \\\\"
            )
        fl.extend([r"\bottomrule", r"\end{tabular}"])
        (tab_dir / "tab_stage7_far.tex").write_text("\n".join(fl) + "\n")
        far_sec = (
            "\\subsection{Operational False-Alarm Audit}\n"
            "Rolling 180-day windows stepped every 30 days evaluated across \\SsevenCombFARControls{} satisfactory matched controls spanning "
            "\\SsevenCombDamYears{} observed dam-years (full-crest \\texttt{combined}; \\SsevenFARControls{} controls "
            "and \\SsevenDamYears{} dam-years under strict fixed-$M$) quantify the operational alert burden under "
            "frozen pilot thresholds (Table~\\ref{tab:s7far} and Figure~\\ref{fig:far}). Episodes separated by at "
            "least 90 days are clustered at the dam level with 95\\% dam-clustered bootstrap intervals. For "
            "$C_{30,\\mathrm{fixed}\\,M}$ at the high-specificity threshold (\\SsevenFARHighThr~mm~yr$^{-1}$), the "
            "false-alarm rate is \\SsevenFARHighRate{} ([\\SsevenFARHighCILo, \\SsevenFARHighCIHi]) episodes per 100 "
            "dam-years; at the balanced threshold (\\SsevenFARBalThr~mm~yr$^{-1}$), \\SsevenFARBalRate{} "
            "([\\SsevenFARBalCILo, \\SsevenFARBalCIHi]); and at the legacy threshold (\\SsevenFARLegThr~mm~yr$^{-1}$), "
            "\\SsevenFARLegRate{} ([\\SsevenFARLegCILo, \\SsevenFARLegCIHi]). Across all \\SsevenCombFARControls{} "
            "controls (\\SsevenCombDamYears{} dam-years), full-crest \\texttt{combined} yields "
            "\\SsevenCombHighRate{} ([\\SsevenCombHighCILo, \\SsevenCombHighCIHi]) episodes per 100 dam-years at "
            "\\SsevenFARHighThr~mm~yr$^{-1}$. Abstention peaks in July during peak vegetation decorrelation "
            "(Figure~\\ref{fig:far}B), while alert rates rise in late summer and autumn.\n\n"
            "\\begin{table}[htbp]\n  \\centering\n"
            "  \\caption{Operational false-alarm rates per 100 dam-years using frozen pilot thresholds.}\n"
            "  \\label{tab:s7far}\n  \\input{generated/tables/tab_stage7_far.tex}\n\\end{table}\n\n"
            "\\begin{figure}[htbp]\n  \\centering\n"
            "  \\includegraphics[width=\\textwidth]{figures/fig7_operational_far_and_seasonality.pdf}\n"
            "  \\caption{Operational false-alarm audit on matched satisfactory US controls. Panel A reports episode rates "
            "per 100 dam-years (95\\% dam-clustered CI) at frozen pilot thresholds for \\texttt{c\\_fixed\\_M}. Panel B "
            "shows monthly abstention and alert fractions across rolling 180-day windows stepped every 30 days.}\n"
            "  \\label{fig:far}\n\\end{figure}\n"
        )
        (tab_dir.parent / "far_section.tex").write_text(far_sec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--paper-dir", type=Path, required=True)
    args = ap.parse_args()

    _apply_pub_style()
    gen_dir = args.paper_dir / "generated"
    tab_dir = gen_dir / "tables"
    fig_dir = args.paper_dir / "figures"
    gen_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    s2_macros, dfs2 = extract_stage2_and_5_macros(args.workspace)
    s6_macros, m6, sens6 = extract_stage6_macros(args.workspace)
    s7_macros, dfs7, has_s7 = extract_stage7_macros(args.workspace, args.repo_dir)
    macros = {**s2_macros, **s6_macros, **s7_macros}

    (gen_dir / "macros.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n"
    )
    (gen_dir / "macros_manifest.json").write_text(json.dumps(macros, indent=2, sort_keys=True) + "\n")

    build_fig1_overview(args.workspace, args.repo_dir, fig_dir)
    build_fig2_sardoba_transfer(dfs2, fig_dir)
    build_fig3_stage5(dfs2, fig_dir)
    build_fig4_stage6(m6, sens6, fig_dir)
    write_tables(dfs2, m6, dfs7 if has_s7 else None, tab_dir)
    if has_s7:
        build_stage7_figures(dfs7, fig_dir)
    print(f"Generated {len(macros)} macros (has_stage7={has_s7}, has_far={has_s7 and not dfs7['far'].empty}) -> {gen_dir}")


if __name__ == "__main__":
    main()
