"""Compute primary-mechanism sensitivity AUCs for Table S8 (M0, M2, M4).

Uses the exact GEOTECH_MECHS set defined in scripts/dam_stage7_cohort.py to
classify incident_mech_1 across the confirmatory geotechnical cohort (34 cases
vs. 98 matched controls) and writes
results/stage11_sbas_variance/primary_mech_sensitivity.csv using a
5,000-resample stratified bootstrap (seed=42).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# Exact set from scripts/dam_stage7_cohort.py
GEOTECH_MECHS = {
    "piping",
    "excessive/increased seepage",
    "slope stability",
    "sliding",
    "sinkhole",
    "cracking",
    "foundation deficiency",
    "abutment failure",
    "landslide",
    "erosion",
}

DISPUTED_FAILURE_SITES = {"S7_0018", "S7_0184", "S7_0191"}

METHOD_COLS = {
    "M0": "M0_raw",
    "M2": "M2_norm_diff_comb",
    "M4": "M4_norm_diff_comb_ev",
}


def roc_auc_score_fast(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney U / tie-adjusted ROC-AUC without sklearn."""
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def stratified_bootstrap_auc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (auc, ci_lo, ci_hi) via stratified bootstrap."""
    y = np.concatenate([np.ones(len(pos_scores), dtype=int), np.zeros(len(neg_scores), dtype=int)])
    s = np.concatenate([pos_scores, neg_scores])
    auc = roc_auc_score_fast(y, s)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    for i in range(n_boot):
        bp = pos_scores[rng.integers(0, n_pos, size=n_pos)]
        bn = neg_scores[rng.integers(0, n_neg, size=n_neg)]
        boots[i] = roc_auc_score_fast(y, np.concatenate([bp, bn]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return auc, float(lo), float(hi)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    work_root = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))

    feat_path = work_root / "dam_stage11_sbas_variance" / "cohort_variance_features.csv"
    if not feat_path.exists():
        feat_path = repo_root / "results/stage11_sbas_variance/cohort_variance_features.csv"
    out_path = repo_root / "results/stage11_sbas_variance/primary_mech_sensitivity.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(feat_path)
    df["mech1"] = df["incident_mech_1"].fillna("").astype(str).str.strip().str.lower()
    df["is_strict_geotech"] = df["mech1"].isin(GEOTECH_MECHS)

    cases_all = df[(df["case"] == 1) & (df["stratum"] == "geotech") & (df["usable"] == True) & df["M0_raw"].notna()].copy()
    geo_groups = set(cases_all["matched_group_id"].dropna())
    ctrls = df[(df["case"] == 0) & (df["usable"] == True) & df["M0_raw"].notna() & (df["matched_group_id"].isin(geo_groups))].copy()

    # Check non-strict primary mechanisms for audit logging
    non_strict = cases_all[~cases_all["is_strict_geotech"]][
        ["site", "incident_type", "incident_mech_1"]
    ].sort_values("site")
    print(f"Geotech cases: {len(cases_all)}, matched controls: {len(ctrls)}")
    print(f"Non-GEOTECH_MECHS primary codes among 34 cases ({len(non_strict)}):")
    for _, r in non_strict.iterrows():
        print(f"  {r['site']} | {r['incident_type']} | {r['incident_mech_1']!r}")

    subsets = [
        ("all_geotech", "All geotechnical", cases_all),
        (
            "excl_3_disputed_failures",
            "Excluding 3 disputed failures",
            cases_all[~cases_all["site"].isin(DISPUTED_FAILURE_SITES)],
        ),
        (
            "strict_primary_geotech",
            "Strictly geotechnical primary mechanism",
            cases_all[cases_all["is_strict_geotech"]],
        ),
        (
            "confirmed_failures",
            "Confirmed failures",
            cases_all[cases_all["incident_type"] == "failure"],
        ),
        (
            "pure_primary_geotech_failures",
            "Pure-primary geotechnical failures",
            cases_all[(cases_all["incident_type"] == "failure") & cases_all["is_strict_geotech"]],
        ),
    ]

    rows: list[dict[str, object]] = []
    for key, label, sub in subsets:
        n_c = len(sub)
        n_ctrl = len(ctrls)
        row: dict[str, object] = {
            "subset": key,
            "description": f"{label} ({n_c} vs {n_ctrl})",
            "n_cases": n_c,
            "n_controls": n_ctrl,
        }
        for m, col in METHOD_COLS.items():
            p = sub[col].dropna().to_numpy(dtype=float)
            n = ctrls[col].dropna().to_numpy(dtype=float)
            auc, lo, hi = stratified_bootstrap_auc(p, n, n_boot=5000, seed=42)
            row[f"{m}_auc"] = round(auc, 3)
            row[f"{m}_ci_lo"] = round(lo, 3)
            row[f"{m}_ci_hi"] = round(hi, 3)
        rows.append(row)
        print(
            f"{key:30s} ({n_c:2d}/{n_ctrl:2d}) | "
            f"M0={row['M0_auc']:.3f} [{row['M0_ci_lo']:.3f}, {row['M0_ci_hi']:.3f}] | "
            f"M2={row['M2_auc']:.3f} [{row['M2_ci_lo']:.3f}, {row['M2_ci_hi']:.3f}] | "
            f"M4={row['M4_auc']:.3f} [{row['M4_ci_lo']:.3f}, {row['M4_ci_hi']:.3f}]"
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
