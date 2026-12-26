"""Stratified sensitivity audit of the matched US geotechnical cohort.

Tests whether modest Sentinel-1 InSAR screening performance is driven solely by
short crests (<250 m), sparse SBAS networks (min_epochs <= 12), weak spatial
support (n_common < 20), or low water presence (on the 82-dam internal holdout).
Also prints inter-method geometry audit offset quantiles when available.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.environ.get("CRESTGUARD_WORK_ROOT", str(REPO / "outputs")))
COHORT_CSV = REPO / "results" / "stage11_sbas_variance" / "cohort_variance_features.csv"
OUT_CSV = REPO / "results" / "stage11_sbas_variance" / "quality_stratification.csv"


def roc_auc_np(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    r = rankdata(s)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def boot_auc(
    y: np.ndarray,
    s: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, int, int]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < 2 or n_neg < 2:
        return (float("nan"), float("nan"), float("nan"), n_pos, n_neg)
    auc = roc_auc_np(y, s)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    boots = [
        roc_auc_np(
            y[idx],
            s[idx],
        )
        for idx in (
            np.concatenate(
                [
                    rng.choice(pos_idx, n_pos, replace=True),
                    rng.choice(neg_idx, n_neg, replace=True),
                ]
            )
            for _ in range(n_boot)
        )
    ]
    return (auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), n_pos, n_neg)


def main() -> None:
    cv = pd.read_csv(COHORT_CSV)
    geo_groups = (
        cv.loc[
            (cv["case"] == 1) & (cv["stratum"].astype(str).str.contains("geotech", case=False)),
            "matched_group_id",
        ]
        .dropna()
        .unique()
    )
    g = cv[(cv["usable"] == True) & (cv["matched_group_id"].isin(geo_groups))].copy()

    subsets = [
        ("all_cohort", "All primary_geotech", g),
        ("all_cohort", "Crest >= 250 m", g[g["crest_length_m"] >= 250]),
        ("all_cohort", "Crest < 250 m", g[g["crest_length_m"] < 250]),
        ("all_cohort", "Crest >= 300 m", g[g["crest_length_m"] >= 300]),
        ("all_cohort", "Min epochs >= 13", g[g["min_epochs"] >= 13]),
        ("all_cohort", "Min epochs <= 12", g[g["min_epochs"] <= 12]),
        ("all_cohort", "Support n_common >= 20", g[g["n_common"] >= 20]),
        ("all_cohort", "Support n_common < 20", g[g["n_common"] < 20]),
        (
            "all_cohort",
            "Crest >= 250 m & min_ep >= 13",
            g[(g["crest_length_m"] >= 250) & (g["min_epochs"] >= 13)],
        ),
    ]

    hg_path = WORK_ROOT / "dam_stage9_holdout98" / "holdout98_geom_audit.csv"
    if hg_path.exists():
        hg = pd.read_csv(hg_path)
        gh = g.merge(
            hg[
                [
                    "site",
                    "wbuf_water_10_150",
                    "wbuf_dry_10_150",
                    "s2_opt_water_side",
                    "dem_water_minus_dry_m",
                ]
            ],
            on="site",
            how="inner",
        )
        subsets.extend(
            [
                ("holdout_82", "Holdout all matched", gh),
                ("holdout_82", "Clear water (wbuf >= 0.30)", gh[gh["wbuf_water_10_150"] >= 0.30]),
                ("holdout_82", "Clear water (wbuf >= 0.50)", gh[gh["wbuf_water_10_150"] >= 0.50]),
                ("holdout_82", "Optical water >= 0.20", gh[gh["s2_opt_water_side"] >= 0.20]),
                ("holdout_82", "Optical water < 0.20 or NaN", gh[~(gh["s2_opt_water_side"] >= 0.20)]),
                ("holdout_82", "DEM consistent (w >= d)", gh[gh["dem_water_minus_dry_m"] >= 0]),
                ("holdout_82", "DEM inverted (w < d)", gh[gh["dem_water_minus_dry_m"] < 0]),
            ]
        )

    rows = []
    for scope, label, sub in subsets:
        m0 = boot_auc(sub["case"], sub["M0_raw"])
        m2 = boot_auc(sub["case"], sub["M2_norm_diff_comb"])
        m4 = boot_auc(sub["case"], sub["M4_norm_diff_comb_ev"])
        rows.append(
            {
                "scope": scope,
                "subset": label,
                "n_pos": m0[3],
                "n_ctrl": m0[4],
                "M0_auc": round(m0[0], 4),
                "M0_ci_lo": round(m0[1], 4),
                "M0_ci_hi": round(m0[2], 4),
                "M2_auc": round(m2[0], 4),
                "M2_ci_lo": round(m2[1], 4),
                "M2_ci_hi": round(m2[2], 4),
                "M4_auc": round(m4[0], 4),
                "M4_ci_lo": round(m4[1], 4),
                "M4_ci_hi": round(m4[2], 4),
            }
        )

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
