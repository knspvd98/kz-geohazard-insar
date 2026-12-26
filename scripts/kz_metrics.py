"""Retrospective, matched-support comparisons. These flags are not labelled failures."""

from pathlib import Path
import numpy as np
import pandas as pd
import shapely as sh

KEY = ["site", "source", "orbit", "index_date", "lead", "geometry"]
METRICS = {"M2": "M4_norm_diff_comb_ev", "M0": "M0_raw", "speed": "v30_full"}


def inspection(centers, scores, target=None, curve=None):
    c = np.asarray(centers)
    order = np.lexsort((c, -np.asarray(scores)))
    picks = c[order]
    edges = np.unique(np.r_[c - 12.5, c + 12.5])
    # Length of the union, so overlapping windows are counted only once.
    marked = np.zeros(len(edges) - 1, bool)
    required = np.nan
    for rank, x in enumerate(picks, 1):
        marked[np.searchsorted(edges, x - 12.5) : np.searchsorted(edges, x + 12.5)] = (
            True
        )
        if target is not None and abs(x - target) <= 12.5 and not np.isfinite(required):
            required = np.diff(edges)[marked].sum()
        if curve is not None and target is not None:
            curve.append(
                dict(
                    rank=rank,
                    center=x,
                    inspected_m=np.diff(edges)[marked].sum(),
                    hit=np.isfinite(required),
                )
            )
    result = dict(
        peak=picks[0],
        supported_m=np.diff(edges)[marked].sum(),
        min_inspection_m=required,
    )
    if target is not None:
        distance = abs(picks[0] - target)
        tied = c[np.isclose(scores, np.max(scores), rtol=1e-10, atol=1e-10)]
        errors = abs(tied - target)
        result.update(
            n_ties=len(tied),
            best_error_m=errors.min(),
            worst_error_m=errors.max(),
            tie_hit_fraction=(errors <= 12.5).mean(),
            margin_m=12.5 - distance,
        )
        result.update(
            target=target,
            error_m=distance,
            hit=distance <= 12.5,
            target_available=np.any(abs(c - target) <= 12.5),
            overlap_m=max(0, 25 - distance),
            chance=np.mean(abs(c - target) <= 12.5),
        )
    return result


def summarize(root, mode):
    from kz_unified import ROOT, axes
    import vorosh_crest as vc

    folder = Path(root) / "kz" / mode
    scores = pd.read_csv(folder / "scores.csv")
    if not scores.status.eq("ok").any():
        return
    profile = pd.read_csv(folder / "profiles.csv.gz")
    archive = pd.read_csv(
        ROOT / "results/stage11_sbas_variance/cohort_variance_features.csv"
    )
    gids = archive.loc[archive.stratum == "geotech", "matched_group_id"]
    ctrl = archive[
        archive.usable & archive.matched_group_id.isin(gids) & archive.case.eq(0)
    ]
    assert len(ctrl) == 98
    indexed = scores.set_index(KEY)
    results = []
    curves = []
    for k, g in profile.groupby(KEY):
        meta = dict(zip(KEY, k))
        target = None
        if meta["site"] == "vorosh":
            axis = axes("vorosh")[meta["geometry"]]
            target = axis.project(sh.Point(vc.xy(710, 310)))
        for method, col in METRICS.items():
            trace = []
            summary = inspection(g.center, g[method], target, trace)
            curves.extend(dict(**meta, method=method, **r) for r in trace)
            score = indexed.loc[k, col]
            q = ctrl[col].quantile(0.95)
            results.append(
                dict(
                    **meta,
                    method=method,
                    score=score,
                    control_p95=q,
                    flag=score > q,
                    supported_fraction=summary["supported_m"]
                    / indexed.loc[k, "length"],
                    **summary,
                )
            )
    pd.DataFrame(
        curves, columns=KEY + ["method", "rank", "center", "inspected_m", "hit"]
    ).to_csv(folder / "vorosh_curve.csv", index=False)
    df = pd.DataFrame(results)
    df.to_csv(folder / "inspection.csv", index=False)
    p = df.query('geometry=="primary" and lead==30').copy()
    p["month"] = pd.to_datetime(p.index_date).dt.to_period("M").astype(int)
    p = p.sort_values("month")
    groups = ["site", "source", "orbit", "method"]
    for lag in (1, 12):
        prev = p[groups + ["month", "peak", "flag"]].copy()
        prev.month += lag
        p = p.merge(
            prev.rename(columns={"peak": "prev", "flag": "prev_flag"}),
            how="left",
            on=groups + ["month"],
            validate="one_to_one",
        )
        p[f"compared_{lag}"] = p.prev.notna()
        p[f"within25_{lag}"] = (p.peak - p.prev).abs() <= 25
        p = p.drop(columns=["prev", "prev_flag"])
    p.groupby(groups).agg(
        n=("score", "size"),
        flags=("flag", "sum"),
        median=("score", "median"),
        adjacent=("compared_1", "sum"),
        repeat_adjacent=("within25_1", "sum"),
        annual=("compared_12", "sum"),
        repeat_annual=("within25_12", "sum"),
    ).to_csv(folder / "repeat.csv")
