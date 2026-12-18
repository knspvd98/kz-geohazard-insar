"""Frozen LOS screening. Outcomes enter only in evaluate()."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from shapely import points, line_locate_point, distance
import dam_stage5 as s5

DATA = s5.dt.DATA / "stage6"
LEADS = (365, 180, 90, 30)
LIMIT = 20.0
METHODS = ("velocity", "differential", "curvature", "combined", "wet", "random")


def profile(sol, axis, mask, width=25, rain=None):
    xy = sol["xy"]
    pts = points(xy)
    along = line_locate_point(axis, pts)
    good = (
        mask
        & (distance(axis, pts) <= 10)
        & (sol["coh"] >= 0.4)
        & np.isfinite(sol["rate"])
    )
    a, v = along[good], sol["rate"][good]
    order = np.argsort(a)
    a, v = a[order], v[order]
    rows = []
    for c in np.arange(1.5 * width, axis.length - 1.5 * width + 0.01, width / 5):
        k = np.searchsorted(a, c + np.array([-1.5, -0.5, 0.5, 1.5]) * width)
        if np.diff(k).min() < 2:
            continue
        l, m, r = [np.median(v[i:j]) for i, j in zip(k, k[1:])]
        rows.append((c, l, m, r, int(np.diff(k).min())))
    if len(rows) < 3:
        raise ValueError("insufficient_dry_cells")
    f = pd.DataFrame(rows, columns=["center", "left", "middle", "right", "min_pixels"])
    f["velocity"] = f.middle.abs()
    f["differential"] = (f.right - f.left).abs() / 2
    f["curvature"] = (f.middle - (f.left + f.right) / 2).abs()
    f["combined"] = (f.velocity + f.differential + f.curvature) / 3
    f["wet"] = np.nan if rain is None else f.combined * (1 + rain)
    f["random"] = 0.5
    return f


def summary(f, width=25, target=None):
    result = {
        "centers": len(f),
        "supported_m": width + np.minimum(np.diff(f.center), width).sum(),
    }
    for name in METHODS:
        if f[name].isna().all():
            continue
        pick = f.loc[f[name].idxmax()]
        result[name] = float(pick[name])
        if name != "random":
            result[name + "_m"] = float(pick.center)
        if target is not None:
            dist = abs(f.center - target)
            result[name + "_hit"] = float(
                (dist <= width / 2).mean()
                if name == "random"
                else abs(pick.center - target) <= width / 2
            )
            if name != "random":
                result[name + "_error"] = abs(pick.center - target)
    return result


def metrics(y, x):
    y = np.asarray(y, int)
    x = np.asarray(x, float)
    p = int(y.sum())
    n = len(y) - p
    if not p or not n:
        raise ValueError("both classes required")
    auc = (rankdata(x)[y == 1].sum() - p * (p + 1) / 2) / (p * n)
    tp = fp = 0
    ap = 0.0
    for score in sorted(set(x), reverse=True):
        a = y[x == score]
        tp += a.sum()
        fp += len(a) - a.sum()
        ap += a.sum() / p * tp / (tp + fp)
    return dict(positives=p, controls=n, roc_auc=auc, average_precision=ap)


def evaluate(scores, labels):
    # Negative labels describe inspected comparison sites, not proven non-events.
    merged = scores.merge(labels, on="site", validate="many_to_one")
    out = []
    for lead, g in merged.groupby("lead"):
        if g.site.duplicated().any():
            raise ValueError("duplicate dam")
        g = g.reindex(columns=["case", *METHODS]).dropna()
        for m in METHODS:
            row = dict(lead=lead, method=m, n=len(g), status="insufficient")
            if g.case.nunique() == 2:
                row.update(metrics(g.case, g[m]), status="exploratory")
                if m != "random":
                    row.update(
                        case_flag_rate=(g.loc[g.case == 1, m] >= LIMIT).mean(),
                        control_flag_rate=(g.loc[g.case == 0, m] >= LIMIT).mean(),
                    )
            out.append(row)
    return pd.DataFrame(out)


def replay(folder, out):
    from dam_stage5_evaluate import EVENTS
    from pyproj import Transformer
    from shapely import Point
    from zipfile import ZipFile

    out.mkdir(exist_ok=True, parents=True)
    records = []
    for site, (event, x, y, _) in EVENTS.items():
        axis, epsg, _, _ = s5.geometry(site, 2023)
        target = axis.project(
            Point(*Transformer.from_crs(4326, epsg, always_xy=True).transform(x, y))
        )
        prefix = "s5sardoba_20160808" if site == "sardoba" else "vorosh_20200828"
        optical = [
            dict(np.load(out.parent / "dam_stage5" / "inputs" / f"{prefix}_{k}.npz"))
            for k in ["B03", "B08", "SCL"]
        ]
        if site == "sardoba":
            with np.load(folder / "sardoba_absolute_pairs.npz") as cache:
                groups = {
                    "sardoba": {
                        o: s5.track_from_sardoba(cache, o) for o in ["ASC", "DESC"]
                    }
                }
        else:
            with ZipFile(folder / "dam_transfer_merged/dam_transfer.zip") as z:
                plan = pd.read_csv(z.open("inputs/orbits.csv")).query("site=='vorosh'")
                groups = {
                    f"winter{year}": {
                        r.orbit: s5.stack(z, r.cache) for r in part.itertuples()
                    }
                    for year, part in plan.groupby("year")
                    if year in [2022, 2023]
                }
            with ZipFile(folder / "vorosh_crest (3).zip") as z:
                groups["crest2023"] = {
                    o: s5.stack(z, f"blocks/2023_{o}.npz") for o in ["ASC", "DESC"]
                }
        for key, tracks in groups.items():
            for lead in LEADS:
                stop = np.datetime64(event) - lead * s5.DAYS
                start = stop - 179 * s5.DAYS
                for o, a in tracks.items():
                    if a["dates"].max() < start or a["dates"].min() > stop:
                        continue
                    row = dict(
                        site=site,
                        source=key,
                        orbit=o,
                        lead=lead,
                        cutoff=str(stop),
                        target_m=target,
                    )
                    try:
                        sol = s5.solve(a, str(start), str(stop))
                        row.update(last=str(sol["dates"][-1]), epochs=len(sol["dates"]))
                        if stop - sol["dates"][-1] > 36 * s5.DAYS:
                            raise ValueError("stale")
                        f = profile(sol, axis, s5.land_mask(optical, sol["xy"]))
                        row.update(
                            summary(f, target=target),
                            status="ok",
                            target_supported=bool(
                                (abs(f.center - target) <= 12.5).any()
                            ),
                        )
                        f.to_csv(out / f"{key}_{lead}_{o}.csv", index=False)
                    except ValueError as e:
                        row.update(status=str(e))
                    records.append(row)
    pd.DataFrame(records).to_csv(out / "replay.csv", index=False)


if __name__ == "__main__":
    import sys

    replay(Path.home() / "Downloads", Path(sys.argv[1]))
