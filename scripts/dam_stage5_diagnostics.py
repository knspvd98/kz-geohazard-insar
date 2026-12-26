"""Independent orbit comparison and holdout errors for the three Sardoba reaches."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from dam_stage5 import geometry, land_mask, solve, stack
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely import points


def edges_by_date(a):
    return {
        tuple(a["dates"][p].astype("datetime64[D]").astype(str)): i
        for i, p in enumerate(a["edges"])
    }


def orbit_check(folder, out):
    with ZipFile(folder / "dam_transfer_merged/dam_transfer.zip") as z:
        index = pd.read_csv(z.open("inputs/orbits.csv")).query(
            "site=='vorosh' and year==2023"
        )
        old = {r.orbit: stack(z, r.cache) for r in index.itertuples()}
    with ZipFile(folder / "vorosh_crest (3).zip") as z:
        new = {o: stack(z, f"blocks/2023_{o}.npz") for o in ("ASC", "DESC")}
    axis, *_ = geometry("vorosh", 2023)
    optics = [
        dict(np.load(out / "inputs" / f"vorosh_20200828_{k}.npz"))
        for k in ("B03", "B08", "SCL")
    ]
    checks = []
    align = []
    for o in ("ASC", "DESC"):
        bounds = ("2023-06-01", "2023-11-30")
        a, b = [solve(src[o], *bounds) for src in (old, new)]
        pair_old, pair_new = [edges_by_date(k) for k in (a, b)]
        keys = sorted(pair_old.keys() & pair_new.keys())
        if keys:
            same = []
            for source in (old[o], new[o]):
                pairs = edges_by_date(source)
                indices = [pairs[k] for k in keys]
                frozen = {
                    **source,
                    **{
                        k: source[k][indices] for k in ("edges", "pair_coh", "pair_los")
                    },
                }
                same.append(solve(frozen, *bounds))
            a, b = same
            pair_old, pair_new = [edges_by_date(k) for k in (a, b)]
        p = points(a["xy"])
        d, j = cKDTree(b["xy"]).query(a["xy"])
        sol = np.array([axis.distance(x) for x in p]) <= 12
        ok = (
            (d <= 8)
            & sol
            & (a["coh"] >= 0.4)
            & (b["coh"][j] >= 0.4)
            & land_mask(optics, a["xy"])
            & land_mask(optics, b["xy"][j])
        )
        distinct = np.r_[True, np.diff(np.sort(j[ok])) != 0].sum() if ok.any() else 0
        for vals in ("rate", "raw_rate"):
            x, y = a[vals][ok], b[vals][j[ok]]
            good = np.isfinite(x) & np.isfinite(y)
            checks.append(
                {
                    "orbit": o,
                    "metric": vals,
                    "common_pairs": len(keys),
                    "matched": int(good.sum()),
                    "new_distinct": distinct,
                    "rho": float(spearmanr(x[good], y[good]).statistic)
                    if good.sum() >= 3
                    else np.nan,
                    "bias": float(np.median(y[good] - x[good]))
                    if good.any()
                    else np.nan,
                    "rmse": float(np.sqrt(np.mean((x[good] - y[good]) ** 2)))
                    if good.any()
                    else np.nan,
                    "old_background_rate": a["bg_rate"],
                    "new_background_rate": b["bg_rate"],
                }
            )
        for k in keys:
            va = a["direct"][pair_old[k], ok]
            vb = b["direct"][pair_new[k], j[ok]]
            usable = np.isfinite(va) & np.isfinite(vb)
            if usable.sum() >= 3:
                va, vb = va[usable], vb[usable]
                align.append(
                    {
                        "orbit": o,
                        "first": k[0],
                        "last": k[1],
                        "n": len(va),
                        "ref_offset": np.median(vb - va),
                        "relative_rmse": np.sqrt(
                            np.mean(((vb - np.median(vb)) - (va - np.median(va))) ** 2)
                        ),
                    }
                )
        for name, sol, ids in [("old", a, np.where(ok)[0]), ("new", b, j[ok])]:
            e = sol["edges"]
            ix = {tuple(k): i for i, k in enumerate(e)}
            closure = []
            for i, j1 in e:
                for j2, k in e:
                    if j1 == j2 and (i, k) in ix:
                        z = (
                            sol["direct"][ix[i, j1], ids]
                            + sol["direct"][ix[j2, k], ids]
                            - sol["direct"][ix[i, k], ids]
                        )
                        closure.extend(abs(z[np.isfinite(z)]))
            checks.append(
                {
                    "orbit": o,
                    "metric": name + "_closure_abs",
                    "matched": len(closure),
                    "bias": np.median(closure) if closure else np.nan,
                }
            )
    pd.DataFrame(checks).to_csv(out / "orbit_check.csv", index=False)
    pd.DataFrame(align).to_csv(out / "common_pairs.csv", index=False)


def mechanism(out):
    stage = out.parent / "sardoba_stage4"
    data = pd.read_csv(stage / "forecast.csv")
    models = [c for c in data if c not in ("date", "center_m", "observed")]
    left = data.copy()
    right = data.assign(center_m=data.center_m - 150)
    diff = left.merge(right, on=["date", "center_m"], suffixes=("_west", "_east"))
    diff["boundary"] = diff.center_m + 75
    rows = []
    for target, chain in [("G2", 5100), ("C7600", 7600), ("C8650", 8650)]:
        center = diff.boundary.iloc[np.argmin(abs(diff.boundary - chain))]
        both = diff[diff.boundary == center]
        for period, q in [
            ("all", both),
            ("2020", both[both.date.str.startswith("2020")]),
        ]:
            observed = q.observed_west - q.observed_east
            for model in models:
                pred = q[model + "_west"] - q[model + "_east"]
                rows.append(
                    {
                        "site": "sardoba",
                        "target": target,
                        "actual_center_m": center,
                        "period": period,
                        "model": model,
                        "rmse": float(np.sqrt(np.mean((pred - observed) ** 2))),
                        "n": len(q),
                        "forcing": "holdout simulation"
                        if model in ("season_5", "fixed_elastic")
                        else "observed forcing scenario"
                        if model.startswith("observed")
                        else "time only",
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(out / "mechanisms.csv", index=False)


def holdout_lag(out):
    stage = out.parent / "sardoba_stage4"
    with (
        np.load(stage / "sbas_2018-12-31.npz") as a,
        np.load(stage / "sbas_2020-04-30.npz") as b,
    ):
        dates = pd.DatetimeIndex(a["d"])
        end = pd.DatetimeIndex(b["d"])
        centers = a["c"]
        np.testing.assert_array_equal(centers, b["c"])
        early, late = a["y"], b["y"]
    source = pd.read_csv(stage / "observed_5.csv", parse_dates=["date"]).set_index(
        "date"
    )
    first = source.index[0]
    lo = dates >= first
    dates, early = dates[lo], early[lo]
    query = end > dates[-1]
    last = np.flatnonzero(end == dates[-1])[0]
    obs = late[query] - late[last]
    ahead = end[query]
    days = (dates - first).days.to_numpy() / 365.25
    time = (ahead - first).days.to_numpy() / 365.25
    water = source.pool_m.loc[: dates[-1]]
    # Forecast by holding the last 30-day-lagged water load available at issue.
    # As the lead increases, use water observations up to issue, then hold the last pool.
    ahead_load = water.reindex(ahead - pd.Timedelta(days=30), method="ffill")
    train_load = water.reindex(dates - pd.Timedelta(days=30), method="ffill").fillna(
        water.iloc[0]
    )
    lag_design = np.log1p(days)
    designs = {
        "zero": (np.ones((len(dates), 1)), np.ones((len(ahead), 1))),
        "log": (
            np.c_[np.ones_like(days), lag_design],
            np.c_[np.ones_like(time), np.log1p(time)],
        ),
        "log_season": (
            np.c_[
                np.ones_like(days),
                lag_design,
                np.sin(2 * np.pi * days),
                np.cos(2 * np.pi * days),
            ],
            np.c_[
                np.ones_like(time),
                np.log1p(time),
                np.sin(2 * np.pi * time),
                np.cos(2 * np.pi * time),
            ],
        ),
        "lag30_known_pool": (
            np.c_[np.ones_like(days), lag_design, train_load.values],
            np.c_[np.ones_like(time), np.log1p(time), ahead_load.values],
        ),
    }
    left = np.flatnonzero(np.diff(centers) == 150)
    bchain = centers[left] + 75
    checks = []
    for method, (x, y) in designs.items():
        pred = (y - x[-1]) @ np.linalg.lstsq(x, early, rcond=None)[0]
        for target, chain in [("G2", 5100), ("C7600", 7600), ("C8650", 8650)]:
            i = left[np.argmin(abs(bchain - chain))]
            error = (pred[:, i] - pred[:, i + 1]) - (obs[:, i] - obs[:, i + 1])
            for label, period in [
                ("all", ahead.year >= 2019),
                ("2020", ahead.year == 2020),
            ]:
                checks.append(
                    {
                        "site": "sardoba",
                        "target": target,
                        "actual_center_m": centers[i] + 75,
                        "period": label,
                        "model": method,
                        "rmse": float(np.sqrt(np.mean(error[period] ** 2))),
                        "n": int(period.sum()),
                        "forcing": "known before 2018-12-31",
                    }
                )
    path = out / "mechanisms.csv"
    result = pd.concat([pd.read_csv(path), pd.DataFrame(checks)], ignore_index=True)
    result.to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    orbit_check(args.downloads, args.out)
    mechanism(args.out)
    holdout_lag(args.out)
