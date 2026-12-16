"""Rolling-origin settlement forecasts with cutoff-specific Sentinel-1 inversions."""

import numpy as np
import pandas as pd
from sardoba_pair_inversion import solve_network
from sardoba_xie import exponential
from scipy.spatial import cKDTree

EVENT = np.datetime64("2020-05-01")
ORIGINS = np.array(
    ["2017-10-01", "2018-04-30", "2018-10-01", "2019-04-30", "2019-09-01", "2020-04-30"],
    dtype="datetime64[D]",
)
METHODS = (
    "persistence",
    "linear",
    "exponential",
    "anchored_exponential",
    "damped_local",
    "half_exponential",
    "recent_mean",
    "seasonal_residual",
)


def predict(dates, y, future):
    t = (dates - dates[0]).astype(float) / 365.25
    f = (future - dates[0]).astype(float) / 365.25
    joined = np.r_[t, f]
    elapsed = f - t[-1]
    results = {method: [] for method in METHODS}
    for column in y.T:
        model, _, _, _ = exponential(
            joined, np.r_[column, np.zeros(len(f))], np.arange(len(joined)) < len(t)
        )
        residual = column - model[: len(t)]
        trend = model[len(t) :] - model[len(t) - 1]
        local = t >= t[-1] - 0.5
        slope = np.polyfit(t[local], column[local], 1)[0]
        seasonal = np.c_[np.sin(2 * np.pi * joined), np.cos(2 * np.pi * joined)]
        coef = np.linalg.solve(
            seasonal[: len(t)].T @ seasonal[: len(t)] + 12 * np.eye(2),
            seasonal[: len(t)].T @ residual,
        )
        season = (seasonal[len(t) :] - seasonal[len(t) - 1]) @ coef
        for key, value in zip(
            METHODS,
            [
                np.full(len(f), column[-1]),
                np.polyval(np.polyfit(t, column, 1), f),
                model[len(t) :],
                column[-1] + trend,
                column[-1] + slope * (-np.expm1(-elapsed / 0.25)) * 0.25,
                column[-1] + 0.5 * trend,
                np.full(len(f), np.mean(column[-3:])),
                column[-1] + trend + season,
            ],
        ):
            results[key].append(value)
    return {name: np.array(values).T for name, values in results.items()}


def pair_series(cache, reference, cutoff=None):
    with np.load(cache) as p, np.load(reference) as b:
        dist, _ids = cKDTree(b["xy"][b["shore"]]).query(p["xy"])
        along, side = p["along_m"], p["side_m"]
        mask = (dist == 0) & (side >= 15) & (side < 65)
        bins = (along // 150).astype(int)
        for orbit in ("ASC", "DESC"):
            if str(p[orbit + "_source"]) != str(b[orbit + "_source"]):
                raise ValueError("Pair and SBAS lineage differ")
            early = p[orbit + "_dates"][p[orbit + "_pairs"][:, 1]] <= ORIGINS[0]
            vals, coh = p[orbit + "_los"][early], p[orbit + "_coh"][early]
            mask &= np.isfinite(vals).all(0) & (np.mean(coh, axis=0) >= 0.4)
        centres = []
        for index in np.unique(bins[mask]):
            cell = mask & (bins == index)
            if np.histogram(along[cell], bins=150 * index + np.arange(4) * 50)[0].min() >= 3:
                centres.append(index)
        selected = mask & np.isin(bins, centres)
        codes = np.searchsorted(centres, bins[selected])
        # The archive retains shoreline pixels. Use their common-mode reference
        # on each date and report this experiment separately from absolute settlement.
        series, vectors, dates = [], [], []
        for orbit in ("ASC", "DESC"):
            axis = p[orbit + "_dates"]
            pairs = p[orbit + "_pairs"]
            last = len(axis) if cutoff is None else np.searchsorted(axis, cutoff, side="right")
            use = (pairs[:, 1] < last) & (
                ~((axis[pairs[:, 0]] < EVENT) & (axis[pairs[:, 1]] >= EVENT))
                if cutoff is not None
                else True
            )
            values = p[orbit + "_los"][use][:, selected].astype(float)
            if not np.isfinite(values).all():
                raise ValueError("Missing observation on fixed shore sample")
            values -= np.median(values, axis=1, keepdims=True)
            series.append(solve_network(pairs[use], values, last, np.ones(use.sum())))
            vectors.append((p[orbit + "_vertical"][selected], p[orbit + "_east"][selected]))
            dates.append(axis[:last])
        a, d = dates
        i = np.flatnonzero((a >= d[0]) & (a <= d[-1]))
        right = np.searchsorted(d, a[i])
        left = np.searchsorted(d, a[i], side="right") - 1
        keep = (d[left] < EVENT) == (d[right] < EVENT)
        i, left, right = i[keep], left[keep], right[keep]
        w = ((a[i] - d[left]).astype(float) / np.maximum((d[right] - d[left]).astype(float), 1))[
            :, None
        ]
        asc = series[0][i]
        desc = (1 - w) * series[1][left] + w * series[1][right]
        (av, ae), (dv, de) = vectors
        v = -(de * (asc - asc[0]) - ae * (desc - desc[0])) / (av * de - dv * ae)
        signal = np.column_stack([v[:, codes == i].mean(1) for i in range(len(centres))])
        return a[i], signal, 150 * np.asarray(centres) + 75


def block_comparison(details, chosen):
    """Paired bootstrap that keeps adjacent shoreline cells and dates together."""
    obs = details.set_index(["method", "date", "s_m"])
    squared = (obs.prediction - obs.observed) ** 2
    rng = np.random.default_rng(127)
    rows = []
    for baseline in ("exponential", "persistence"):
        a = squared.loc[chosen].unstack().to_numpy()
        b = squared.loc[baseline].unstack().to_numpy()
        s = squared.loc[chosen].unstack().columns.to_numpy()
        spatial = [np.flatnonzero(s // 1200 == i) for i in np.unique(s // 1200)]
        temporal = [np.arange(i, min(i + 3, len(a))) for i in range(0, len(a), 3)]
        dist = []
        for _ in range(1000):
            i = np.concatenate(
                [temporal[j] for j in rng.integers(len(temporal), size=len(temporal))]
            )
            j = np.concatenate([spatial[j] for j in rng.integers(len(spatial), size=len(spatial))])
            idx = np.ix_(i, j)
            dist.append(np.sqrt(a[idx].mean()) - np.sqrt(b[idx].mean()))
        rows.append(
            [
                chosen,
                baseline,
                np.sqrt(a.mean()) - np.sqrt(b.mean()),
                *np.quantile(dist, [0.025, 0.975]),
            ]
        )
    return pd.DataFrame(rows, columns=["method", "baseline", "delta_rmse", "p025", "p975"])


def evaluate(name, dates, values, centres, training, out):
    scores, details = [], []
    for origin in ORIGINS:
        test = (dates > origin) & (dates <= origin + np.timedelta64(228, "D"))
        train_dates, train_values = training(origin)
        assert train_dates[-1] <= origin
        actual = values[test]
        for method, forecast in predict(train_dates, train_values, dates[test]).items():
            error = forecast - actual
            scores.append([origin, method, len(actual), len(centres), np.mean(error**2)])
            if origin == ORIGINS[-1]:
                for day, v, p in zip(dates[test], actual, forecast):
                    details.extend(zip([method] * len(v), [day] * len(v), centres, v, p))
    frame = pd.DataFrame(scores, columns=["origin", "method", "dates", "cells", "mse"])
    frame["rmse"] = np.sqrt(frame.mse)
    frame.to_csv(out / (name + "_folds.csv"), index=False)
    validation = frame[frame.origin < ORIGINS[-1]].groupby("method").mse.mean().pow(0.5)
    final = frame[frame.origin == ORIGINS[-1]].set_index("method").rmse
    summary = pd.DataFrame({"validation_rmse": validation, "holdout_rmse": final}).sort_values(
        "validation_rmse"
    )
    summary.to_csv(out / (name + "_scores.csv"))
    detail = pd.DataFrame(details, columns=["method", "date", "s_m", "observed", "prediction"])
    detail.to_csv(out / (name + "_holdout.csv"), index=False)
    block_comparison(detail, summary.index[0]).to_csv(
        out / (name + "_uncertainty.csv"), index=False
    )
    print(name, summary.to_string())
    return summary


def run(series, cache, reference, out):
    wide = pd.read_csv(series, parse_dates=["date"]).pivot(
        index="date", columns="s_m", values="obs"
    )
    dates, values = wide.index.to_numpy(dtype="datetime64[D]"), wide.to_numpy()
    evaluate(
        "absolute",
        dates,
        values,
        wide.columns,
        lambda t: (dates[dates <= t], values[dates <= t]),
        out,
    )
    dates, values, centres = pair_series(cache, reference)

    def training(origin):
        days, signal, ids = pair_series(cache, reference, origin)
        np.testing.assert_array_equal(ids, centres)
        return days, signal

    evaluate("shore_relative", dates, values, centres, training, out)
