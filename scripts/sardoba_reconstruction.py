"""Integrate archived Sardoba physics and replay cutoff-specific forecasts."""
import argparse
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from sardoba_absolute_replay import HORIZON, ORIGINS, invert_at, prepare
from sardoba_forecast import predict


def table(root, archive, member):
    with ZipFile(root / f"Sardoba_{archive}.zip") as bundle, bundle.open(member) as stream:
        return pd.read_csv(stream)


def load_features(water, dates, origin, tau, observed_future=False):
    """Sample-and-hold optical head and its first-order delayed response."""
    date = water.date.to_numpy(dtype="datetime64[D]")
    head = water.AW3D30.to_numpy()
    available = (date <= dates[-1]) & (observed_future | (date <= origin))
    date, head = date[available], head[available]
    if not len(date):
        raise ValueError("No optical levels available")
    lag = np.empty(len(date))
    lag[0] = head[0]
    for j in range(1, len(date)):
        lag[j] = head[j - 1] + (lag[j - 1] - head[j - 1]) * np.exp(
            -(date[j] - date[j - 1]).astype(float) / tau
        )
    ix = np.maximum(np.searchsorted(date, dates, side="right") - 1, 0)
    elapsed = np.maximum((dates - date[ix]).astype(float), 0)
    delayed = head[ix] + (lag[ix] - head[ix]) * np.exp(-elapsed / tau)
    return np.column_stack([head[ix], delayed])


def physical_forecasts(water, dates, y, future, origin, base):
    joined = np.r_[dates, future]
    usable = dates >= np.datetime64(water.date.iloc[0], "D")
    baseline = predict(dates, y, dates[usable])["anchored_exponential"]
    residual = y[usable] - baseline
    options = {}
    for tau in (30, 90, 180):
        x = load_features(water, joined, origin, tau)
        xo = load_features(water, joined, origin, tau, observed_future=True)
        train = x[:len(dates)][usable]
        for count, name in ((1, "direct_head"), (2, f"direct_delayed_{tau}d")):
            if count == 1 and tau != 30:
                continue
            features = train[:, :count]
            centered = features - features.mean(axis=0)
            # Fixed regularization limits extrapolation when head and lag covary.
            coef = np.linalg.solve(centered.T @ centered + 25 * np.eye(count),
                                   centered.T @ residual)
            for suffix, values in (("", x), ("_observed_forcing", xo)):
                delta = values[len(dates):, :count] - values[len(dates)-1, :count]
                options[name + suffix] = base + delta @ coef
    return options


def inspection(dates, y, centers, origin):
    """Rank adjacent cells and charge the union of their lengths to the budget."""
    left = np.flatnonzero(np.diff(centers) == 150)
    boundary = centers[left] + 75
    dt = (dates - dates[-1]).astype(float)
    recent = dt >= -90
    if recent.sum() < 4:
        raise ValueError("Insufficient recent epochs for inspection")
    contrasts = y[:, left] - y[:, left + 1]
    short = np.polyfit(dt[recent], contrasts[recent], 1)[0] * 90
    long = contrasts[-1] - contrasts[0]
    target = np.argmin(np.abs(boundary - 5110.76))
    if abs(boundary[target] - 5110.76) > 75:
        raise ValueError("No adjacent supported cells near G2")
    for name, values in (("cumulative", long), ("recent_90d", short)):
        covered = set()
        for rank, ix in enumerate(np.argsort(-np.abs(values), kind="stable"), 1):
            covered.update((left[ix], left[ix] + 1))
            yield dict(origin=origin, last_epoch=dates[-1], method=name, rank=rank,
                       boundary_m=boundary[ix], contrast_mm=values[ix],
                       coverage_m=len(covered) * 150, support_m=len(centers) * 150,
                       percent=100 * len(covered) / len(centers), g2_boundary=ix == target)


def run(archives, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    water = table(archives, "Xie", "results/storage.csv").sort_values("date")
    fs = table(archives, "FS_design", "results/design_fs.csv")
    xie = pd.read_csv(archives / "Sardoba_Fig13_FS.csv")
    fs.to_csv(out / "stability_scenarios.csv", index=False)
    xie.to_csv(out / "published_stability_comparison.csv", index=False)
    for archive, member, dest in [
        ("Xie", "results/daily.csv", "april_weather"),
        ("unloading_review", "run4/transfer.csv", "elastic_orbit_transfer"),
        ("unloading_review", "run4/sensitivity.csv", "elastic_sensitivity"),
        ("final_check", "boundary_april.csv", "last_pairs_g2"),
        ("multiscale", "target_metrics.csv", "multiscale_targets"),
        ("G2_90d_contrast", "results/g2_windows.csv", "local_contrasts"),
    ]:
        table(archives, archive, member).to_csv(out / f"{dest}.csv", index=False)
    water.to_csv(out / "water_storage.csv", index=False)
    with np.load(cache) as archive:
        prepared = prepare(archive, ORIGINS[0])

    @lru_cache(maxsize=None)
    def solve(cutoff):
        print(f"SBAS through {cutoff}", flush=True)
        return invert_at(prepared, cutoff)

    centers = np.array([center for center, _ in prepared[2]])
    records, detail, screening = [], [], []
    january = np.datetime64("2020-01-31")
    for origin in sorted(set(ORIGINS.tolist() + [january.tolist()])):
        origin = np.datetime64(origin)
        dates, y = solve(origin)
        screening.extend(inspection(dates, y, centers, origin))
        for horizon in (90, int(HORIZON.astype(int))):
            if horizon != 90 and origin == january:
                continue
            end = origin + np.timedelta64(horizon, "D")
            actual_dates, actual = solve(end)
            if dates[0] != actual_dates[0]:
                raise ValueError("Displacement reference epoch changed")
            future = actual_dates > origin
            actual_dates, actual = actual_dates[future], actual[future]
            forecasts = predict(dates, y, actual_dates)
            forecasts.update(physical_forecasts(
                water, dates, y, actual_dates, origin, forecasts["anchored_exponential"]
            ))
            for method, forecast in forecasts.items():
                error = forecast - actual
                records.append((origin, horizon, dates[-1], actual_dates[-1], method,
                                *error.shape, np.mean(error ** 2)))
                if origin in (january, ORIGINS[-1]):
                    detail.extend((origin, horizon, method, date, center, obs, pred)
                                  for date, observation, prediction in
                                  zip(actual_dates, actual, forecast)
                                  for center, obs, pred in zip(centers, observation, prediction))
    scores = pd.DataFrame(records, columns=[
        "origin", "horizon_days", "last_train", "last_test", "method", "dates", "cells", "mse"
    ])
    scores["rmse_mm"] = np.sqrt(scores.mse)
    scores.to_csv(out / "forecast_scores.csv", index=False)
    pd.DataFrame(detail, columns=[
        "origin", "horizon_days", "method", "date", "chainage_m", "observed_mm", "predicted_mm",
    ]).to_csv(out / "forecast_holdouts.csv", index=False)
    holdouts = pd.read_csv(out / "forecast_holdouts.csv")
    pair = holdouts[holdouts.chainage_m.isin([5025, 5175])]
    contrast = pair.pivot(
        index=["origin", "horizon_days", "method", "date"], columns="chainage_m",
        values=["observed_mm", "predicted_mm"],
    )
    g2 = pd.DataFrame({
        "observed_mm": contrast["observed_mm"][5025] - contrast["observed_mm"][5175],
        "predicted_mm": contrast["predicted_mm"][5025] - contrast["predicted_mm"][5175],
    })
    g2.to_csv(out / "forecast_g2.csv")
    pd.DataFrame(screening).to_csv(out / "inspection.csv", index=False)
    with cache.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    (out / "cache_sha256.txt").write_text(f"{checksum}  {cache.name}\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archives", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.archives, args.cache, args.out)
