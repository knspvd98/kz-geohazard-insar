"""Replay seasonal orbit caches and compare the same spatial statistic across dams."""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import dam_transfer as dt
import numpy as np
import pandas as pd
from sardoba_land import LAND, on_land
from sardoba_scan import BANK
from sardoba_sections import SITES as TARGETS
from scipy.spatial import cKDTree
from shapely.geometry import LineString


def sardoba(cache, start, end):
    tracks = {}
    b = pd.read_csv(BANK)
    for k in range(15, 116, 5):
        b[f"dry{k}"] = b.dry
    land = pd.read_csv(LAND)
    shore = cache["shore"].astype(bool)
    ref = cache["reference"].astype(bool)
    xy = cache["xy"][shore]
    for o in ["ASC", "DESC"]:
        dates = cache[o + "_dates"].astype("datetime64[D]")
        use = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
        edges = cache[o + "_edges"]
        ix = use[edges].all(1)
        inc = np.deg2rad(cache[o + "_incidence_deg"][shore])
        az = np.deg2rad(cache[o + "_look_az_deg"][shore])
        a = {
            "dates": dates[use],
            "edges": (use.cumsum() - 1)[edges[ix]],
            "pair_coh": cache[o + "_coh"][ix],
            "pair_los": cache[o + "_los"][ix],
            "pair_xy": cache["xy"],
            "ref": ref,
            "bg": cache["regular"].astype(bool) & ~shore & ~ref,
            "corridor": shore,
            "xy": xy,
            "vertical": np.cos(inc),
            "east": -np.sin(inc) * np.sin(az),
            "shore": np.ones(len(xy), bool),
            "resolved": np.ones(use.sum(), bool),
        }
        a = dt.prefix(a, o, end)
        a["land"] = on_land(xy, land)
        tracks[o] = a
    return tracks, b


def measured(tracks, b):
    comp, xy, d, u, c, span = dt.measure(tracks, b)
    if "land" in next(iter(tracks.values())):
        c[~tracks["ASC"]["land"]] = np.nan
    return comp, xy, d, u, c, span


def scan(s, r, valid, rate, size, shift, centers):
    bands = []
    for low in (15 + shift, 35 + shift, 75 - shift, 95 - shift):
        ids = np.flatnonzero(valid & (r >= low) & (r < low + 20))
        ids = ids[np.argsort(s[ids])]
        edges = np.searchsorted(
            s[ids], centers[:, None] + np.arange(-size, size + 1, 50)
        )
        ok = (np.diff(edges, axis=1) >= 3).all(1)
        a, j, k = edges[ok][:, [0, size // 50, -1]].T
        cum = np.r_[0, np.cumsum(rate[ids])]
        diff = np.full(len(centers), np.nan)
        diff[ok] = (cum[k] - cum[j]) / (k - j) - (cum[j] - cum[a]) / (j - a)
        bands.append(diff)
    return (bands[0] + bands[1] - bands[2] - bands[3]) / 2


def spatial(key, y, b, tracks, out):
    comp, xy, d, u, c, span = measured(tracks, b)
    s, r, dry = dt.geometry(xy, b)
    good = dry & (c >= 0.4) & np.isfinite(u).all(0)
    t = (d - d[0]).astype(float) / 365.25
    t -= t.mean()
    rate = t @ u / (t @ t)
    p = b[["east_m", "north_m"]].values
    normal = b[["normal_e", "normal_n"]].values
    edge = b[f"water{y}"].to_numpy() if f"water{y}" in b else np.full(len(b), np.nan)
    audit = {
        "site": key,
        "year": y,
        "component": comp,
        "length_m": b.s_m.iloc[-1],
        "simple": LineString(p).is_simple,
        "offset_intersections": sum(
            not LineString(p + normal * k).is_simple for k in (15, 55, 75, 115)
        ),
        "edge_known": np.isfinite(edge).mean() if f"water{y}" in b else np.nan,
        "edge_abs_median_m": np.nanmedian(abs(edge))
        if np.isfinite(edge).any()
        else np.nan,
        "n_dry": dry.sum(),
        "valid": good.sum(),
        "first": d[0],
        "last": d[-1],
        "n": len(d),
        "max_desc_span": span,
    }
    if len(tracks) == 2:
        dist, j = cKDTree(tracks["DESC"]["xy"]).query(xy)
        audit["match_p95_m"] = np.percentile(dist[good], 95)
        audit["unique_desc"] = len(np.unique(j[good]))
    tangent = np.diff(p, axis=0)
    folded = (np.diff(p + normal * 115, axis=0) * tangent).sum(1) <= 0
    starts = b.s_m.values[:-1][folded]
    safe = good.copy()
    for x in starts:
        safe &= abs(s - x) > 30
    centers = np.arange(150, b.s_m.iloc[-1] - 150, 25)
    raw = scan(s, r, good, rate, 150, 0, centers)
    filtered = scan(s, r, safe, rate, 150, 0, centers)
    out["filtered"].append(
        pd.DataFrame(
            {
                "site": key,
                "year": y,
                "center": centers,
                "original": raw,
                "filtered": filtered,
            }
        )
    )
    audit["base_centers"] = np.isfinite(raw).sum()
    audit["filtered_centers"] = np.isfinite(filtered).sum()
    if key != "sardoba" and len(tracks) == 1:
        resolved = next(iter(tracks.values()))["resolved"].astype(bool)
        tr = t[resolved] - t[resolved].mean()
        clean = scan(s, r, safe, tr @ u[resolved] / (tr @ tr), 150, 0, centers)
        if np.isfinite(clean).any():
            audit["qc_median_change"] = np.nanmedian(abs(clean - filtered))
    for x in starts:
        out["folds"].append({"site": key, "year": y, "start": x})
    out["audit"].append(audit)
    if key in ("sardoba", "vorosh"):
        short_series(key, y, b, tracks, out)
    for orbit, a in tracks.items():
        e = a["edges"]
        out["orbits"].append(
            {
                "site": key,
                "year": y,
                "orbit": orbit,
                "first": a["dates"][0],
                "last": a["dates"][-1],
                "n": len(a["dates"]),
                "pairs": len(e),
                "rank": np.linalg.matrix_rank(
                    np.eye(len(a["dates"]))[e[:, 1]] - np.eye(len(a["dates"]))[e[:, 0]]
                ),
                "unresolved": (a["resolved"] == 0).sum()
                if key != "sardoba"
                else np.nan,
                "max_gap_days": np.diff(a["dates"]).astype(int).max(),
                "coh_median": np.nanmedian(a["coh"][dt.geometry(a["xy"], b)[2]]),
            }
        )
    for length in (100, 150, 200):
        centers = np.arange(length, b.s_m.iloc[-1] - length, 25)
        for shift in (0, 5, 10):
            v = scan(s, r, good, rate, length, shift, centers)
            q = pd.DataFrame(
                {
                    "site": key,
                    "year": y,
                    "length": length,
                    "shift": shift,
                    "center": centers,
                    "contrast": v,
                }
            )
            q["rank"] = q.contrast.abs().rank(ascending=False, method="max")
            q["flag"] = (q["rank"] <= np.ceil(q.contrast.count() * 0.05)) & (
                q.contrast.abs() > 0
            )
            out["profiles"].append(q)
    if key == "vorosh":
        for channel, data in [("Up", (xy, d, u, c))] + [
            (o, (a["xy"], a["dates"], a["los"], a["coh"])) for o, a in tracks.items()
        ]:
            points, dates, values, coh = data
            along, offset, land = dt.geometry(points, b)
            means = []
            for lo in (15, 75):
                for left in (0, 50):
                    ids = (
                        land
                        & (coh >= 0.4)
                        & np.isfinite(values).all(0)
                        & (along >= left)
                        & (along < left + 50)
                        & (offset >= lo)
                        & (offset < lo + 40)
                    )
                    means.append(
                        values[:, ids].mean(1)
                        if ids.sum() >= 3
                        else np.full(len(dates), np.nan)
                    )
            short = means[1] - means[0] - means[3] + means[2]
            out["short"].append(
                pd.DataFrame(
                    {
                        "year": y,
                        "channel": channel,
                        "date": dates,
                        "contrast": short,
                        "near": means[1] - means[0],
                        "far": means[3] - means[2],
                    }
                )
            )
    return d, u


def models(d, dates, origin, rain, levels):
    all_dates = pd.DatetimeIndex(np.r_[d, dates])
    n = len(d)
    t = (all_dates - all_dates[0]).days.to_numpy() / 365.25
    # Forecast antecedent moisture with the in-sample mean daily rain after issue.
    x = rain.loc[: pd.Timestamp(origin)]
    x = x.reindex(pd.date_range(x.index.min(), all_dates.max())).fillna(x.mean())
    wet = x.ewm(halflife=30).mean().loc[all_dates].values
    seasonal = [t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]
    features = {
        "linear": [t],
        "season": seasonal,
        "log_time": [np.log1p(t * 365.25 / 30)],
        "rain": [t, wet],
        "ridge": seasonal + [wet],
    }
    if levels is not None:
        h = levels.loc[: pd.Timestamp(origin)]
        if len(h) > 2 and h.index[0] <= all_dates[0]:
            ht = h.reindex(all_dates, method="ffill").values
            features["level"] = [t, ht]
            # Continue reservoir volume by the previous year's change, using past scenes only.
            vol = levels.attrs["volume"].loc[: pd.Timestamp(origin)]
            prev = all_dates[n - 1 :] - pd.DateOffset(years=1)
            if prev[0] >= vol.index[0]:
                projected = vol.reindex(all_dates, method="ffill").values.copy()
                analog = vol.reindex(prev, method="ffill").values
                projected[n:] = projected[n - 1] + analog[1:] - analog[0]
                features["volume"] = [t, projected]
    for model, cols in features.items():
        X = np.column_stack(cols)
        X = (X - X[:n].mean(0)) / np.maximum(X[:n].std(0), 1e-8)
        if model == "ridge":
            weights = np.linalg.solve(X[:n].T @ X[:n] + np.eye(X.shape[1]) * n, X[:n].T)
        else:
            weights = np.linalg.pinv(X[:n])
        yield model, (X[n:] - X[n - 1]) @ weights


def forecast(key, y, b, tracks, end, origin, rain, levels, out):
    sub = {o: dt.prefix(a, o, origin) for o, a in tracks.items()}
    _, xy, d, u, c, _ = measured(sub, b)
    _, _, dates, z, _, _ = measured(tracks, b)
    base = np.flatnonzero(dates == d[-1])[0]
    test = dates > np.datetime64(origin)
    s, r, dry = dt.geometry(xy, b)
    good = dry & (c >= 0.4) & np.isfinite(u).all(0)
    weights = dict(models(d, dates[test], origin, rain, levels))
    if key in ("vorosh", "sardoba"):
        center = 50 if key == "vorosh" else 5100
        masks = [
            good & (s >= left) & (s < left + 50) & (r >= lo) & (r < lo + 40)
            for lo in (15, 75)
            for left in (center - 50, center)
        ]
        if min(m.sum() for m in masks) >= 3:

            def contrast(values):
                a, b1, c1, d1 = [values[:, m].mean(1) for m in masks]
                return b1 - a - d1 + c1

            truth = contrast(z)
            train = contrast(u)
            out["short_forecast"].append(
                pd.DataFrame(
                    dict(
                        site=key,
                        year=y,
                        cutoff=origin,
                        last_train=d[-1],
                        date=dates[test],
                        observed=truth[test] - truth[base],
                        zero=0.0,
                        **{m: w @ train for m, w in weights.items()},
                    )
                )
            )
        if key == "vorosh":
            return
    for band, lo in [("near", 15), ("far", 75)]:
        for left in np.arange(0, b.s_m.iloc[-1] - 149, 150):
            use = good & (s >= left) & (s < left + 150) & (r >= lo) & (r < lo + 40)
            if min(np.histogram(s[use], left + np.arange(4) * 50)[0]) < 3:
                continue
            train = u[:, use].mean(1)
            obs = (z[test][:, use] - z[base, use]).mean(1)
            out["forecast"].append(
                pd.DataFrame(
                    dict(
                        site=key,
                        year=y,
                        cutoff=origin,
                        last_train=d[-1],
                        date=dates[test],
                        band=band,
                        left=left,
                        observed=obs,
                        zero=0.0,
                        **{m: w @ train for m, w in weights.items()},
                    )
                )
            )


def slope_ci(t, v):
    """Moving blocks of three residuals, conditional on the selected pixels."""
    t = (t - t[0]).astype(float) / 365.25
    t -= t.mean()
    slope = t @ v / (t @ t)
    residual = v - v.mean() - slope * t
    rng = np.random.default_rng(42)
    idx = (
        rng.integers(len(t), size=(2000, (len(t) + 2) // 3, 1)) + np.arange(3)
    ) % len(t)
    draws = slope + residual[idx.reshape(2000, -1)[:, : len(t)]] @ t / (t @ t)
    return slope, *np.quantile(draws, [0.025, 0.975])


def short_series(key, y, b, tracks, out):
    _comp, xy, d, u, c, _ = measured(tracks, b)
    along, r, dry = dt.geometry(xy, b)
    for center in [50] if key == "vorosh" else TARGETS:
        ids = [
            dry
            & (c >= 0.4)
            & np.isfinite(u).all(0)
            & (along >= s)
            & (along < s + 50)
            & (r >= lo)
            & (r < lo + 40)
            for lo in (15, 75)
            for s in (center - 50, center)
        ]
        if min(i.sum() for i in ids) < 3:
            continue
        v = np.array([u[:, i].mean(1) for i in ids])
        diff = v[1] - v[0] - v[3] + v[2]
        rate, l, h = slope_ci(d, diff)
        out["matched_short"].append(
            {
                "site": key,
                "year": y,
                "center": center,
                "last": d[-1],
                "min_px": min(i.sum() for i in ids),
                "rate": rate,
                "low": l,
                "high": h,
            }
        )
    if key == "sardoba":
        ids = [
            dry
            & (c >= 0.4)
            & np.isfinite(u).all(0)
            & (along >= s)
            & (along < s + 150)
            & (r >= lo)
            & (r < lo + 20)
            for lo in (15, 35, 75, 95)
            for s in (4950, 5100)
        ]
        if min(i.sum() for i in ids) >= 3:
            v = np.array([u[:, i].mean(1) for i in ids])
            diff = (v[1] - v[0] + v[3] - v[2] - v[5] + v[4] - v[7] + v[6]) / 2
            for label, mask in [
                ("season", np.ones(len(d), bool)),
                ("last90", d >= d[-1] - np.timedelta64(90, "D")),
            ]:
                if mask.sum() < 5:
                    continue
                rate, l, h = slope_ci(d[mask], diff[mask])
                out["g2"].append(
                    {
                        "year": y,
                        "window": label,
                        "last": d[-1],
                        "n": mask.sum(),
                        "rate": rate,
                        "low": l,
                        "high": h,
                    }
                )


def fixed_vorosh(z, plan, dest):
    records = []
    for y in dt.SEASONS["vorosh"]:
        b = dt.bank_for("vorosh", y)
        tracks = {
            o.orbit: dict(np.load(io.BytesIO(z.read(o.cache)), allow_pickle=False))
            for o in plan.itertuples()
            if o.site == "vorosh" and o.year == y
        }
        _, xy, d, u, c, _ = measured(tracks, b)
        s, r, land = dt.geometry(xy, b)
        ok = land & (c >= 0.4) & np.isfinite(u).all(0)
        if records:
            np.testing.assert_array_equal(xy, records[0][0])
        for track in tracks.values():
            np.testing.assert_array_equal(xy, track["xy"])
        records.append((xy, y, d, u, ok, tracks))
    same = np.logical_and.reduce([record[4] for record in records])
    ids = [
        same & (s >= j) & (s < j + 50) & (r >= lo) & (r < lo + 40)
        for lo in (15, 75)
        for j in (0, 50)
    ]
    data = []
    for xy, y, d, u, _, tracks in records:
        for k, dates, values in [("Up", d, u)] + [
            (o, a["dates"], a["los"]) for o, a in tracks.items()
        ]:
            m = [values[:, i].mean(1) for i in ids]
            v = m[1] - m[0] - m[3] + m[2]
            for label, mask in [
                ("full", np.ones(len(dates), bool)),
                (
                    "common",
                    (dates >= np.datetime64(f"{y}-06-22"))
                    & (dates <= np.datetime64(f"{y + 1}-02-12")),
                ),
            ]:
                data.append(
                    [
                        y,
                        k,
                        label,
                        dates[mask][-1],
                        mask.sum(),
                        *[i.sum() for i in ids],
                        *slope_ci(dates[mask], v[mask]),
                    ]
                )
    pd.DataFrame(
        data,
        columns=[
            "year",
            "component",
            "span",
            "last",
            "n",
            "near1",
            "near2",
            "far1",
            "far2",
            "rate",
            "low",
            "high",
        ],
    ).to_csv(dest / "fixed_vorosh.csv", index=False)


def persistence(p, dest):
    data = []
    for site, f in p.groupby("site"):
        for label, g in [("primary", f.query("length==150 and shift==0")), ("all", f)]:
            a = g.pivot(
                index="center", columns=["year", "length", "shift"], values="contrast"
            ).dropna()
            stable = (a.min(axis=1) > 0) | (a.max(axis=1) < 0)
            data.append(
                [
                    site,
                    label,
                    len(a),
                    stable.sum(),
                    (a.min(axis=1) > 0).sum(),
                    (a.max(axis=1) < 0).sum(),
                ]
            )
    pd.DataFrame(
        data, columns=["site", "test", "eligible", "stable", "positive", "negative"]
    ).to_csv(dest / "persistence.csv", index=False)


def summarize(dest):
    df = pd.read_csv(dest / "forecast.csv").dropna(subset=["observed"])
    assert ((df.last_train <= df.cutoff) & (df.cutoff < df.date)).all()
    models = [
        "zero",
        "linear",
        "season",
        "log_time",
        "rain",
        "ridge",
        "level",
        "volume",
    ]
    errors = df[models].sub(df.observed, axis=0) ** 2
    seasonal = np.sqrt(errors.groupby([df.site, df.year]).mean())
    seasonal.to_csv(dest / "seasonal_rmse.csv")
    pooled = np.sqrt(errors.groupby(df.site).mean())
    pooled.to_csv(dest / "rmse.csv")
    rng = np.random.default_rng(42)
    boot = []
    for key, frame in df.groupby("site"):
        # Resample whole seasons so that neighbouring cells and dates stay together.
        e = errors.loc[frame.index]
        sums = e.groupby(frame.year).sum().values
        n = frame.groupby("year").size().values
        ids = rng.integers(len(n), size=(5000, len(n)))
        score = np.sqrt(sums[ids].sum(1) / n[ids].sum(1)[:, None])
        for i, m in enumerate(models[1:], 1):
            if frame[m].isna().any():
                continue
            lo, hi = np.quantile(score[:, i] - score[:, 0], [0.025, 0.975])
            boot.append(
                [
                    key,
                    m,
                    len(n),
                    len(frame),
                    pooled.loc[key, m] - pooled.loc[key, "zero"],
                    lo,
                    hi,
                ]
            )
    pd.DataFrame(
        boot, columns=["site", "model", "seasons", "n", "delta", "low", "high"]
    ).to_csv(dest / "uncertainty.csv", index=False)
    p = pd.read_csv(dest / "profiles.csv")
    persistence(p, dest)
    sensitivity = []
    for (site, length, shift), group in p.groupby(["site", "length", "shift"]):
        pairs = group.merge(
            group.assign(year=group.year - 1),
            on=["year", "center"],
            suffixes=("", "_next"),
        ).dropna(subset=["contrast", "contrast_next"])
        same = pairs.contrast * pairs.contrast_next > 0
        sensitivity.append(
            [
                site,
                length,
                shift,
                group.contrast.count(),
                len(pairs),
                pairs.flag.sum(),
                (pairs.flag & pairs.flag_next & same).sum(),
            ]
        )
    pd.DataFrame(
        sensitivity,
        columns=["site", "length", "shift", "valid", "common", "verified", "repeat"],
    ).to_csv(dest / "repeat.csv", index=False)
    q = p.query('site=="sardoba" and center in [5100,5150,7600,8650]').copy()
    q.to_csv(dest / "targets.csv", index=False)
    primary = p.query("length==150 and shift==0").dropna(subset=["contrast"])
    stability = []
    for (site, year), a in primary.groupby(["site", "year"]):
        scores = (
            p[(p.site == site) & (p.year == year)]
            .pivot(index="center", columns=["length", "shift"], values="contrast")
            .reindex(a.center)
        )
        counts = scores.count(axis=1)
        consistent = (scores.mul(a.set_index("center").contrast, axis=0) > 0).sum(
            axis=1
        )
        for row in a.itertuples():
            if row.flag or (site == "sardoba" and row.center in TARGETS):
                stability.append(
                    [
                        site,
                        year,
                        row.center,
                        row.contrast,
                        row.flag,
                        counts[row.center],
                        consistent[row.center],
                        scores.loc[row.center].min(),
                        scores.loc[row.center].max(),
                    ]
                )
    pd.DataFrame(
        stability,
        columns=[
            "site",
            "year",
            "center",
            "rate",
            "flag",
            "supported",
            "same_sign",
            "min",
            "max",
        ],
    ).to_csv(dest / "stability.csv", index=False)


def run(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    z = ZipFile(folder / "dam_transfer_merged/dam_transfer.zip")
    plan = pd.read_csv(z.open("inputs/orbits.csv"))
    status = pd.read_csv(z.open("status.csv"))
    out = {
        k: []
        for k in [
            "filtered",
            "short_forecast",
            "audit",
            "orbits",
            "profiles",
            "forecast",
            "short",
            "matched_short",
            "g2",
            "folds",
        ]
    }
    for row in status.itertuples():
        key, y = row.site, row.year
        print(key, y, flush=True)
        for name in [key + ".csv", key + "_weather.csv"]:
            assert z.read("inputs/" + name) == (dt.DATA / name).read_bytes()
        b = dt.bank_for(key, y)
        tracks = {
            o.orbit: dict(np.load(io.BytesIO(z.read(o.cache)), allow_pickle=False))
            for o in plan.itertuples()
            if o.site == key and o.year == y
        }
        spatial(key, y, b, tracks, out)
        if pd.isna(row.test_cells_dates) and key != "vorosh":
            continue
        rain = pd.read_csv(
            z.open(f"inputs/{key}_weather.csv"), index_col="time", parse_dates=True
        ).precipitation_sum
        end = dt.window(key, y)[1]
        origin = np.datetime64(end) - np.timedelta64(
            90 if key == "vorosh" else int(row.horizon_days), "D"
        )
        forecast(key, y, b, tracks, end, origin, rain, None, out)
    fixed_vorosh(z, plan, dest)
    cache = dict(np.load(folder / "sardoba_absolute_pairs.npz", allow_pickle=False))
    rain = pd.read_csv(
        folder / "sardoba_stage1_era5_meteo.csv", index_col="date", parse_dates=True
    ).precip_mm
    h = pd.read_csv(
        folder / "sardoba_stage1_water_load (2).csv", index_col="date", parse_dates=True
    ).water_level_m.sort_index()
    h.attrs["volume"] = pd.read_csv(
        folder / "sardoba_stage1_water_load (2).csv", index_col="date", parse_dates=True
    ).volume_km3.sort_index()
    for y in range(2015, 2020):
        try:
            tracks, b = sardoba(cache, f"{y}-06-01", f"{y + 1}-03-31")
            spatial("sardoba", y, b, tracks, out)
            end = f"{y + 1}-03-31"
            forecast(
                "sardoba",
                y,
                b,
                tracks,
                end,
                np.datetime64(end) - np.timedelta64(90, "D"),
                rain,
                h,
                out,
            )
        except ValueError as exc:
            if "Insufficient network" not in str(exc):
                raise
            print("Sardoba", y, exc, flush=True)
    tracks, b = sardoba(cache, "2019-06-01", "2020-04-30")
    short_series("sardoba", 2020, b, tracks, out)
    for k, rows in out.items():
        (
            pd.DataFrame(rows)
            if k in ["audit", "orbits", "matched_short", "g2", "folds"]
            else pd.concat(rows)
        ).to_csv(dest / f"{k}.csv", index=False)

    summarize(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--folder", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    run(args.folder, args.dest)
