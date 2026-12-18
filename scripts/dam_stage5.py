"""Replay archived interferograms by cutoff and compare inspection budgets."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import dam_transfer as dt
import numpy as np
import pandas as pd
from run_sbas_2d import invert_sbas
from sardoba_multiscale import percentile, profiles
from sardoba_replay import mean_coh
from shapely import LineString, line_locate_point, points

AXES = json.loads((dt.DATA / "stage5_axes.json").read_text())
THRESHOLDS = (0.40, 0.70)
HORIZONS = (180, 120, 90, 60, 30, 7, 1)
DAYS = np.timedelta64(1, "D")
FULL = "season"
RECENT = "90d"
METHODS = ("speed", "adjacent", "multiscale", "agreement", "previous")
ROOT = Path(__file__).resolve().parents[1]
PRESEASON = {"sardoba": "06-01", "vorosh": "03-15"}


def track_from_sardoba(cache, orbit):
    return {
        "dates": cache[orbit + "_dates"].astype("datetime64[D]"),
        "edges": cache[orbit + "_edges"],
        "pair_coh": cache[orbit + "_coh"],
        "pair_los": cache[orbit + "_los"],
        "pair_xy": cache["xy"],
        "ref": cache["reference"].astype(bool),
        "bg": cache["regular"].astype(bool) & ~cache["shore"] & ~cache["reference"],
        "corridor": cache["shore"].astype(bool),
    }


def stack(zipfile, member):
    with np.load(io.BytesIO(zipfile.read(member)), allow_pickle=False) as data:
        return dict(data)


def solve(track, start, stop, project_plane=True):
    dates = track["dates"].astype("datetime64[D]")
    eligible = (dates >= np.datetime64(start)) & (dates <= np.datetime64(stop))
    edges = track["edges"]
    pair_mask = eligible[edges].all(1)
    if not pair_mask.any():
        raise ValueError("no_pairs")
    used_edges = edges[pair_mask]
    idx = np.unique(used_edges)
    dates = dates[idx]
    if len(dates) < 4:
        raise ValueError("fewer_than_four_epochs")
    if (dates[-1] - dates[0]) / DAYS < 30:
        raise ValueError("span_under_30d")
    edges = np.searchsorted(idx, used_edges)
    coh = mean_coh(track["pair_coh"][pair_mask])
    ref = track["ref"] & (coh >= 0.45)
    bg = track["bg"] & (coh >= 0.45)
    corridor = track["corridor"]
    take = corridor | bg | ref
    xy = track["pair_xy"][take]
    ref, bg = ref[take], bg[take]
    obs = track["pair_los"][np.ix_(pair_mask, take)].copy()
    if ref.sum() < 15 or (np.isfinite(obs[:, ref]).sum(1) < 15).any():
        raise ValueError("insufficient_reference")
    obs -= np.nanmedian(obs[:, ref], axis=1)[:, None]
    disp, _ = invert_sbas(
        obs[:, None, :], edges, len(dates), coh[take][None, :] >= 0.22
    )
    disp = disp[:, 0].astype(float)
    finite = np.isfinite(disp).all(0)
    ref &= finite
    bg &= finite
    if ref.sum() < 15 or bg.sum() < 150:
        raise ValueError("insufficient_connected_background")
    uncorrected = disp - np.median(disp[:, ref], axis=1)[:, None]
    design = np.c_[np.ones(len(xy)), (xy - np.mean(xy, axis=0)) / 1000]
    if project_plane:
        coef = np.linalg.lstsq(design[bg], disp[:, bg].T, rcond=None)[0]
        disp -= (design @ coef).T
    disp -= np.median(disp[:, ref], axis=1)[:, None]
    d = (dates - dates[0]) / DAYS / 365.25
    t = d - d.mean()
    ids = corridor[take]
    return {
        "dates": dates,
        "n_pairs": int(pair_mask.sum()),
        "xy": xy[ids],
        "coh": coh[corridor],
        "raw_rate": (t @ uncorrected / (t @ t))[ids],
        "rate": (t @ disp / (t @ t))[ids],
        "bg_rate": float(np.median((t @ uncorrected[:, bg]) / (t @ t))),
        "disp": disp[:, ids],
        "direct": obs[:, ids],
        "pair_coh": track["pair_coh"][np.ix_(pair_mask, corridor)],
        "edges": edges,
    }


def geometry(site, year):
    if site in AXES:
        a = AXES[site]
        return LineString(a["vertices"]), a["epsg"], a["type"], a["date"]
    bank = dt.bank_for(site, year)
    return (
        LineString(bank[["east_m", "north_m"]].values),
        dt.config(site)["epsg"],
        "embankment" if site in dt.TAILINGS else "shoreline",
        None,
    )


def land_mask(data, xy):
    green, nir, scl = data

    def sample(arr):
        x, y = arr["x"], arr["y"]
        i = np.rint((xy[:, 0] - x[0]) / (x[1] - x[0])).astype(int)
        j = np.rint((xy[:, 1] - y[0]) / (y[1] - y[0])).astype(int)
        ok = (i >= 0) & (i < len(x)) & (j >= 0) & (j < len(y))
        out = np.full(len(i), np.nan)
        out[ok] = arr["z"][j[ok], i[ok]]
        return out

    g, n, c = map(sample, (green, nir, scl))
    return np.isin(c, [4, 5, 7]) & (g < n)


def spatial(site, year, solved, axis, threshold, optics):
    short = site == "vorosh"
    width = 25 if short else 150
    grid = np.arange(width / 2, axis.length - width / 2 + 1e-8, 5 if short else 25)
    frame = pd.DataFrame({"center": grid})
    components = {}
    for orbit, sol in solved.items():
        xy = sol["xy"]
        p = points(xy)
        along = line_locate_point(axis, p)
        seg = np.diff(np.asarray(axis.coords), axis=0)
        cumulative = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
        k = np.clip(
            np.searchsorted(cumulative, along, side="right") - 1, 0, len(seg) - 1
        )
        xy0 = np.asarray(axis.coords)[k]
        delta = xy - xy0
        side = (seg[k, 0] * delta[:, 1] - seg[k, 1] * delta[:, 0]) / np.linalg.norm(
            seg[k], axis=1
        )
        if site in optics:
            dry = land_mask(optics[site], xy)
            if short:
                side = np.abs(side)
                eligible = dry & (side <= 10)
            else:
                eligible = dry & (side >= 15) & (side < 115)
        else:
            along, side, dry = dt.geometry(xy, dt.bank_for(site, year))
            eligible = dry & (side >= 15) & (side < 115)
        use = eligible & (sol["coh"] >= threshold) & np.isfinite(sol["rate"])
        a, b, v, uncorrected = (
            along[use],
            side[use],
            sol["rate"][use],
            sol["raw_rate"][use],
        )
        count = []
        result = []
        for c in grid:
            mid = abs(a - c) < width / 2
            if not short:
                mid &= b < 65
            if short:
                lo, hi = a < c - width / 2, a >= c + width / 2
            else:
                lo = (a >= c - 1.5 * width) & (a < c - width / 2) & (b < 65)
                hi = (a < c + 1.5 * width) & (a >= c + width / 2) & (b < 65)
            ns = [mask.sum() for mask in (mid, lo, hi)]
            count.append(ns[0])
            if ns[0] < 2:
                result.append([np.nan] * 4)
                continue
            midval = np.median(v[mid])
            result.append(
                [
                    midval,
                    midval - (np.median(v[lo]) + np.median(v[hi])) / 2
                    if min(ns) >= 2
                    else np.nan,
                    np.median(v[hi]) - np.median(v[lo]) if min(ns) >= 2 else np.nan,
                    np.median(uncorrected[mid])
                    - (np.median(uncorrected[lo]) + np.median(uncorrected[hi])) / 2
                    if min(ns) >= 2
                    else np.nan,
                ]
            )
        r = np.asarray(result)
        components[orbit] = r
        frame[orbit + "_n"] = count
        frame[orbit + "_rate"] = r[:, 0]
        frame[orbit + "_contrast"] = r[:, 1]
        frame[orbit + "_raw_contrast"] = r[:, 3]
        if not short:
            ps = profiles(a, b, np.repeat(v[:, None], 3, axis=1), grid, 0, 0)
            feats = (
                ps[["difference", "curvature", "local_contrast"]]
                .abs()
                .groupby(ps.width_m)
                .transform(percentile)
            )
            ensemble = feats.mean(axis=1, skipna=False)
            scores = (
                ensemble.groupby(ps.center_m)
                .median()
                .where(ensemble.groupby(ps.center_m).count() >= 3)
            )
            frame[orbit + "_multiscale"] = scores.reindex(grid).values
    if not components:
        return frame
    # Require all available orbits for comparisons and use ranks to combine magnitudes.
    for j, m in enumerate(("speed", "contrast", "adjacent")):
        frame[m] = np.mean(
            [percentile(np.abs(r[:, j])) for r in components.values()], axis=0
        )
    if not short:
        frame["multiscale"] = frame[[o + "_multiscale" for o in solved]].mean(
            axis=1, skipna=False
        )
    if set(solved) == {"ASC", "DESC"}:
        a, d = [components[o][:, 1] for o in ("ASC", "DESC")]
        frame["agreement"] = np.where(
            np.isfinite(a * d),
            np.where(a * d > 0, np.minimum(abs(a), abs(d)), 0),
            np.nan,
        )
    return frame


def cutoffs(site, year, lo, hi):
    bounds = pd.date_range(lo, hi, freq="ME").strftime("%Y-%m-%d").tolist()
    end = {"sardoba": "2020-04-30", "vorosh": "2024-03-29"}.get(site)
    values = set(bounds + [hi])
    if (
        end
        and str(year) in ("2019", "2023")
        and (site, year) in (("sardoba", 2019), ("vorosh", 2023))
    ):
        for d in HORIZONS:
            t = np.datetime64(end) + DAYS - d * DAYS
            if lo <= str(t) <= hi:
                values.add(str(t))
    return sorted(values)


def process(name, site, year, tracks, lo, hi, optics, features, coverage):
    axis, _epsg, kind, optical_date = geometry(site, year)
    for cutoff in cutoffs(site, year, lo, hi):
        for window in (FULL, RECENT):
            begin = (
                lo
                if window == FULL
                else max(lo, str(np.datetime64(cutoff) - 89 * DAYS))
            )
            solved = {}
            for orbit, a in tracks.items():
                rec = {
                    "source": name,
                    "site": site,
                    "year": year,
                    "cutoff": cutoff,
                    "window": window,
                    "orbit": orbit,
                    "start": begin,
                    "axis": kind,
                    "axis_length": axis.length,
                }
                try:
                    if optical_date and cutoff < optical_date:
                        raise ValueError("axis_image_after_cutoff")
                    sol = solve(a, begin, cutoff)
                    solved[orbit] = sol
                    rec.update(
                        status="ok",
                        last=str(sol["dates"][-1]),
                        dates=len(sol["dates"]),
                        pairs=sol["n_pairs"],
                        background_rate=sol["bg_rate"],
                    )
                except ValueError as exc:
                    rec.update(status=str(exc))
                coverage.append(rec)
            if set(solved) != set(tracks):
                continue
            # A stale summer result cannot be called an updated winter observation.
            age = max(
                (np.datetime64(cutoff) - a["dates"][-1]) / DAYS for a in solved.values()
            )
            for threshold in THRESHOLDS:
                f = spatial(site, year, solved, axis, threshold, optics)
                f = f.assign(
                    source=name,
                    site=site,
                    year=year,
                    cutoff=cutoff,
                    window=window,
                    threshold=threshold,
                    age=age,
                    axis_length=axis.length,
                )
                features.append(f)


def build(folder, out):
    f_s = folder / "sardoba_absolute_pairs.npz"
    f_w = folder / "dam_transfer_merged/dam_transfer.zip"
    f_v = folder / "vorosh_crest (3).zip"
    optics = {}
    for site, prefix in [
        ("sardoba", "s5sardoba_20160808"),
        ("vorosh", "vorosh_20200828"),
    ]:
        optics[site] = [
            dict(np.load(out / "inputs" / f"{prefix}_{k}.npz"))
            for k in ("B03", "B08", "SCL")
        ]
    paths = [
        f_s,
        f_w,
        f_v,
        dt.DATA / "stage5_axes.json",
        Path(__file__),
        *sorted((out / "inputs").glob("*.npz")),
        Path(__file__).with_name("dam_stage5_evaluate.py"),
    ]
    p = {
        "revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "inputs": {
            x.name: hashlib.file_digest(x.open("rb"), "sha256").hexdigest()
            for x in paths
        },
        "cutoffs": "month end plus named horizons",
        "horizons": HORIZONS,
        "thresholds": THRESHOLDS,
        "budgets": [1, 5, 10],
        "coverage": "4 connected epochs spanning at least 30 days, 15 reference pixels and 150 background pixels, common mask by method",
        "long_cell_m": 150,
        "short_cell_m": 25,
        "primary_window": "season",
        "comparison": "separate same-signed LOS for two-orbit methods; equal-weight average of per-LOS percentile ranks for velocity and multiscale",
        "recent_window_days": 90,
        "freshness_days": 36,
    }
    (out / "protocol.json").write_text(json.dumps(p, indent=2))
    coverage, features = [], []
    with np.load(f_s) as a:
        tracks = {o: track_from_sardoba(a, o) for o in ("ASC", "DESC")}
    for year in range(2016, 2020):
        process(
            "sardoba",
            "sardoba",
            year,
            tracks,
            f"{year}-06-01",
            f"{year + 1}-" + ("04-30" if year == 2019 else "05-31"),
            optics,
            features,
            coverage,
        )
        print("sardoba", year, flush=True)
    del tracks
    with ZipFile(f_v) as z:
        for year in range(2017, 2024):
            tracks = {o: stack(z, f"blocks/{year}_{o}.npz") for o in ("ASC", "DESC")}
            process(
                "crest_056",
                "vorosh",
                year,
                tracks,
                f"{year}-03-15",
                f"{year}-11-30" if year < 2023 else "2024-03-29",
                optics,
                features,
                coverage,
            )
            print("crest", year, flush=True)
    with ZipFile(f_w) as z:
        plan = pd.read_csv(z.open("inputs/orbits.csv"))
        for (site, year), jobs in plan.groupby(["site", "year"]):
            tracks = {r.orbit: stack(z, r.cache) for r in jobs.itertuples()}
            lo, hi = dt.window(site, year)
            process(
                "winter_129" if site == "vorosh" else "transfer",
                site,
                year,
                tracks,
                lo,
                hi,
                optics,
                features,
                coverage,
            )
            print(site, year, flush=True)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    pd.concat(features, ignore_index=True).to_csv(out / "features.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    a = parser.parse_args()
    build(a.downloads, a.out)
