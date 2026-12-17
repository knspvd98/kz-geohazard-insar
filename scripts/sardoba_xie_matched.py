"""Compare the Sardoba pair cache and reservoir geometry with Xie et al."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator

from run_stage1_sardoba_geomechanics import build_reservoir_polygon_utm, polygon_mask_on_grid

from run_sbas_2d import SARDOBA_WAYPOINTS
from sardoba_absolute_replay import ORIGINS, invert_at, prepare
from sardoba_forecast import predict
from sardoba_fs_design import DATES, DEPTHS
from sardoba_xie import exponential

EVENT = np.datetime64("2020-05-01")
ANCHOR = 5110.76


def figure10(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=int)
    # Panel geometry for the archived 743 × 990 rendering of PDF page 10.
    if rgb.shape[:2] != (990, 743):
        raise ValueError("Unexpected Fig. 10 page rendering")
    rows = []
    for i, (x, zero, bottom, tick_a, tick_b) in enumerate([
        (120, 646.4, 728, 144.5, 283.5),
        (301, 646.4, 728, 325.5, 465.5),
        (483, 646.4, 728, 507, 646),
        (120, 760.4, 842, 144.5, 283.5),
        (301, 760.4, 842, 325.5, 465.5),
    ], 1):
        y, col = np.mgrid[int(zero)-5:bottom, x+4:x+165]
        r, g, b = rgb[y, col].transpose(2, 0, 1)
        mask = (r > g + 20) & (b > g + 10) & (r > b)
        if i == 1:
            mask &= ~((col >= 228) & (col <= 242) & (y >= 696))
        xs = np.unique(col[mask])
        red_mid = np.array([np.median(y[mask & (col == a)]) for a in xs])
        yellow = ((r > 225) & (g > 168) & (g < 250) & (b < 155)
                  & (g > r - 60) & (abs(y - np.interp(col, xs, red_mid)) <= 7))
        if i == 1:
            yellow &= ~((col >= 228) & (col <= 242) & (y >= 696))
        for xpos in xs:
            values = y[mask & (col == xpos)]
            day = np.datetime64("2016-01-01") + np.timedelta64(
                round((xpos - tick_a) * 1827 / (tick_b - tick_a)), "D"
            )
            model = y[yellow & (col == xpos)]
            rows.append((f"G{i}", day, (np.median(values) - zero) * 400 / (bottom - zero),
                         (np.median(model) - zero) * 400 / (bottom - zero) if len(model) else np.nan))
    return pd.DataFrame(rows, columns=["window", "date", "xie_mm", "xie_model_mm"])


def insar(root, cache, out):
    with np.load(cache) as data:
        prepared = prepare(data, ORIGINS[0])
        along, side = data["along"], data["side"]
        shore_ids = np.flatnonzero(data["shore"])
    xy, samples, geometry = prepared
    good = np.isin(shore_ids, np.concatenate([ids for _, ids in geometry]))
    # Translate paper grid boundaries to our bank chainage using the G2/G3 boundary.
    windows = []
    for offset in (-50, 0, 50):
        for j in range(5):
            windows.append((f"G{j + 1}", offset, ANCHOR + (j - 1.5) * 150 + offset))
    bank = pd.read_csv(root / "work/xie/inputs/bank.csv")
    waypoints = [(name, lon, lat) for name, lon, lat in SARDOBA_WAYPOINTS if len(name) == 1]
    transform = Transformer.from_crs(4326, 32642, always_xy=True)
    coords = np.array([transform.transform(lon, lat) for _, lon, lat in waypoints])
    _, nearest = cKDTree(bank[["east_m", "north_m"]]).query(coords)
    windows.extend((name, 0, bank.s_m.iloc[idx]) for (name, _, _), idx in zip(waypoints, nearest))
    selected = []
    support = []
    for name, offset, center in windows:
        bins = center + np.array([-75, -25, 25, 75])
        in_window = good & (side >= 15) & (side < 65) & (along >= bins[0]) & (along < bins[-1])
        counts = np.histogram(along[in_window], bins)[0]
        support.append((name, offset, center, *counts, counts.min() >= 3))
        if counts.min() >= 3:
            selected.append((name, offset, center, shore_ids[in_window]))
    pd.DataFrame(support, columns=[
        "window", "offset_m", "center_m", "first_50m", "middle_50m", "last_50m", "supported"
    ]).to_csv(out / "window_support.csv", index=False)

    all_windows = geometry + [(center, ids) for _, _, center, ids in selected]
    bundle = xy, samples, all_windows
    before = invert_at(bundle, np.datetime64("2020-04-30"), return_tracks=True)
    full = invert_at(bundle, np.datetime64("2020-12-31"), return_tracks=True)
    if before[0][0] != full[0][0] or not np.array_equal(full[1], before[1]):
        raise ValueError("Inconsistent spatial or temporal reference")
    paper = figure10(root / "work/xie/f10.png")
    paper.to_csv(out / "figure10_digitized.csv", index=False)
    rows, forecast, rates = [], [], []
    entries = selected + [("A-H", 0, center, ids) for center, ids in geometry]
    tdate, pix, shift, asc_only, _ = before
    av, ae = samples[0][-2:]
    dv, de = samples[1][-2:]
    # Use both LOS projections in a least-squares recovery of the East component.
    east_num = (shift - asc_only) * av[pix] * ae[pix]
    east_num += (shift - before[4]) * dv[pix] * de[pix]
    east = east_num / (ae[pix]**2 + de[pix]**2)
    t = (tdate - tdate[0]).astype(float) / 365.25
    for name, offset, center, ids in entries:
        idx = np.searchsorted(pix, ids)
        y = shift[:, idx].mean(1)
        e = east[:, idx].mean(1)
        dates = full[0]
        values = full[2][:, idx].mean(1)
        post = dates >= EVENT
        years = (dates - tdate[0]).astype(float) / 365.25
        strict = predict(tdate, y[:, None], dates[post])
        loose, *_ = exponential(years, values, ~post)
        for method, array in [
            ("cutoff_exponential", strict["exponential"][:, 0]),
            ("cutoff_anchored", strict["anchored_exponential"][:, 0]),
            ("cutoff_persistence", strict["persistence"][:, 0]),
            ("full_network_exponential", loose[post]),
        ]:
            forecast.extend(zip([name]*post.sum(), [offset]*post.sum(), [center]*post.sum(),
                                [method]*post.sum(), dates[post], values[post], array))
        rates.append((name, offset, center, len(ids), -np.polyfit(t, y, 1)[0],
                      np.polyfit(t, e, 1)[0], y[-1]))
        x = paper[paper.window == name]
        if x.empty:
            continue
        day = x.date.to_numpy(dtype="datetime64[D]").astype(int)
        epoch = dates.astype(int)
        j = np.searchsorted(day, epoch)
        lo, hi = np.clip(j-1, 0, len(day)-1), np.clip(j, 0, len(day)-1)
        use = (epoch >= day[0]) & (epoch <= day[-1]) & (day[hi]-day[lo] <= 36)
        other = np.interp(epoch[use], day, x.xie_mm)
        xt = (day - day[0]) / 365.25
        xmodel, *_ = exponential(xt, x.xie_mm.to_numpy(), day < EVENT.astype(int))
        paper_fit = np.interp(epoch[use], day, xmodel)
        # Compare changes relative to the first jointly represented epoch.
        for a, b, paper_prediction, actual, model in zip(
            dates[use], other - other[0], paper_fit - other[0],
                                       values[use] - values[use][0], loose[use] - values[use][0]):
            rows.append((name, offset, a, b, paper_prediction, actual, model))
    pd.DataFrame(rows, columns=["window", "offset_m", "date", "xie_mm", "xie_refit_mm", "observed_mm",
                               "fitted_mm"]).to_csv(out / "figure10_common_epochs.csv", index=False)
    scores = pd.DataFrame(forecast, columns=["window", "offset_m", "center_m", "method",
                                             "date", "observed_mm", "forecast_mm"])
    scores.to_csv(out / "forecast_common_holdout.csv", index=False)
    paper_errors = []
    for (name, method), frame in scores.loc[
        (scores.offset_m == 0) & scores.window.isin(paper.window.unique())
    ].groupby(["window", "method"]):
        digitized = paper[(paper.window == name) & paper.xie_model_mm.notna()]
        digitized = digitized[digitized.date >= pd.Timestamp(EVENT)]
        tt = digitized.date.to_numpy(dtype="datetime64[D]").astype(int)
        if len(tt) < 2:
            continue
        ttest = frame.date.to_numpy(dtype="datetime64[D]").astype(int)
        j = np.searchsorted(tt, ttest)
        lo, hi = np.clip(j-1, 0, len(tt)-1), np.clip(j, 0, len(tt)-1)
        keep = (ttest >= tt[0]) & (ttest <= tt[-1]) & (tt[hi]-tt[lo] <= 36)
        other = np.interp(ttest[keep], tt, digitized.xie_mm)
        model = np.interp(ttest[keep], tt, digitized.xie_model_mm)
        paper_errors.extend(zip([name]*keep.sum(), [method]*keep.sum(), frame.date[keep],
                                other, model, frame.observed_mm[keep], frame.forecast_mm[keep]))
    pd.DataFrame(paper_errors, columns=[
        "window", "method", "date", "xie_mm", "xie_model_mm", "ours_mm", "our_model_mm",
    ]).to_csv(out / "figure10_forecast_common_epochs.csv", index=False)
    scores["mse"] = (scores.observed_mm - scores.forecast_mm)**2
    scores.groupby(["window", "offset_m", "method"]).mse.mean().pow(.5).rename(
        "rmse_mm"
    ).to_csv(out / "forecast_rmse.csv")
    pd.DataFrame(rates, columns=["window", "offset_m", "center_m", "pixels", "up_mm_yr",
                                "east_mm_yr", "settlement_mm"]).to_csv(out / "insar_rates.csv", index=False)


def april_optical(root, out):
    """Compare both footprints on the same cached Sentinel-2 observations."""
    poly = build_reservoir_polygon_utm()[1]
    directory = root / "work/whole"
    rows = []
    with np.load(root / "work/inference/basin.npz") as basin:
        every = np.column_stack([basin["east"], basin["north"]])
    for path in sorted(directory.glob("*B03.npz")):
        with np.load(path) as g, np.load(str(path).replace("B03", "B08")) as n, \
                np.load(str(path).replace("B03", "SCL")) as c:
            x, y = g["x"], g["y"]
            iy = np.rint((every[:, 1] - y[0]) / (y[1] - y[0])).astype(int)
            ix = np.rint((every[:, 0] - x[0]) / (x[1] - x[0])).astype(int)
            if not (np.allclose(every[:, 1], y[iy]) and np.allclose(every[:, 0], x[ix])):
                raise ValueError("Optical footprint is misregistered")
            wide = np.zeros(g["z"].shape, bool)
            wide[iy, ix] = True
            tight = polygon_mask_on_grid(poly, x, y)
            scl = RegularGridInterpolator((c["y"], c["x"]), c["z"], method="nearest",
                                          bounds_error=False, fill_value=0)((y[:, None], x[None, :]))
            clear = ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
            wet = g["z"] > n["z"]
            date = pd.to_datetime(path.name.split("_")[2], format="%Y%m%d")
            for label, mask in [("fixed_polygon", tight), ("optical_2020_footprint", wide)]:
                detected = (wet & clear & mask).sum()
                unknown = (mask & ~clear).sum()
                rows.append((date, label, mask.sum()*1e-4, detected*1e-4,
                             (detected+unknown)*1e-4, unknown*1e-4))
    pd.DataFrame(rows, columns=["date", "mask", "mask_km2", "detected_water_km2",
                                "max_water_km2", "unclassified_km2"]).to_csv(
                                    out / "optical_same_scene.csv", index=False)


def water(root, out):
    src = root / "work/xie"
    obs = pd.read_csv(src / "inputs/water.csv").set_index("date")
    rows, stages = [], []
    same_scene = pd.read_csv(out / "optical_same_scene.csv")
    same_scene = same_scene[same_scene.date == "2020-04-19"].set_index("mask")
    dates = ["2020-04-19", "2020-05-24", "2020-05-29", "2020-07-03"]
    area = obs.water_area_km2
    for label, path in [("fixed_polygon", src / "inputs/beds.npz"),
                        ("optical_2020_footprint", src / "othermask.npz")]:
        with np.load(path) as beds:
            for dem in ("AW3D30", "GLO30"):
                z = np.sort(beds[dem])
                if not np.isfinite(z).all():
                    raise ValueError(f"Invalid DEM: {path}")
                for date, a, h in [
                    *[(d, area[d], None) for d in dates],
                    ("2020-04-19_same_scene", same_scene.loc[label, "detected_water_km2"], None),
                    ("2020-04-30_xie_head", None, 258.2),
                    ("2020-04-30_xie_area", 54.5, None),
                ]:
                    if a is not None and a > len(z)*1e-4:
                        rows.append((label, dem, date, a, np.nan, np.nan, "area exceeds mask"))
                        continue
                    if h is None:
                        h = np.interp(a, (np.arange(len(z))+1)*1e-4, z)
                    submerged = z < h
                    v = np.maximum(h-z, 0).sum() * 1e-7
                    rows.append((label, dem, date, submerged.sum()*1e-4, h, v, "ok"))
                for day, depth in zip(DATES, DEPTHS):
                    h = depth + 232.5
                    stages.append((label, dem, day, h, (z < h).sum()*1e-4,
                                   np.maximum(h-z, 0).sum()*1e-7))
    v = pd.DataFrame(rows, columns=["mask", "DEM", "date_or_scenario", "area_km2",
                                   "level_m", "volume_km3", "status"])
    v.to_csv(out / "water_scenarios.csv", index=False)
    pd.DataFrame(stages, columns=["mask", "DEM", "date", "level_m", "area_km2",
                                 "volume_km3"]).to_csv(out / "water_four_levels.csv", index=False)
    split = v.pivot(index=["mask", "DEM"], columns="date_or_scenario", values="volume_km3")
    records = {}
    for name in ("2020-04-19", "2020-04-19_same_scene", "2020-04-30_xie_head", "2020-04-30_xie_area"):
        for day in dates[1:]:
            records[f"{name}_to_{day}"] = split[name] - split[day]
    pd.DataFrame(records).to_csv(out / "storage_loss_km3.csv")


def fs_compare(root, out):
    rows = []
    for side, image, ranges, y, bars in [
        ("up", 4, [(61,376),(410,725),(759,1074),(1110,1424)], 668,
         [(283,357,827),(631,706,825),(981,1055,825),(1331,1405,825)]),
        ("down", 5, [(77,389),(423,734),(766,1078),(1113,1423)], 659,
         [(297,372,815),(642,717,815),(987,1062,815),(1332,1407,815)]),
    ]:
        img = np.asarray(Image.open(root / f"work/xie5/supp/word/media/image{image}.png").convert("RGB"),
                         dtype=float)
        for i, ((left, right), (a, b, line)) in enumerate(zip(ranges, bars)):
            x = round((left + right) / 2)
            patch = img[y-3:y+4, x-3:x+4].reshape(-1, 3)
            patch = patch[patch.max(axis=1) > 100]
            palette_x = np.arange(a, b+1)
            palette = img[line, palette_x]
            delta = np.linalg.norm(palette - np.median(patch, axis=0), axis=1)
            approx = 1 + 4 * (palette_x[delta.argmin()]-a)/(b-a)
            rows.append((side, DATES[i], approx, delta.min()))
    paper = pd.DataFrame(rows, columns=["slope", "date", "supplement_FS_approx", "rgb_distance"])
    paper["published_FS"] = np.nan
    paper.loc[paper.date == DATES[0], "published_FS"] = [2.6, 3.1]
    paper.loc[paper.date == DATES[-1], "published_FS"] = [3.32, 2.42]
    paper.to_csv(out / "xie_fs_reference.csv", index=False)
    fs = pd.read_csv(out / "design_fs.csv", parse_dates=["date"])
    if len(fs) != 512 or fs.FS.isna().any():
        raise ValueError("Incomplete factorial FS run")
    merged = fs.merge(paper, on=["date", "slope"], validate="many_to_one")
    ref = merged.published_FS.fillna(merged.supplement_FS_approx)
    merged["difference"] = merged.FS - ref
    merged.to_csv(out / "fs_matched.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--skip-fs-comparison", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    april_optical(args.workspace, args.out)
    water(args.workspace, args.out)
    insar(args.workspace, args.cache, args.out)
    if not args.skip_fs_comparison:
        fs_compare(args.workspace, args.out)
