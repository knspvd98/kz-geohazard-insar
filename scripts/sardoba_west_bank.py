"""Measure the western Sardoba bank independently of InSAR, in EPSG:32642.

Rebuild the transects from Sentinel-2 L2A with run_stage1_sardoba_geomechanics.py
--rebuild-bank. Only the three pre-event dates set the sampling geometry.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, map_coordinates, label

BANK_CSV = Path(__file__).resolve().parents[1] / "aoi" / "sardoba_west_bank.csv"
DATES = ["2020-02-29", "2020-03-15", "2020-04-19", "2020-05-04", "2020-05-24", "2020-05-29"]
OFFSETS = [20, 40, 60]


def read_scenes(items, sign, x0, y0, bounds=None):
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.warp import reproject, Resampling

    scenes = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for scene in items:
            bands = {}
            for k in ("B03", "B08", "SCL"):
                with rasterio.open(sign(scene["assets"][k]["href"])) as src:
                    if src.crs.to_epsg() != 32642:
                        raise ValueError("Expected Sentinel-2 tile 42TVK in UTM 42N")
                    extent = bounds or (x0-1300, y0-1800, x0+1300, y0+3000)
                    win = from_bounds(*extent,
                                      transform=src.transform).round_offsets().round_lengths()
                    data = src.read(1, window=win)
                    tr = src.window_transform(win)
                    if not scenes and k == "B03":
                        grid, shape = tr, data.shape
                    bands[k] = reproject(data, np.zeros(shape, np.float32),
                                         src_transform=tr, dst_transform=grid, src_crs=src.crs,
                                         dst_crs=src.crs, resampling=Resampling.nearest)[0]
            g, nir = bands["B03"], bands["B08"]
            ok = (~np.isin(bands["SCL"], [0, 1, 3, 8, 9, 10, 11])) & (g > 0) & (nir > 0)
            scenes.append(np.divide(g - nir, g + nir, out=np.full_like(g, np.nan), where=ok))
    return (grid.c + (np.arange(shape[1]) + .5) * grid.a,
            grid.f + (np.arange(shape[0]) + .5) * grid.e, np.array(scenes))


def west_transects(xs, ys, ndwi, y0):
    # First 100 m continuous run of water scanning east into the reservoir.
    # Limit the analysis to the west bank, clear of both ends of the tile crop.
    rows = np.where((ys >= y0 - 1100) & (ys <= y0 + 2450))[0][::-1]
    wet = ((ndwi[:3, rows] > 0).sum(axis=0) >= 2)
    runs = np.lib.stride_tricks.sliding_window_view(wet, 10, axis=1).all(axis=-1)
    if not runs.any(axis=1).all():
        raise ValueError("Incomplete pre-event shoreline. Check the scene masks.")
    east = xs[runs.argmax(axis=1)] - 5
    north = ys[rows]
    if np.max(np.abs(np.diff(east))) > 60:
        raise ValueError("Discontinuous west-bank waterline")
    east = gaussian_filter1d(east, sigma=2)
    length = np.r_[0., np.cumsum(np.hypot(np.diff(east), np.diff(north)))]
    along = length - np.interp(y0, north, length)
    pos = np.arange(-1200, 2301, 10)
    if pos.min() < along.min() or pos.max() > along.max():
        raise ValueError("Insufficient west-bank coverage")
    x, y = np.interp(pos, along, east), np.interp(pos, along, north)
    dx, dy = np.gradient(x), np.gradient(y)
    norm = np.hypot(dx, dy)
    frame = pd.DataFrame(dict(distance_m=pos, east_m=x, north_m=y,
                              normal_e=-dy/norm, normal_n=dx/norm))
    for offset in OFFSETS:
        u, v = bank_xy(frame, offset)
        ij = [(v - ys[0]) / (ys[1] - ys[0]), (u - xs[0]) / (xs[1] - xs[0])]
        for date, scene in zip(DATES, ndwi):
            frame[f"ndwi_{date}_{offset}"] = map_coordinates(scene, ij, order=0, cval=np.nan)
    return frame.round(6)


def bank_xy(frame, offset):
    return (np.asarray(frame.east_m + offset * frame.normal_e),
            np.asarray(frame.north_m + offset * frame.normal_n))


def opening(frame, threshold=0.0):
    """Longest stretch where all three dry-bank offsets subsequently show water."""
    changed = []
    for offset in OFFSETS:
        z = frame[[f"ndwi_{d}_{offset}" for d in DATES]].to_numpy()
        changed.append(((z[:, :3] <= threshold).sum(1) >= 2) & ((z[:, 3:] > threshold).sum(1) >= 2))
    ids, n = label(np.all(changed, axis=0))
    if n == 0:
        return None
    k = np.bincount(ids)[1:].argmax() + 1
    distances = frame.distance_m[ids == k]
    return [int(distances.min()) - 5, int(distances.max()) + 5]


def build_bank(items, xs, ys, ndwi, y0, dest):
    frame = west_transects(xs, ys, ndwi, y0)
    summary = {
        "source": "Contains modified Copernicus Sentinel-2 data (2020), Microsoft Planetary Computer",
        "scenes": [s["id"] for s in items],
        "epsg": 32642, "origin_northing_m": y0,
        "distance": "Metres northward along the pre-event waterline from the configured breach latitude in UTM",
        "offsets_landward_m": OFFSETS,
        "pre_dates": DATES[:3], "post_dates": DATES[3:],
        "persistent_water_interval_m": {str(t): opening(frame, t) for t in [-0.1, 0.0, 0.1]},
    }
    frame.to_csv(dest, index=False)
    dest.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def differential_trend(time, difference, seed=42):
    """Conditional slope interval from four-epoch moving blocks of residuals."""
    x = time - time.mean()
    weights = x / (x @ x)
    slope = float(weights @ difference)
    residual = difference - difference.mean() - slope * x
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x) - 3, size=(1000, (len(x)+3)//4))
    draws = (starts[:, :, None] + np.arange(4)).reshape(1000, -1)[:, :len(x)]
    interval = np.percentile(slope + residual[draws] @ weights, [2.5, 97.5])
    return round(slope, 4), interval.round(4).tolist()


def adjacent_cells(data, along, lateral, cohort, good, time):
    """Mean Up in two contiguous 150 m by 50 m cells, south then north.

    Xie et al. (2022), Fig. 5, used point targets. These are SBAS pixel
    centers in local shoreline coordinates, not the authors' exact targets.
    """
    tests, series = [], {}
    dt = time - time.mean()
    weights = dt / (dt @ dt)
    centers = np.arange(-1050, 2151, 25)
    for coh in (0.4, 0.5):
        for offset in (35, 40, 45):
            use = (good & (cohort >= coh) & (lateral >= offset - 25)
                   & (lateral < offset + 25))
            s = along[use]
            up = data[:, use].astype(float)
            local_tests = []
            changes = np.full(len(centers), np.nan)
            for i, boundary in enumerate(centers):
                south = (s >= boundary - 150) & (s < boundary)
                north = (s >= boundary) & (s < boundary + 150)
                ns, nn = int(south.sum()), int(north.sum())
                # Fixed support, with data in every 50 m third of both cells.
                bins = ((s[south | north] - boundary + 150) // 50).astype(int)
                supported = np.bincount(bins, minlength=6).min() >= 3
                if supported:
                    a = up[:, south].mean(axis=1)
                    b = up[:, north].mean(axis=1)
                    delta = b - a
                    changes[i] = np.median(delta[-3:]) - np.median(delta[:3])
                if abs(boundary) > 50:
                    continue
                test = dict(min_coherence=coh, offset_m=offset, boundary_m=int(boundary),
                            south_pixels=ns, north_pixels=nn, change_mm=None,
                            south_mmyr=None, north_mmyr=None, trend_mmyr=None,
                            trend_ci95_mmyr=None, abs_change_rank=None)
                if supported:
                    slope, ci = differential_trend(time, delta)
                    test.update(change_mm=round(float(changes[i]), 3),
                                south_mmyr=round(float(weights @ a), 3),
                                north_mmyr=round(float(weights @ b), 3),
                                trend_mmyr=slope, trend_ci95_mmyr=ci)
                    key = f"coh{coh}_offset{offset}_boundary{boundary}"
                    series["south_up_mm_" + key] = a
                    series["north_up_mm_" + key] = b
                local_tests.append(test)
            for test in local_tests:
                test["valid_centers"] = int(np.isfinite(changes).sum())
                if test["change_mm"] is not None:
                    k = np.searchsorted(centers, test["boundary_m"])
                    test["abs_change_rank"] = 1 + int((np.abs(changes) > abs(changes[k])).sum())
            tests.extend(local_tests)
    return tests, series


def measure_west(ds, bank, breach_date):
    """Compare fixed landward strips, keeping post-event imagery out of sampling."""
    from scipy.spatial import cKDTree

    dates = np.array([str(d)[:10] for d in ds.date.values])
    pre = dates < breach_date
    if pre.sum() < 10:
        raise ValueError("Insufficient dates for west-bank comparison")
    if ds.attrs.get("site", "sardoba_breach_2020") != "sardoba_breach_2020":
        raise ValueError("Expected Sardoba NetCDF")
    if int(ds.attrs.get("epsg", 32642)) != 32642:
        raise ValueError("Expected UTM 42N")
    # Nearest pre-event shoreline sample defines chainage and signed normal distance.
    xy = bank[["east_m", "north_m"]].to_numpy()
    normal = bank[["normal_e", "normal_n"]].to_numpy()
    x, y = ds.x.values, ds.y.values
    ix, iy = [np.flatnonzero((z >= a.min()-90) & (z <= a.max()+90)) for z, a in zip((x, y), xy.T)]
    if not len(ix) or not len(iy):
        raise ValueError("NetCDF grid misses Sardoba west bank")
    crop = ds.isel(x=slice(ix.min(), ix.max()+1), y=slice(iy.min(), iy.max()+1))
    xx, yy = np.meshgrid(crop.x.values, crop.y.values)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    distance, index = cKDTree(xy).query(points)
    delta = points - xy[index]
    n = normal[index]
    lateral = (delta * n).sum(axis=1)
    along = bank.distance_m.to_numpy()[index] + delta[:, 0] * n[:, 1] - delta[:, 1] * n[:, 0]
    cohort = np.minimum(crop.coh_asc.values, crop.coh_desc.values).ravel()
    data = crop.disp_up_mm.values[pre].reshape(pre.sum(), -1)
    dates = dates[pre]
    time = (dates.astype("datetime64[D]") - np.datetime64(dates[0])).astype(float) / 365.25
    good = (distance <= 85) & np.isfinite(data).all(axis=0)
    centers = np.arange(-1150, 2251, 50)
    rows, tests, paired = [], [], {"date": dates}
    late = dates >= "2018-11-01"
    dry_bank = {}
    for offset in OFFSETS:
        values = bank[[f"ndwi_{d}_{offset}" for d in DATES[:3]]].to_numpy()
        dry_bank[offset] = (values <= 0).sum(axis=1) >= 2
    dry = np.logical_and.reduce(list(dry_bank.values()))
    cells, cell_series = adjacent_cells(data, along, lateral, cohort, good & dry[index], time)
    paired.update(cell_series)
    # Same spatial support as the full estimate. Only test date selection
    # here: this is not a second inversion with edges removed.
    sensitivity = {"status": "no_orbit_flags"}
    if "trend_resolved" in ds:
        keep = ds.trend_resolved.values[pre] == 1
        sensitivity = {
            "status": "ok" if keep.sum() >= 10 else "insufficient_dates",
            "n_dates": int(keep.sum()),
            "excluded_dates": dates[~keep].tolist(),
            "first_three": dates[keep][:3].tolist(),
            "last_three": dates[keep][-3:].tolist(),
            "method": "Epoch subset of the same inversion. ASC and both bracketing DESC complex trends must be resolved.",
        }
        if keep.sum() >= 10:
            for cell in cells:
                if cell["change_mm"] is None:
                    continue
                suffix = "coh{min_coherence}_offset{offset_m}_boundary{boundary_m}".format(**cell)
                z = (paired["north_up_mm_" + suffix] - paired["south_up_mm_" + suffix])[keep]
                change = np.median(z[-3:]) - np.median(z[:3])
                slope, interval = differential_trend(time[keep], z)
                cell.update(resolved_change_mm=round(float(change), 3),
                            resolved_trend_mmyr=slope, resolved_trend_ci95_mmyr=interval)
    for coh in (0.4, 0.5):
        for offset in OFFSETS:
            inside = good & dry_bank[offset][index] & (cohort >= coh) & (np.abs(lateral - offset) < 10)
            series = np.full((len(centers), len(time)), np.nan)
            counts = []
            for k, center in enumerate(centers):
                mask = inside & (along >= center - 25) & (along < center + 25)
                counts.append(int(mask.sum()))
                if counts[-1] >= 3:
                    series[k] = np.median(data[:, mask], axis=1)
            dt = time - time.mean()
            v = series @ dt / (dt @ dt)
            change = np.median(series[:, -3:], axis=1) - np.median(series[:, :3], axis=1)
            for span in (100, 200, 300):
                step = span // 100
                gradient = np.full(len(v), np.nan)
                differential = np.full(len(v), np.nan)
                gradient[step:-step] = np.abs(v[2*step:] - v[:-2*step]) * 100 / span
                differential[step:-step] = change[2*step:] - change[:-2*step]
                key = dict(min_coherence=coh, offset_m=offset, span_m=span)
                for k, center in enumerate(centers):
                    rows.append(dict(**key, distance_m=center, n_pixels=counts[k],
                                     velocity_up_mmyr=v[k], grad_mmyr_per_100m=gradient[k],
                                     north_minus_south_change_mm=differential[k]))
                target = int(np.flatnonzero(centers == 0)[0])
                valid = np.isfinite(gradient)
                test = dict(**key, valid_centers=int(valid.sum()), total_centers=len(v),
                            target_rank=None, target_gradient=None, target_difference_mm=None,
                            strongest_center_m=None, target_trend_mmyr=None,
                            target_trend_ci95_mmyr=None, trend_since_nov2018_mmyr=None)
                if valid.any():
                    test["strongest_center_m"] = int(centers[np.nanargmax(gradient)])
                if valid[target]:
                    difference = series[target + step] - series[target - step]
                    paired[f"north_minus_south_mm_coh{coh}_offset{offset}_span{span}"] = difference
                    slope, ci = differential_trend(time, difference)
                    test["target_trend_mmyr"] = slope
                    test["target_trend_ci95_mmyr"] = ci
                    if late.sum() >= 10 and (~late).any():
                        test["trend_since_nov2018_mmyr"] = differential_trend(time[late], difference[late])[0]
                    test.update(target_rank=1 + int((gradient > gradient[target]).sum()),
                                target_gradient=round(float(gradient[target]), 3),
                                target_difference_mm=round(float(differential[target]), 2))
                tests.append(test)
    return pd.DataFrame(rows), pd.DataFrame(paired), {
        "uncertainty": "95% residual moving-block interval on signed linear slope, 4 epochs, 1000 draws. Conditional on geometry and processing.",
        "inversion": ds.attrs.get("inversion", "legacy_unknown"),
        "coherence": "Minimum of ASC and DESC mean coherence",
        "sampling": "50 m alongshore by 20 m cross-shore. At least 3 pixels per window. Rank among overlapping west-bank centers.",
        "target_difference_mm": "Change in north minus south Up, median last three minus median first three pre-event epochs",
        "pre_event_dates": len(time), "first_three": dates[:3].tolist(), "last_three": dates[-3:].tolist(),
        "target_distance_m": 0, "post_event_water_interval_m": opening(bank),
        "trend_sensitivity": sensitivity,
        "adjacent_cells": cells,
        "cell_method": "Mean Up in adjacent 150 m alongshore by 50 m inland windows. Change is the last minus first three-epoch median of north minus south. Absolute change ranked every 25 m on the west bank.",
        "comparisons": tests,
    }


def run_west(ds, out_dir, breach_date):
    """Report every scale and offset, including unsupported comparisons."""
    import matplotlib.pyplot as plt

    bank = pd.read_csv(BANK_CSV)
    profile, paired, result = measure_west(ds, bank, breach_date)
    result["source"] = str(ds.encoding.get("source", "in-memory"))
    check = result["trend_sensitivity"]
    print(f"[West bank] Trend sensitivity: {check['status']} | "
          f"retained {check.get('n_dates', 'unknown')}/{result['pre_event_dates']} dates")
    tests = result["comparisons"]
    n = sum(t["target_rank"] is not None for t in tests)
    result["supported_tests"] = n
    cells = pd.DataFrame(result["adjacent_cells"])
    cells.to_csv(out_dir / "sardoba_west_cells.csv", index=False)
    result["supported_cells"] = int(cells.change_mm.notna().sum())
    print(f"[West bank] Supported cell comparisons: {result['supported_cells']}/{len(cells)}")
    for c in result["adjacent_cells"]:
        if c["boundary_m"] == 0 and c["min_coherence"] == 0.4:
            print(f"  150 x 50 m | inland center {c['offset_m']} m | south {c['south_mmyr']} "
                  f"north {c['north_mmyr']} mm/yr | difference {c['change_mm']} mm | "
                  f"rank {c['abs_change_rank']}/{c['valid_centers']}")
            if "resolved_change_mm" in c:
                print(f"  Resolved epochs: {c['resolved_change_mm']} mm, {c['resolved_trend_mmyr']} mm/yr")
    paired.to_csv(out_dir / "sardoba_west_differences.csv", index=False, float_format="%.4f")
    profile.to_csv(out_dir / "sardoba_west_profiles.csv", index=False, float_format="%.4f")
    (out_dir / "sardoba_west_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"[West bank] {n}/{len(tests)} supported comparisons | {result['inversion']}")
    for t in tests:
        if t["span_m"] == 300 and t["min_coherence"] == 0.4:
            print(f"  Offset {t['offset_m']} m | north minus south {t['target_difference_mm']} mm | "
                  f"gradient rank {t['target_rank']}/{t['valid_centers']}")
    if not n:
        print("  No supported comparison at the target. Inspect pixel counts and coverage.")
        return result
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, layout="constrained")
    for ax, span, col, ylabel in zip(axes, [100, 200, 300],
            ["velocity_up_mmyr", "grad_mmyr_per_100m", "north_minus_south_change_mm"],
            ["Up (mm/yr)", "|Gradient| over 200 m\n(mm/yr per 100 m)", "North minus south\nover 300 m (mm)"]):
        if result["post_event_water_interval_m"]:
            ax.axvspan(*result["post_event_water_interval_m"], color="#93c5db", alpha=.35, label="Post-event water")
        for offset, color in zip(OFFSETS, ["#147767", "#934318", "#43377a"]):
            p = profile[(profile.min_coherence == 0.4) & (profile.span_m == span) & (profile.offset_m == offset)]
            ax.plot(p.distance_m, p[col], ".-", ms=3, lw=1.2, label=f"{offset} m inland", color=color)
        ax.axvline(0, color="#333", lw=.8, ls="--")
        ax.grid(alpha=.18)
        ax.set_ylabel(ylabel)
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title("Sardoba west bank   |   Pre-breach vertical displacement   |   Both orbits ≥ 0.40 coherence")
    axes[-1].set_xlabel("Distance along pre-event shoreline from breach latitude (m, positive north)")
    fig.savefig(out_dir / "sardoba_west_profiles.png", dpi=180)
    plt.close(fig)
    return result
