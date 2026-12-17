"""Audit the last pre-breach tracks, detection sensitivity and shoreline ranks."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sardoba_absolute_replay import ORBITS, invert_at, prepare
from sardoba_forecast import EVENT

G2 = 5110.76
FREEZE = np.datetime64("2017-10-01")
LAST = {"ASC": ("2020-04-05", "2020-04-17", "2020-04-29"),
        "DESC": ("2020-03-30", "2020-04-11", "2020-04-23")}
DAYS = np.timedelta64(1, "D")


def select_pairs(dates, edges, cutoff):
    return (dates[edges] <= np.datetime64(cutoff)).all(axis=1)


def slope(dates, data, scale):
    t = (dates - dates[0]) / DAYS
    t -= t.mean()
    return scale * (t @ data) / (t @ t)


def shoreline_mask(archive, samples):
    good = archive["shore"].copy()
    ids = np.flatnonzero(good)
    for orbit, (dates, edges, los, *_) in zip(ORBITS, samples, strict=True):
        early = np.flatnonzero(select_pairs(dates, edges, FREEZE))
        phase = los[np.ix_(early, ids)]
        coh = archive[f"{orbit}_coh"][np.ix_(early, ids)]
        good[ids] &= np.isfinite(phase).all(0) & np.isfinite(coh).all(0) & (coh.mean(0) >= .4)
    return good


def pair_groups(cell, stride):
    groups = {}
    for k in range(-33 if stride == 1 else -32, 146, stride):
        boundary = G2 + k * 150
        south, north = (cell(s, 15, 65) for s in (boundary - 150, boundary))
        if south is not None and north is not None:
            groups[boundary] = (south, north)
    if stride >= 2:
        flat = np.concatenate([ids for pair in groups.values() for ids in pair])
        if len(np.unique(flat)) != len(flat):
            raise ValueError("Spatial controls share pixels")
    return groups


def correct_pairs(xy, los, bg, ref):
    plane = np.c_[np.ones(len(xy)), (xy - xy.mean(0)) / 1000]
    corrected = los.astype(float).copy()
    for row in corrected:
        stable = bg & np.isfinite(row)
        refs = ref & np.isfinite(row)
        if stable.sum() < 500 or refs.sum() < 15:
            raise ValueError("Insufficient pair controls")
        row -= np.median(row[refs])
        row -= plane @ np.linalg.lstsq(plane[stable], row[stable], rcond=None)[0]
        row -= np.median(row[refs])
    return corrected


def contrast(values, groups, reducer=np.mean):
    south, north = (reducer(values[..., ids], axis=-1) for ids in groups)
    return north - south


def leave_edge_out(edges, values, omit, start, end):
    use = np.arange(len(edges)) != omit
    edges, values = edges[use], values[use]
    design = np.eye(end + 1)[edges[:, 1]] - np.eye(end + 1)[edges[:, 0]]
    target = np.eye(end + 1)[end] - np.eye(end + 1)[start]
    weights = np.linalg.lstsq(design.T, target, rcond=None)[0]
    if np.max(abs(weights @ design - target)) > 1e-8:
        raise ValueError("No alternate network path")
    return weights @ values


def audit_orbit(orbit, dates, edges, raw, corrected, coh, groups):
    previous, start, end = np.searchsorted(dates, np.array(LAST[orbit], dtype="datetime64[D]"))
    lookup = {tuple(edge): i for i, edge in enumerate(edges)}
    direct, first, total = (lookup[key] for key in [(start, end), (previous, start), (previous, end)])
    pixels = np.concatenate(groups[G2])
    sc, nc = groups[G2]
    local = (np.arange(len(sc)), np.arange(len(sc), len(pixels)))
    values = corrected[:, pixels]
    support = np.isfinite(values).all(axis=0)
    shared = tuple(ids[support[ids]] for ids in local)
    if any(len(ids) == 0 for ids in shared):
        raise ValueError(f"{orbit} lacks common pixel support through the final date")
    closure = values[first] + values[direct] - values[total]
    network = np.full(len(pixels), np.nan)
    use = np.flatnonzero(dates[edges[:, 1]] <= dates[end])
    network[support] = leave_edge_out(edges[use], values[use][:, support],
                                      np.flatnonzero(use == direct)[0], start, end)
    rows = []
    variants = {"direct_corrected": values[direct], "direct_raw": raw[direct, pixels],
                "triangle_path": values[total] - values[first], "network_without_direct": network,
                "triangle_closure": closure}
    for name, result in variants.items():
        for method in ("finite", "common"):
            selected = shared if method == "common" else tuple(ids[np.isfinite(result[ids])] for ids in local)
            south, north = (result[ids] for ids in selected)
            rows.append(dict(orbit=orbit, start=dates[start], end=dates[end], method=name, support=method,
                             south_n=len(south), north_n=len(north),
                             south_los_mm=np.mean(south), north_los_mm=np.mean(north),
                             contrast_mm=contrast(result, selected),
                             median_contrast_mm=contrast(result, selected, np.median),
                             south_coherence=np.mean(coh[direct, pixels[selected[0]]]),
                             north_coherence=np.mean(coh[direct, pixels[selected[1]]]),
                             pixel_abs_p50_mm=np.median(abs(result[np.concatenate(selected)])),
                             pixel_abs_p95_mm=np.quantile(abs(result[np.concatenate(selected)]), .95)))
    intervals = dates[edges]
    controls = []
    for edge in np.flatnonzero((intervals[:, 1] - intervals[:, 0]) == 12 * DAYS):
        for boundary, pair in groups.items() if edge == direct else [(G2, groups[G2])]:
            c = contrast(corrected[edge], pair)
            if np.isfinite(c):
                controls.append(dict(orbit=orbit, start=intervals[edge, 0], end=intervals[edge, 1],
                                     boundary_m=boundary, contrast_mm=c,
                                     spring=pd.Timestamp(intervals[edge, 1]).month in (3, 4, 5)))
    common_pixels = np.concatenate(shared)
    pixel_closure = pd.DataFrame(dict(
        orbit=orbit, pixel_index=pixels[common_pixels],
        group=np.where(common_pixels < len(sc), "south", "north"),
        closure_los_mm=closure[common_pixels],
    ))
    return rows, controls, pixel_closure


def threshold(values):
    if not len(values):
        raise ValueError("Empty calibration sample")
    return float(np.quantile(values, .95))


def edge_signal(intervals, start, duration):
    days = (intervals - start) / DAYS
    response = np.clip(days / duration, 0, 1) if duration else (days >= 0).astype(float)
    return response[:, 1] - response[:, 0]


def simulate(orbit, intervals, corrected, vertical, pair, limit, starts, experiment):
    short = (intervals[:, 1] - intervals[:, 0]) == 12 * DAYS
    south, north = pair
    short &= np.isfinite(corrected[:, south]).all(1) & np.isfinite(corrected[:, north]).all(1)
    rows = []
    for start in starts:
        for duration in (0, 12, 30):
            fractions = edge_signal(intervals, start, duration)
            # Perturb each edge at its two acquisitions, then apply the same contrast.
            edges = np.flatnonzero(short & (fractions > 0))
            for amplitude in (0, 1, 2, 5, 10, 15, 20):
                moved = corrected[:, south] - amplitude * fractions[:, None] * vertical[south]
                score = corrected[np.ix_(edges, north)].mean(1) - moved[edges].mean(1)
                rows.append(dict(experiment=experiment, orbit=orbit, start=start, duration_days=duration,
                                 amplitude_mm=amplitude, pairs=len(edges),
                                 max_fraction=fractions[edges].max() if len(edges) else np.nan,
                                 detected=bool((score > limit).any()) if len(edges) else None,
                                 peak_los_mm=float(score.max()) if len(edges) else np.nan))
    return rows


def spatial_ranking(xy, samples, cell, out):
    geometry, indices, candidates = [], {}, []
    for center in range(300, 27000, 150):
        flank = [(center - 150, 15, 65), (center, 15, 65)]
        local = [(s - 75, lo, hi) for s in (center - 150, center, center + 150)
                 for lo, hi in ((15, 55), (75, 115))]
        specs = flank + local
        pixels = [cell(*spec, split=(i >= 2)) for i, spec in enumerate(specs)]
        if any(ids is None for ids in pixels):
            continue
        for spec, ids in zip(specs, pixels, strict=True):
            if spec not in indices:
                indices[spec] = len(geometry)
                geometry.append((indices[spec], ids))
        candidates.append((center, [indices[spec] for spec in specs]))

    centers, mapping = zip(*candidates, strict=True)
    centers = np.array(centers)
    mapping = np.array(mapping)
    budget = len(centers) // 20
    if not budget:
        raise ValueError("Insufficient common coverage for a 5% selection")
    tables, summaries, sections = [], [], []
    previous = {}
    for cutoff in ("2017-12-31", "2018-12-31", "2019-12-31", "2020-04-30"):
        dates, settlement = invert_at((xy, samples, geometry), np.datetime64(cutoff))
        rates = slope(dates, settlement, 365.25)[mapping]
        left, right = rates[:, :2].T
        near_far = rates[:, 2::2] - rates[:, 3::2]
        scores = {"settlement_rate": abs((left + right) / 2),
                  "adjacent_rate_difference": abs(left - right),
                  "near_far_local_anomaly": abs(near_far[:, [0, 2]].mean(1) - near_far[:, 1])}
        for metric, score in scores.items():
            order = np.lexsort((centers, -score))
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(score) + 1)
            selected = set(centers[ranks <= budget])
            old = previous.get(metric)
            previous[metric] = selected
            intervals = []
            for center in sorted(selected):
                if intervals and intervals[-1][1] == center - 75:
                    intervals[-1][1] += 150
                else:
                    intervals.append([center - 75, center + 75])
            for lo, hi in intervals:
                sections.append(dict(cutoff=cutoff, metric=metric, start_m=lo, end_m=hi))
            at_g2 = abs(centers - G2) < 75
            distance = min(max(lo - G2, G2 - hi, 0) for lo, hi in intervals)
            tables.append(pd.DataFrame(dict(cutoff=cutoff, metric=metric, center_m=centers,
                                            score_mm_yr=score, rank=ranks, selected=ranks <= budget,
                                            g2_footprint=at_g2)))
            summaries.append(dict(cutoff=cutoff, last_up=dates[-1], n_epochs=len(dates), metric=metric,
                                  supported_centers=len(centers), supported_length_m=150*len(centers),
                                  coverage_fraction=150*len(centers)/27300,
                                  selected_m=sum(hi-lo for lo, hi in intervals),
                                  g2_rank=int(ranks[at_g2][0]) if at_g2.any() else None,
                                  g2_distance_m=distance, g2_hit=distance == 0,
                                  overlap_with_previous_m=150*len(selected & old) if old else None))
    pd.concat(tables).to_csv(out / "shoreline_ranks.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "shoreline_summary.csv", index=False)
    pd.DataFrame(sections).to_csv(out / "shoreline_selected.csv", index=False)


def detection_tables(trials, out):
    pairs = trials.pivot(index=["experiment", "start", "duration_days", "amplitude_mm"],
                         columns="orbit", values="pairs").reset_index()
    pairs["coverage"] = np.select([(pairs.ASC > 0) & (pairs.DESC > 0), pairs.ASC > 0, pairs.DESC > 0],
                                  ["both", "ASC_only", "DESC_only"], default="neither")
    trials = trials.merge(pairs.drop(columns=list(ORBITS)),
                          on=["experiment", "start", "duration_days", "amplitude_mm"])
    coverage = pairs[pairs.amplitude_mm == 0].groupby(
        ["experiment", "duration_days", "coverage"]
    ).size().rename("onsets").reset_index()
    coverage.to_csv(out / "simulation_coverage.csv", index=False)
    trials.to_csv(out / "simulation_trials.csv", index=False)
    history = trials[(trials.experiment == "2019") & (trials.pairs > 0)].copy()
    history["detected"] = history.detected.astype(int)
    history["quarter"] = pd.to_datetime(history.start).dt.quarter
    keys = ["orbit", "duration_days", "amplitude_mm"]
    blocks = history.groupby(keys + ["quarter"]).detected.agg(["mean", "size"]).reset_index()
    limits = blocks.groupby(keys)["mean"].agg(["min", "max", "count"])
    curves = history.groupby(keys).detected.agg(["mean", "size"]).join(limits).reset_index()
    curves.columns = keys + ["detection_rate", "trials", "quarter_min", "quarter_max", "quarters"]
    blocks.to_csv(out / "simulation_quarters.csv", index=False)
    curves.to_csv(out / "simulation_summary.csv", index=False)
    return curves


def plot_results(trace, observations, limits, curves, out):
    fig, axes = plt.subplots(3, figsize=(10, 9), layout="constrained")
    axes[0].plot(trace.date, trace.difference_mm, "o-", color="#22577a")
    axes[0].axvline(EVENT, color="#333333", linestyle=":")
    axes[0].set(ylabel="South − north (mm)", title="G2 | Cumulative vertical settlement contrast")
    axes[1].axhline(0, color=".7")
    for y, orbit in enumerate(ORBITS):
        row = observations[(observations.orbit == orbit) &
                           (observations.method == "direct_corrected") &
                           (observations.support == "common")].iloc[0]
        color = ("#22577a", "#ab4835")[y]
        axes[1].plot([row.start, row.end], [row.contrast_mm]*2, "o-", label=orbit, color=color)
        axes[1].axhline(limits[orbit], color=color, alpha=.55, linestyle="--")
    axes[1].set(ylabel="Oriented LOS contrast (mm)", title="Final 12-day pairs | Dashed lines show detection thresholds")
    axes[1].legend(frameon=False)
    for (orbit, duration), data in curves.groupby(["orbit", "duration_days"]):
        axes[2].plot(data.amplitude_mm, data.detection_rate, marker="o",
                     color={"ASC": "#22577a", "DESC": "#ab4835"}[orbit],
                     linestyle={0: "-", 12: "--", 30: ":"}[duration],
                     label=f"{orbit} · {duration} d")
    axes[2].axhline(.8, color=".55", linewidth=.8)
    axes[2].set(xlabel="Injected vertical settlement (mm)", ylabel="Detection fraction",
                ylim=(-.04, 1.04), title="2019 trials with at least one sampled increment")
    axes[2].legend(ncol=3, frameon=False)
    fig.savefig(out / "sardoba_g2_review.png", dpi=170)
    plt.close(fig)


def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(path) as archive:
        xy, samples, _ = prepare(archive, FREEZE)
        good = shoreline_mask(archive, samples)
        shore = np.flatnonzero(archive["shore"])
        along, side = archive["along"], archive["side"]
        good = good[shore]

        def cell(start, low, high, split=False):
            strips = np.linspace(low, high, 3 if split else 2)
            groups = []
            for lo, hi in zip(strips[:-1], strips[1:], strict=True):
                ids = np.flatnonzero(good & (along >= start) & (along < start + 150) &
                                     (side >= lo) & (side < hi))
                if np.histogram(along[ids], start + np.arange(4)*50)[0].min() < 3:
                    return None
                groups.append(shore[ids])
            return np.concatenate(groups)

        groups = pair_groups(cell, 1)
        space_controls = pair_groups(cell, 2)
        pixel_groups = [ids for pair in groups.values() for ids in pair]
        geometry = list(enumerate(pixel_groups))
        dates, series = invert_at((xy, samples, geometry), EVENT - DAYS)
        use = dates > np.datetime64("2020-01-31")
        trend = slope(dates[use], series[use, ::2] - series[use, 1::2], 90)
        i = list(groups).index(G2)
        left, right = series[:, 2*i:2*i+2].T
        trace = pd.DataFrame(dict(date=dates, south_mm=left, north_mm=right, difference_mm=left-right))
        trace.to_csv(out / "g2_trace.csv", index=False)
        np.savez_compressed(out / "g2_pixel_indices.npz", south=groups[G2][0], north=groups[G2][1])
        rank = int(1 + (trend > trend[i]).sum())
        validation = dict(pixels=[len(ids) for ids in groups[G2]], up_epochs=int(use.sum()),
                          final_up=str(dates[-1]), trend_mm_per_90d=float(trend[i]), rank=rank,
                          rank_count=len(groups))
        assert validation["pixels"] == [39, 36] and rank == 96 and len(groups) == 167, validation
        np.testing.assert_allclose(trend[i], -.05972738, atol=2e-5)
        print("Joint Up baseline reproduced", flush=True)

        observations, controls, trials, calibration, closures = [], [], [], [], []
        limits = {}
        for orbit, (dates, edges, los, bg, ref, vertical, _) in zip(ORBITS, samples, strict=True):
            use = select_pairs(dates, edges, EVENT - DAYS)
            edges, raw = edges[use], los[use]
            intervals = dates[edges]
            corrected = correct_pairs(xy, raw, bg, ref)
            signal = contrast(corrected, groups[G2])
            finite_short = np.isfinite(signal) & ((intervals[:, 1]-intervals[:, 0]) == 12*DAYS)
            train = finite_short & (intervals[:, 0] > FREEZE) & (intervals[:, 1] < np.datetime64("2019-01-01"))
            limit = limits[orbit] = threshold(signal[train])
            held = finite_short & (intervals[:, 0] >= np.datetime64("2019-01-01")) & (
                intervals[:, 1] < np.datetime64("2020-01-01"))
            for quarter in range(1, 5):
                month = pd.DatetimeIndex(intervals[:, 1]).quarter
                data = signal[held & (month == quarter)]
                calibration.append(dict(orbit=orbit, threshold_mm=limit, calibration_pairs=int(train.sum()),
                                        validation_quarter=quarter, validation_pairs=len(data),
                                        exceedances=int((data > limit).sum())))
            for experiment, start, end in (("2019", "2019-01-05", "2019-11-23"),
                                           ("April coverage", "2020-04-01", "2020-04-30")):
                step = 7 if experiment == "2019" else 1
                triggers = np.arange(np.datetime64(start), np.datetime64(end)+DAYS, step*DAYS)
                restrict = ((intervals[:, 0] >= np.datetime64("2019-01-01")) &
                            (intervals[:, 1] < np.datetime64("2020-01-01"))) if experiment == "2019" else (
                            intervals[:, 1] >= np.datetime64("2020-04-01"))
                trials.extend(simulate(orbit, intervals[restrict], corrected[restrict], vertical,
                                       groups[G2], limit, triggers, experiment))
            rows, distribution, pixel_closure = audit_orbit(orbit, dates, edges, raw, corrected,
                                             archive[f"{orbit}_coh"][use], space_controls)
            closures.append(pixel_closure)
            observations.extend(rows)
            controls.extend(distribution)
            print(f"{orbit} pair audit and detection trials complete", flush=True)

    pd.concat(closures).to_csv(out / "g2_pixel_closure.csv", index=False)
    observations = pd.DataFrame(observations)
    observations.to_csv(out / "last_pairs.csv", index=False)
    controls = pd.DataFrame(controls)
    controls.to_csv(out / "observed_controls.csv", index=False)
    comparisons = []
    for orbit, frame in controls.groupby("orbit"):
        end = np.datetime64(LAST[orbit][-1])
        target = frame[(frame.end == end) & (frame.boundary_m == G2)].contrast_mm.iloc[0]
        temporal = frame[(frame.end < end) & (frame.boundary_m == G2)]
        for name, pool in (("spatial_300m", frame[(frame.end == end) & (frame.boundary_m != G2)]),
                           ("historical_12d", temporal),
                           ("historical_spring_12d", temporal[temporal.spring])):
            comparisons.append(dict(orbit=orbit, comparison=name, target_mm=target,
                                    control_count=len(pool), controls_at_least_target=int(
                                        (pool.contrast_mm >= target).sum())))
    pd.DataFrame(comparisons).to_csv(out / "control_ranks.csv", index=False)
    pd.DataFrame(calibration).to_csv(out / "threshold_validation.csv", index=False)
    curves = detection_tables(pd.DataFrame(trials), out)
    plot_results(trace.loc[trace.date >= pd.Timestamp("2020-02-01")], observations, limits, curves, out)
    (out / "parameters.json").write_text(json.dumps(dict(
        g2_m=G2, archive=str(path), mask_cutoff=str(FREEZE), threshold_quantile=.95,
        ranking_budget_fraction=.05, rank_tie_break="increasing chainage", **validation), indent=2))
    spatial_ranking(xy, samples, cell, out)
    print("Spatial ranking complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.cache, args.out)
