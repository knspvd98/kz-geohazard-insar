"""Estimate Sardoba G2/G3 East sensitivity directly from cached LOS pairs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_sbas_2d import invert_sbas
from sardoba_absolute_replay import ORIGINS, prepare
from sardoba_xie_matched import ANCHOR


def rates(series, dates, start, seasonal):
    keep = dates >= np.datetime64(start)
    t = (dates[keep] - dates[keep][0]).astype(float) / 365.25
    design = np.c_[np.ones(len(t)), t]
    if seasonal:
        design = np.c_[design, np.sin(2*np.pi*t), np.cos(2*np.pi*t)]
    return np.linalg.lstsq(design, series[keep], rcond=None)[0][1]


def run(cache, out):
    with np.load(cache) as data:
        xy, samples, cells = prepare(data, ORIGINS[0])
        shore = np.flatnonzero(data["shore"])
        stable = np.isin(shore, np.concatenate([ids for _, ids in cells]))
        along, side = data["along"], data["side"]
        geometry = []
        for orbit in ("ASC", "DESC"):
            inc = np.deg2rad(data[f"{orbit}_incidence_deg"])
            az = np.deg2rad(data[f"{orbit}_look_az_deg"])
            geometry.append(np.c_[np.cos(inc), -np.sin(inc)*np.sin(az), -np.sin(inc)*np.cos(az)])
    groups = []
    for label, delta in [("G2", -75), ("G3", 75)]:
        for offset in (-50, 0, 50):
            center = ANCHOR + delta + offset
            selected = stable & (abs(along-center) < 75) & (side >= 15) & (side < 65)
            groups.append((label, offset, shore[selected]))
    pixels = np.unique(np.concatenate([ids for _, _, ids in groups]))
    planar = np.c_[np.ones(len(xy)), (xy - xy.mean(0)) / 1000]
    series, date_vectors = [], []
    for dates, edges, los, bg, ref, _, _ in samples:
        stop = np.searchsorted(dates, np.datetime64("2020-04-30"), side="right")
        use = edges[:, 1] < stop
        picked = np.unique(np.r_[pixels, np.flatnonzero(bg | ref)])
        y = los[np.ix_(use, picked)].astype(float)
        if (np.isfinite(y[:, ref[picked]]).sum(1) < 15).any():
            raise ValueError("Missing reference on a pair")
        y -= np.nanmedian(y[:, ref[picked]], axis=1, keepdims=True)
        disp, _ = invert_sbas(y[:, None, :], edges[use], stop, np.ones((1, len(picked)), bool))
        disp = disp[:, 0, :].astype(float)
        valid = np.isfinite(disp).all(0)
        if not valid[np.searchsorted(picked, pixels)].all():
            raise ValueError("Incomplete G2/G3 histories")
        stable_bg = valid & bg[picked]
        stable_ref = valid & ref[picked]
        coefficients = np.linalg.lstsq(planar[picked][stable_bg], disp[:, stable_bg].T,
                                       rcond=None)[0]
        linear = disp - (planar[picked] @ coefficients).T
        tracks = {}
        for method, values in [("reference_only", disp), ("planar", linear)]:
            referenced = values - np.median(values[:, stable_ref], axis=1)[:, None]
            tracks[method] = referenced[:, np.searchsorted(picked, pixels)]
        series.append(tracks)
        date_vectors.append(dates[:stop])

    a, d = date_vectors
    common = a[(a >= d[0]) & (a <= d[-1])]
    left = np.searchsorted(d, common, side="right") - 1
    right = np.searchsorted(d, common)
    weights = ((common-d[left]).astype(float) /
               np.maximum((d[right]-d[left]).astype(float), 1))[:, None]
    av, ae, an = geometry[0][pixels].T
    dv, de, dn = geometry[1][pixels].T
    det = av*de - ae*dv
    if np.any(abs(det) < 0.1):
        raise ValueError("Poor LOS geometry")
    east_north = (av*dn-dv*an)/det
    records = []
    for reference in ("planar", "reference_only"):
        ar, dr = [data[reference] for data in series]
        aligned = (1-weights)*dr[left] + weights*dr[right]
        for start in ("2015-05-01", "2017-01-01"):
            for seasonal in (False, True):
                for mode in ("native_epochs", "common_epochs"):
                    if mode == "native_epochs":
                        a_rate, d_rate = rates(ar, a, start, seasonal), rates(dr, d, start, seasonal)
                    else:
                        a_rate = rates(ar[np.searchsorted(a, common)], common, start, seasonal)
                        d_rate = rates(aligned, common, start, seasonal)
                    up = (de*a_rate - ae*d_rate) / det
                    east = (av*d_rate - dv*a_rate) / det
                    for label, offset, ids in groups:
                        ix = np.searchsorted(pixels, ids)
                        e, cross = east[ix].mean(), east_north[ix].mean()
                        records.append((label, offset, start, reference, seasonal, mode, len(ix),
                                        a_rate[ix].mean(), d_rate[ix].mean(), up[ix].mean(),
                                        e, cross, (e-5)/cross if abs(cross)>1e-5 else np.nan,
                                        e/cross if abs(cross)>1e-5 else np.nan))
    frame = pd.DataFrame(records, columns=[
        "window", "offset_m", "start", "reference", "seasonal", "timing", "pixels",
        "ASC_mm_yr", "DESC_mm_yr", "Up_mm_yr", "East_if_N0_mm_yr", "East_bias_per_North",
        "North_to_East5_mm_yr", "North_to_East0_mm_yr",
    ])
    frame.to_csv(out / "east_sensitivity.csv", index=False)
    pairs = frame.pivot(
        index=["offset_m", "start", "reference", "seasonal", "timing"],
        columns="window", values="East_if_N0_mm_yr",
    )
    (pairs.G3 - pairs.G2).rename("G3_minus_G2_mm_yr").to_csv(out / "east_local_contrast.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.cache, args.out)
