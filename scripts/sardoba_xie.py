"""Local comparison with Xie et al. (2022), DOI 10.1016/j.jag.2022.102849."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr

EVENT = np.datetime64("2020-05-01")


def hydro(src, out):
    df = pd.read_csv(src / "water.csv", parse_dates=["date"]).sort_values("date")
    with np.load(src / "beds.npz") as beds:
        for key in ("AW3D30", "GLO30"):
            z = np.sort(beds[key].astype(float))
            area = np.arange(1, len(z) + 1) * 0.0001
            if not np.isfinite(z).all() or df.water_area_km2.max() > area[-1]:
                raise ValueError("Invalid common basin")
            h = np.interp(df.water_area_km2, area, z)
            df[key] = h
            n = np.searchsorted(z, h)
            df[key + "_km3"] = (n * h - np.r_[0.0, z.cumsum()][n]) * 1e-7
    df.to_csv(out / "storage.csv", index=False)
    shoreline = pd.read_csv(src / "shore.csv", parse_dates=["date"])
    edge = (
        shoreline[shoreline.distance > 500]
        .groupby("date")
        .agg(
            AW3D30=("AW3D30", "mean"),
            GLO30=("GLO30", "mean"),
            n=("x", "size"),
            area=("area", "first"),
        )
        .reset_index()
    )
    edge.to_csv(out / "shore_levels.csv", index=False)
    records = []
    for file, key in [("atl03", "ATL03"), ("laser", "icesat2_h_m")]:
        for _, row in pd.read_csv(src / (file + ".csv"), parse_dates=["date"]).iterrows():
            t = row.date
            for method, levels in [("area", df), ("shore", edge)]:
                valid = levels[(levels.date < EVENT) == (t < EVENT)]
                before, after = valid[valid.date <= t], valid[valid.date >= t]
                if before.empty or after.empty:
                    raise ValueError("Laser date outside optical range")
                a, b = before.iloc[-1], after.iloc[0]
                weight = (t - a.date).days / max(1, (b.date - a.date).days)
                for dem in ["AW3D30", "GLO30"]:
                    value = (1 - weight) * a[dem] + weight * b[dem]
                    records.append(
                        [method, file, t, a.date, b.date, dem, row[key], value, value - row[key]]
                    )
    pairs = pd.DataFrame(
        records,
        columns=["method", "source", "date", "before", "after", "dem", "laser", "optical", "error"],
    )
    pairs.to_csv(out / "altimetry.csv", index=False)
    print(
        "Level MAE (m)",
        pairs.groupby(["method", "source", "dem"]).error.apply(lambda v: v.abs().mean()),
    )
    return df


def exponential(t, s, train):
    # S = offset + A*(1-exp(-beta*t)), equivalent to Eq. 2 with a free origin.
    def fit(beta):
        x = -np.expm1(-beta * t)
        xx, yy = x[train], s[train]
        slope = max(0.0, ((xx - xx.mean()) @ yy) / np.sum((xx - xx.mean()) ** 2))
        offset = yy.mean() - slope * xx.mean()
        return offset + slope * x, offset, slope

    def error(log_beta):
        return np.mean((fit(np.exp(log_beta))[0][train] - s[train]) ** 2)

    opt = minimize_scalar(error, bounds=(-8, 2), method="bounded")
    if not opt.success:
        raise RuntimeError("Failed exponential fit")
    beta = np.exp(opt.x)
    y, c, a = fit(beta)
    return y, beta, c, a


def decompose(b):
    xy = b["xy"]
    design = np.c_[np.ones(len(xy)), (xy - xy.mean(0)) / 1000]
    shore = b["shore"]
    good = shore.copy()
    los, vectors = [], []
    for orb in ("ASC", "DESC"):
        raw = b[orb + "_mm"].astype(float)
        stable = (b[orb + "_mean_coh"] >= 0.4) & np.isfinite(raw).all(0)
        good &= stable
        bg = stable & b["regular"] & ~shore
        if bg.sum() < 500:
            raise ValueError("Insufficient background pixels")
        plane = np.linalg.lstsq(design[bg], raw[:, bg].T, rcond=None)[0]
        los.append(raw[:, shore] - (design[shore] @ plane).T)
        inc, az = [np.deg2rad(b[orb + "_" + k][shore]) for k in ("incidence_deg", "look_az_deg")]
        vectors.append((np.cos(inc), -np.sin(inc) * np.sin(az)))
    ta, td = b["ASC_dates"], b["DESC_dates"]
    ids = np.flatnonzero((ta >= td[0]) & (ta <= td[-1]))
    l = np.searchsorted(td, ta[ids], side="right") - 1
    r = np.searchsorted(td, ta[ids])
    use = (td[l] < EVENT) == (td[r] < EVENT)
    ids, l, r = ids[use], l[use], r[use]
    w = ((ta[ids] - td[l]).astype(float) / np.maximum(1, (td[r] - td[l]).astype(float)))[:, None]
    a, d = los[0][ids], (1 - w) * los[1][l] + w * los[1][r]
    a, d = a - a[0], d - d[0]
    (av, ae), (dv, de) = vectors
    det = av * de - ae * dv
    if np.any(abs(det) < 0.1):
        raise ValueError("Ill conditioned LOS decomposition")
    return ta[ids], (a * de - d * ae) / det, (av * d - dv * a) / det, good[shore]


def settlement_index(obs, t, height, age):
    if age <= 0 or height <= 0:
        raise ValueError("Positive construction age and height required")
    return np.r_[np.nan, (obs[1:] - obs[0]) / (1000 * height * np.log10(1 + (t[1:] - t[0]) / age))]


def settlement(src, out, df):
    with np.load(src / "los.npz") as b:
        dates, up, east, good = decompose(b)
        s, r = b["along"], b["side"]
    t = (dates - dates[0]).astype(float) / 365.25
    pre = dates < EVENT
    met = pd.read_csv(src / "era.csv", parse_dates=["date"]).set_index("date")
    temperature = met.temp_c.reindex(pd.to_datetime(dates)).values
    h = np.full(len(dates), np.nan)
    for period in (pre, ~pre):
        w = df[(df.date < EVENT) == bool(pre[period][0])]
        h[period] = np.interp(
            dates[period].astype(float),
            w.date.values.astype("datetime64[D]").astype(float),
            w.AW3D30,
            left=np.nan,
            right=np.nan,
        )
    rows, series, sens = [], [], []
    for start in range(0, 27300, 150):
        use = good & (r >= 15) & (r < 65) & (s >= start) & (s < start + 150)
        if np.histogram(s[use], bins=start + np.arange(4) * 50)[0].min() < 3:
            continue
        obs = -up[:, use].mean(1)
        e = east[:, use].mean(1)
        fit, beta, c, a = exponential(t, obs, pre)
        residual = obs - fit
        linear = np.polyval(np.polyfit(t[pre], obs[pre], 1), t)
        east_res = e - np.polyval(np.polyfit(t[pre], e[pre], 1), t)

        def corr(y, x):
            ok = pre & np.isfinite(x)
            return pearsonr(y[ok], x[ok]).statistic

        def rms(v):
            return np.sqrt(np.mean(v**2))

        rows.append(
            [
                start + 75,
                use.sum(),
                beta,
                c,
                a,
                rms(residual[pre]),
                rms(residual[~pre]),
                rms(residual),
                corr(residual, h),
                corr(east_res, h),
                corr(residual, temperature),
                corr(east_res, temperature),
                corr(-obs, h),
                corr(e, h),
                corr(-obs, temperature),
                corr(e, temperature),
                rms((obs - linear)[~pre]),
                rms((obs - obs[pre][-1])[~pre]),
            ]
        )
        for age in (0.25, 1, 2, 4):
            for height in (24, 32):
                si = settlement_index(obs, t, height, age)
                sens.append([start + 75, age, height, si[pre][-1], np.mean(si[pre][1:] < 0.02)])
                if age == 1 and height == 32:
                    series.extend(zip([start + 75] * len(t), dates, obs, fit, residual, si))
    table = pd.DataFrame(
        rows,
        columns=[
            "s_m",
            "n",
            "beta",
            "offset",
            "amplitude",
            "fit_mm",
            "test_mm",
            "overall_mm",
            "S_H",
            "E_H",
            "S_T",
            "E_T",
            "Up_H_raw",
            "East_H_raw",
            "Up_T_raw",
            "East_T_raw",
            "linear_test_mm",
            "persistence_test_mm",
        ],
    )
    table.to_csv(out / "fit.csv", index=False)
    pd.DataFrame(series, columns=["s_m", "date", "obs", "fit", "residual", "SI"]).to_csv(
        out / "series.csv", index=False
    )
    pd.DataFrame(sens, columns=["s_m", "age", "height", "final_pre_SI", "fraction_below"]).to_csv(
        out / "si.csv", index=False
    )
    sensitivity(out, up, good, s, r, t, pre)
    print(
        len(table),
        pre.sum(),
        (~pre).sum(),
        np.sqrt((table[["fit_mm", "test_mm", "overall_mm"]] ** 2).mean()),
    )
    print(table[["S_H", "E_H", "S_T", "E_T"]].abs().median())


def weather(src, out):
    era = pd.read_csv(src / "era.csv", parse_dates=["date"]).set_index("date")
    era.groupby(era.index.year).agg(
        rain_mm=("precip_mm", "sum"), wind_ms=("wind_mean_ms", "mean"), days=("precip_mm", "count")
    ).to_csv(out / "annual.csv")
    daily = pd.read_csv(src / "imerg_day.csv", parse_dates=["utc"]).set_index("utc")
    daily = (daily * 24).add_prefix("IMERG_UTC_")
    daily = daily.join(era[["wind_max_ms", "wind_gust_ms", "precip_mm"]])
    for code in ["dz", "syr"]:
        obs = pd.read_csv(src / (code + ".csv"), parse_dates=["DATE"]).set_index("DATE")
        daily[code + "_mm"] = obs.PRCP.where((obs.PRCP < 99) & (obs.PRCP_ATTRIBUTES != "I")) * 25.4
        daily[code + "_flag"] = obs.PRCP_ATTRIBUTES
        daily[code + "_max_ms"] = obs.MXSPD.where(obs.MXSPD < 999) * 0.514444
    half = pd.read_csv(src / "imerg_half.csv", parse_dates=["utc"]).set_index("utc")
    half.index += pd.Timedelta(hours=5)
    if not half.index.equals(pd.date_range("2020-04-28", "2020-05-01 06:30", freq="30min")):
        raise ValueError("Incomplete IMERG window")
    hourly = half.resample("h").sum(min_count=2) * 0.5
    hourly = hourly.join(pd.read_csv(src / "hourly.csv", parse_dates=["time"]).set_index("time"))
    if hourly[["wind_speed_10m", "wind_gusts_10m"]].isna().any().any():
        raise ValueError("Missing hourly wind")
    hourly.to_csv(out / "hourly.csv", index_label="local_hour")
    daily = daily.join(
        hourly[["low", "high"]].resample("D").sum(min_count=24).add_prefix("IMERG_local_")
    )
    daily.to_csv(out / "daily.csv", index_label="date")


def sensitivity(out, up, good, s, r, t, pre):
    rows = []
    for offset in (35, 40, 45, 55):
        for omit in (False, True):
            errors = []
            for start in range(0, 27300, 150):
                if omit and abs(start + 75 - 5110.76) < 375:
                    continue
                use = (
                    good & (r >= offset - 25) & (r < offset + 25) & (s >= start) & (s < start + 150)
                )
                if np.histogram(s[use], bins=start + np.arange(4) * 50)[0].min() < 3:
                    continue
                y = -up[:, use].mean(1)
                errors.append(y - exponential(t, y, pre)[0])
            e = np.asarray(errors)
            rows.append(
                [
                    offset,
                    omit,
                    len(e),
                    *(np.sqrt(np.mean(a * a)) for a in [e[:, pre], e[:, ~pre], e]),
                ]
            )
    pd.DataFrame(rows, columns=["offset", "omit_event", "n", "fit", "test", "overall"]).to_csv(
        out / "sensitivity.csv", index=False
    )


if __name__ == "__main__":
    from sardoba_slopes import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    water = hydro(args.inputs, args.out)
    settlement(args.inputs, args.out, water)
    weather(args.inputs, args.out)
    run(args.out)

    from sardoba_xie_plot import plot

    plot(args.out)
