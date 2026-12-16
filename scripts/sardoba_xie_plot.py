"""Comparison figures from the Sardoba tables."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, RED, GREEN, GRAY = "#175679", "#b44326", "#007765", "#64717d"


def plot(out):
    def read(name, dates=None):
        return pd.read_csv(out / (name + ".csv"), parse_dates=dates)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "axes.axisbelow": True,
            "axes.titlepad": 10,
        }
    )

    def canvas(title, titles, rows=3):
        fig, axes = plt.subplots(rows, 2, figsize=(14, 3.45 * rows + 0.65), layout="constrained")
        fig.suptitle(title, fontsize=17, weight="bold", color="#132e40")
        for ax, label in zip(axes.flat, titles):
            ax.set_title(label)
            ax.grid(axis="y", color="#dce3e6", lw=0.7)
        return fig, axes.ravel()

    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=170)
        plt.close(fig)

    f = read("fit")
    v = read("series", ["date"])
    st = read("storage", ["date"])
    pairs = read("altimetry", ["date"]).query("source=='atl03'")
    fs = read("slopes", ["date"]).query("c==10 and phi==22.5 and slices==80 and D==100")
    day = read("daily", ["date"])
    hour = read("hourly", ["local_hour"])
    fig, (a, b, c, d, e, g) = canvas(
        "Sardoba   /   Independent comparison with Xie et al. (2022)",
        [
            "A    Water elevation, m above WGS84 ellipsoid",
            "B    Signed error against ATL03, m",
            "C    Settlement across 171 shoreline cells, mm",
            "D    Forecast RMSE, 11 May to 13 December 2020, mm",
            "E    Simplified Bishop scenarios, FS",
            "F    Rain near 29 April 2020, mm",
        ],
    )
    for dem, col in [("AW3D30", BLUE), ("GLO30", RED)]:
        a.plot(st.date, st[dem], color=col, label=dem, lw=1.6)
    pt = pairs.drop_duplicates("date")
    a.scatter(
        pt.date, pt.laser, c=GREEN, s=55, marker="D", edgecolors="white", label="ATL03", zorder=5
    )
    a.legend(ncol=3, loc="lower center")
    b.axhline(0, color=GRAY, lw=0.8)
    for i, ((method, dem), z) in enumerate(pairs.groupby(["method", "dem"])):
        b.bar(
            np.arange(3) + 0.19 * (i - 1.5),
            z.error,
            width=0.18,
            color=[BLUE, RED, "#78acc6", "#df917b"][i],
            label=method + " / " + dem,
        )
    b.set_xticks(range(3), pt.date.dt.strftime("%d %b %Y"))
    b.legend(ncol=2, loc="lower left")
    b.set_ylim(-1.75, 0.72)
    q = v.groupby("date").obs.quantile([0.1, 0.5, 0.9]).unstack()
    c.fill_between(q.index, q[0.1], q[0.9], color="#d4e5ed", label="10–90% spatial range")
    c.plot(q.index, q[0.5], color=BLUE, label="Median observed")
    c.plot(q.index, v.groupby("date").fit.median(), color=RED, ls="--", label="Median model")
    c.axvline(pd.Timestamp("2020-05-01"), color=GRAY, ls=":")
    c.invert_yaxis()
    c.legend(loc="lower left")
    errors = [6.7, *np.sqrt((f[["persistence_test_mm", "test_mm", "linear_test_mm"]] ** 2).mean())]
    bars = d.barh(
        ["Xie et al.¹", "Last observation", "Exponential", "Linear trend"],
        errors,
        color=[GRAY, GREEN, BLUE, RED],
    )
    d.bar_label(bars, fmt="%.2f", padding=4)
    d.set_xlim(0, 32)
    d.invert_yaxis()
    d.set_xlabel("¹ Published benchmark uses a different set of measurement points.")
    for side, col, ref in [("up", BLUE, [2.6, 3.32]), ("down", RED, [3.1, 2.42])]:
        z = fs[fs.slope == side]
        e.plot(z.depth, z.FS, ".-", color=col, label=side + "stream")
        e.scatter([8.4, 25.7], ref, marker="x", s=52, color=col, label="Xie " + side + "stream")
    e.legend(ncol=2, loc="center left")
    e.set_xlabel("Pool depth, m    /    assumed diffusivity 100 m²/day")
    rr = day.loc[day.date == "2020-04-29"].iloc[0]
    mid = (rr.IMERG_local_low + rr.IMERG_local_high) / 2
    g.bar(
        ["ERA5", "Dzizak", "Syr Dar’ya", "IMERG", "Yangiyer¹"],
        [rr.precip_mm, rr.dz_mm, rr.syr_mm, mid, 45],
        color=[BLUE, GREEN, GREEN, RED, GRAY],
    )
    g.errorbar(3, mid, yerr=mid - rr.IMERG_local_low, color="black", capsize=5)
    g.set_xlabel("¹ Yangiyer, 29–30 April (Xie et al.). Reporting windows differ.")
    save(fig, "Sardoba_Xie")
    fig, (a, b, c, d, e, g) = canvas(
        "Sardoba   /   Sensitivity and event observations",
        [
            "A    Settlement index by assumed age, H = 32 m",
            "B    Pre-event Pearson r by cell",
            "C    Critical arcs at high pool, indicative section (m)",
            "D    Annual precipitation, ERA5 (mm)",
            "E    Daily precipitation, April and May (mm)",
            "F    Hourly wind, ERA5 (m/s), local time",
        ],
    )
    si = read("si").query("height==32")
    for age, z in si.groupby("age"):
        a.scatter(z.s_m / 1000, z.final_pre_SI, s=6, label=f"{age:g} yr")
    a.axhline(0.02, ls="--", color=GRAY)
    a.set_xlabel("Distance along shoreline, km")
    a.legend(ncol=4)
    b.boxplot(
        [f[k] for k in ["S_H", "E_H", "S_T", "E_T"]],
        tick_labels=["Settlement / H", "East / H", "Settlement / T", "East / T"],
    )
    b.axhline(0, color=GRAY, lw=0.7)
    b.set_xlabel("Exponential settlement residuals and linearly detrended East")
    with np.load(out / "heads.npz") as h:
        c.plot(h["x"], h["ground"], color=GRAY)
        c.plot(h["x"], h["head"][-1], color=GREEN, ls="--", label="Head")
    for _, r in fs[fs.date == fs.date.max()].iterrows():
        x = np.linspace(r.exit, r.entry, 200)
        c.plot(x, r.yc - np.sqrt(r.radius**2 - (x - r.xc) ** 2), label=r.slope + "stream")
    c.set_aspect("equal", adjustable="datalim")
    c.legend(ncol=3, loc="lower center")
    year = read("annual")
    d.bar(year.date, year.rain_mm, color=BLUE)
    e.fill_between(
        day.date,
        day.IMERG_UTC_low,
        day.IMERG_UTC_high,
        color=RED,
        alpha=0.7,
        label="IMERG bounds (UTC)",
    )
    e.plot(day.date, day.precip_mm, color=BLUE, label="ERA5 (UTC+5)")
    e.legend()
    e.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    g.plot(hour.local_hour, hour.wind_speed_10m, color=BLUE, label="10 m wind")
    g.plot(hour.local_hour, hour.wind_gusts_10m, color=RED, label="Gust")
    g.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    g.legend()
    save(fig, "Sensitivity")
