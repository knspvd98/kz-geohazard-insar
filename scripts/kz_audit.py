"""Create the audit trail, time-aligned forcing, and coverage diagnostics."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely as sh
from kz_unified import axes, TRACKS, DATA, banks, imagery
import vorosh_crest as vc

NAMES = {
    "vorosh": "Ворошиловское",
    "shardara": "Шардара",
    "karat": "Каратомарское",
    "verkh": "Верхнетобольское",
    "aktogay": "Актогай",
    "ssgpo": "ССГПО",
}


def register(work):
    folder = work / "kz"
    registry = []
    vertices = []
    optical = pd.read_csv(DATA / "optical.csv")
    for site in NAMES:
        src = optical.query("site==@site and year==2020").iloc[0].sources.split(";")
        files = imagery(work, site)
        assert all(any(k.split("_")[2][:8] in name for k in src) for name, _ in files)
        for name, line in axes(site).items():
            visual_date = "2023-08-31" if site in banks.TAILINGS else "2020-04-29"
            date = (
                visual_date
                if name == "visual"
                else (
                    "2020-08-28" if name == "primary" and site == "vorosh" else "2020"
                )
            )
            registry.append(
                dict(
                    site=site,
                    geometry=name,
                    epsg=TRACKS[site][0],
                    axis_vintage=date,
                    type="tailings" if site in banks.TAILINGS else "reservoir",
                    length_m=line.length,
                    axis_source="Esri Wayback, manually traced"
                    if name == "visual"
                    else "historical transfer inputs",
                    water_sources=";".join(src),
                    dry_last=max(k.split("_")[2][:8] for k in src),
                    target_offset_m=line.distance(sh.Point(vc.xy(710, 310)))
                    if site == "vorosh"
                    else np.nan,
                    event="2024-03-30" if site == "vorosh" else "unknown",
                    target_source="Figure 7a, 10.3389/feart.2025.1638088"
                    if site == "vorosh"
                    else "",
                    target_m=line.project(sh.Point(vc.xy(710, 310)))
                    if site == "vorosh"
                    else np.nan,
                )
            )
            for j, (x, y) in enumerate(line.coords):
                vertices.append(
                    dict(site=site, geometry=name, vertex=j, east=x, north=y)
                )
    pd.DataFrame(registry).to_csv(folder / "registry.csv", index=False)
    pd.DataFrame(vertices).to_csv(folder / "vertices.csv", index=False)


def audit(work, mode):
    folder = work / "kz" / mode
    scores = pd.read_csv(folder / "scores.csv")
    moments = pd.read_csv(folder / "networks.csv")
    context = []
    for site, g in moments.groupby("site"):
        w = pd.read_csv(DATA / (site + "_weather.csv"), parse_dates=["time"]).set_index(
            "time"
        )
        for t in sorted(g.cutoff.unique()):
            weather = w.reindex(pd.date_range(end=t, periods=30))
            row = dict(site=site, cutoff=t)
            for d in (7, 30):
                row[f"rain_{d}d_mm"] = weather.precipitation_sum.tail(d).sum(
                    min_count=d
                )
                temp = weather.temperature_2m_mean.tail(d)
                row[f"temp_{d}d_C"] = temp.mean() if temp.count() == d else np.nan
            context.append(row)
    pd.DataFrame(context).to_csv(folder / "weather.csv", index=False)
    if not scores.status.eq("ok").any():
        return
    ins = pd.read_csv(folder / "inspection.csv")
    coords = []
    for r in ins.itertuples():
        p = axes(r.site)[r.geometry].interpolate(r.peak)
        coords.append([p.x, p.y])
    ins[["east", "north"]] = coords
    keys = ["site", "source", "orbit", "index_date", "lead", "method"]
    p = ins.query('geometry=="primary"')
    compare = ins.query('geometry!="primary"').merge(
        p, on=keys, suffixes=("", "_original")
    )
    compare["peak_shift_m"] = np.hypot(
        compare.east - compare.east_original, compare.north - compare.north_original
    )
    compare.to_csv(folder / "sensitivity.csv", index=False)
    ins.to_csv(folder / "locations.csv", index=False)
    chosen = ins.query("lead==30")
    chosen.groupby(["geometry", "site", "orbit", "method"]).agg(
        n=("flag", "size"),
        above_us95=("flag", "sum"),
        median=("score", "median"),
        coverage=("supported_fraction", "median"),
    ).reset_index().to_csv(folder / "summary.csv", index=False)
    if mode == "cached":
        p = p.query("lead==30")
        fig, axs = plt.subplots(3, 2, figsize=(12, 8), layout="constrained")
        for ax, ((site, orb), g) in zip(axs.flat, p.groupby(["site", "orbit"])):
            for method, color, marker in [
                ("M2", "#046c76", "o"),
                ("speed", "#b14d26", "x"),
            ]:
                z = g[g.method == method]
                ax.scatter(
                    pd.to_datetime(z.index_date),
                    z.peak / 1000,
                    s=22,
                    c=color,
                    marker=marker,
                    label=method,
                )
            ax.set_title(f"{NAMES[site]}   {orb}", loc="left")
            ax.grid(alpha=0.2)
            ax.tick_params(axis="x", labelsize=8, rotation=18)
            ax.set_ylabel("км вдоль оси")
        axs[0, 0].legend(ncols=2, fontsize=8)
        fig.suptitle(
            "Положение максимума на общей маске • сезонные данные, отсечка 30 суток"
        )
        fig.savefig(folder / "peaks.png", dpi=160)
        plt.close(fig)


def plot(work):
    folder = work / "kz"
    fig, axs = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    for ax, site in zip(axs.flat, NAMES):
        x0, y0, x1, y1 = sh.union_all(list(axes(site).values())).bounds
        pad = 25 if site == "vorosh" else 110
        dx = max((x1 - x0) / 750, 1)
        xx, yy = np.meshgrid(
            np.arange(x0 - pad, x1 + pad, dx), np.arange(y0 - pad, y1 + pad, dx)
        )
        from kz_unified import sample

        raster = []
        for _, layers in imagery(work, site):
            g, b, c = [sample(layer, xx, yy) for layer in layers]
            raster.append(
                np.where(
                    np.isin(c, [4, 5, 6, 7]) & (g > 0) & (b > 0),
                    (g - b) / (g + b + 1),
                    np.nan,
                )
            )
        z = np.ma.median(np.ma.masked_invalid(np.stack(raster)), axis=0)
        ax.imshow(
            z,
            extent=(xx.min(), xx.max(), yy.min(), yy.max()),
            origin="lower",
            cmap="BrBG",
            vmin=-0.45,
            vmax=0.45,
        )
        for name, col in [("primary", "#153153"), ("visual", "#e65315")]:
            ax.plot(*axes(site)[name].xy, color=col, lw=1.3, label=name)
        if site == "vorosh":
            ax.scatter(
                *vc.xy(710, 310),
                marker="*",
                s=110,
                color="#f7c337",
                edgecolor="black",
                zorder=5,
            )
        ax.axis("off")
        ax.set_title(NAMES[site], loc="left")
    fig.suptitle(
        "Sentinel-2, 2020 • индекс воды NDWI     |     Синяя линия — исходная ось, оранжевая — проверка по снимку"
    )
    fig.savefig(folder / "geometry.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    work = Path(sys.argv[1])
    register(work)
    plot(work)
    for mode in ["cached", "window", "filtered"]:
        if (work / "kz" / mode / "scores.csv").exists():
            audit(work, mode)
