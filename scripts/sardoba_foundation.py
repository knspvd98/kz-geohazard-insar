"""Compare historical ground profiles and conditional seepage at three Sardoba sections."""

import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sardoba_fs_fig13 import SECTION
from sardoba_scan import BANK
from sardoba_seepage import Seepage
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

SITES = {"G2": 5100, "C7600": 7600, "C8650": 8650}
BANKS = pd.read_csv(BANK)


def xy(s, o):
    b = BANKS

    def at(k):
        return np.interp(s, b.s_m, b[k])

    return at("east_m") + o * at("normal_e"), at("north_m") + o * at("normal_n")


def terrain(work, out):
    with gzip.open(work / "s4local/srtm.gz") as f:
        dem = np.frombuffer(f.read(), ">i2").reshape(3601, 3601).astype(float)
    s = np.arange(3600, 9901, 10)[:, None]
    offset = np.arange(-300, 351, 10)
    lon, lat = Transformer.from_crs(32642, 4326, always_xy=True).transform(
        *xy(s, offset)
    )
    height = map_coordinates(dem, [(41 - lat) * 3600, (lon - 68) * 3600], order=1)
    with rasterio.open(work / "matched/egm.tif") as src:
        i, j = ~src.transform * (lon, lat)
        u, v = int(i.min()) - 2, int(j.min()) - 2
        g = src.read(
            1,
            window=rasterio.windows.Window(
                u, v, int(i.max()) - u + 4, int(j.max()) - v + 4
            ),
        )
        height += map_coordinates(g, [j - v - 0.5, i - u - 0.5], order=1)
    if not ((height > 200) & (height < 300)).all():
        raise ValueError("DEM coverage")
    pd.DataFrame(height, index=s[:, 0], columns=offset).to_csv(
        out / "terrain.csv", index_label="s_m"
    )
    floors = {}
    for site, c in SITES.items():
        floors[site] = np.median(
            height[np.ix_(abs(s[:, 0] - c) <= 150, (offset >= 0) & (offset <= 200))]
        )
    return floors


def scenario(args):
    site, floor, case, spacing, water = args
    # Keep slope ratios and a common assumed crest elevation. The conduit is
    # a hypothetical high-K contact in a 2D section, not a mapped pipe.
    scale = (264.5 - floor) / 32
    cutoff = case in ["wall", "bypass"]

    def multiplier(x, z):
        path = (z < 0) & (z >= -4) & (x >= 48) & (x <= 268)
        wall = (abs(x - 163) < 6) & (z < 0) & (z >= -9)
        k = np.ones(len(x))
        if cutoff:
            k[wall] = 0.01
        if case in ["contact", "bypass", "drained"]:
            k[path] = 10
        if case == "moderate":
            k[path] = 3
        if case == "tight":
            k[path] = 0.1
        return k

    m = Seepage(
        spacing,
        0.03,
        1,
        section=tuple(v * scale for v in SECTION),
        upstream_limit=160 * scale,
        toe=286 * scale,
        conductivity_multiplier=lambda x, z: multiplier(x / scale, z),
    )
    x, z = m.nodes.T
    if case == "drained":
        m.internal_drain = np.array(
            [
                ids[np.argmin(abs(z[ids]))]
                for col in np.unique(x[(x >= 240 * scale) & (x < 286 * scale)])
                if (ids := np.flatnonzero(x == col)).size
            ]
        )
    v = m.nodes[m.tri]
    a = np.concatenate([np.ones((*m.tri.shape, 1)), v], axis=2)
    grad = np.linalg.inv(a)[:, 1:]
    xc, zc = v.mean(1).T
    zone = (xc / scale > 265) & (xc / scale < 296) & (zc >= -6) & (zc < 0)
    head = np.maximum(0, water.iloc[0] - floor) * np.clip((286 - x / scale) / 256, 0, 1)
    for _ in range(10):
        head, _ = m.step(head, max(0, water.iloc[0] - floor), 500)
    rows = []
    for day, H in water.items():
        depth = max(0, H - floor)
        head, q = m.step(head, depth, 7)
        grad_h = (grad @ head[m.tri, None])[:, :, 0]
        i = np.linalg.norm(grad_h[zone], axis=1)
        rows.append(
            [
                site,
                case,
                spacing,
                day,
                floor,
                depth,
                -q[3],
                np.quantile(i, 0.95),
                np.quantile(-grad_h[zone, 1], 0.95),
                np.quantile(i * m.ks[zone], 0.95),
                abs(q[1] - q[2] - q[3]),
            ]
        )
    return rows


def hydraulic(work, out):
    floors = terrain(work, out)
    print(floors, flush=True)
    water = (
        pd.read_csv(
            out.parent / "sardoba_reconstruction/water_storage.csv",
            parse_dates=["date"],
        )
        .set_index("date")
        .AW3D30.loc[:"2020-04-30"]
    )
    dates = pd.date_range(end="2020-04-30", periods=116, freq="7D")
    water = water.reindex(water.index.union(dates)).interpolate("time").loc[dates]
    jobs = [
        (s, h, c, d, water)
        for s, h in floors.items()
        for d in [4, 2.5]
        for c in ["uniform", "tight", "contact", "drained", "wall", "bypass"]
    ]
    with ProcessPoolExecutor(5) as pool:
        frames = list(pool.map(scenario, jobs))
    df = pd.DataFrame(
        [row for frame in frames for row in frame],
        columns=[
            "site",
            "case",
            "mesh",
            "date",
            "floor",
            "depth",
            "outflow_m2d",
            "i95",
            "upward_i95",
            "flux95_md",
            "balance_error",
        ],
    )
    extra = [
        (s, h + delta, c, 2.5, water)
        for s, h in floors.items()
        for delta in [-2, 0, 2]
        for c in ["uniform", "contact", "moderate"]
        if delta or c == "moderate"
    ]
    with ProcessPoolExecutor(5) as pool:
        rows = [r[-1] for r in pool.map(scenario, extra)]
    pd.DataFrame(rows, columns=df.columns).to_csv(out / "sensitivity.csv", index=False)
    df.to_csv(out / "seepage.csv", index=False)
    df[df.date == dates[-1]].to_csv(out / "final.csv", index=False)


def optical(work, out):
    cache = work / "s4local"
    rows = []
    for path in sorted(cache.glob("*_B08.npz")) + sorted(cache.glob("*_nir08.npz")):
        prefix = path.stem.rsplit("_", 1)[0]
        s2 = prefix.startswith("S2")
        date = prefix[11:19] if s2 else prefix[-8:]
        image = np.load(path)
        x, y = image["x"], image["y"]

        def band(name, mode="nearest", prefix=prefix, x=x, y=y):
            a = np.load(cache / f"{prefix}_{name}.npz")
            return RegularGridInterpolator(
                (a["y"], a["x"]), a["z"], method=mode, bounds_error=False, fill_value=0
            )((y[:, None], x[None, :]))

        if s2:
            good = np.isin(band("SCL"), [4, 5, 6])
            sw = band("B11", "linear")
            red = band("B04")
            nir = image["z"].astype(float)
            wet = band("B03") > nir
        else:
            good = (band("qa_pixel").astype(int) & 63) == 0
            sw = band("swir16") * 0.0000275 - 0.2
            red = band("red") * 0.0000275 - 0.2
            nir = image["z"] * 0.0000275 - 0.2
            wet = np.zeros_like(good)
        good &= (nir > 0) & (sw > 0) & (red > 0)
        ndmi = (nir - sw) / np.maximum(nir + sw, 1e-6)
        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        b = BANKS
        pts = np.stack(np.meshgrid(x, y), axis=-1)
        _, ix = cKDTree(b[["east_m", "north_m"]].values).query(pts)
        off = (pts[:, :, 0] - b.east_m.values[ix]) * b.normal_e.values[ix] + (
            pts[:, :, 1] - b.north_m.values[ix]
        ) * b.normal_n.values[ix]
        along = b.s_m.values[ix]
        for site, c in SITES.items():
            for lo, hi in [(-180, -60), (15, 115), (115, 215), (215, 315), (315, 415)]:
                box = (abs(along - c) <= 150) & (off >= lo) & (off < hi)
                valid = box & good
                if valid.sum() < 0.7 * box.sum() or valid.sum() < 8:
                    continue
                rows.append(
                    [
                        site,
                        date,
                        lo,
                        valid.sum(),
                        np.median(ndmi[valid]),
                        np.median(ndvi[valid]),
                        np.median(red[valid]) / (10000 if s2 else 1),
                        wet[valid].mean() if s2 else np.nan,
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns=["site", "date", "offset", "n", "ndmi", "ndvi", "red", "water_frac"],
    )
    df.to_csv(out / "optical.csv", index=False)


def radar(work, out):
    a = np.load(out.parent / "sardoba_stage4/sbas_2020-04-30.npz")
    c, y, d = a["c"], a["y"], pd.DatetimeIndex(a["d"])
    z = pd.read_csv(out / "terrain.csv").set_index("s_m")
    water = (
        pd.read_csv(
            out.parent / "sardoba_reconstruction/water_storage.csv",
            parse_dates=["date"],
        )
        .set_index("date")
        .AW3D30.loc[:"2020-04-30"]
    )
    h = water.reindex(water.index.union(d)).interpolate("time").loc[d]
    rows = []
    for site, center in SITES.items():
        i = np.argmin(abs(c - 75 - center))
        assert c[i] - c[i - 1] == 150
        limits = c[i] - 75
        ground = z[[str(k) for k in range(0, 201, 10)]].median(axis=1)
        for j in [i - 1, i]:
            rows.append(
                [
                    site,
                    c[j],
                    ground.loc[c[j] - 75 : c[j] + 75].median(),
                    y[-1, j],
                    y[-1, j] - y[d.year == 2018, j][-1],
                ]
            )
        delta = y[:, i - 1] - y[:, i]
        h0 = ground.loc[limits - 150 : limits + 150].median()
        data = pd.DataFrame(
            {"date": d, "contrast": delta, "head": (h - h0).clip(lower=0)}
        )
        data.to_csv(out / f"{site}.csv", index=False)
    pd.DataFrame(
        rows, columns=["site", "center", "ground", "settlement", "change_after_2018"]
    ).to_csv(out / "adjacent.csv", index=False)
    g = pd.read_csv(work / "strain/profiles.csv")
    g[g.s_m.isin([5100, 7600, 8650])].to_csv(out / "periods.csv", index=False)


def cross(cache, out):
    from sardoba_seasons import LABELS, YEARS, rates

    a = np.load(cache)
    ok = np.min([a[f"{y}_Up_coh"] for y in YEARS], axis=0) >= 0.4
    s, r = a["along_m"], a["side_m"]
    rows = []
    for component in ("ASC", "DESC", "Up"):
        v = rates(
            [(a[f"{y}_{component}_dates"], a[f"{y}_{component}_mm"]) for y in YEARS]
        )
        for site, c in SITES.items():
            for shift in range(-50, 51, 25):
                for length in [100, 150, 200]:
                    diffs = []
                    for lo in [15, 35, 75, 95]:
                        mask = ok & (r >= lo) & (r < lo + 20)
                        x = s - c - shift
                        if (
                            min(
                                np.sum(mask & (x >= k) & (x < k + 50))
                                for k in range(-length, length, 50)
                            )
                            < 3
                        ):
                            break
                        diffs.append(
                            v[:, mask & (x >= 0) & (x < length)].mean(1)
                            - v[:, mask & (x >= -length) & (x < 0)].mean(1)
                        )
                    if len(diffs) != 4:
                        continue
                    near, far = np.mean(diffs[:2], axis=0), np.mean(diffs[2:], axis=0)
                    for j in [-3, -2, -1]:
                        rows.append(
                            [
                                component,
                                site,
                                shift,
                                length,
                                LABELS[j],
                                near[j],
                                far[j],
                                near[j] - far[j],
                            ]
                        )
    pd.DataFrame(
        rows,
        columns=[
            "component",
            "site",
            "shift",
            "length",
            "period",
            "near",
            "far",
            "contrast",
        ],
    ).to_csv(out / "cross.csv", index=False)


def flanks(work, out):
    t = work / "s4local"
    s = np.arange(3700, 9751, 20)[:, None]
    o = np.arange(-200, 451, 10)
    x, y = xy(s, o)

    def read(path, key):
        a = np.load(path.with_name(path.name.replace("B08", key)))
        return RegularGridInterpolator(
            (a["y"], a["x"]), a["z"], method="nearest", bounds_error=False, fill_value=0
        )((y, x)).astype(float)

    R = []
    for path in sorted(t.glob("*B08*")):
        n, sw, red, scl, g = [
            read(path, k) for k in ["B08", "B11", "B04", "SCL", "B03"]
        ]
        good = np.isin(scl, [4, 5, 6]) & (n > 0) & (sw > 0)
        for off in [-150, 90, 140, 190, 240, 290]:
            for site, c in SITES.items():
                m = (o >= off) & (o < off + 100)
                for zone, ids in [
                    ("core", abs(s - c) < 150),
                    ("flank", (abs(s - c) > 200) & (abs(s - c) < 550)),
                ]:
                    mask = m & ids
                    j = good & mask
                    if j.sum() >= mask.sum() * 0.65:
                        R.append(
                            [
                                path.name[11:19],
                                off,
                                site,
                                zone,
                                np.median((n[j] - sw[j]) / (n[j] + sw[j])),
                                np.median((n[j] - red[j]) / (n[j] + red[j])),
                                np.mean(n[j] < g[j]),
                            ]
                        )
    df = pd.DataFrame(
        R, columns=["date", "start", "site", "zone", "ndmi", "ndvi", "wet"]
    )
    df.to_csv(out / "flanks.csv", index=False)


def figure(work, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
    t = work / "s4local"
    for ax, d in zip(axes[0], ["20080710", "20140913", "20150409"]):
        a = np.load(next(t.glob("*" + d + "_nir08.npz")))
        z = a["z"]
        ax.imshow(
            z,
            extent=[a["x"][0] - 15, a["x"][-1] + 15, a["y"][-1] - 15, a["y"][0] + 15],
            cmap="gray",
            vmin=np.percentile(z, 2),
            vmax=np.percentile(z, 98),
        )
        ax.plot(BANKS.east_m, BANKS.north_m, color="#ffc34a", lw=0.9, ls="--")
        for site, c in SITES.items():
            x, y = xy(c, 0)
            ax.scatter(x, y, s=60, edgecolors="#ce3231", facecolors="none")
            ax.text(
                x + 90,
                y - 210,
                site,
                color="white",
                bbox={"fc": "black", "alpha": 0.6, "ec": "none", "pad": 1},
            )
        ax.set(
            xlim=(449800, 453100),
            ylim=(4464700, 4468550),
            title=f"{d[:4]}-{d[4:6]}-{d[6:]}    Landsat NIR",
        )
        ax.axis("off")
    names = ["G2", "C7600", "C8650"]
    ax = axes[1, 0]
    f = pd.read_csv(out / "cross.csv").query(
        "component=='Up' and shift==0 and length==150"
    )
    n = np.arange(3)
    for delta, k, color in [(-0.18, "early", "#145468"), (0.18, "late", "#c06e28")]:
        ax.bar(
            n + delta,
            f[f.period == k].set_index("site").loc[names].contrast.abs(),
            0.34,
            color=color,
            label=k,
        )
    ax.set(xticks=n, xticklabels=names, title="Near–far differential rate | mm/yr")
    ax = axes[1, 1]
    f = pd.read_csv(out / "final.csv").query("mesh==2.5")
    for delta, k, color in [
        (-0.18, "uniform", "#145468"),
        (0.18, "contact", "#c06e28"),
    ]:
        ax.bar(
            n + delta,
            f[f.case == k].set_index("site").loc[names].i95,
            0.34,
            color=color,
            label=k,
        )
    ax.set(xticks=n, xticklabels=names, title="Toe gradient | 95th percentile")
    ax = axes[1, 2]
    f = (
        pd.read_csv(out / "flanks.csv")
        .query("start==140")
        .set_index(["date", "site", "zone"])
        .ndmi.unstack()
    )
    g = (f.core - f.flank).unstack()
    for name, color in zip(names, ["#aa3c29", "#145468", "#478569"]):
        ax.scatter(
            pd.to_datetime(g.index.astype(str)), g[name], label=name, color=color, s=19
        )
    ax.axhline(0, color="grey", lw=0.7)
    ax.set_title("NDMI difference from nearby flanks")
    ax.tick_params(axis="x", rotation=45)
    for ax in axes[1]:
        ax.grid(axis="y", alpha=0.18)
        ax.legend(fontsize=8, loc="best")
    fig.savefig(out / "evidence.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / "Downloads/sardoba_shore_pairs.npz"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    hydraulic(args.work, args.out)
    optical(args.work, args.out)
    flanks(args.work, args.out)
    radar(args.work, args.out)
    cross(args.cache, args.out)
    figure(args.work, args.out)
