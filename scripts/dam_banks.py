"""Build fixed pre-test axes and independently observed seasonal land masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
# UTM guide vertices follow the impoundment side. Positive offsets face land.
GUIDES = {
    "karat": [(502990, 5862470), (503510, 5862110), (503990, 5861750)],
    "verkh": [
        (454015, 5820850),
        (454935, 5820000),
        (454970, 5819900),
        (454930, 5818910),
        (454957, 5818710),
        (455395, 5817820),
    ],
    "vorosh": [(646335, 4812505), (646515, 4812515)],
    "ssgpo": [
        (518125, 5876750),
        (513880, 5876830),
        (513230, 5876410),
        (513210, 5875950),
        (513900, 5874750),
        (515430, 5875300),
        (518160, 5875350),
    ],
    "aktogay": [
        (414960, 5195900),
        (415180, 5195400),
        (415480, 5194940),
        (416170, 5194380),
        (416670, 5194100),
        (417260, 5193940),
        (418920, 5194290),
        (419630, 5194780),
    ],
}
TAILINGS = {"aktogay", "ssgpo"}
SEASONS = {
    "shardara": range(2021, 2026),
    "vorosh": range(2021, 2024),
    "aktogay": range(2021, 2026),
    **{s: (2025, 2026) for s in ["karat", "verkh", "ssgpo"]},
}
OFF = np.arange(-500, 161, 5)


def normals(p, sign):
    d = np.gradient(gaussian_filter1d(p, 3, axis=0), axis=0)
    return sign * np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]


def scenes(work, key, year):
    if key == "shardara" and year == 2020:
        return sorted((work / "shardara").glob("*B08.npz"))
    files = sorted((work / "dams").glob(f"{key}_{year}*B08.npz"))
    if key == "verkh":
        files = [f for f in files if "_R063_" in str(np.load(f)["scene"])]
    return files


def samples(files, p, n):
    x, y = (p[:, None] + n[:, None] * OFF[:, None]).transpose(2, 0, 1)
    result = []
    for f in files:

        def read(band, f=f):
            with np.load(str(f).replace("B08", band)) as a:
                return RegularGridInterpolator(
                    (a["y"], a["x"]),
                    a["z"],
                    method="nearest",
                    bounds_error=False,
                    fill_value=0,
                )((y, x)).astype(float)

        g, b, cl = read("B03"), read("B08"), read("SCL")
        good = np.isin(cl, [4, 5, 6]) & (g > 0) & (b > 0)
        result.append(np.where(good, (g - b) / (g + b + 1.0), np.nan))
    if len(result) < 2:
        raise ValueError(f"Insufficient optical scenes {files}")
    return np.stack(result)


def shoreline(z):
    # Require at least 30 m of consecutive water followed by dry ground.
    water = (z > 0).sum(0) >= len(z) // 2 + 1
    land = (z <= 0).sum(0) >= len(z) // 2 + 1
    run = np.lib.stride_tricks.sliding_window_view(water, 6, axis=1).all(-1)
    edge = run[:, :-1] & land[:, 6:]
    offsets = OFF[5:-1] + 2.5
    j = np.argmin(np.where(edge, abs(offsets), np.inf), axis=1)
    return np.where(edge.any(1), offsets[j], np.nan)


def axis(work, key):
    if key == "shardara":
        b = pd.read_csv(ROOT / "aoi/shardara_bank.csv")
        return b[["east_m", "north_m"]].values, b[["normal_e", "normal_n"]].values
    line = LineString(GUIDES[key])
    p = np.array(
        [
            line.interpolate(d).coords[0]
            for d in np.linspace(0, line.length, round(line.length / 10) + 1)
        ]
    )
    sign = -1 if key in TAILINGS else 1
    n = normals(p, sign)
    if key not in TAILINGS:
        edge = shoreline(samples(scenes(work, key, 2020), p, n))
        good = np.isfinite(edge) & (abs(edge) <= 110)
        if good.sum() < 0.4 * len(p):
            raise ValueError(f"{key}: ambiguous shoreline {good.mean()}")
        shift = np.interp(np.arange(len(p)), np.flatnonzero(good), edge[good])
        p += n * gaussian_filter1d(median_filter(shift, 5), 2)[:, None]
        n = normals(p, sign)
    if not LineString(p).is_simple:
        raise ValueError("Crossed trace")
    return p, n


def build(work, folder):
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for key, years in SEASONS.items():
        p, n = axis(work, key)
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        f = pd.DataFrame(
            np.c_[dist, p, n],
            columns=["s_m", "east_m", "north_m", "normal_e", "normal_n"],
        )
        for year in [2020, *years]:
            files = scenes(work, key, year)
            z = samples(files, p, n)
            water = shoreline(z)
            dry = ((z <= 0).sum(0) >= 2) & ~(z > 0).any(0)
            if year == 2020:
                aligned = (
                    np.isfinite(water) & (abs(water) <= 20)
                    if key not in TAILINGS
                    else np.ones(len(p), bool)
                )
                f["edge_m"] = water
            ix = (OFF >= 15) & (OFF <= 115)
            mask = dry[:, ix] & aligned[:, None]
            if year == 2020:
                base = mask.copy()
            mask &= base
            if key == "aktogay" and year >= 2022:
                mask[p[:, 0] < 417400, :] = False
            f = pd.concat(
                [
                    f,
                    pd.DataFrame(
                        mask.astype(int), columns=[f"dry{year}_{k}" for k in OFF[ix]]
                    ),
                ],
                axis=1,
            )
            f[f"water{year}"] = water
            records.append(
                [
                    key,
                    year,
                    round(dist[-1]),
                    round(mask.mean(), 4),
                    round(np.isfinite(water).mean(), 4),
                    ";".join(
                        str(np.load(file)["scene"])
                        if key != "shardara" or year != 2020
                        else next(
                            item["id"]
                            for item in json.loads(
                                (work / "shardara/pc.json").read_text()
                            )["features"]
                            if item["id"].startswith(file.stem[:25])
                            and "42TVL" in item["id"]
                        )
                        for file in files
                    ),
                ]
            )

            fig, ax = plt.subplots(figsize=(10, 4))
            display = max(range(len(files)), key=lambda j: np.isfinite(z[j]).sum())
            with (
                np.load(files[display]) as a,
                np.load(str(files[display]).replace("B08", "B03")) as b,
            ):
                rgb = np.stack([a["z"], b["z"], b["z"]], -1) / 4200
                ax.imshow(
                    np.clip(rgb, 0, 1),
                    extent=[
                        a["x"][0] - 5,
                        a["x"][-1] + 5,
                        a["y"][-1] - 5,
                        a["y"][0] + 5,
                    ],
                )
            ax.plot(*p.T, color="gold", lw=1, label="Fixed axis")
            ax.scatter(
                *(p + n * water[:, None]).T, s=3, c="#40ceff", label="Water edge"
            )
            for off in [35, 95]:
                ok = mask[:, (off - 15) // 5]
                ax.scatter(
                    *(p[ok] + off * n[ok]).T,
                    s=1,
                    c="#64ff88",
                    label="Dry samples" if off == 35 else None,
                )
            pad = 140 if key == "vorosh" else 500
            ax.set(
                xlim=(p[:, 0].min() - pad, p[:, 0].max() + pad),
                ylim=(p[:, 1].min() - pad, p[:, 1].max() + pad),
                title=f"{key}  {year}   |   Sentinel-2   |   UTM m",
            )
            ax.legend(fontsize=7, loc="upper left")
            ax.ticklabel_format(useOffset=False, style="plain")
            fig.savefig(folder / f"{key}_{year}.png", dpi=125, bbox_inches="tight")
            plt.close(fig)
        f.to_csv(folder / f"{key}.csv", index=False, float_format="%.4f")
        print(key, dist[-1], aligned.mean(), flush=True)
    pd.DataFrame(
        records,
        columns=[
            "site",
            "year",
            "length_m",
            "dry_fraction",
            "water_edge_fraction",
            "sources",
        ],
    ).to_csv(folder / "optical.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    build(args.work, args.folder)
