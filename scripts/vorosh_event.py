"""Retrospective geolocation and load checks for the 2024 Voroshilov breach."""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import dam_transfer as dt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dam_validation import measured, slope_ci
from pyproj import Transformer
from scipy.ndimage import label

utm = Transformer.from_crs(4326, 32643, always_xy=True)


def locate(b):
    # Frontiers 10.3389/feart.2025.1638088, native figures 7a and 11a.
    # Tick coordinates in pixels. Fit longitude and latitude lines separately.
    rows = []
    for fig, x0, x1, y0, y1, lon, lat, scale, picks in [
        (7, 425, 442, 488, 453, 33, 4, 249.5, [(710, 310), (610, 330), (815, 290)]),
        (11, 240, 240, 271, 271, 33, 4, 175.5, [(370, 214)]),
    ]:
        for name, (x, y) in zip(["center", "west", "east"], picks):
            if fig == 7:
                secx = lon + (x - x0 - (x1 - x0) * (y - 52) / 800) * 3 / 545
                secy = lat + (y0 + (y1 - y0) * (x - 62) / 1658 - y) / scale
            else:
                secx = lon + (x - x0) * 3 / 263
                secy = lat + (y0 - y) * 2 / scale
            ll = (76 + 48 / 60 + secx / 3600, 43 + 27 / 60 + secy / 3600)
            xy = utm.transform(*ll)
            s, r, _ = dt.geometry(np.array([xy]), b)
            rows.append([fig, name, x, y, *ll, *xy, s[0], r[0]])
    return pd.DataFrame(
        rows,
        columns=[
            "figure",
            "point",
            "px",
            "py",
            "lon",
            "lat",
            "east",
            "north",
            "s",
            "offset",
        ],
    )


def radar(folder, out):
    data = []
    with ZipFile(folder / "dam_transfer_merged/dam_transfer.zip") as z:
        plan = pd.read_csv(z.open("inputs/orbits.csv"))
        for y in [2021, 2022, 2023]:
            b = dt.bank_for("vorosh", y)
            tracks = {
                a.orbit: dict(np.load(io.BytesIO(z.read(a.cache)), allow_pickle=False))
                for a in plan.itertuples()
                if a.site == "vorosh" and a.year == y
            }
            _, xy, d, u, c, _ = measured(tracks, b)
            s, r, land = dt.geometry(xy, b)
            for t in tracks.values():
                np.testing.assert_array_equal(t["xy"], xy)
            if data:
                np.testing.assert_array_equal(data[0][1], xy)
            data.append((y, xy, d, u, c, land, tracks))
    geo = locate(b)
    geo.to_csv(out / "location.csv", index=False)
    print(geo.to_string(index=False))
    fixed = np.logical_and.reduce(
        [land & (c >= 0.4) & np.isfinite(u).all(0) for y, xy, d, u, c, land, tr in data]
    )
    results = []
    for y, xy, d, u, c, land, tr in data:
        _, _, dates_e, east, _, _ = dt.measure(tr, dt.bank_for("vorosh", y), east=True)
        np.testing.assert_array_equal(dates_e, d)
        valid = land & (c >= 0.4) & np.isfinite(u).all(0)
        if y == 2023:
            pd.DataFrame(
                {
                    "east": xy[:, 0],
                    "north": xy[:, 1],
                    "s": s,
                    "offset": r,
                    "coh": c,
                    "common": fixed,
                    "valid": valid,
                }
            ).to_csv(out / "pixels.csv", index=False)
        for mode, good in [
            ("common", fixed),
            ("annual", valid),
            ("coh70", valid & (c >= 0.7)),
        ]:
            for center in sorted(
                set(list(range(50, 131, 5)) + list(range(68, 96)) + geo.s.tolist())
            ):
                ids = [
                    good & (s >= left) & (s < left + 50) & (r >= lo) & (r < lo + 40)
                    for lo in (15, 75)
                    for left in (center - 50, center)
                ]
                for channel, dates, v in [("Up", d, u), ("East", d, east)] + [
                    (o, a["dates"], a["los"]) for o, a in tr.items()
                ]:
                    mask = (dates >= np.datetime64(f"{y}-06-22")) & (
                        dates <= np.datetime64(f"{y + 1}-02-12")
                    )
                    means = [
                        v[mask][:, i].mean(1)
                        if i.sum() >= 3
                        else np.full(mask.sum(), np.nan)
                        for i in ids
                    ]
                    near, far = means[1] - means[0], means[3] - means[2]
                    results.append(
                        [
                            y,
                            mode,
                            channel,
                            center,
                            *[i.sum() for i in ids],
                            slope_ci(dates[mask], near)[0],
                            slope_ci(dates[mask], far)[0],
                            *slope_ci(dates[mask], near - far),
                        ]
                    )
    q = pd.DataFrame(
        results,
        columns=[
            "year",
            "mode",
            "component",
            "center",
            "nearW",
            "nearE",
            "farW",
            "farE",
            "near",
            "far",
            "rate",
            "low",
            "high",
        ],
    )
    q.to_csv(out / "scan.csv", index=False)
    return geo, q, b


def water(cache, out):
    rows = []
    masks = []
    for date in [
        "20240325",
        "20240229",
        "20240305",
        "20240315",
        "20240330",
        "20240404",
        "20240419",
        "20240509",
    ]:
        with np.load(cache / f"vpool_{date}_B03.npz") as a:
            x, y, scene = a["x"], a["y"], str(a["scene"])

        def band(k, date=date, x=x, y=y):
            with np.load(cache / f"vpool_{date}_{k}.npz") as a:
                val = a["z"].astype(float)
                if k in ("SCL", "B11"):
                    np.testing.assert_allclose(a["x"], x[::2] + 5)
                    np.testing.assert_allclose(a["y"], y[::2] - 5)
                    val = val.repeat(2, 0).repeat(2, 1)
                return val

        g = band("B03")
        n = band("B08")
        sw = band("B11")
        scl = band("SCL")
        if date == "20240325":
            regions, _ = label(
                (g > n) & (y[:, None] < 4812500) & (y[:, None] > 4809500),
                np.ones((3, 3)),
            )
            pool = regions == np.argmax(np.bincount(regions.ravel())[1:]) + 1
            assert np.any(pool & (y[:, None] > 4812440) & (abs(x - 646415) < 70))
        valid = np.isin(scl, [2, 4, 5, 6, 7]) & pool
        coverage = valid.sum() / pool.sum()
        row = {"date": date, "scene": scene, "coverage": coverage}
        for k, m in [("ndwi", g > n), ("mndwi", g > sw), ("scl", scl == 6)]:
            row[k + "_ha"] = (valid & m).sum() / 100 if coverage >= 0.90 else np.nan
        if coverage >= 0.90:
            masks.append([date, valid & (g > n)])
        rows.append(row)
    w = pd.DataFrame(rows).sort_values("date")
    w.to_csv(out / "optical.csv", index=False)
    print(w.drop(columns="scene").round(3))
    area = pool.sum() * 100
    pd.DataFrame(
        [
            {
                "state": k,
                "volume_m3": v,
                "weight_GN": v * 9810 / 1e9,
                "depth_equivalent_m": v / area,
                "load_equivalent_kPa": 9.81 * v / area,
            }
            for k, v in [("before", 700000), ("retained", 228000), ("released", 472000)]
        ]
    ).to_csv(out / "load.csv", index=False)
    weather = pd.read_csv(
        dt.DATA / "vorosh_weather.csv", parse_dates=["time"]
    ).set_index("time")
    records = []
    for y0 in range(2021, 2025):
        raw = pd.read_csv(cache / f"snow{y0}.csv", parse_dates=["time"]).set_index(
            "time"
        )
        frame = (
            raw[["snow_depth", "soil_moisture_0_to_7cm"]]
            .resample("D")
            .mean()
            .join(weather)
        )
        records.append(frame.loc[f"{y0}-03-01" : f"{y0}-03-29"])
    daily = pd.concat(records)
    assert daily.notna().all().all()
    daily.to_csv(out / "march.csv")
    print(daily.groupby(daily.index.year).precipitation_sum.sum())
    return daily, masks


def plot(out, geo, q, daily, masks):
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    red, blue = "#a93823", "#16546b"
    mid = geo.s.iloc[0]
    for ax in axs[0]:
        ax.axvspan(*geo.s.iloc[1:3], color=red, alpha=0.12)
        ax.axvline(mid, color=red, ls="--")
        ax.axvline(50, color="0.3", ls=":")
        ax.set_xlabel("Расстояние вдоль линии воды, м")
    a = axs[0, 0]
    px = pd.read_csv(out / "pixels.csv")
    for mask, c, name in [
        (px.valid & ~px.common, "0.65", "Только сезонная выборка"),
        (px.common, blue, "Общие пиксели"),
    ]:
        a.scatter(px.s[mask], px.offset[mask], s=25, c=c, label=name)
    a.plot(mid, geo.offset.iloc[0], "x", ms=10, color=red, label="Центр размыва")
    a.set(
        xlim=(0, 180),
        ylim=(0, 170),
        ylabel="Отступ на сушу, м",
        title="Ворошиловское  |  положение размыва и пикселей",
    )
    a.legend(ncol=2, fontsize=8, loc="upper left")
    a = axs[0, 1]
    for mode, color, name in [
        ("common", blue, "Общие"),
        ("annual", "#bb7914", "Сезонные"),
    ]:
        z = q.query('mode==@mode and year==2023 and component=="Up"').sort_values(
            "center"
        )
        a.plot(z.center, z.rate, ".-", color=color, label=name)
        if mode == "common":
            a.fill_between(z.center, z.low, z.high, color=color, alpha=0.14)
    a.axhline(0, color="0.5", lw=0.7)
    a.set(
        ylabel="Контраст Up, мм/год",
        title="22 июня 2023 – 12 февраля 2024  |  окна 2 × 50 м",
    )
    a.legend(loc="lower right")
    a = axs[1, 0]
    v = daily.loc["2024"]
    a.bar(v.index.day, v.precipitation_sum, color=blue)
    a.set(
        title="Март 2024  |  ERA5 и ERA5-Land",
        xlabel="День марта, UTC",
        ylabel="Осадки, мм/сут",
    )
    sec = a.twinx()
    sec.plot(v.index.day, 100 * v.snow_depth, color=red)
    sec.set_ylabel("Высота снега, см", color=red)
    a = axs[1, 1]
    for i, (day, m) in enumerate(sorted(masks)):
        j, k = np.nonzero(m)
        a.scatter(k * 10 - 1800 + 1500 * i, -j * 10 + 1040, s=1, color=blue, marker="s")
        a.text(1500 * i + 380, 180, day[6:] + "." + day[4:6], ha="center")
    a.set_aspect("equal")
    a.set(
        title="Открытая вода в контуре 25 марта  |  Sentinel-2, NDWI > 0",
        ylabel="Севернее / южнее створа, м",
        xticks=[],
        ylim=(-2700, 400),
    )
    fig.savefig(out / "event.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    geo, q, _ = radar(args.folder, args.out)
    daily, masks = water(args.cache, args.out)
    plot(args.out, geo, q, daily, masks)
