"""Replay absolute settlement forecasts from complete ASC/DESC pair histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_sbas_2d import invert_sbas
from sardoba_forecast import EVENT, ORIGINS, block_comparison, predict

ORBITS = ("ASC", "DESC")
HORIZON = np.timedelta64(228, "D")


def export(folder, dest):
    import xarray as xr
    from pyproj import Transformer
    from sardoba_background import BANK, CONFIG, LAND, SITE, sample_grid
    from sardoba_closure import read_pairs
    from sardoba_localization import coordinates

    cfg = json.loads(CONFIG.read_text())["sites"][SITE]
    ref = Transformer.from_crs(4326, 32642, always_xy=True).transform(*cfg["ref_lonlat"])
    bank, land = pd.read_csv(BANK), pd.read_csv(LAND)
    for orbit in ORBITS:
        with xr.open_dataset(folder / f"{SITE}_{orbit}_sbas_16m.nc") as ds:
            expected = {
                "site": SITE,
                "orbit": orbit,
                "epsg": 32642,
                "inversion": "finite-connected-v1",
            }
            if any(ds.attrs.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unexpected {orbit} dataset")
            if orbit == "ASC":
                x, y = ds.x.values, ds.y.values
                index, archive = sample_grid(x, y, bank, land, ref, cfg["ref_radius_m"])
                along, side, dry = coordinates(archive, bank, land)
                if not dry.all():
                    raise ValueError("Shore classification changed when sampled")
                archive.update(along=along, side=side)
            elif not (np.array_equal(x, ds.x.values) and np.array_equal(y, ds.y.values)):
                raise ValueError("Orbit grid mismatch")
            edges, los, coh = read_pairs(folder.parent.parent / "sardoba_pair_cache", ds, index)
            fields = {
                key: ds[key].transpose("y", "x").values.ravel()[index]
                for key in ("incidence_deg", "look_az_deg")
            }
            fields.update(
                dates=ds.date.values.astype("datetime64[D]"),
                edges=edges,
                los=los,
                coh=coh,
                source=np.array(ds.attrs["source_sha256"]),
            )
            archive.update({f"{orbit}_{k}": v for k, v in fields.items()})
    np.savez_compressed(dest, **archive)


def prepare(archive, first_origin):
    xy = archive["xy"]
    shore, reference, regular = (archive[key] for key in ("shore", "reference", "regular"))
    good = shore.copy()
    samples = []
    for orbit in ORBITS:

        def get(key, prefix=orbit):
            return archive[f"{prefix}_{key}"]

        dates, edges, los, coh = (get(key) for key in ("dates", "edges", "los", "coh"))
        early = dates[edges[:, 1]] <= first_origin
        if not early.any():
            raise ValueError("No pairs before first validation origin")
        stable = np.isfinite(los[early]).all(0) & np.isfinite(coh[early]).all(0)
        quality = np.mean(coh[early], axis=0)
        good &= stable & (quality >= 0.4)
        bg = stable & (quality >= 0.4) & regular & ~shore & ~reference
        ref = stable & (quality >= 0.45) & reference
        if bg.sum() < 500 or ref.sum() < 15:
            raise ValueError(f"Insufficient early controls in {orbit}")
        inc, az = np.deg2rad(get("incidence_deg")), np.deg2rad(get("look_az_deg"))
        samples.append((dates, edges, los, bg, ref, np.cos(inc), -np.sin(inc) * np.sin(az)))
    along, side = archive["along"], archive["side"]
    ids = np.flatnonzero(shore)
    geometry = []
    for start in range(0, 27300, 150):
        cell = good[ids] & (side >= 15) & (side < 65) & (along >= start) & (along < start + 150)
        if np.histogram(along[cell], bins=start + np.arange(4) * 50)[0].min() >= 3:
            geometry.append((start + 75, ids[cell]))
    if not geometry:
        raise ValueError("No supported shore cells")
    return xy, samples, geometry


def invert_at(prepared, cutoff, *, return_tracks=False):
    xy, samples, geometry = prepared
    shore = np.unique(np.concatenate([ids for _, ids in geometry]))
    trend = np.c_[np.ones(len(xy)), (xy - xy.mean(0)) / 1000]
    orbits = []
    for dates, edges, los, bg, ref, vert, east in samples:
        last = np.searchsorted(dates, cutoff, side="right")
        use = edges[:, 1] < last
        ids = np.unique(np.r_[shore, np.flatnonzero(bg | ref)])
        values = los[np.ix_(use, ids)].astype(float)
        if (np.isfinite(values[:, ref[ids]]).sum(1) < 15).any():
            raise ValueError(f"Insufficient reference support on a pair through {cutoff}")
        values -= np.nanmedian(values[:, ref[ids]], axis=1, keepdims=True)
        disp, _ = invert_sbas(
            values[:, None, :], edges[use], last, np.ones((1, len(ids)), dtype=bool)
        )
        disp = disp[:, 0, :].astype(float)
        complete = np.isfinite(disp).all(0)
        background = complete & bg[ids]
        reference = complete & ref[ids]
        if background.sum() < 500 or reference.sum() < 15:
            raise ValueError(f"Insufficient connected controls through {cutoff}")
        if not complete[np.searchsorted(ids, shore)].all():
            raise ValueError(f"Shore sample has disconnected pixels through {cutoff}")
        coef = np.linalg.lstsq(trend[ids][background], disp[:, background].T, rcond=None)[0]
        disp -= (trend[ids] @ coef).T
        disp -= np.median(disp[:, reference], axis=1, keepdims=True)
        orbits.append(
            (dates[:last], disp[:, np.searchsorted(ids, shore)], vert[shore], east[shore])
        )

    (a, asc, av, ae), (d, desc, dv, de) = orbits
    i = np.flatnonzero((a >= d[0]) & (a <= d[-1]))
    left = np.searchsorted(d, a[i], side="right") - 1
    right = np.searchsorted(d, a[i])
    valid = (d[left] < EVENT) == (d[right] < EVENT)
    i, left, right = i[valid], left[valid], right[valid]
    w = ((a[i] - d[left]).astype(float) / np.maximum((d[right] - d[left]).astype(float), 1))[
        :, None
    ]
    asc, desc = asc[i], (1 - w) * desc[left] + w * desc[right]
    det = av * de - ae * dv
    if not len(i) or np.any(abs(det) < 0.1):
        raise ValueError("Invalid ASC/DESC overlap or geometry")
    settlement = -(de * (asc - asc[0]) - ae * (desc - desc[0])) / det
    if return_tracks:
        return a[i], shore, settlement, -(asc - asc[0]) / av, -(desc - desc[0]) / dv
    return a[i], np.column_stack(
        [settlement[:, np.searchsorted(shore, ids)].mean(1) for _, ids in geometry]
    )


def replay(path, out):
    with np.load(path) as archive:
        prepared = prepare(archive, ORIGINS[0])
    centres = [centre for centre, _ in prepared[2]]
    stats, detail, history = [], [], []
    for k, origin in enumerate(ORIGINS):
        final = k == len(ORIGINS) - 1
        end = origin + HORIZON
        if not final and end > ORIGINS[-1]:
            raise ValueError("Validation reaches final holdout")
        train, observed = invert_at(prepared, origin)
        dates, truth = invert_at(prepared, end)
        if train[0] != dates[0]:
            raise ValueError("Inconsistent displacement datum")
        test = dates > origin
        actual = truth[test]
        for name, forecast in predict(train, observed, dates[test]).items():
            stats.append(
                [
                    origin,
                    end,
                    train[-1],
                    dates[test][-1],
                    name,
                    len(actual),
                    len(centres),
                    np.mean((forecast - actual) ** 2),
                ]
            )
            if final:
                for day, y, f in zip(dates[test], actual, forecast):
                    detail.extend(zip([name] * len(y), [day] * len(y), centres, y, f))
        history.extend(
            zip(
                np.repeat(origin, len(train) * len(centres)),
                np.repeat(train, len(centres)),
                np.tile(centres, len(train)),
                observed.ravel(),
            )
        )
        print(origin, train[-1], len(train), int(test.sum()), len(centres), flush=True)
    frame = pd.DataFrame(
        stats,
        columns=[
            "origin",
            "verification_end",
            "training_last",
            "test_last",
            "method",
            "test_dates",
            "cells",
            "mse",
        ],
    )
    frame["rmse"] = np.sqrt(frame.mse)
    validation = frame[frame.origin < ORIGINS[-1]].groupby("method").mse.mean().pow(0.5)
    result = pd.DataFrame(
        {
            "validation_rmse": validation,
            "holdout_rmse": frame[frame.origin == ORIGINS[-1]].set_index("method").rmse,
        }
    )
    result = result.sort_values("validation_rmse")
    detail = pd.DataFrame(detail, columns=["method", "date", "s_m", "observed", "prediction"])
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "folds.csv", index=False)
    result.to_csv(out / "scores.csv")
    detail.to_csv(out / "holdout.csv", index=False)
    block_comparison(detail, result.index[0]).to_csv(out / "uncertainty.csv", index=False)
    pd.DataFrame(history, columns=["origin", "date", "s_m", "obs"]).to_csv(
        out / "training.csv", index=False
    )
    print(result.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.input:
        from sardoba_replay import SITE

        eligible = [
            p.parent
            for p in args.input.rglob(f"{SITE}_ASC_sbas_16m.nc")
            if (p.parent.parent.parent / "sardoba_pair_cache").is_dir()
        ]
        if len(eligible) != 1:
            parser.error(
                f"Expected one connected Sardoba dataset with pair-cache blocks: {eligible}"
            )
        export(eligible[0], args.cache)
    replay(args.cache, args.out)
