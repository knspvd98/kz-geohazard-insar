"""KZ LOS replay. Keep native seasonal diagnostics separate from window-specific processing."""

import io
import re
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shapely as sh
import dam_stage5 as s5
import dam_stage6 as s6
import dam_stage7_sbas as s7
import run_stage11_step1_variance as v
from kz_worker import index_date, REV
from functools import lru_cache
import dam_banks as banks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "aoi/transfer"
DAY = np.timedelta64(1, "D")


def control(work, out):
    data = {}
    for name, blob in v.ev._iter_npz_blobs(
        work / "dam_stage7_results/cohort_checkpoints"
    ):
        with np.load(io.BytesIO(blob), allow_pickle=False) as a:
            row = json.loads(str(a["result"]))
            if row["status"] != "ok" or row["tag"] not in ["365", "30"]:
                continue
            assert str(a["dates"].max())[:10] <= row["cutoff"]
            data[row["site"], row["tag"]] = (
                pd.DataFrame.from_records(a["profile"]),
                v.causal_sbas_gamma(a["dates"], a["edges"]),
            )
    ref = pd.read_csv(
        ROOT / "results/stage11_sbas_variance/cohort_variance_features.csv"
    ).set_index("site")
    rows = []
    for site in ref.index:
        if (site, "30") in data and (site, "365") in data:
            t, gt = data[site, "30"]
            b, gb = data[site, "365"]
            m = v.compute_window_pair_scores(t, b, gt, gb)
            if m:
                rows.append(dict(site=site, **m))
    df = pd.DataFrame(rows).set_index("site")
    assert set(df.index) == set(ref.index[ref.usable])
    for c in df.columns:
        np.testing.assert_allclose(
            df[c], ref.loc[df.index, c], rtol=1e-9, atol=1e-9, equal_nan=True
        )
    df.to_csv(out / "us_control.csv")
    print("Matched", df.shape, flush=True)


LEADS = (365, 180, 30)
TRACKS = s5.dt.SITES


@lru_cache(None)
def original_axes(site):
    b = s5.dt.bank_for(site, 2020)
    p = b[["east_m", "north_m"]].values
    n = b[["normal_e", "normal_n"]].values
    proxy = sh.LineString(p + 25 * n)
    if site == "vorosh":
        return {"primary": s5.geometry(site, 2020)[0], "alternative": sh.LineString(p)}
    if site in banks.TAILINGS:
        return {"primary": sh.LineString(p), "alternative": proxy}
    return {"primary": proxy, "alternative": sh.LineString(p + 35 * n)}


@lru_cache(None)
def axes(site):
    visual = sh.LineString(json.loads((DATA / "kz/axes.json").read_text())[site])
    return dict(original_axes(site), visual=visual)


def sample(a, x, y):
    i = np.rint((x - a["x"][0]) / np.diff(a["x"][:2])[0]).astype(int)
    j = np.rint((y - a["y"][0]) / np.diff(a["y"][:2])[0]).astype(int)
    ok = (i >= 0) & (i < len(a["x"])) & (j >= 0) & (j < len(a["y"]))
    z = np.full(i.shape, np.nan)
    z[ok] = a["z"][j[ok], i[ok]]
    return z


@lru_cache(2)
def imagery(work, site):
    files = banks.scenes(work.parent / "work", site, 2020)
    sources = []
    for path in files:
        layers = []
        for k in ("B03", "B08", "SCL"):
            with np.load(str(path).replace("B08", k)) as a:
                layers.append({s: a[s] for s in ("x", "y", "z")})
        sources.append((path.name, layers))
    if len(sources) < 2:
        raise ValueError("insufficient optical sources")
    return sources


def land(work, site, xy):
    offsets = np.array(
        [
            (i, j)
            for i in range(-6, 7, 3)
            for j in range(-6, 7, 3)
            if i * i + j * j <= 36
        ]
    )
    x, y = (xy[:, None, :] + offsets).T
    dry = np.zeros(len(xy), int)
    water = np.zeros(len(xy), bool)
    center = np.argmin(np.linalg.norm(offsets, axis=1))
    for _, layers in imagery(work, site):
        g, b, c = [sample(layer, x, y) for layer in layers]
        valid = (g > 0) & (b > 0) & np.isin(c, [4, 5, 6, 7])
        water |= (valid & (g > b)).any(axis=0)
        dry += (valid & (g <= b))[center]
    return (dry >= 2) & ~water


def paired_scores(t, b, gt, gb):
    a = t.merge(
        b, on="center", suffixes=("_t", "_b"), validate="one_to_one"
    ).sort_values("center")
    if len(a) < 3:
        raise ValueError("insufficient_common_centers")
    m = v.compute_window_pair_scores(t, b, gt, gb)
    a["M0"] = a.spatial_contrast_t - a.spatial_contrast_b
    a["M2"] = (
        a.spatial_contrast_t / gt["gamma_comb"]
        - a.spatial_contrast_b / gb["gamma_comb"]
    )
    a["M4"] = a.M2 / m["ev_m"]
    a["speed"] = a.velocity_t
    for key, col in [
        ("M0", "M0_raw"),
        ("M2", "M2_norm_diff_comb"),
        ("M4", "M4_norm_diff_comb_ev"),
    ]:
        np.testing.assert_allclose(a[key].max(), m[col])
    fixed = s7.profile_fixed_M(t[t.center.isin(a.center)])
    return a, dict(m, **fixed)


def read_network(a, stop, lead):
    start = stop - 179 * DAY
    sol = s5.solve(a, str(start), str(stop))
    d = sol["dates"]
    if d.max() > stop or d.min() < start:
        raise AssertionError("outside acquisition window")
    if stop - d.max() > 36 * DAY:
        raise ValueError("stale")
    if lead == 365 and (len(d) < 6 or d[-1] - d[0] < 60 * DAY):
        raise ValueError("baseline_catalog")
    g = v.causal_sbas_gamma(d, sol["edges"])
    if g["n_comp"] != 1:
        raise ValueError("disconnected")
    return sol, g


def cached(work):
    paths = {
        "transfer": "dam_transfer_merged/dam_transfer.zip",
        "crest": "vorosh_crest (3).zip",
    }
    for src, file in paths.items():
        with zipfile.ZipFile(Path.home() / "Downloads" / file) as z:

            @lru_cache(4)
            def read(name):
                return s5.stack(z, name)

            for row in (
                pd.read_csv(work / "kz_coverage.csv")
                .query("source==@src")
                .to_dict("records")
            ):
                yield row, read


def fresh(work):
    def load(name):
        with np.load(name, allow_pickle=False) as f:
            return dict(f)

    for site in TRACKS:
        for orbit, bid in TRACKS[site][-1].items():
            row = dict(
                source="window", site=site, orbit=orbit, index_date=index_date(site)
            )
            for lead in LEADS:
                paths = list((work / "kz/raw").rglob(f"{site}_{orbit}_{lead}.npz"))
                if len(paths) > 1:
                    raise ValueError(paths)
                row[f"status_{lead}"] = "ok" if paths else "missing"
                if paths:
                    row[f"block_{lead}"] = str(paths[0])
            yield row, load


def compare(site, sols, gammas, work, meta, tlead, geometry, coverage=None):
    axis = axes(site)[geometry]
    if (
        geometry == "visual"
        and site in banks.TAILINGS
        and np.datetime64(meta["index_date"]) - 365 * DAY < np.datetime64("2023-08-31")
    ):
        return dict(
            meta, lead=tlead, geometry=geometry, status="axis_after_cutoff"
        ), None
    t, b = sols[tlead], sols[365]

    def keys(s):
        return pd.MultiIndex.from_arrays(np.round(s["xy"], 3).T)

    kt, kb = keys(t), keys(b)
    if not kt.is_unique or not kb.is_unique:
        raise ValueError("duplicate_grid")
    common = kt.intersection(kb)
    it, ib = kt.get_indexer(common), kb.get_indexer(common)
    xy = t["xy"][it]
    near = sh.distance(axis, sh.points(xy)) <= 10
    ok = near.copy()
    for s, i in [(t, it), (b, ib)]:
        ok &= np.isfinite(s["rate"][i]) & (s["coh"][i] >= 0.4)
    dry = np.zeros_like(ok)
    dry[near] = land(work, site, xy[near])
    if site == "aktogay":
        dry &= xy[:, 0] >= 417400
    good = ok & dry
    stats = dict(
        meta,
        lead=tlead,
        geometry=geometry,
        length=axis.length,
        simple=axis.is_simple,
        near=int(near.sum()),
        dry=int((near & dry).sum()),
        coherent=int(ok.sum()),
        usable=int(good.sum()),
    )
    if site == "vorosh" and coverage is not None:
        a = sh.line_locate_point(axis, sh.points(xy[near]))
        for center in np.arange(37.5, axis.length - 37.5 + 0.01, 5):
            counts = {}
            for label, mask in [("grid", near), ("land", dry), ("usable", good)]:
                k = np.searchsorted(
                    np.sort(a[mask[near]]),
                    center + np.array([-37.5, -12.5, 12.5, 37.5]),
                )
                counts[label] = np.diff(k).min()
            coverage.append(
                dict(meta, lead=tlead, geometry=geometry, center=center, **counts)
            )
        stats["valid_centers"] = sum(
            r["usable"] >= 2
            for r in coverage
            if all(r[k] == v for k, v in meta.items())
            and r["lead"] == tlead
            and r["geometry"] == geometry
        )
    if not axis.is_simple:
        return dict(stats, status="crossed_axis"), None
    try:
        profiles = []
        for s, idx in [(t, it), (b, ib)]:
            sub = {k: s[k][idx] for k in ("xy", "rate", "coh")}
            f = s6.profile(sub, axis, good)
            f["spatial_contrast"] = (f.differential + f.curvature) / 2
            profiles.append(f)
        a, m = paired_scores(*profiles, gammas[tlead], gammas[365])
    except ValueError as exc:
        if str(exc) not in ("insufficient_dry_cells", "insufficient_common_centers"):
            raise
        return dict(stats, status=str(exc)), None
    return dict(stats, status="ok", **m), a.assign(
        **meta, lead=tlead, geometry=geometry
    )


def trend_warnings(work):
    # Save only whitelisted keys and dates. Raw logs may contain account details.
    raw = work / "kz/raw"
    out = work / "kz/trend.csv"
    logs = list(raw.glob("*/*.log"))
    if not logs and out.is_file():
        return (
            pd.read_csv(out, keep_default_na=False)
            .set_index("block")
            .warnings.to_dict()
        )
    result = {}
    for path in logs:
        dates = set()
        for line in json.loads(path.read_text()):
            msg = line["data"]
            dates.update(
                re.findall(r"trend2d.*?(\d{4}-\d{2}-\d{2}) did not resolve", msg)
            )
            saved = re.search(
                r"Saved /kaggle/working/([a-z]+_(?:ASC|DESC)_\d+.npz)", msg
            )
            if saved:
                name = saved.group(1)
                with np.load(path.parent / name) as a:
                    assert dates.issubset(set(map(str, a["dates"])))
                result[name] = " ".join(sorted(dates))
                dates.clear()
    pd.DataFrame(list(result.items()), columns=["block", "warnings"]).sort_values(
        "block"
    ).to_csv(out, index=False)
    return result


def exclude_warned(a, warnings):
    use = ~np.isin(a["dates"].astype(str), warnings.split())
    keep = use[a["edges"]].all(axis=1)
    return {
        k: (v[keep] if k in ("pair_coh", "pair_los", "edges") else v)
        for k, v in a.items()
    }


def run(work, mode):
    out = work / "kz" / mode
    out.mkdir(exist_ok=True, parents=True)
    networks = []
    comparisons = []
    profiles = []
    coverage = []
    warnings = trend_warnings(work) if mode == "filtered" else {}
    for row, read in fresh(work) if mode != "cached" else cached(work):
        site, orbit, src = row["site"], row["orbit"], row["source"]
        bid = TRACKS[site][-1][orbit]
        if src == "crest" and orbit == "ASC":
            bid = "056_118393_IW1"
        meta = dict(
            site=site, orbit=orbit, source=src, bid=bid, index_date=row["index_date"]
        )
        sols = {}
        gammas = {}
        for lead in LEADS:
            stop = np.datetime64(row["index_date"]) - lead * DAY
            status = row[f"status_{lead}"]
            info = dict(
                meta,
                lead=lead,
                cutoff=str(stop),
                status=status,
                block=Path(str(row.get(f"block_{lead}", ""))).name,
            )
            if status == "ok":
                a = read(row[f"block_{lead}"])
                if mode == "filtered":
                    a = exclude_warned(a, warnings[info["block"]])
                    info["excluded"] = warnings[info["block"]]
                if mode != "cached":
                    assert (
                        str(a["bid"]) == bid
                        and str(a["revision"]) == REV
                        and str(a["index_date"]) == row["index_date"]
                    )
                    assert (
                        a["dates"].max() <= stop
                        and a["dates"].min() >= stop - 179 * DAY
                    )
                try:
                    s, g = read_network(a, stop, lead)
                    sols[lead] = s
                    gammas[lead] = g
                    info.update(
                        g,
                        age=int((stop - s["dates"][-1]) / DAY),
                        dates=" ".join(map(str, s["dates"])),
                        edges=json.dumps(s["edges"].tolist()),
                        dx=np.diff(np.unique(s["xy"][:, 0])).min(),
                        dy=np.diff(np.unique(s["xy"][:, 1])).min(),
                    )
                except ValueError as exc:
                    if str(exc) not in (
                        "insufficient_reference",
                        "insufficient_connected_background",
                        "stale",
                        "baseline_catalog",
                        "disconnected",
                        "no_pairs",
                        "fewer_than_four_epochs",
                        "span_under_30d",
                    ):
                        raise
                    info["status"] = str(exc)
            networks.append(info)
        for lead in (30, 180):
            for geometry in axes(site):
                if lead not in sols or 365 not in sols:
                    comparisons.append(
                        dict(
                            meta,
                            lead=lead,
                            geometry=geometry,
                            status="network_unavailable",
                        )
                    )
                    continue
                stats, a = compare(
                    site, sols, gammas, work, meta, lead, geometry, coverage
                )
                comparisons.append(stats)
                if a is not None:
                    profiles.append(a)
    pd.DataFrame(coverage).to_csv(out / "vorosh_support.csv", index=False)
    pd.DataFrame(networks).to_csv(out / "networks.csv", index=False)
    df = pd.DataFrame(comparisons)
    df.to_csv(out / "scores.csv", index=False)
    (pd.concat(profiles) if profiles else pd.DataFrame()).to_csv(
        out / "profiles.csv.gz", index=False
    )
    print(
        df.query('lead==30 and geometry=="primary"').groupby(["site", "status"]).size(),
        flush=True,
    )


if __name__ == "__main__":
    import subprocess
    from kz_metrics import summarize

    work = Path(sys.argv[1])
    (work / "kz").mkdir(exist_ok=True)
    for mode in sys.argv[2:] or ["control", "cached", "window", "filtered"]:
        if mode == "control":
            control(work, work / "kz")
        else:
            if mode == "cached":
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts/kz_coverage.py"), str(work)],
                    check=True,
                )
            run(work, mode)
            summarize(work, mode)
