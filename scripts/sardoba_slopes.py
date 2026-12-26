"""Approximate Fig. 13 section, linearized unconfined diffusion and simplified Bishop slices."""

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

X = np.array([0, 32, 107, 113, 158, 166, 197, 203, 238, 244, 285, 315.0])
Z = np.array([0, 0, 18, 18, 32, 32, 23, 23, 12, 12, 0, 0.0])
GRID = np.arange(316.0)
WATER = 9.81
SOIL = 1.65 * 9.81


def heads(levels, diffusivity):
    # Unit spatial and daily steps. Diffuse squared head in the saturated region.
    # Submerged upstream nodes follow pool stage, with a drain at the downstream toe.
    ground = np.interp(GRID, X, Z)
    wet = (GRID <= 158) & (ground <= levels[0])
    x0 = GRID[wet].max()
    u = levels[0] ** 2 * np.clip((285 - GRID) / (285 - x0), 0, 1)
    history = []
    for level in levels:
        wet = (GRID <= 158) & (ground <= level)
        fixed = wet | (GRID >= 285)
        u[wet] = level**2
        u[GRID >= 285] = 0
        k = diffusivity * (~fixed)
        ab = np.vstack([np.r_[0, -k[:-1]], 1 + 2 * k, np.r_[-k[1:], 0]])
        u = solve_banded((1, 1), ab, u)
        u[~wet] = np.clip(u[~wet], 0, ground[~wet] ** 2)
        history.append(np.sqrt(np.maximum(u, 0)))
    return np.array(history)


def circles(upstream, slices=80, *, section=(X, Z), toes=(32, 285)):
    x_profile, z_profile = section
    # Local coordinate increases from either toe toward the crest.
    a, b, k = np.meshgrid(
        np.arange(-16, 82, 6), np.arange(94, 178, 4), np.geomspace(0.58, 3.5, 17), indexing="ij"
    )
    a, b, k = a.ravel(), b.ravel(), k.ravel()

    def world(x):
        return toes[0] + x if upstream else toes[1] - x

    def ground(x):
        return np.interp(world(x), x_profile, z_profile)

    za, zb = ground(a), ground(b)
    xc, yc = (a + b) / 2 - k * (zb - za), (za + zb) / 2 + k * (b - a)
    radius = np.hypot(a - xc, za - yc)
    edges = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, slices + 1)
    x = (edges[:, 1:] + edges[:, :-1]) / 2
    sn = (x - xc[:, None]) / radius[:, None]
    cs = np.sqrt(np.maximum(1 - sn**2, 0))
    base = yc[:, None] - radius[:, None] * cs
    top = ground(x)
    valid = (
        (yc > np.maximum(za, zb))
        & ((top - base).min(1) > 0)
        & ((top - base).max(1) >= 5)
        & (base.min(1) > -30)
        & (cs.min(1) > 0.25)
    )
    ids = np.flatnonzero(valid)
    slope = np.diff(ground(edges), axis=1) / np.diff(edges, axis=1)
    return {
        "x": world(x[ids]),
        "base": base[ids],
        "top": top[ids],
        "sn": sn[ids],
        "cs": cs[ids],
        "arm": (sn - slope * (yc[:, None] - top) / radius[:, None])[ids],
        "xc": world(xc[ids]),
        "yc": yc[ids],
        "radius": radius[ids],
        "exit": world(a[ids]),
        "entry": world(b[ids]),
    }


def bishop(
    g,
    head,
    level,
    cohesion,
    phi,
    *,
    pressure=None,
    upstream_limit=158,
    foundation_cohesion=None,
    foundation_phi=None,
    foundation_top=0.0,
):
    # Constant slice width cancels. External water pressure acts normal to the slope.
    w = SOIL * (g["top"] - g["base"])
    if pressure is None:
        pressure = WATER * np.maximum(0, np.interp(g["x"], GRID, head) - g["base"])
    ext = WATER * np.where(g["x"] <= upstream_limit, np.maximum(level - g["top"], 0), 0)
    moment = (w * g["sn"] + ext * g["arm"]).sum(1)
    friction = np.tan(np.deg2rad(phi))
    if foundation_cohesion is not None:
        cohesion = np.where(g["base"] < foundation_top, foundation_cohesion, cohesion)
        friction = np.where(g["base"] < foundation_top, np.tan(np.deg2rad(foundation_phi)), friction)
    strength = cohesion + np.maximum(0, w + ext - pressure) * friction
    fs = np.full(len(w), 2.0)
    for _ in range(60):
        m = g["cs"] + g["sn"] * friction / np.maximum(fs[:, None], 0.01)
        new = (strength / np.maximum(m, 0.01)).sum(1) / np.maximum(moment, 0.001)
        ok = (moment > 0) & (m.min(1) > 0.2) & (abs(new - fs) < 1e-6)
        if np.all(ok | (moment <= 0) | (m.min(1) <= 0.2)):
            break
        fs = new
    if not ok.any():
        raise ValueError("No converged admissible slip surfaces")
    j = np.argmin(np.where(ok, new, np.inf))
    return new[j], j, int(ok.sum())


def run(out):
    w = pd.read_csv(out / "storage.csv", parse_dates=["date"]).set_index("date")
    w = w.loc["2019-10-01":"2020-04-30", "AW3D30"]
    start = w.idxmin()
    dates = pd.date_range(start, w.index[-1])
    h = w.reindex(dates).interpolate().values
    # Compare the published low/high pools with identical level endpoints.
    pool = 8.4 + 17.3 * (h - h[0]) / (h[-1] - h[0])
    results, restricted = [], []
    for diffusivity in (10, 100, 1000):
        history = heads(pool, diffusivity)
        for up in (True, False):
            for slices in (80, 160):
                g = circles(up, slices)
                if slices == 160:
                    in_fill = g["base"].min(axis=1) >= 0
                    fill = {key: value[in_fill] for key, value in g.items()}
                    for i in [0, len(pool) - 1]:
                        fs, j, n = bishop(fill, history[i], pool[i], 10, 22.5)
                        restricted.append(
                            [
                                dates[i],
                                pool[i],
                                diffusivity,
                                "up" if up else "down",
                                fs,
                                n,
                                fill["exit"][j],
                                fill["entry"][j],
                            ]
                        )
                ids = (
                    np.unique(np.r_[np.arange(0, len(pool), 14), len(pool) - 1])
                    if diffusivity == 100 and slices == 80
                    else [0, len(pool) - 1]
                )
                for i in ids:
                    parameters = [(10, 22.5)]
                    if i in (0, len(pool) - 1) and slices == 80 and diffusivity == 100:
                        parameters = [(c, f) for c in (0, 10, 20) for f in (10, 22.5, 35)]
                    for c, f in parameters:
                        fs, j, n = bishop(g, history[i], pool[i], c, f)
                        results.append(
                            [
                                dates[i],
                                pool[i],
                                diffusivity,
                                slices,
                                "up" if up else "down",
                                c,
                                f,
                                fs,
                                n,
                                *[g[k][j] for k in ("xc", "yc", "radius", "exit", "entry")],
                            ]
                        )
    a = pd.DataFrame(
        results,
        columns=[
            "date",
            "depth",
            "D",
            "slices",
            "slope",
            "c",
            "phi",
            "FS",
            "converged",
            "xc",
            "yc",
            "radius",
            "exit",
            "entry",
        ],
    )
    a.to_csv(out / "slopes.csv", index=False)
    pd.DataFrame(
        restricted, columns=["date", "depth", "D", "slope", "FS", "converged", "exit", "entry"]
    ).to_csv(out / "fill_only.csv", index=False)
    print(a.query("slices==160")[["date", "depth", "D", "slope", "FS"]].to_string(index=False))
    np.savez_compressed(
        out / "heads.npz",
        dates=dates.values,
        depth=pool,
        x=GRID,
        ground=np.interp(GRID, X, Z),
        head=heads(pool, 100),
    )
