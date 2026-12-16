"""Compare Fig. 13 traced circular arcs with unrestricted Bishop searches."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.tri import LinearTriInterpolator, Triangulation
from sardoba_seepage import Seepage
from sardoba_slopes import WATER, bishop, circles

# Digitized from Fig. 13 panel axes, rounded to metres.
X = np.array([0, 30, 67, 74, 109, 117, 160, 166, 197, 204, 237, 244, 286, 320])
Z = np.array([0, 0, 10, 10, 20, 20, 32, 32, 22, 22, 12, 12, 0, 0])
SECTION = X, Z
TOES = 30, 286
REFERENCE = {True: 3.32, False: 2.42}


def traced_arc(up):
    # Toe and crest intersections and one point on the visible arc below grade.
    x = np.array([30, 62, 165] if up else [302, 269, 166])
    z = np.array([0, -3, 32])
    local = (x - x[0]) * (1 if up else -1)
    xc, zc, c = np.linalg.solve(np.c_[2 * local, 2 * z, np.ones(3)], local**2 + z**2)
    radius = np.sqrt(c + xc**2 + zc**2)
    edges = np.linspace(0, local[-1], 161)
    s = (edges[:-1] + edges[1:]) / 2
    world = x[0] + s * (1 if up else -1)
    crest = np.interp(world, X, Z)
    sn = (s - xc) / radius
    cs = np.sqrt(1 - sn**2)
    thickness = crest - (zc - radius * cs)
    if thickness.min() < -0.1:
        raise ValueError("Digitized arc exits section")
    slope = np.diff(np.interp(x[0] + edges * (1 if up else -1), X, Z)) / np.diff(edges)
    return {
        k: val[None, :]
        for k, val in {
            "x": world,
            "base": zc - radius * cs,
            "top": crest,
            "sn": sn,
            "cs": cs,
            "arm": sn - slope * (zc - crest) / radius,
        }.items()
    }


def run(storage, out):
    out.mkdir(parents=True, exist_ok=True)
    water = pd.read_csv(storage, parse_dates=["date"]).set_index("date")
    w = water.loc["2019-10-01":"2020-04-30", "AW3D30"]
    w = w.loc[w.idxmin() :]
    h = w.reindex(pd.date_range(w.index[0], w.index[-1])).interpolate().to_numpy()
    levels = 8.4 + 17.3 * (h - h[0]) / (h[-1] - h[0])
    rows = []
    for conductivity in (0.03, 0.12, 0.48):
        model = Seepage(2.5, conductivity, 1, section=SECTION, upstream_limit=160, toe=286)
        mesh = Triangulation(*model.nodes.T, model.tri)
        head = np.maximum(0, levels[0] * (286 - model.nodes[:, 0]) / 256)
        for _ in range(12):
            head, _ = model.step(head, levels[0], 500)
        head, _ = model.step(head, levels[0], 1e8)
        for level in levels[1:]:
            head, _ = model.step(head, level, 1)
        pore = LinearTriInterpolator(mesh, head)
        for up in (True, False):
            searched = circles(up, 160, section=SECTION, toes=TOES)
            fitted = traced_arc(up)
            for label, g in [("search", searched), ("traced", fitted)]:
                p = pore(g["x"], g["base"])
                if np.ma.getmaskarray(p).any():
                    raise ValueError("Invalid slice coordinates")
                pressure = WATER * np.maximum(0, p.data - g["base"])
                for soil, cohesion, phi in [("uniform", 10, 22.5), ("stronger_base", 25, 30)]:
                    for scenario, u in [
                        ("FEM", pressure),
                        ("zero_pore_pressure", np.zeros_like(pressure)),
                    ]:
                        fs, _, _ = bishop(
                            g,
                            None,
                            levels[-1],
                            10,
                            22.5,
                            pressure=u,
                            upstream_limit=160,
                            foundation_cohesion=cohesion,
                            foundation_phi=phi,
                        )
                        rows.append(
                            [
                                conductivity,
                                "up" if up else "down",
                                label,
                                soil,
                                scenario,
                                fs,
                                REFERENCE[up],
                                fs - REFERENCE[up],
                            ]
                        )
    pd.DataFrame(
        rows,
        columns=[
            "K_m_day",
            "slope",
            "surface",
            "strength",
            "pressure",
            "FS",
            "published_FS",
            "difference",
        ],
    ).to_csv(out / "fig13_fs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("storage", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.storage, args.out)
