"""Compare published Sardoba stages and design-informed seepage scenarios."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.tri import LinearTriInterpolator, Triangulation
from sardoba_fs_fig13 import SECTION, TOES, traced_arc
from sardoba_seepage import Seepage
from sardoba_slopes import WATER, bishop, circles

# Xie et al. supplement, Figs. S4/S5 panels c–f. Datum follows Fig. 13.
DATES = pd.to_datetime(["2019-10-12", "2019-12-16", "2020-03-15", "2020-04-30"])
DEPTHS = np.array([240.9, 248.7, 258.9, 258.2]) - 232.5
# Rudnev and Umurzakov report the embankment conductivity range. Cutoff
# conductivity, width and location are explicit scenario assumptions.
CASES = [
    ("previous_K", 0.12, 0, False, 1),
    ("design_K_low", 0.026, 0, False, 1),
    ("design_K_mid", 0.030, 0, False, 1),
    ("design_K_high", 0.034, 0, False, 1),
    ("cutoff_5m", 0.030, 5, False, 1),
    ("cutoff_10m", 0.030, 10, False, 1),
    ("cutoff_10m_ideal_drain", 0.030, 10, True, 1),
    ("cutoff_10m_permeable_deep_layer", 0.030, 10, False, 10),
]


def run(out, *, spacing=2.5, selected_case=None, pressure_control=False):
    out.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(DATES[0], DATES[-1])
    pool = pd.Series(DEPTHS, index=DATES).reindex(days).interpolate().to_numpy()
    surfaces = {
        side: {
            "search": circles(side, 160, section=SECTION, toes=TOES),
            "fig13_arc": traced_arc(side),
        }
        for side in (True, False)
    }
    rows, fluxes = [], []
    for name, k, cutoff, drained, deep in CASES:
        if selected_case is not None and name != selected_case:
            continue
        print(name, flush=True)

        def multiplier(x, z, cutoff=cutoff, deep=deep):
            wall = (abs(x - 163) <= 4) & (z < 0) & (z >= -cutoff)
            return np.where(wall, 0.1, np.where(z < -8.5, deep, 1.0))

        fem = Seepage(
            spacing,
            k,
            1,
            section=SECTION,
            upstream_limit=160,
            toe=286,
            conductivity_multiplier=multiplier,
        )
        x, z = fem.nodes.T
        if drained:
            # Ideal atmospheric pressure in a hypothetical blanket near foundation level.
            columns = np.unique(x[(x >= 240) & (x < 286)])
            fem.internal_drain = np.array(
                [
                    ids[np.argmin(abs(z[ids]))]
                    for column in columns
                    if (ids := np.flatnonzero(x == column)).size
                ]
            )
        grid = Triangulation(x, z, fem.tri)
        head = np.maximum(0, pool[0] * (286 - x) / 256)
        for _ in range(12):
            head, _ = fem.step(head, pool[0], 500)
        head, spin = fem.step(head, pool[0], 1e8)
        if abs(spin[1]) > 1e-4:
            raise RuntimeError(f"Initialization did not reach steady state in {name}")
        for i, level in enumerate(pool):
            if i:
                head, qc = fem.step(head, level, 1)
                fluxes.append([name, days[i], *qc])
            if days[i] not in DATES:
                continue
            interpolate = LinearTriInterpolator(grid, head)
            for up, options in surfaces.items():
                for surface, g in options.items():
                    sampled = interpolate(g["x"], g["base"])
                    if np.ma.getmaskarray(sampled).any():
                        raise ValueError("Slice outside mesh")
                    pressure = WATER * np.maximum(0, sampled.data - g["base"])
                    modes = [("FEM", pressure)]
                    if pressure_control:
                        modes.append(("zero_pore_pressure", np.zeros_like(pressure)))
                    for pressure_mode, sample_pressure in modes:
                        for c, phi in [(10, 22.5), (25, 30)]:
                            fs, j, count = bishop(
                                g,
                                None,
                                level,
                                10,
                                22.5,
                                pressure=sample_pressure,
                                upstream_limit=160,
                                foundation_cohesion=c,
                                foundation_phi=phi,
                            )
                            rows.append(
                                [
                                    name,
                                    days[i],
                                    level,
                                    k,
                                    cutoff,
                                    drained,
                                    deep,
                                    "up" if up else "down",
                                    surface,
                                    c,
                                    phi,
                                    fs,
                                    count,
                                    g["base"][j].min(),
                                    g["x"][j, 0],
                                    g["x"][j, -1],
                                    sample_pressure[j].mean(),
                                    pressure_mode,
                                ]
                            )
    pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "date",
            "depth_m",
            "K_fill_m_day",
            "cutoff_depth_m",
            "ideal_drain",
            "deep_K_ratio",
            "slope",
            "surface",
            "foundation_c_kPa",
            "foundation_phi_deg",
            "FS",
            "admissible_circles",
            "min_base_m",
            "first_slice_x",
            "last_slice_x",
            "mean_base_pressure_kPa",
            "pressure_mode",
        ],
    ).to_csv(out / "design_fs.csv", index=False)
    pd.DataFrame(
        fluxes,
        columns=[
            "scenario",
            "date",
            "iterations",
            "storage",
            "inflow",
            "drain",
            "free_residual_l1",
        ],
    ).to_csv(out / "design_flux.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spacing", type=float, default=2.5)
    parser.add_argument("--case", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    run(args.out, spacing=args.spacing, selected_case=args.case)
