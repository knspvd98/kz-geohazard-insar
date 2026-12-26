"""Transient 2D Richards seepage on the Sardoba section, with a drained toe."""

import itertools

import numpy as np
import pandas as pd
from sardoba_slopes import WATER, X, Z, bishop, circles
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def mesh(spacing, floor=-32.0, section=(X, Z)):
    X, Z = section
    horizontal = np.concatenate(
        [
            np.linspace(a, b, int(np.ceil((b - a) / spacing)), endpoint=False)
            for a, b in itertools.pairwise(X)
        ]
        + [X[-1:]]
    )
    layers = int(np.ceil((max(Z) - floor) / spacing))
    surface = np.interp(horizontal, X, Z)
    elevation = floor + np.linspace(0, 1, layers + 1)[:, None] * (surface - floor)
    nodes = np.c_[np.tile(horizontal, layers + 1), elevation.ravel()]
    ids = np.arange(len(nodes)).reshape(elevation.shape)
    a, b, c, d = (v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
    return nodes, np.vstack([np.c_[a, b, c], np.c_[b, d, c]]), ids[-1]


class Seepage:
    def __init__(
        self,
        spacing,
        conductivity,
        foundation_ratio,
        *,
        section=(X, Z),
        upstream_limit=158,
        toe=285,
        conductivity_multiplier=None,
        internal_drain=(),
    ):
        self.nodes, self.tri, self.surface = mesh(spacing, section=section)
        self.upstream_limit, self.toe = upstream_limit, toe
        vertices = self.nodes[self.tri]
        affine = np.concatenate([np.ones((*vertices.shape[:2], 1)), vertices], axis=2)
        area = np.linalg.det(affine) / 2
        gradient = np.linalg.inv(affine)[:, 1:, :]
        self.element = area[:, None, None] * (gradient.transpose(0, 2, 1) @ gradient)
        self.row = np.repeat(self.tri, 3, axis=1).ravel()
        self.col = np.tile(self.tri, (1, 3)).ravel()
        self.mass = np.bincount(self.tri.ravel(), np.repeat(area / 3, 3))
        self.ks = conductivity * np.where(vertices[:, :, 1].mean(1) < 0, foundation_ratio, 1.0)
        if conductivity_multiplier is not None:
            self.ks *= conductivity_multiplier(*vertices.mean(axis=1).T)
        self.z = self.nodes[:, 1]
        self.internal_drain = np.asarray(internal_drain, dtype=int)

    @staticmethod
    def water_content(psi):
        # Gardner retention plus small specific storage, all expressed in head units.
        return 0.22 * np.exp(np.minimum(psi, 0) / 4) + 0.0002 * psi

    def stiffness(self, head):
        pressure = (head - self.z)[self.tri].mean(1)
        k = self.ks * np.exp(np.clip(pressure / 4, -12, 0))
        values = (k[:, None, None] * self.element).ravel()
        return coo_matrix((values, (self.row, self.col)), shape=(len(head), len(head))).tocsr()

    def step(self, old, level, days, *, recharge=0.0):
        x, z = self.nodes[self.surface].T
        reservoir = self.surface[(x < self.upstream_limit) & (z <= level)]
        outfall = self.surface[x >= self.toe]
        drain = np.r_[outfall, self.internal_drain]
        fixed = np.r_[reservoir, drain]
        free = np.setdiff1d(np.arange(len(old)), fixed)
        source = np.zeros_like(old)
        if recharge:
            # Prescribed net infiltration per horizontal area on exposed fill.
            widths = np.diff(x)
            weights = (np.r_[widths, 0] + np.r_[0, widths]) / 2
            source[self.surface] = recharge * weights * (z > 0)
            source[fixed] = 0
        head = old.copy()
        head[reservoir], head[outfall] = level, 0
        head[self.internal_drain] = self.z[self.internal_drain]
        water_old = self.water_content(old - self.z)
        for iteration in range(200):
            psi = head - self.z
            water = self.water_content(psi)
            stiffness = self.stiffness(head)
            residual = stiffness @ head + self.mass * (water - water_old) / days - source
            if np.max(np.abs(residual[free])) < 2e-7:
                # Boundary reaction balances storage; positive reactions supply water.
                storage = (self.mass * (water - water_old)).sum() / days
                return head, (
                    iteration,
                    storage,
                    residual[reservoir].sum() + source.sum(),
                    residual[drain].sum(),
                    abs(residual[free]).sum(),
                )
            capacity = 0.0002 + 0.055 * np.exp(np.minimum(psi, 0) / 4) * (psi < 0)
            jacobian = stiffness + diags(self.mass * capacity / days)
            delta = spsolve(jacobian[free][:, free], -residual[free])
            head[free] += np.clip(0.8 * delta, -2, 2)
        raise RuntimeError(f"Richards iteration failed at pool {level:.3f} m")


def run(storage, out):
    import matplotlib.pyplot as plt
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    water = pd.read_csv(storage, parse_dates=["date"]).set_index("date")
    series = water.loc["2019-10-01":"2020-04-30", "AW3D30"]
    series = series.loc[series.idxmin() :]
    dates = pd.date_range(series.index[0], series.index[-1])
    observed = series.reindex(dates).interpolate().to_numpy()
    # Remove the published reservoir reference offset to put depths on the section datum.
    pool = observed - 232.5
    sections = {side: circles(side, 160) for side in (True, False)}
    reports, balances, fields = [], [], []
    for spacing, dt, k, ratio in [
        (5, 1, 0.12, 1),
        (2.5, 1, 0.12, 1),
        (2.5, 0.5, 0.12, 1),
        (2.5, 1, 0.03, 1),
        (2.5, 1, 0.48, 1),
        (2.5, 1, 0.12, 0.1),
        (2.5, 1, 0.12, 10),
    ]:
        model = Seepage(spacing, k, ratio)
        triangulation = Triangulation(*model.nodes.T, model.tri)
        head = np.maximum(0, pool[0] * (285 - model.nodes[:, 0]) / 253)
        for _ in range(12):
            head, _ = model.step(head, pool[0], 500)
        head, spin = model.step(head, pool[0], 1e8)
        if abs(spin[1]) > 1e-4:
            raise RuntimeError("Steady-state initialization failed")
        case = f"{spacing:g}m_{dt:g}d_K{k:g}_F{ratio:g}"
        print(case, len(head), flush=True)
        for i, level in enumerate(pool):
            if i:
                for sub in range(1, round(1 / dt) + 1):
                    stage = pool[i - 1] + sub * dt * (level - pool[i - 1])
                    head, qc = model.step(head, stage, dt)
                    balances.append([case, dates[i], sub, *qc])
            if i % 14 and i != len(pool) - 1:
                continue
            sampler = LinearTriInterpolator(triangulation, head)
            for side, g in sections.items():
                sampled = sampler(g["x"], g["base"])
                if np.any(np.ma.getmaskarray(sampled)):
                    raise ValueError("Bishop slice outside the finite-element section")
                pressure = WATER * np.maximum(0, sampled.data - g["base"])
                fs, j, _ = bishop(g, None, level, 10, 22.5, pressure=pressure)
                reports.append(
                    [
                        case,
                        dates[i],
                        level,
                        spacing,
                        dt,
                        k,
                        ratio,
                        len(head),
                        len(model.tri),
                        "upstream" if side else "downstream",
                        fs,
                        *[g[name][j] for name in ("xc", "yc", "radius", "exit", "entry")],
                    ]
                )
            if case == "2.5m_0.5d_K0.12_F1" and i in (0, len(pool) - 1):
                fields.append((dates[i], level, triangulation, head - model.z))
    frame = pd.DataFrame(
        reports,
        columns=[
            "case",
            "date",
            "pool",
            "mesh_m",
            "dt_days",
            "K_m_day",
            "foundation_ratio",
            "nodes",
            "elements",
            "slope",
            "FS",
            "xc",
            "yc",
            "radius",
            "exit",
            "entry",
        ],
    )
    frame.to_csv(out / "fem_stability.csv", index=False)
    pd.DataFrame(
        balances,
        columns=[
            "case",
            "date",
            "substep",
            "iterations",
            "storage",
            "inflow",
            "drain",
            "free_residual_l1",
        ],
    ).to_csv(out / "fem_balance.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained", sharex=True)
    for ax, (date, level, tri, pressure) in zip(axes, fields):
        filled = ax.tricontourf(
            tri, WATER * pressure, levels=np.arange(-400, 351, 25), cmap="RdBu", extend="both"
        )
        ax.tricontour(tri, pressure, [0], colors="black", linewidths=1)
        ax.plot(X, Z, color="#273746", lw=1)
        ax.plot([0, np.interp(level, Z[1:6], X[1:6])], [level, level], color="#155c9e", lw=2)
        ax.set(
            title=f"{date:%d %b %Y}  |  Pool depth {level:.2f} m",
            ylabel="Section elevation (m)",
            aspect="equal",
        )
    axes[-1].set_xlabel("Cross-section distance (m)")
    fig.colorbar(filled, ax=axes, label="Pore pressure (kPa)")
    fig.savefig(out / "fem_section.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(
        out / "fem_fields.npz",
        nodes=np.c_[fields[0][2].x, fields[0][2].y],
        triangles=fields[0][2].triangles,
        pressure_head_m=np.array([f[3] for f in fields]),
        dates=np.array([str(f[0].date()) for f in fields]),
    )
