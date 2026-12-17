"""Sardoba retrospective, plane strain in kPa and metres, tension positive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.tri import LinearTriInterpolator, Triangulation
from sardoba_absolute_replay import invert_at, prepare
from sardoba_fs_fig13 import SECTION, TOES
from sardoba_seepage import Seepage
from sardoba_slopes import SOIL, WATER, bishop, circles
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

CUT = pd.Timestamp("2018-12-31")
END = pd.Timestamp("2020-04-30")


class Elastic:
    def __init__(self, m, E=50000.0, nu=0.3):
        t = m.tri
        v = m.nodes[t]
        a = np.concatenate([np.ones((*t.shape, 1)), v], axis=2)
        self.area = np.linalg.det(a) / 2
        self.grad = np.linalg.inv(a)[:, 1:]
        self.xy = v.mean(1)
        self.dof = (2 * t[:, :, None] + np.arange(2)).reshape(len(t), 6)
        B = self.B = np.zeros((len(t), 3, 6))
        B[:, 0, ::2] = B[:, 2, 1::2] = self.grad[:, 0]
        B[:, 1, 1::2] = B[:, 2, ::2] = self.grad[:, 1]
        self.D = (
            E
            / ((1 + nu) * (1 - 2 * nu))
            * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, 0.5 - nu]])
        )
        self.bt = B.transpose(0, 2, 1) * self.area[:, None, None]
        k = self.bt @ self.D @ B
        K = coo_matrix(
            (
                k.ravel(),
                (self.dof.repeat(6, axis=1).ravel(), np.tile(self.dof, (1, 6)).ravel()),
            ),
            shape=(2 * len(m.z),) * 2,
        ).tocsc()
        x, z = m.nodes.T
        self.free = np.flatnonzero(
            np.c_[(x > 0) & (x < 320) & (z > -32), z > -32].ravel()
        )
        self.solver = splu(K[self.free][:, self.free])
        self.K = K
        self.m = m

    def solve(self, h, level):
        m = self.m
        p = WATER * np.maximum(h - m.z, 0)[m.tri].mean(1)
        f = np.bincount(
            self.dof.ravel(), (self.bt[:, :, :2].sum(2) * p[:, None]).ravel()
        )
        f[1::2] -= SOIL * m.mass
        # Exact integral of hydrostatic traction on the submerged edge fraction.
        i, j = m.surface[:-1], m.surface[1:]
        dx, dz = (m.nodes[j] - m.nodes[i]).T
        depth = np.where(m.nodes[i, 0] < 160, np.maximum(level - m.z[i], 0), 0)
        q = np.clip(depth / np.maximum(dz, 1e-10), 0, 1)
        total = depth * q - dz * q * q / 2
        second = depth * q * q / 2 - dz * q**3 / 3
        for nodes, w in [(i, total - second), (j, second)]:
            f.reshape(-1, 2)[nodes] += WATER * np.c_[dz, -dx] * w[:, None]
        u = np.zeros_like(f)
        u[self.free] = self.solver.solve(f[self.free])
        err = np.max(abs((self.K @ u - f)[self.free]))
        if err > 1e-6:
            raise ValueError("force imbalance")
        strain = (self.B @ u[self.dof, None])[:, :, 0]
        return u.reshape(-1, 2), strain @ self.D, p, err


def history(source, out, spacing, dt, forecast, weather=None, april=False):
    w = (
        pd.read_csv(source / "water_storage.csv", parse_dates=["date"])
        .set_index("date")
        .AW3D30.sort_index()
        .loc[:END]
        - 232.5
    )
    dates = pd.date_range(w.index[0], END)
    h = w.loc[:CUT].reindex(dates).interpolate()
    later = dates[dates > CUT]
    if forecast:
        h.loc[later] = h.loc[later - pd.DateOffset(years=2)].values
    else:
        h.loc[later] = (
            w.reindex(dates).combine_first(h.loc[:CUT]).interpolate().loc[later]
        )
    times = (
        pd.date_range(dates[0], CUT, freq=f"{dt}D")
        .union(pd.date_range(CUT, END, freq=f"{dt}D"))
        .union(pd.DatetimeIndex([END]))
    )
    m = Seepage(spacing, 0.03, 1, section=SECTION, upstream_limit=160, toe=286)
    e = Elastic(m)
    x, z = e.xy.T
    toe = (x >= 276) & (x <= 296) & (z >= -6)
    core = (abs(x - 163) < 6) & (abs(z) < 5)
    crest = m.surface[m.z[m.surface] == 32]
    head = np.maximum(0, h.iloc[0] * (286 - m.nodes[:, 0]) / 256)
    for _ in range(12):
        head, _ = m.step(head, h.iloc[0], 500)
    head, _ = m.step(head, h.iloc[0], 1e8)
    tri = Triangulation(*m.nodes.T, m.tri)
    arcs = [circles(up, 80, section=SECTION, toes=TOES) for up in (True, False)]
    if weather:
        rain = (
            pd.read_csv(weather, parse_dates=["date"])
            .set_index("date")
            .precip_mm.reindex(dates)
        )
        if rain.isna().any():
            raise ValueError("missing rainfall")
    if april:
        rain.loc[:"2020-03-31"] = 0
    rows = []
    for i, t in enumerate(times):
        level = h[t]
        if i:
            recharge = (
                rain.loc[times[i - 1] + pd.Timedelta(days=1) : t].mean() / 1000
                if weather
                else 0
            )
            head, qc = m.step(head, level, (t - times[i - 1]).days, recharge=recharge)
        else:
            qc = [0] * 5
        u, s, p, err = e.solve(head, level)
        grad = np.linalg.norm((e.grad @ head[m.tri, None])[:, :, 0], axis=1)
        row = {
            "date": t,
            "pool_m": level,
            "settlement_mm": -1000 * u[crest, 1].mean(),
            "core_p_kpa": p[core].mean(),
            "core_effective_vertical_kpa": -s[core, 1].mean(),
            "toe_i95": np.quantile(grad[toe], 0.95),
            "drain_m2_day": -qc[3],
            "balance_error_m2_day": abs(qc[1] - qc[2] - qc[3]),
            "force_error": err,
        }
        if not forecast and (i % 5 == 0 or t == END):
            interp = LinearTriInterpolator(tri, head)
            for side, g in zip(["up", "down"], arcs):
                pp = WATER * np.maximum(
                    interp(g["x"], g["base"]).filled(np.nan) - g["base"], 0
                )
                if not np.isfinite(pp).all():
                    raise ValueError("outside mesh")
                row["fs_" + side] = bishop(
                    g, None, level, 10, 22.5, pressure=pp, upstream_limit=160
                )[0]
        rows.append(row)
    if weather:
        spacing = f"{spacing}_april" if april else f"{spacing}_rain"
    name = "season" if forecast else "observed"
    if not forecast:
        np.savez_compressed(
            out / f"fields_{spacing}.npz",
            nodes=m.nodes,
            tri=m.tri,
            u_m=u,
            effective_kpa=s,
            pressure_kpa=p,
            gradient=grad,
        )
    pd.DataFrame(rows).to_csv(out / f"{name}_{spacing}.csv", index=False)


def replay(cache, out):
    with np.load(cache) as a:
        prep = prepare(a, CUT.to_datetime64().astype("datetime64[D]"))
        shore = np.flatnonzero(a["shore"])
        along, side = a["along"], a["side"]
        stable = np.ones(len(shore), bool)
        for orbit in ("ASC", "DESC"):
            early = a[orbit + "_dates"][a[orbit + "_edges"][:, 1]] <= np.datetime64(
                CUT, "D"
            )
            stable &= np.isfinite(a[orbit + "_los"][early][:, shore]).all(0) & (
                a[orbit + "_coh"][early][:, shore].mean(0) >= 0.4
            )
    tests = []
    for shift in (-50, 0, 50):
        cells = []
        for start in range(shift, 27151 + shift, 150):
            mask = (
                stable
                & (side >= 15)
                & (side < 65)
                & (along >= start)
                & (along < start + 150)
            )
            if np.histogram(along[mask], bins=start + np.arange(4) * 50)[0].min() >= 3:
                cells.append((start + 75, shore[mask]))
        _, a = invert_at((*prep[:2], cells), np.datetime64(END, "D"))
        c = np.array([v for v, _ in cells])
        ix = np.flatnonzero(np.diff(c) == 150)
        b = c[ix] + 75
        val = a[-1, ix] - a[-1, ix + 1]
        for target in (5110.76, 7600, 8650):
            j = np.argmin(abs(b - target))
            if abs(b[j] - target) <= 75:
                tests.append(
                    [
                        shift,
                        target,
                        b[j],
                        val[j],
                        1 + (abs(val) > abs(val[j])).sum(),
                        len(b),
                    ]
                )
    pd.DataFrame(
        tests, columns=["shift", "target", "boundary", "contrast_mm", "rank", "n"]
    ).to_csv(out / "shift.csv", index=False)
    centers = np.array([c for c, _ in prep[2]])
    for end in (CUT, "2019-06-30", "2019-12-31", "2020-03-31", END):
        cutoff = np.datetime64(end, "D")
        d, y = invert_at(prep, cutoff)
        print(cutoff, len(centers), len(d), d[-1], flush=True)
        np.savez_compressed(out / f"sbas_{cutoff}.npz", d=d, y=y, c=centers)


def evaluate(out):
    import matplotlib.pyplot as plt

    runs = {
        k: pd.read_csv(out / f"{k}.csv", parse_dates=["date"]).set_index("date")
        for k in ["season_5", "observed_5", "observed_3", "observed_5_rain"]
    }
    hist = runs["season_5"]
    np.testing.assert_allclose(
        hist.loc[:CUT].settlement_mm, runs["observed_5"].loc[:CUT].settlement_mm
    )

    def read(t):
        with np.load(out / f"sbas_{str(t)[:10]}.npz") as a:
            return pd.DatetimeIndex(a["d"]), a["y"], a["c"]

    dates, y, c = read(CUT)
    use = dates >= hist.index[0]
    dates, y = dates[use], y[use]
    all_dates, truth, centers = read(END)
    assert np.array_equal(c, centers)
    future = all_dates[all_dates > CUT]
    actual = truth[all_dates > CUT] - truth[all_dates == dates[-1]]

    def design(t):
        days = (t - hist.index[0]).days.to_numpy()
        return np.c_[np.ones(len(t)), np.log1p(days / 365.25)]

    def elastic(run, t):
        return np.interp(
            t.to_numpy().astype("datetime64[D]").astype(int),
            run.index.to_numpy().astype("datetime64[D]").astype(int),
            run.settlement_mm.values,
        )[:, None]

    X = design(dates)
    change = design(future) - X[-1]
    fit = np.linalg.pinv(X)
    h = elastic(hist, dates)
    r = h - X @ (fit @ h)
    alpha = np.clip((r.T @ y / (r.T @ r)).ravel(), 0, 2)
    pd.DataFrame(
        {"center_m": c, "elastic_scale": alpha, "log_mm": (fit @ (y - h * alpha))[1]}
    ).to_csv(out / "calibration.csv", index=False)
    pred = {"persistence": np.zeros_like(actual), "log": change @ (fit @ y)}
    for name, run in runs.items():
        z = elastic(run, dates)
        f = elastic(run, future) - z[-1]
        residual = z - X @ (fit @ z)
        scale = np.clip((residual.T @ y / (residual.T @ residual)).ravel(), 0, 2)
        pred[name] = change @ (fit @ (y - z * scale)) + f * scale
        if name == "season_5":
            pred["fixed_elastic"] = change @ (fit @ (y - z)) + f
    scores = []
    left = np.flatnonzero(np.diff(c) == 150)
    b = c[left] + 75

    def diff(a):
        return a[..., left] - a[..., left + 1]

    targets = [5100, 7600, 8650]
    ids = [np.argmin(abs(b - t)) for t in targets]
    if max(abs(b[ids] - targets)) > 75:
        raise ValueError("unsupported target")
    for name, a in pred.items():
        for label, sel in [
            ("all", future > CUT),
            ("2019", future.year == 2019),
            ("2020", future.year == 2020),
        ]:
            err = (a - actual)[sel]
            scores.append(
                {
                    "model": name,
                    "period": label,
                    "n_dates": len(err),
                    "rmse": np.mean(err**2) ** 0.5,
                    "mae": np.mean(abs(err)),
                    "bias": err.mean(),
                    "contrast_rmse": np.mean(diff(err) ** 2) ** 0.5,
                    "g2_contrast_rmse": np.mean(diff(err)[:, ids[0]] ** 2) ** 0.5,
                }
            )
    pd.DataFrame(scores).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(
        dict(
            date=future.repeat(len(c)),
            center_m=np.tile(c, len(future)),
            observed=actual.ravel(),
            **{k: v.ravel() for k, v in pred.items()},
        )
    ).to_csv(out / "forecast.csv", index=False)
    rows = []
    for end in [CUT, "2019-06-30", "2019-12-31", "2020-03-31", END]:
        d, a, centers = read(end)
        assert np.array_equal(c, centers)
        age = (d - d[-1]).days.to_numpy()
        recent = age >= -90
        if recent.sum() < 4:
            raise ValueError("short window")
        recent_change = np.polyfit(age[recent], diff(a)[recent], 1)[0] * 90
        measures = {
            "total": diff(a[-1]),
            "last90": recent_change,
            "local_settlement": (a[-1, left] + a[-1, left + 1]) / 2,
        }
        if d[-1] > CUT:
            j = future.get_loc(d[-1])
            measures["excess"] = diff(
                a[-1] - a[d.get_loc(dates[-1])] - pred["season_5"][j]
            )
        for metric, v in measures.items():
            covered = set()
            for k, ix in enumerate(np.argsort(-abs(v), kind="stable")):
                covered.update([left[ix], left[ix] + 1])
                rows.append(
                    {
                        "cutoff": str(end)[:10],
                        "last_epoch": d[-1],
                        "metric": metric,
                        "rank": k + 1,
                        "n": len(v),
                        "boundary_m": b[ix],
                        "value_mm": v[ix],
                        "coverage_pct": 100 * len(covered) / len(c),
                        "target": ["G2", "C7600", "C8650"][ids.index(ix)]
                        if ix in ids
                        else "",
                    }
                )
    ranks = pd.DataFrame(rows)
    ranks.to_csv(out / "inspection.csv", index=False)
    ranks[ranks.target != ""].to_csv(out / "targets.csv", index=False)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), layout="constrained")
    for key in ["observed_5", "season_5", "observed_5_rain", "observed_3"]:
        t = runs[key]
        axes[0].plot(t.index, t.settlement_mm - t.settlement_mm.iloc[0], label=key)
    axes[0].axvline(CUT, color="k", ls=":")
    axes[0].set_ylabel("Elastic settlement (mm)")
    for key, t in [
        ("Observed", actual),
        ("Log trend", pred["log"]),
        ("Seasonal + FEM", pred["season_5"]),
    ]:
        axes[1].plot(future, diff(t)[:, ids[0]], label=key)
    axes[1].set_ylabel("G2 contrast change (mm)")
    for target, g in ranks[ranks.metric.eq("total") & ranks.target.ne("")].groupby(
        "target"
    ):
        axes[2].plot(g.cutoff, g.coverage_pct, "o-", label=target)
    axes[2].axhline(5, color="grey", ls=":")
    axes[2].set_ylabel("Length to inspect (%)")
    for ax in axes:
        ax.legend(ncol=4, fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(out / "stage4.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path, default=Path.home() / "Downloads")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for spacing, dt, forecast, weather in [
        (5, 7, True, None),
        (5, 7, False, None),
        (3, 4, False, None),
        (5, 7, False, args.archive / "sardoba_stage1_era5_meteo.csv"),
    ]:
        history(args.source, args.out, spacing, dt, forecast, weather)
    history(
        args.source,
        args.out,
        5,
        7,
        False,
        args.archive / "sardoba_stage1_era5_meteo.csv",
        True,
    )
    replay(args.archive / "sardoba_absolute_pairs.npz", args.out)
    evaluate(args.out)
