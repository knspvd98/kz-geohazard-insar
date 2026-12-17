import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dam_transfer as dt
from dam_banks import OFF, shoreline


def test_edge_and_unknown():
    z = np.full((3, 2, len(OFF)), -0.3)
    z[:, :, OFF <= 25] = 0.4
    z[:, 1, OFF == 30] = np.nan
    edge = shoreline(z)
    assert edge[0] == 27.5 and np.isnan(edge[1])


def test_site_inputs():
    assert dt.window("vorosh", 2023)[1] == "2024-03-29"
    assert dt.bank_for("vorosh", 2023).s_m.max() < 300
    for site, years in dt.SEASONS.items():
        for y in years:
            b = dt.bank_for(site, y)
            assert (np.diff(b.s_m) > 0).all()
            assert np.allclose(np.hypot(b.normal_e, b.normal_n), 1, atol=0.0001)
            dry = b[[f"dry{k}" for k in range(15, 116, 5)]].values
            assert dry.any() and np.isin(dry, [0, 1]).all()
            if site == "aktogay" and y >= 2022:
                assert not dry[b.east_m < 417400].any()


def test_replay_and_restore(tmp_path):
    n = 25
    xy = np.random.default_rng(42).uniform(-2000, 2000, (660, 2))
    xy[:60] = np.c_[np.arange(60) * 5 + 2, np.full(60, 25)]
    d = np.datetime64("2021-06-01") + np.arange(n) * 12
    edges = np.array([(i, j) for i in range(n) for j in range(i + 1, min(n, i + 4))])
    ix = np.arange(len(xy))
    obs = (edges[:, 1] - edges[:, 0])[:, None] * (ix < 60)[None, :] * 1.0
    a = {
        "dates": d,
        "edges": edges,
        "pair_coh": np.ones_like(obs),
        "pair_los": obs,
        "pair_xy": xy,
        "ref": ix >= 640,
        "bg": (ix >= 60) & (ix < 640),
        "resolved": np.ones(n),
        "corridor": ix < 60,
        "xy": xy[:60],
    }
    bank = pd.DataFrame(
        dict(
            east_m=np.arange(0, 310, 10),
            north_m=0.0,
            normal_e=0.0,
            normal_n=1.0,
            s_m=np.arange(0, 310, 10),
            **{f"dry{k}": 1 for k in range(15, 116, 5)},
        )
    )
    folder = tmp_path / "results" / "site"
    folder.mkdir(parents=True)
    result = dt.forecast({"DESC": a}, bank, d[-1], folder, 2021)
    assert result["trend_rmse"] < 1e-4 < result["zero_rmse"]
    obs[edges[:, 1] > 15] += 100
    np.testing.assert_allclose(dt.prefix(a, "DESC", d[15])["los"][-1], 15, atol=0.001)
    path = folder / "cache.npz"
    np.savez(path, dates=d)
    dt.archive(folder.parent)
    path.unlink()
    dt.restore(path, [tmp_path / "dam_transfer.zip"])
    np.testing.assert_array_equal(np.load(path)["dates"], d)


def test_components():
    b = dt.bank_for("shardara", 2022)
    xy = b[["east_m", "north_m"]].values + 35 * b[["normal_e", "normal_n"]].values
    t = np.arange(12)[:, None]

    def orbit(sign):
        return {
            "xy": xy,
            "shore": np.ones(len(b), bool),
            "vertical": np.full(len(b), 0.8),
            "east": np.full(len(b), sign * 0.6),
            "coh": np.ones(len(b)),
            "dates": np.datetime64("2021-01-01") + t.ravel() * 12,
            "los": np.tile(t * (0.8 * 2 + sign * 0.6 * 3), (1, len(b))),
        }

    tracks = {"ASC": orbit(-1), "DESC": orbit(1)}
    for east, expected in [(False, 2), (True, 3)]:
        _, _, _, v, c, _ = dt.measure(tracks, b, east)
        assert np.isfinite(c).any()
        np.testing.assert_allclose(v[:, -1], t.ravel() * expected)
