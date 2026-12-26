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


def test_resume_afb2d63_zip_and_unpacked(tmp_path, monkeypatch):
    from zipfile import ZipFile

    inputs = tmp_path / "input"
    out = tmp_path / "working" / "dam_results"
    inputs.mkdir()
    out.mkdir(parents=True)
    tags = {
        "shardara": "f0d514c24e2c1b0a",
        "karat": "c19f477f5f9f00da",
        "verkh": "9c4f02c78163ea0e",
        "ssgpo": "9038999aa8fe3c5e",
        "aktogay": "6857990af7dbe8f2",
        "vorosh": "c2108d526591d61d",
    }
    assert {k: dt.fingerprint(k) for k in dt.SITES} == tags
    names = [
        f"shardara/{year}_{orbit}_{tags['shardara']}.npz"
        for year in (2021, 2022)
        for orbit in ("ASC", "DESC")
    ]
    with ZipFile(inputs / "dam_transfer.zip", "w") as z:
        for i, name in enumerate(names):
            dates = np.datetime64(f"{2021 + i // 2}-06-01") + np.arange(20) * 12
            path = tmp_path / "cache.npz"
            np.savez_compressed(
                path,
                dates=dates,
                pairs=19,
                edges=np.c_[np.arange(19), np.arange(1, 20)],
                ref_pixels=20,
                resolved=np.ones(20),
                xy=np.ones((4, 2)),
                pair_xy=np.ones((24, 2)),
                los=np.ones((20, 4)),
                coh=np.ones(4),
                vertical=np.ones(4),
                east=np.ones(4),
                shore=np.ones(4, bool),
                corridor=np.arange(24) < 4,
                ref=np.arange(24) >= 4,
                bg=np.zeros(24, bool),
                pair_coh=np.ones((19, 24)),
                pair_los=np.ones((19, 24)),
            )
            if i == 3:
                dest = inputs / "expanded" / name
                dest.parent.mkdir(parents=True)
                path.replace(dest)
            else:
                z.write(path, "nested/" + name)

    def restored(out, jobs, archives, optical, prefetch, ready):
        assert len(prefetch.pending) == 23
        assert prefetch.pending[0] == ("karat", 2025, "DESC")
        assert set(names) == ready
        with ZipFile(out.parent / "dam_transfer.zip") as z:
            for name in names:
                assert z.read(name) == (out / name).read_bytes()
        for year in (2021, 2022):
            for orbit in ("ASC", "DESC"):
                a = dt.track("shardara", year, orbit, None, out / "shardara", [])
                assert len(a["dates"]) == 20

    def isolated_path(path):
        if path == "/kaggle/input":
            return inputs
        if path == "/tmp/dam-transfer":
            return tmp_path / "scratch"
        return Path(path)

    monkeypatch.setattr(dt, "Path", isolated_path)
    monkeypatch.setattr(dt, "process", restored)
    dt.run(out, resume=True)
    dt.run(out, fast=True)


def test_fast_without_checkpoint(tmp_path, monkeypatch):
    def isolated_path(path):
        if path in ("/kaggle/input", "/tmp/dam-transfer"):
            return tmp_path / "empty"
        return Path(path)

    def check_queue(out, jobs, archives, optical, prefetch, ready):
        assert not ready
        assert len(prefetch.pending) == 27
        assert prefetch.pending[:2] == [
            ("shardara", 2021, "ASC"),
            ("shardara", 2021, "DESC"),
        ]
        assert not (out.parent / "dam_transfer.zip").exists()

    monkeypatch.setattr(dt, "Path", isolated_path)
    monkeypatch.setattr(dt, "process", check_queue)
    dt.run(tmp_path / "results", fast=True)


def test_resume_empty_zip(tmp_path):
    from zipfile import ZipFile

    import pytest
    from dam_resume import restore_all

    with ZipFile(tmp_path / "dam_transfer.zip", "w") as z:
        z.writestr("status.csv", "site,year,status\nshardara,2021,error\n")
    with pytest.raises(RuntimeError, match="No compatible orbit"):
        restore_all(
            tmp_path / "out",
            tmp_path,
            {"shardara/2021_ASC_x.npz": dt.window("shardara", 2021)},
        )


def test_one_download_ahead(monkeypatch):
    import dam_resume

    calls = []

    class Download:
        def __init__(self, args, **kwargs):
            self.orbit = args[-1]
            calls.append(("start", self.orbit))

        def wait(self):
            calls.append(("wait", self.orbit))
            return 0

    monkeypatch.setattr(dam_resume.subprocess, "Popen", Download)
    queue = dam_resume.Prefetch([("shardara", 2024, "ASC"), ("shardara", 2024, "DESC")])
    queue.before(("shardara", 2021, "ASC"))
    assert calls == []
    queue.before(("shardara", 2024, "ASC"))
    assert calls == [("start", "ASC"), ("wait", "ASC"), ("start", "DESC")]
    queue.before(("shardara", 2024, "DESC"))
    assert calls[-1] == ("wait", "DESC")
    assert not queue.pending
