import json
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dam_stage6 as s
import dam_stage6_kaggle as k


def test_mask_and_difference():
    x = np.arange(1, 151, 2)
    v = np.where((x >= 50) & (x < 75), 30.0, 0.0)
    sol = dict(xy=np.c_[x, x * 0], coh=np.ones(len(x)), rate=v)
    line = s.s5.LineString([(0, 0), (150, 0)])
    f = s.profile(sol, line, x > 0, rain=0.5)
    r = f.loc[f.center == 62.5].iloc[0]
    assert r.combined == 20 and r.wet == 30 and r.differential == 0
    with pytest.raises(ValueError, match="dry_cells"):
        s.profile(sol, line, x < 50)
    assert s.summary(f, target=62.5)["random_hit"] == pytest.approx(5 / 16)


def test_ties_and_horizons():
    assert s.metrics([0, 1, 0], [1, 1, 1])["average_precision"] == pytest.approx(1 / 3)
    assert s.metrics([0, 1, 0], [1, 1, 1])["roc_auc"] == 0.5
    assert s.metrics([0, 1], [1, 2])["average_precision"] == 1
    labels = pd.DataFrame(dict(site=["a", "b"], case=[0, 1]))
    rows = pd.DataFrame(
        [
            dict(site=site, lead=30, **dict.fromkeys(s.METHODS, val))
            for site, val in zip("ab", [0, 21])
        ]
    )
    assert s.evaluate(rows, labels).control_flag_rate.iloc[0] == 0
    with pytest.raises(ValueError):
        s.evaluate(pd.concat([rows, rows]), labels)


def test_resume(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(k, "OUT", out)
    monkeypatch.setattr(k, "ARCHIVE", tmp_path / "archive.zip")
    keys = {"a_30.npz", "a_90.npz"}
    k.save(dict(signature="v1", site="a", lead=30, status="catalog_gap"))
    k.package(keys, "v1")
    (out / "a_30.npz").write_bytes(b"invalid")
    assert k.restore(keys, "v1", tmp_path) == {"a_90.npz"}
    assert k.restore(keys, "v2", tmp_path) == keys


def test_cohort():
    plan = json.loads(k.PLAN.read_text())
    labels = pd.read_csv(s.DATA / "labels.csv")
    assert set(labels.site) == set(plan) and labels.case.sum() == 10 and len(plan) == 35
    for p in plan.values():
        assert "case" not in p
        assert p["orbit"] in ("ASC", "DESC")
        assert np.asarray(p["dry"]).shape == (200, 200)
        assert max(p["files"]) <= p["windows"]["30"]["stop"]
        for h in s.LEADS:
            stop = pd.Timestamp(p["windows"][str(h)]["stop"])
            assert pd.Timestamp(p["image"].split("_")[6]) <= stop
            age = (stop - pd.to_datetime(list(p["files"]))).days
            assert ((age >= 0) & (age <= 179)).sum() >= 4


def test_split_and_automatic_archive_merge(tmp_path, monkeypatch):
    plan = json.loads(k.PLAN.read_text())
    groups = k.partitions(plan)
    assert sorted(site for group in groups for site in group) == sorted(plan)
    loads = [sum(len(plan[site]["files"]) for site in group) for group in groups]
    assert max(loads) - min(loads) < 50

    inputs = tmp_path / "input"
    inputs.mkdir()
    keys = set()
    for i in range(1, 4):
        site = f"site{i}"
        name = f"{site}_30.npz"
        keys.add(name)
        part = tmp_path / f"output{i}"
        part.mkdir()
        monkeypatch.setattr(k, "OUT", part)
        monkeypatch.setattr(k, "ARCHIVE", inputs / f"dam_stage6_part{i}.zip")
        k.save(dict(signature="current", site=site, lead=30, status="catalog_gap"))
        k.package({name}, "current", evaluate_cohort=False)

    merged = tmp_path / "merged"
    merged.mkdir()
    monkeypatch.setattr(k, "OUT", merged)
    monkeypatch.setattr(k, "ARCHIVE", tmp_path / "dam_stage6.zip")
    assert k.restore(keys, "current", inputs) == set()
    k.package(keys, "current")
    with ZipFile(k.ARCHIVE) as z:
        state = json.loads(z.read("state.json"))
        assert state["saved"] == 3 and state["pending"] == []
        assert keys <= set(z.namelist())
    assert k.restore(keys, "different", inputs) == keys


def test_partition_worker_writes_where_parent_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(k, "ROOT", tmp_path)
    monkeypatch.setenv("STAGE6_PART", "2")
    monkeypatch.setattr(k, "signature", lambda: "test-signature")
    site = k.partitions(json.loads(k.PLAN.read_text()))[1][0]
    monkeypatch.setattr(sys, "argv", [str(k.SCRIPT), site])

    def write_checkpoint(site, plan, sig):
        k.save(dict(signature=sig, site=site, lead=30, status="catalog_gap"))

    monkeypatch.setattr(k, "worker", write_checkpoint)
    k.main()
    key = f"{site}_30.npz"
    assert (tmp_path / "stage6_part2" / key).is_file()
    k.package({key}, "test-signature", evaluate_cohort=False)
    with ZipFile(tmp_path / "dam_stage6_part2.zip") as z:
        assert key in z.namelist()


def test_recover_legacy_output_from_old_working_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(k, "ROOT", tmp_path)
    k.configure_output("all")
    k.save(dict(signature="legacy", site="test", lead=30, status="catalog_gap"))
    k.configure_output("2")
    assert (
        k.restore({"test_30.npz"}, "current", tmp_path / "input", ("legacy",)) == set()
    )
    assert (tmp_path / "stage6_part2" / "test_30.npz").is_file()


def test_later_window_uses_full_stack_only_for_look_geometry(tmp_path, monkeypatch):
    import types

    import insardev
    import xarray as xr
    import run_sbas_2d as sbas
    import sbas_pairs

    dates = pd.date_range("2020-01-01", periods=6, freq="12D")
    data = xr.Dataset(
        {"BPR": ("date", [0, 20, 30, 40, 50, 60])}, coords={"date": dates}
    )
    grid = xr.Dataset(
        {"ele": (("y", "x"), np.zeros((2, 2)))}, coords={"x": [0, 8], "y": [0, 8]}
    )
    visits = []

    class Geometry:
        def __getitem__(self, keys):
            return self

        def downsample(self, step):
            return self

        def to_dataset(self):
            return grid.assign(incidence=grid.ele)

    class TestedLookGeometry(Exception):
        pass

    class Stack(dict):
        def load(self, path):
            return Stack({"burst": data})

        def chunk2d(self, size):
            return self

        def psfunction(self):
            assert self["burst"].sizes["date"] == 4
            return xr.DataArray(np.ones(2))

        def transform(self):
            return Geometry()

        def where(self, mask):
            return self

        def trend2d(self, covars, union):
            return grid

        def detrend(self, trend, strict):
            return self

        def incidence(self):
            assert 0 in self["burst"].BPR.values
            visits.append("incidence")
            return Geometry()

        def look(self):
            assert 0 in self["burst"].BPR.values
            visits.append("look")
            raise TestedLookGeometry

    def collect(stack, pairs, used, *args, **kwargs):
        assert 0 not in stack["burst"].BPR.values
        assert used == list(dates[2:].strftime("%Y-%m-%d"))
        assert np.asarray(pairs).max() < 4
        return grid, None, None

    monkeypatch.setattr(insardev, "Stack", Stack)
    monkeypatch.setitem(sys.modules, "rioxarray", types.ModuleType("rioxarray"))
    distributed = types.ModuleType("dask.distributed")
    distributed.Client = lambda **kwargs: types.SimpleNamespace(close=lambda: None)
    monkeypatch.setitem(sys.modules, "dask.distributed", distributed)
    monkeypatch.setattr(sbas_pairs, "collect_pairs", collect)
    monkeypatch.setattr(
        sbas_pairs, "trend_quality", lambda *args: (np.ones(4, bool), "test")
    )
    with pytest.raises(TestedLookGeometry):
        sbas.run_orbit_sbas(
            tmp_path / "stack.zarr",
            {},
            "test",
            "ASC",
            tmp_path,
            date_window=("2020-01-25", "2020-03-01"),
            min_window_epochs=4,
        )
    assert visits == ["incidence", "look"]


def test_pilot_restores_365_and_stops_after_first_sbas_error(tmp_path, monkeypatch):
    import run_s1_burst_insar
    import run_sbas_2d
    import shardara_transfer

    plan = json.loads(k.PLAN.read_text())
    site = "AR01217"
    monkeypatch.setattr(k, "ROOT", tmp_path)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    archived = inputs / f"{site}_365.npz"
    original = dict(
        site=site, lead=365, signature="old", cutoff="2023-01-01", status="ok"
    )
    np.savez(
        archived,
        result=json.dumps(original),
        dates=np.arange("2022-12-01", "2022-12-05", dtype="datetime64[D]"),
        edges=np.array([[0, 1]]),
        pair_los=np.zeros((1, 1)),
        pair_coh=np.zeros((1, 1)),
    )
    dates = sorted(plan[site]["files"])
    calls = []

    def build(*args, **kwargs):
        args[7].mkdir()

    def run(*args, date_window, **kwargs):
        calls.append(date_window[1])
        raise RuntimeError("test SBAS error")

    monkeypatch.setattr(run_s1_burst_insar, "build_zarr_stack", build)
    monkeypatch.setattr(
        shardara_transfer,
        "stack_dates",
        lambda *args: np.array(dates, dtype="datetime64[D]"),
    )
    monkeypatch.setattr(run_sbas_2d, "run_orbit_sbas", run)
    with pytest.raises(RuntimeError, match="test SBAS error"):
        k.pilot(site, plan, "unit-test-fail-fast-AR01217", inputs, ("old",))
    assert calls == [plan[site]["windows"]["180"]["stop"]]
    with ZipFile(tmp_path / f"dam_stage6_pilot_{site}.zip") as z:
        assert z.read(archived.name) == archived.read_bytes()
        state = json.loads(z.read("state.json"))
        assert state["saved"] == 1
        assert set(state["pending"]) == {f"{site}_{h}.npz" for h in (180, 90, 30)}
