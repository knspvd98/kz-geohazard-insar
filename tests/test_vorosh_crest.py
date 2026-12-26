import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vorosh_crest as vc
from run_sbas_2d import build_connected_short_pairs


def test_catalog_and_brackets():
    assert vc.CAT.groupby("orbit").size().to_dict() == {"ASC": 156, "DESC": 150}
    for (_, orbit), rows in vc.CAT.groupby(["year", "orbit"]):
        edges = build_connected_short_pairs(
            rows.date.tolist(), None, max_days=48, max_neighbors=4
        )
        a = {
            "dates": rows.date.to_numpy(dtype="datetime64[D]"),
            "edges": edges,
            "bid": rows.bid.iloc[0],
            "los": np.ones((len(rows), 1)),
        }
        vc.validate(a, rows)
        assert rows.file.str.contains(rows.bid.iloc[0][4:]).all()
        assert orbit in ("ASC", "DESC")


def test_2024_event_and_block_offsets(tmp_path):
    logs, series = [], []
    for y in (2023, 2024):
        for orbit in ["ASC", "DESC"]:
            rows = vc.CAT.query("year==@y and orbit==@orbit")
            dates = rows.date.to_numpy(dtype="datetime64[D]")
            t = (dates - dates[0]).astype(float) / 365.25
            a = {
                "xy": np.array([vc.xy(710, 310)]),
                "dates": dates,
                "los": (12 * t[:, None] + 100 * (y - 2023)),
                "edges": [],
                "resolved": np.ones(len(t)),
                "east": np.array([-0.6 if orbit == "ASC" else 0.6]),
                "vertical": np.array([0.8]),
                "coh": np.array([0.65]),
            }
            vc.sample(a, orbit, y, logs, series)
    vc.summarize(tmp_path, logs, series)
    rates = pd.read_csv(tmp_path / "rates.csv")
    assert (rates.threshold == 0.4).all()
    np.testing.assert_allclose(rates.rate, 12)
    ev = pd.read_csv(tmp_path / "event_step.csv")
    assert set(ev.date_pre) == {"2024-03-26", "2024-03-30"}
    assert set(ev.date_post) == {"2024-04-07", "2024-04-11"}
    np.testing.assert_allclose(ev.change_mm, 12 * 12 / 365.25)


def test_resume_after_sbas_without_dask(tmp_path, monkeypatch):
    from zipfile import ZipFile

    import xarray as xr
    import zarr

    rows = vc.CAT.query('year==2017 and orbit=="ASC"')
    bid = rows.bid.iloc[0]
    work = tmp_path / "scratch"
    pairs = work / "pairs" / "series"
    pairs.mkdir(parents=True)
    group = zarr.open_group(str(work / "stack.zarr"), mode="w").create_group(bid)
    group.create_group("transform")
    for i, date in enumerate(rows.date):
        scene = group.create_group(f"scene_{len(rows) - i}")
        scene.attrs.update({"startTime": date + "T12:00:00Z", "BPR": i - 8.0})
    zarr.consolidate_metadata(str(work / "stack.zarr"))
    edges = np.asarray(
        build_connected_short_pairs(
            rows.date.tolist(), None, max_days=48, max_neighbors=4
        )
    )
    x, y = vc.xy(710, 310)
    field = np.ones((1, 1))
    ds = xr.Dataset(
        {
            "disp_los_mm": (("date", "y", "x"), np.ones((len(rows), 1, 1))),
            "trend_resolved": ("date", np.ones(len(rows), dtype="i1")),
            "incidence_deg": (("y", "x"), field * 35),
            "look_az_deg": (("y", "x"), field * 80),
            "mean_coh": (("y", "x"), field * 0.8),
        },
        coords={"date": rows.date.tolist(), "x": [x], "y": [y]},
        attrs={"n_pairs": len(edges), "unreferenced_pairs": 0, "ref_pixels": 20},
    )
    ds.to_netcdf(work / "vorosh_ASC_sbas_8m.nc")
    cube = np.ones((len(edges), 1, 1))
    np.savez(
        pairs / f"pairs_0000_{len(edges):04d}.npz",
        pairs=edges,
        x=[x],
        y=[y],
        los=cube,
        coh=cube * 0.8,
    )

    def fail(*args, **kwargs):
        raise AssertionError("Unexpected recomputation")

    monkeypatch.setattr(vc, "run_orbit_sbas", fail)
    monkeypatch.setattr("run_s1_burst_insar.build_zarr_stack", fail)
    out = tmp_path / "results"
    (out / "blocks").mkdir(parents=True)
    target = out / "blocks" / "2017_ASC.npz"
    vc.fetch(rows, target, work)
    archive = tmp_path / "vorosh_crest.zip"
    vc.checkpoint(out, archive)
    with ZipFile(archive) as z, z.open("blocks/2017_ASC.npz") as f, np.load(f) as data:
        vc.validate(data, rows)
        np.testing.assert_array_equal(data["bperp"], np.arange(len(rows)) - 8)
