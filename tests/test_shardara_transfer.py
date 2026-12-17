import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import shardara_transfer as st


def test_transfer_preserves_bands_and_support(monkeypatch):
    s, r = np.meshgrid(np.arange(855, 1150, 10), [25, 45, 85, 105])
    s, r = s.ravel(), r.ravel()
    monkeypatch.setattr(st, "geometry", lambda xy: (s, r, np.ones(len(s), bool)))
    d = np.datetime64("2021-06-01") + np.arange(20) * 12
    t = (d - d[0]).astype(float) / 365.25
    up = t[:, None] * ((s >= 1000) * np.where(r < 55, 7.0, 2.0) + 5)
    coh = np.full(len(s), 0.4)

    def result():
        return st.profile(None, d, up, coh).set_index("s_m").at[1000, "contrast"]

    np.testing.assert_allclose(result(), 5)
    coh[:3] = 0.39
    assert np.isnan(result())


def test_unobserved_followup_is_not_negative(tmp_path):
    a = pd.DataFrame(
        {
            "s_m": np.arange(40) * 25,
            "near": np.arange(40.0),
            "contrast": np.arange(40.0),
        }
    )
    b = a.copy()
    b.loc[39, "contrast"] = np.nan
    b.loc[38, "contrast"] = -38
    st.evaluate({2021: a, 2022: b}, tmp_path)
    row = pd.read_csv(tmp_path / "scores.csv").iloc[0]
    assert (row.issued, row.verified, row.repeated, row.unconfirmed) == (2, 1, 0, 1)


def test_reuse_nested_geocoded_store(tmp_path, monkeypatch):
    import pytest
    import xarray as xr

    zarr = pytest.importorskip("zarr")

    bid = "129_275189_IW3"
    previous = tmp_path / "old"
    store = previous / "2023" / "building_vorosh_ASC.zarr"
    coords = {"x": np.arange(8) * 4.0, "y": np.arange(8)[::-1] * 12.0}
    zeros = (("y", "x"), np.zeros((8, 8), dtype="f4"))
    dates = np.datetime64("2023-06-05") + np.arange(12) * 12
    for date in dates:
        scene = xr.Dataset(
            {"re": zeros, "im": zeros},
            coords=coords,
            attrs={
                "startTime": str(date),
                "polarization": "VV",
                "burst": f"S1_VV_{date}",
            },
        )
        scene.to_zarr(
            store, group=f"{bid}/{date}", mode="a", consolidated=False, zarr_format=3
        )
    xr.Dataset(
        {"ele": zeros}, coords=coords, attrs={"spatial_ref": "EPSG:32643"}
    ).to_zarr(
        store, group=f"{bid}/transform", mode="a", consolidated=False, zarr_format=3
    )
    zarr.consolidate_metadata(store)
    with xr.open_zarr(store / bid, consolidated=False) as group:
        assert "date" not in group.coords

    def unexpected_download(*args, **kwargs):
        pytest.fail("A valid geocoded cache should avoid all downloads")

    monkeypatch.setattr("run_s1_burst_insar.query_shared_bursts", unexpected_download)
    cfg = {"orbits": {"ASC": {"bursts": [bid], "flight_direction": "ASCENDING"}}}
    result = st.get_stack(
        "vorosh",
        "ASC",
        2023,
        "2023-06-01",
        "2024-03-29",
        tmp_path / "new",
        cfg,
        previous=previous,
    )
    assert result == store
    np.testing.assert_array_equal(st.stack_dates(result, bid), dates)
