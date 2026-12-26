"""Offline unit tests for Stage 7 cohort construction, exclusion, and blinding."""

import json
import numpy as np
import pandas as pd
import pyproj
import pytest
from shapely.geometry import box, mapping
from shapely.ops import transform as shapely_transform

import dam_stage7_cohort as c7


def _square_burst_geojson(lon: float, lat: float, half_m: float = 12000.0, north_clip_m: float | None = None):
    epsg = c7.utm_epsg_from_lon(lon)
    to_utm = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform
    to_ll = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True).transform
    ux, uy = to_utm(lon, lat)
    max_y = uy + north_clip_m if north_clip_m is not None else uy + half_m
    poly_utm = box(ux - half_m, uy - half_m, ux + half_m, max_y)
    return mapping(shapely_transform(to_ll, poly_utm)), poly_utm, epsg


def test_exclusion_blocks_stage6_nid_and_5km_radius():
    excluded = pd.DataFrame(
        [
            {"site": "TN07107", "lat": 35.0, "lon": -88.0, "source": "stage6_us"},
            {"site": "sardoba", "lat": 40.3365, "lon": 68.4210, "source": "eurasia_africa"},
        ]
    )
    # ~4.9 km north of 35.0 (1 deg lat ~ 111.195 km)
    near_4_9 = pd.DataFrame([{"nid": "NEW0001", "lat": 35.0 + 4.9 / 111.195, "lon": -88.0}])
    with pytest.raises(ValueError, match="limit > 5.0 km"):
        c7.assert_no_overlap(near_4_9, excluded, min_km=5.0)

    # Same NID must fail regardless of coordinates
    same_nid = pd.DataFrame([{"nid": "TN07107", "lat": 39.0, "lon": -100.0}])
    with pytest.raises(ValueError, match="NID collision"):
        c7.assert_no_overlap(same_nid, excluded, min_km=5.0)

    # ~5.2 km north passes
    far_5_2 = pd.DataFrame([{"nid": "NEW0002", "lat": 35.0 + 5.2 / 111.195, "lon": -88.0}])
    audit = c7.assert_no_overlap(far_5_2, excluded, min_km=5.0)
    assert float(audit["min_haversine_km"].iloc[0]) > 5.0
    assert not bool(audit["nid_match"].iloc[0])


def test_asdso_normalization_and_stratum_assignment():
    raw_df = pd.DataFrame(
        [
            {
                "nid": "GE001",
                "dam_name": "Alpha",
                "dam_type": "RE",
                "state": "GA",
                "inc_date": "2020-05-01",
                "inc_id": "1",
                "incident_type": "Failure ",
                "incident_mech_1": " Piping ",
                "incident_mech_2": "",
                "latitude": 33.0,
                "longitude": -83.0,
            },
            {
                "nid": "GE002",
                "dam_name": "Beta",
                "dam_type": "ER",
                "state": "VA",
                "inc_date": "2021-06-15",
                "inc_id": "2",
                "incident_type": "Non-failure",
                "incident_mech_1": "Excessive/Increased Seepage",
                "incident_mech_2": "",
                "latitude": 37.5,
                "longitude": -78.0,
            },
            {
                "nid": "HY001",
                "dam_name": "Gamma",
                "dam_type": "RE",
                "state": "NE",
                "inc_date": "2019-07-01",
                "inc_id": "3",
                "incident_type": "Failure",
                "incident_mech_1": "Overtopping",
                "incident_mech_2": "",
                "latitude": 41.0,
                "longitude": -97.0,
            },
            {
                "nid": "ME001",
                "dam_name": "Delta",
                "dam_type": "RE",
                "state": "OH",
                "inc_date": "2020-08-01",
                "inc_id": "4",
                "incident_type": "Non-Failure",
                "incident_mech_1": "Gate/Valve Failure",
                "incident_mech_2": "",
                "latitude": 40.0,
                "longitude": -82.0,
            },
            {
                "nid": "HYNF01",
                "dam_name": "Epsilon",
                "dam_type": "RE",
                "state": "IA",
                "inc_date": "2020-09-01",
                "inc_id": "5",
                "incident_type": "NON-FAILURE",
                "incident_mech_1": "Overtopping",
                "incident_mech_2": "",
                "latitude": 42.0,
                "longitude": -94.0,
            },
        ]
    )
    excluded = pd.DataFrame([{"site": "sardoba", "lat": 40.3365, "lon": 68.4210, "source": "ea"}])
    kept, log, all_nids = c7.screen_asdso_dataframe(raw_df, excluded, min_date="2017-01-01")
    strata = dict(zip(kept["nid"], kept["stratum"]))
    assert strata == {"GE001": "geotech", "GE002": "geotech", "HY001": "hydro_overtop"}
    assert "ME001" in all_nids
    assert "HYNF01" in all_nids
    assert len(log) == 5


def test_past_only_burst_selection_ignores_future_dates():
    lon, lat = -90.0, 35.0
    geom, _, _ = _square_burst_geojson(lon, lat)
    dates_past = pd.date_range("2020-01-10", "2020-06-20", freq="12D")
    feats_past = []
    # BID_A has more past dates (14) than BID_B (8)
    for d in dates_past:
        feats_past.append(
            {
                "geometry": geom,
                "properties": {
                    "polarization": "VV",
                    "startTime": d.strftime("%Y-%m-%dT00:00:00Z"),
                    "flightDirection": "ASCENDING",
                    "burst": {"fullBurstID": "BID_A"},
                    "fileID": f"A_{d.strftime('%Y%m%d')}",
                },
            }
        )
    for d in dates_past[::2]:
        feats_past.append(
            {
                "geometry": geom,
                "properties": {
                    "polarization": "VV",
                    "startTime": d.strftime("%Y-%m-%dT00:00:00Z"),
                    "flightDirection": "DESCENDING",
                    "burst": {"fullBurstID": "BID_B"},
                    "fileID": f"B_{d.strftime('%Y%m%d')}",
                },
            }
        )
    # Add 30 future scenes favoring BID_B after cutoff_365
    feats_with_future = list(feats_past)
    for d in pd.date_range("2020-07-05", periods=30, freq="6D"):
        feats_with_future.append(
            {
                "geometry": geom,
                "properties": {
                    "polarization": "VV",
                    "startTime": d.strftime("%Y-%m-%dT00:00:00Z"),
                    "flightDirection": "DESCENDING",
                    "burst": {"fullBurstID": "BID_B"},
                    "fileID": f"B_FUT_{d.strftime('%Y%m%d')}",
                },
            }
        )
    b1 = c7.select_best_burst_past_only(feats_past, lon, lat, "2020-06-30")
    b2 = c7.select_best_burst_past_only(feats_with_future, lon, lat, "2020-06-30")
    assert b1 is not None and b2 is not None
    assert b1["bid"] == "BID_A"
    assert b2["bid"] == "BID_A"
    assert b1["n_dates_365"] == b2["n_dates_365"]
    assert max(b2["files"].keys()) <= "2020-06-30"


def test_interior_ref_rejects_burst_edge_like_ia00985():
    lon, lat = -95.5462, 41.8027
    # Clipped northern burst edge only 1400 m north of dam (like IA00985)
    _, burst_utm, epsg = _square_burst_geojson(lon, lat, half_m=10000.0, north_clip_m=1400.0)
    cands = c7.select_interior_ref_candidates(lon, lat, epsg, burst_utm)
    assert len(cands) > 0
    # Any northward candidate (az in {315, 0, 45}) has y > uy + 500 -> too close to north edge
    for c in cands:
        assert c["az_deg"] not in (0.0, 45.0, 315.0)
        assert c["ref_edge_margin_m"] >= 1000.0


def test_blind_table_contains_zero_label_columns():
    df = pd.DataFrame(
        [
            {
                "nid": f"N{i:03d}",
                "dam_name": f"Dam {i}",
                "case": i % 2,
                "stratum": "geotech" if i % 2 else "control",
                "incident_date": "2021-01-01",
                "incident_type": "failure" if i % 2 else "control",
                "incident_mech_1": "piping" if i % 2 else "",
                "nid_length_m": 250.0,
                "control_verification_tier": "" if i % 2 else "tier1_regular_post_satisfactory",
                "far_eligible": not bool(i % 2),
                "state": "GA",
                "lat": 33.0 + 0.2 * i,
                "lon": -83.0,
                "epsg": 32617,
                "cutoff_365": "2020-01-01",
                "cutoff_180": "2020-07-05",
                "cutoff_30": "2020-12-02",
                "bid": "100_100000_IW1",
                "orbit": "ASC",
                "burst_margin_m": 3000.0,
                "n_dates_365": 15,
                "n_dates_30": 15,
                "ref_candidates_json": json.dumps([]),
                "far_start": "2021-01-01",
                "far_end": "2022-11-22",
            }
            for i in range(6)
        ]
    )
    blind_df, key_df = c7.build_blind_outputs(df, seed=42)
    assert len(blind_df) == 6 and len(key_df) == 6
    assert set(blind_df["blind_id"]) == set(key_df["blind_id"])
    assert c7.FORBIDDEN_BLIND_COLUMNS.isdisjoint({c.lower() for c in blind_df.columns})
    assert all(s.startswith("S7_") for s in blind_df["blind_id"])
