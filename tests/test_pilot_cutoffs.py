import json

import pandas as pd
import pytest

import fetch_eo_channels as eo


def test_legacy_mask_cannot_enter_pilot(tmp_path, monkeypatch):
    cache = tmp_path / "cache_eo"
    cache.mkdir()
    monkeypatch.setattr(eo, "OUT", tmp_path)
    monkeypatch.setattr(eo, "CACHE_DIR", cache)
    site = {"site": "dam", "incident_date": "2019-01-01"}
    (tmp_path / "pilot_cohort.json").write_text(json.dumps({"sites": [site]}))
    (cache / "dam.json").write_text(json.dumps({**site, "jrc_ok": True}))
    with pytest.raises(ValueError, match="Legacy EO cache"):
        eo.main()


def test_later_scene_does_not_affect_earlier_features():
    record = {"site": "dam", "incident_date": "2020-05-01",
              "mask_policy": "geometry_only_v1", "n_corridor_px": 100}
    before = pd.DataFrame(eo.compute_eo_features(record))
    record["s1_obs"] = [{"date": "2020-04-30", "water_frac": 0.9}]
    after = pd.DataFrame(eo.compute_eo_features(record))
    assert after.loc[0, "s1_water_frac"] == 0.9
    pd.testing.assert_frame_equal(before.iloc[1:], after.iloc[1:])
    record["s1_obs"][0]["date"] = record["incident_date"]
    with pytest.raises(ValueError, match="on or after"):
        eo.compute_eo_features(record)
