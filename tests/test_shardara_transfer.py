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
