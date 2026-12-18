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
