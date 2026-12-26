import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sardoba_slopes import bishop, circles, heads
from sardoba_xie import exponential, settlement_index, weather


def test_post_breach_does_not_enter_fit():
    t = np.linspace(0, 6, 81)
    train = t < 5
    truth = 3 + 120 * (1 - np.exp(-0.45 * t))
    observed = truth.copy()
    observed[~train] += 500
    prediction, beta, _, _ = exponential(t, observed, train)
    np.testing.assert_allclose(prediction, truth, atol=0.001)
    assert beta == pytest.approx(0.45, abs=0.0001)


def test_si_reference_and_units():
    si = settlement_index(np.array([30.0, 130.0]), np.array([0.0, 9.0]), 20, 1)
    assert np.isnan(si[0])
    assert si[1] == pytest.approx(0.005)


def test_slope_convergence():
    h = heads(np.linspace(8.4, 25.7, 186), 100)
    assert h[-1, 32] == pytest.approx(25.7)
    assert np.all(h[:, 285] == 0)
    for up in (True, False):
        g = circles(up, 80)
        start = bishop(g, h[0], 8.4, 10, 22.5)[0]
        end = bishop(g, h[-1], 25.7, 10, 22.5)[0]
        assert (end > start) == up
        assert bishop(circles(up, 160), h[-1], 25.7, 10, 22.5)[0] == pytest.approx(end, rel=0.01)


def test_rain_integration_and_missing_observations(tmp_path):
    def save(name, **kw):
        pd.DataFrame(kw).to_csv(tmp_path / (name + ".csv"), index=False)

    day = ["2020-04-28"]
    save("era", date=day, precip_mm=2, wind_mean_ms=1, wind_max_ms=2, wind_gust_ms=4)
    for code in ("dz", "syr"):
        save(code, DATE=day, PRCP=0, PRCP_ATTRIBUTES="I", MXSPD=999.9)
    save("imerg_day", utc=day, low=1, high=2)
    save(
        "hourly",
        time=pd.date_range(day[0], periods=79, freq="h"),
        precipitation=2,
        wind_speed_10m=1,
        wind_gusts_10m=2,
    )
    times = pd.date_range("2020-04-27 19:00", periods=158, freq="30min")
    save("imerg_half", utc=times, low=1, high=2)
    weather(tmp_path, tmp_path)
    df = pd.read_csv(tmp_path / "daily.csv")
    assert df.IMERG_local_low[0] == 24 and df.IMERG_local_high[0] == 48
    assert np.isnan(df.dz_mm[0])
    save("imerg_half", utc=times[1:], low=1, high=2)
    with pytest.raises(ValueError, match="Incomplete"):
        weather(tmp_path, tmp_path)
