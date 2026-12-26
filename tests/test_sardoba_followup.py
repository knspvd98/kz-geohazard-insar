import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sardoba_forecast import predict
from sardoba_seepage import Seepage


def test_seepage_water_balance_and_boundary_response():
    model = Seepage(10, 0.12, 1)
    uniform_head = np.zeros(len(model.nodes))
    held, balance = model.step(uniform_head, 0, 1)
    np.testing.assert_allclose(held, uniform_head)
    np.testing.assert_allclose(balance[1:], 0)
    raised, (_, storage, inflow, drain, residual) = model.step(held, 8, 1)
    assert storage > 0 and inflow > 0 and drain < 1e-8
    assert abs(storage - inflow - drain) <= residual + 1e-11
    drained = model.surface[model.nodes[model.surface, 0] >= 285]
    np.testing.assert_allclose(raised[drained], 0)


def test_forecast_uses_state_available_at_origin():
    dates = np.datetime64("2018-01-01") + np.arange(100) * np.timedelta64(12, "D")
    y = (1 - np.exp(-np.arange(100) / 45))[:, None] * 100
    predictions = predict(dates[:-10], y[:-10], dates[-10:])
    np.testing.assert_allclose(predictions["exponential"], y[-10:], atol=0.01)
    np.testing.assert_allclose(predictions["persistence"], np.repeat(y[-11], 10)[:, None])
