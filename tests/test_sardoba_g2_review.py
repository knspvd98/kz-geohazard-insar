from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from sardoba_g2_review import (
    contrast,
    edge_signal,
    leave_edge_out,
    select_pairs,
    simulate,
    threshold,
)


def test_edge_signal_uses_both_acquisitions():
    intervals = np.array([["2020-04-01", "2020-04-13"],
                          ["2020-04-13", "2020-04-25"],
                          ["2020-04-25", "2020-05-07"]], dtype="datetime64[D]")
    onset = np.datetime64("2020-04-07")
    np.testing.assert_equal(edge_signal(intervals, onset, 0), [1, 0, 0])
    np.testing.assert_equal(edge_signal(intervals, onset, 12), [.5, .5, 0])


def test_injection_sign_zero_and_missing_coverage():
    intervals = np.array([["2020-04-01", "2020-04-13"]], dtype="datetime64[D]")
    los = np.array([[2., 1., 3.]])
    pair = (np.array([0, 1]), np.array([2]))
    starts = np.array(["2020-04-07", "2020-04-14"], dtype="datetime64[D]")
    rows = simulate("ASC", intervals, los, np.array([.6, .8, .9]), pair, 2., starts, "test")
    valid = [r for r in rows if r["start"] == starts[0] and r["duration_days"] == 0]
    assert valid[0]["peak_los_mm"] == contrast(los[0], pair)
    assert valid[2]["peak_los_mm"] == pytest.approx(2.9)
    assert valid[2]["detected"]
    missing = [r for r in rows if r["start"] == starts[1]]
    assert all(r["detected"] is None and np.isnan(r["peak_los_mm"]) for r in missing)


def test_cutoff_excludes_future_pairs_from_leave_one_out():
    dates = np.arange(np.datetime64("2020-04-01"), np.datetime64("2020-04-05"))
    edges = np.array([[0, 1], [1, 2], [0, 2], [1, 3], [2, 3]])
    values = np.array([[3.], [34.], [5.], [9.], [16.]])
    mask = select_pairs(dates, edges, dates[2])
    unaffected = leave_edge_out(edges[mask], values[mask], 1, 1, 2)
    values[~mask] += 1000
    np.testing.assert_allclose(leave_edge_out(edges[mask], values[mask], 1, 1, 2), unaffected)
    np.testing.assert_allclose(unaffected, [2.])


def test_empty_calibration_fails():
    with pytest.raises(ValueError, match="Empty calibration"):
        threshold(np.array([]))
