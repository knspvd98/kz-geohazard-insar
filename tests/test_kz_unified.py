import numpy as np
import pandas as pd
import pytest
from kz_unified import paired_scores, land, axes, TRACKS
from kz_metrics import inspection
import kz_unified as kz


def test_rank_and_common_centers():
    def profile(c, values):
        return pd.DataFrame(
            dict(
                center=c,
                differential=values,
                curvature=values,
                spatial_contrast=values,
                velocity=values,
                combined=values,
                wet=np.nan,
            )
        )

    def gamma(x):
        return dict(
            gamma_comb=x,
            gamma_comb_a025=x,
            gamma_epoch=x,
            gamma_pair=x,
            n_epochs=10,
            n_pairs=12,
            span_days=110,
        )

    t = profile([0, 25, 50, 75], [900, 4, 6, 10])
    b = profile([25, 50, 75, 100], [2, 1, 4, 800])
    f, m = paired_scores(t, b, gamma(2), gamma(1))
    assert list(f.center) == [25, 50, 75]
    assert m["M0_raw_ck"] == 75 and m["M2_norm_diff_comb_ck"] == 50
    assert m["M4_norm_diff_comb_ev"] == pytest.approx(2 / np.sqrt(2 * np.log(3)))
    assert not m["fixed_m_ok"]


def test_inspection_overlap_and_abstention():
    z = inspection([10, 15, 20], [3, 2, 1], 31)
    assert z["min_inspection_m"] == 35 and not z["hit"]
    assert z["chance"] == pytest.approx(1 / 3)
    assert not inspection([10, 15, 20], [3, 2, 1], 80)["target_available"]


def test_mask_rejects_single_scene_and_buffered_water(monkeypatch):
    def scene(water):
        def grid(value):
            return dict(x=np.arange(30), y=np.arange(30), z=np.full((30, 30), value))

        green = grid(2)
        if water:
            green["z"][10, 16] = 7
        return ("test", [green, grid(5), grid(4)])

    xy = np.array([[10, 10], [22, 22]])
    frames = [scene(False)]
    monkeypatch.setattr(kz, "imagery", lambda *a: frames)
    assert not land(None, None, xy).any()
    frames.extend([scene(False), scene(True)])
    assert list(land(None, None, xy)) == [False, True]


def test_all_axes():
    assert len(TRACKS) == 6
    for s in TRACKS:
        for axis in axes(s).values():
            assert axis.is_simple and axis.length > 150


def test_warned_endpoints_are_excluded_before_inversion():
    a = dict(
        dates=np.arange("2023-01-01", "2023-01-04", dtype="datetime64[D]"),
        edges=np.array([[0, 1], [0, 2], [1, 2]]),
        pair_los=np.arange(3),
        pair_coh=np.arange(3),
    )
    out = kz.exclude_warned(a, "2023-01-02")
    assert out["edges"].tolist() == [[0, 2]]
    assert out["pair_los"].tolist() == out["pair_coh"].tolist() == [1]
    assert len(out["dates"]) == 3


def test_equal_maxima_can_change_the_hit():
    row = inspection([0, 5, 10], [2, 2, 1], -10)
    assert row["hit"] and row["n_ties"] == 2 and row["tie_hit_fraction"] == 0.5
