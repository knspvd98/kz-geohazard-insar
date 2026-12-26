"""Offline unit tests for Stage 7 zero-leakage evaluation and FAR episode clustering."""

import io
import json
import numpy as np
import pandas as pd

import dam_stage7_evaluate as e7


def test_episode_clustering_90d_merge_vs_91d_split():
    # Exact 90-day gap -> 1 episode
    ep1 = e7.cluster_alert_episodes(["2022-01-01", "2022-04-01"], [True, True], gap_days=90)
    assert len(ep1) == 1
    assert ep1[0]["n_windows"] == 2

    # Exact 91-day gap -> 2 episodes
    ep2 = e7.cluster_alert_episodes(["2022-01-01", "2022-04-02"], [True, True], gap_days=90)
    assert len(ep2) == 2
    assert ep2[0]["n_windows"] == 1 and ep2[1]["n_windows"] == 1


def test_dam_clustered_far_bootstrap_deterministic():
    eps = np.array([0, 1, 2, 0, 1, 0, 3, 1])
    dys = np.array([2.0, 1.9, 2.0, 1.8, 2.0, 1.9, 2.0, 1.7])
    r1 = e7.dam_clustered_far_bootstrap(eps, dys, n_boot=2000, seed=42)
    r2 = e7.dam_clustered_far_bootstrap(eps, dys, n_boot=2000, seed=42)
    assert r1 == r2
    assert r1[1] <= r1[0] <= r1[2]


def test_score_table_independent_of_labels(tmp_path):
    # Create minimal synthetic cohort checkpoints; compute_blind_site_scores never touches labels
    cohort_dir = tmp_path / "cohort"
    cohort_dir.mkdir()
    centers = np.arange(37.5, 250.0, 5.0)
    prof = np.zeros(
        len(centers),
        dtype=[
            ("center", "f8"), ("left", "f8"), ("middle", "f8"), ("right", "f8"),
            ("min_pixels", "i8"), ("velocity", "f8"), ("differential", "f8"),
            ("curvature", "f8"), ("combined", "f8"), ("wet", "f8"), ("random", "f8"),
        ],
    )
    prof["center"] = centers
    prof["velocity"] = 10.0
    prof["differential"] = 4.0
    prof["curvature"] = 2.0
    prof["combined"] = (10.0 + 4.0 + 2.0) / 3.0
    prof["min_pixels"] = 4

    plan = {}
    for s in ("S7_0001", "S7_0002"):
        plan[s] = {"crest_length_m": 250.0, "open_crest_fraction": 0.95, "orbit": "ASC"}
        for tag, cutoff in (("365", "2020-01-01"), ("30", "2020-12-01")):
            row = {"site": s, "tag": tag, "cutoff": cutoff, "status": "ok", "epochs": 10}
            np.savez_compressed(
                cohort_dir / f"{s}_{tag}.npz",
                result=json.dumps(row),
                dates=np.array([cutoff], dtype="datetime64[D]"),
                profile=prof,
            )
    s1, _ = e7.compute_blind_site_scores(cohort_dir, plan)
    s2, _ = e7.compute_blind_site_scores(cohort_dir, plan)
    pd.testing.assert_frame_equal(s1, s2)
    assert bool(s1["usable"].all())
    assert bool(s1["fixed_m_ok"].all())


def test_missing_bounds_brackets_any_rank_assignment():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    a = np.array([0.8, 0.6, 0.2, 0.7, 0.4, 0.3, 0.2, 0.1])
    b = np.array([0.5, 0.5, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1])
    lo, hi = e7.missing_delta_auc_bounds(y, a, b, n_miss_pos=1, n_miss_neg=1)
    assert lo <= hi
    rng = np.random.default_rng(0)
    y_full = np.concatenate([y, [1, 0]])
    for _ in range(50):
        a_f = np.concatenate([a, rng.uniform(-1, 2, size=2)])
        b_f = np.concatenate([b, rng.uniform(-1, 2, size=2)])
        d = e7.auc_ap(y_full, a_f)[0] - e7.auc_ap(y_full, b_f)[0]
        assert lo - 1e-9 <= d <= hi + 1e-9


def test_hypergeometric_budget_and_tie_interval():
    y = np.array([1, 1, 0, 0, 0])
    x = np.array([5.0, 2.0, 2.0, 2.0, 1.0])
    res = e7.budget_capture(y, x, k=2)
    assert res["min_hits"] == 1
    assert res["max_hits"] == 2
    assert np.isclose(res["exp_hits"], 1.0 + 1.0 / 3.0)
    assert np.isclose(res["random_exp"], 0.8)
