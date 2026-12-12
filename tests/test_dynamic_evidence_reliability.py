from app import compute_incremental_proxy_xg


def test_dynamic_weight_is_not_fixed_65_percent():
    full = compute_incremental_proxy_xg(10, {"shots_h": 2, "sot_h": 1, "shots_a": 1, "sot_a": 0}, [], {}, 5)
    assert full["creation_reliability_h"] == 0.8333
    assert full["creation_reliability_a"] == 0.8333
    partial = compute_incremental_proxy_xg(10, {"shots_h": 2, "sot_h": None, "shots_a": None, "sot_a": 0}, [], {}, 5)
    assert partial["creation_reliability_h"] == 0.4583
    assert partial["creation_reliability_a"] == 0.4583


def test_long_observation_gap_reduces_dynamic_weight():
    short = compute_incremental_proxy_xg(20, {"shots_h": 4, "sot_h": 2}, [], {}, 5)
    medium = compute_incremental_proxy_xg(40, {"shots_h": 6, "sot_h": 2}, [], {}, 15)
    long = compute_incremental_proxy_xg(60, {"shots_h": 8, "sot_h": 3}, [], {}, 30)
    assert short["creation_reliability_h"] == 0.8333
    assert medium["creation_reliability_h"] == 0.5
    assert long["creation_reliability_h"] == 0.5


def test_inconsistent_counters_reduce_weight_and_missing_feed_is_zero():
    inconsistent = compute_incremental_proxy_xg(20, {"shots_h": 2, "sot_h": 3}, [], {}, 15)
    missing = compute_incremental_proxy_xg(20, {"shots_h": None, "sot_h": None}, [], {}, 15)
    assert inconsistent["creation_reliability_h"] == 0.25
    assert missing["creation_reliability_h"] == 0.0


def test_observation_interval_is_saved_for_diagnostics():
    payload = compute_incremental_proxy_xg(20, {"shots_h": 2, "sot_h": 1}, [], {}, 7.25)
    assert payload["bayes_observation_interval_minutes"] == 7.25
