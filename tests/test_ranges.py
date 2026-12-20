"""Tests for the range scoring, the widening and the quantile regression averaging."""

import numpy as np
import pandas as pd
import pytest

from isem_forecast import ranges


def test_coverage_width_and_pinball_by_hand():
    actual = pd.Series([1.0, 5.0, 9.0, 20.0])
    low, high = pd.Series([0.0] * 4), pd.Series([10.0] * 4)
    assert ranges.coverage(actual, low, high) == 0.75
    assert ranges.mean_width(low, high) == 10.0
    # above the prediction by 2 at level 0.9 costs 1.8; below by 2 costs 0.2
    assert ranges.pinball(pd.Series([12.0]), pd.Series([10.0]), 0.9) == pytest.approx(1.8)
    assert ranges.pinball(pd.Series([8.0]), pd.Series([10.0]), 0.9) == pytest.approx(0.2)


def test_widening_factor_makes_the_range_hold_the_target():
    rng = np.random.default_rng(0)
    median = pd.Series(np.full(2000, 100.0))
    actual = median + rng.normal(0, 20, 2000)
    low, high = median - 5, median + 5  # far too narrow
    k = ranges.widening_factor(actual, median, low, high)
    widened = ranges.widen(median, low, high, k)
    assert ranges.coverage(actual, widened["low"], widened["high"]) == pytest.approx(0.8, abs=0.01)
    assert k > 1


def test_widening_factor_is_one_ish_for_an_honest_range():
    rng = np.random.default_rng(1)
    median = pd.Series(np.zeros(5000))
    actual = pd.Series(rng.normal(0, 1, 5000))
    k = ranges.widening_factor(actual, median, median - 1.2816, median + 1.2816)
    assert k == pytest.approx(1.0, abs=0.05)


def test_scored_days_wait_for_a_full_window_before_d_minus_1():
    days = list(range(10))
    # window 3: D needs days D-4..D-2, so the first scored day is the 5th (index 4)
    assert ranges.scored_days(days, 3) == [4, 5, 6, 7, 8, 9]
    assert ranges.past_days(days, 4, 3) == [0, 1, 2]
    assert ranges.past_days(days, 9, 3) == [5, 6, 7]


def make_frame(n_days=12, seed=0):
    rng = np.random.default_rng(seed)
    n = n_days * 4
    truth = 100 + 30 * rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "delivery_day": np.repeat(np.arange(n_days), 4),
            "actual": truth,
            "a": truth + rng.normal(0, 5, n),
            "b": truth + rng.normal(0, 8, n),
        },
        index=pd.date_range("2026-10-01", periods=n, freq="30min", tz="UTC"),
    )
    frame["a_low"], frame["a_high"] = frame["a"] - 3, frame["a"] + 3
    return frame


def test_rolling_widen_never_looks_at_the_day_it_scores_or_the_day_before():
    frame = make_frame()
    base = ranges.rolling_widen(frame, "a", 4)
    # Wreck the actual prices of D-1 and D for one scored day: its factor must not move.
    day = 8
    wrecked = frame.copy()
    wrecked.loc[wrecked["delivery_day"].isin([day - 1, day]), "actual"] += 1000
    changed = ranges.rolling_widen(wrecked, "a", 4)
    mine = frame["delivery_day"].reindex(base.index) == day
    assert base.loc[mine, "factor"].iloc[0] == changed.loc[mine, "factor"].iloc[0]
    # ... while wrecking D-2 does move it
    wrecked = frame.copy()
    wrecked.loc[wrecked["delivery_day"] == day - 2, "actual"] += 1000
    moved = ranges.rolling_widen(wrecked, "a", 4)
    assert base.loc[mine, "factor"].iloc[0] != moved.loc[mine, "factor"].iloc[0]


def test_rolling_qra_returns_sorted_quantiles_on_scored_days_only():
    frame = make_frame()
    out = ranges.rolling_qra(frame, ["a", "b"], 4)
    assert set(frame.loc[out.index, "delivery_day"]) == set(range(5, 12))
    assert (out["low"] <= out["median"]).all() and (out["median"] <= out["high"]).all()


def test_rolling_qra_ignores_the_future():
    frame = make_frame()
    base = ranges.rolling_qra(frame, ["a", "b"], 4)
    wrecked = frame.copy()
    wrecked.loc[wrecked["delivery_day"] >= 8, "actual"] += 500  # days D-1 and later for day 9...
    changed = ranges.rolling_qra(wrecked, ["a", "b"], 4)
    early = frame["delivery_day"].reindex(base.index) <= 8  # day 8 uses days <= 6 only
    pd.testing.assert_frame_equal(base[early], changed[early])


def test_qra_median_follows_a_clean_linear_relation():
    frame = make_frame(n_days=30)
    frame["actual"] = 10 + 2 * frame["a"]  # exact
    out = ranges.rolling_qra(frame, ["a", "b"], 10)
    expected = 10 + 2 * frame.loc[out.index, "a"]
    assert (out["median"] - expected).abs().max() < 0.5


def test_rolling_qra_ignores_the_day_before_and_the_day_itself():
    frame = make_frame()
    base = ranges.rolling_qra(frame, ["a", "b"], 4)
    wrecked = frame.copy()
    wrecked.loc[wrecked["delivery_day"].isin([7, 8]), "actual"] += 1000  # D-1 and D for day 8
    changed = ranges.rolling_qra(wrecked, ["a", "b"], 4)
    day8 = frame["delivery_day"].reindex(base.index) == 8
    pd.testing.assert_frame_equal(base[day8], changed[day8])
