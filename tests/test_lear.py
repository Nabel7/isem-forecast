"""Tests for LEAR, on made-up prices where the right answer is known."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from isem_forecast.data import delivery_day  # noqa: E402
from isem_forecast.lear import LEAR, day_matrix, features, slot_of  # noqa: E402

LOCAL = "Europe/Dublin"


def half_hours(first: date, last: date) -> pd.DatetimeIndex:
    """Every half-hour of the delivery days first to last, in UTC."""
    start = pd.Timestamp(first).tz_localize(LOCAL) - pd.Timedelta(hours=1)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(LOCAL) - pd.Timedelta(hours=1)
    return pd.date_range(start, end, freq="30min", inclusive="left").tz_convert("UTC")


def weekly_prices(first=date(2026, 1, 1), last=date(2026, 5, 31), noise=0.0, seed=0):
    """A daily shape (dearer in the evening) that repeats every week, with optional noise."""
    times = half_hours(first, last)
    slot = slot_of(times)
    weekday = pd.to_datetime(delivery_day(times)).day_of_week
    rng = np.random.default_rng(seed)
    values = 80 + 40 * (slot >= 36) + 10 * np.asarray(weekday) + rng.normal(0, noise, len(times))
    return pd.Series(values, index=times)


def test_slots_start_at_23_00_irish_time():
    times = half_hours(date(2026, 6, 1), date(2026, 6, 1))
    assert len(times) == 48
    assert list(slot_of(times[[0, 1, -1]])) == [0, 1, 47]


@pytest.mark.parametrize(
    "day, half_hours_in_day",
    [(date(2026, 3, 29), 46), (date(2026, 10, 25), 50)],  # clocks forward, clocks back
)
def test_clock_change_days_still_give_48_slots(day, half_hours_in_day):
    times = half_hours(day, day)
    assert len(times) == half_hours_in_day
    matrix = day_matrix(pd.Series(np.arange(len(times), dtype=float), index=times))
    assert matrix.shape == (1, 48)
    assert matrix.notna().all(axis=None)


def test_a_day_with_a_big_gap_is_left_incomplete():
    times = half_hours(date(2026, 6, 1), date(2026, 6, 2))
    prices = pd.Series(100.0, index=times).drop(times[10:20])
    matrix = day_matrix(prices)
    assert matrix.loc[date(2026, 6, 1)].isna().any()
    assert matrix.loc[date(2026, 6, 2)].notna().all()


def test_inputs_are_the_days_before_and_the_weekday():
    prices = day_matrix(weekly_prices(date(2026, 1, 1), date(2026, 1, 31)))
    row = features(prices, None, [date(2026, 1, 20)]).iloc[0]
    assert len(row) == 4 * 48 + 7
    assert row["price_7d_0"] == prices.loc[date(2026, 1, 13), 0]
    assert row["weekday_1"] == 1.0 and row.filter(like="weekday_").sum() == 1.0  # a Tuesday


def test_it_learns_a_weekly_pattern():
    prices = weekly_prices()
    day = date(2026, 5, 20)
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    history = prices[prices.index < targets[0]]
    forecast = LEAR()(history, targets)
    assert np.abs(forecast - prices[targets]).max() < 2.0  # €/MWh


def test_it_never_sees_the_day_it_forecasts():
    prices = weekly_prices(noise=5.0)
    day = date(2026, 5, 20)
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    history = prices[prices.index < targets[0]]
    changed = prices.copy()
    changed[changed.index >= targets[0]] += 1000.0  # the day itself and everything after
    first = LEAR()(history, targets)
    again = LEAR()(changed[changed.index < targets[0]], targets)
    pd.testing.assert_series_equal(first, again)


def test_no_forecast_until_there_are_enough_days():
    prices = weekly_prices(date(2026, 1, 1), date(2026, 1, 25))
    day = date(2026, 1, 25)
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    history = prices[prices.index < targets[0]]
    assert LEAR(min_days=21)(history, targets).isna().all()  # 17 complete days so far


def test_wind_helps_when_the_price_follows_it():
    times = half_hours(date(2026, 1, 1), date(2026, 4, 30))
    rng = np.random.default_rng(1)
    daily_wind = np.repeat(rng.uniform(500, 4000, len(times) // 48 + 1), 48)
    wind = pd.Series(daily_wind[: len(times)], times)
    prices = 200 - 0.04 * wind + rng.normal(0, 2, len(times))  # windy days are cheap
    day = date(2026, 4, 25)
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    history = prices[prices.index < targets[0]]
    with_wind = LEAR(wind)(history, targets)
    without = LEAR()(history, targets)
    actual = prices[targets]
    assert (with_wind - actual).abs().mean() < 0.5 * (without - actual).abs().mean()


def test_wind_after_the_day_changes_nothing():
    times = half_hours(date(2026, 1, 1), date(2026, 4, 30))
    rng = np.random.default_rng(2)
    wind = pd.Series(rng.uniform(500, 4000, len(times)), times)
    prices = 200 - 0.04 * wind + rng.normal(0, 2, len(times))
    day = date(2026, 4, 25)
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    history = prices[prices.index < targets[0]]
    later = wind.copy()
    later[later.index > targets[-1]] += 5000.0
    pd.testing.assert_series_equal(LEAR(wind)(history, targets), LEAR(later)(history, targets))
