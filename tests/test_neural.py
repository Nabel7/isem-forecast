"""Tests for the NBEATSx / NHITS forecaster, on made-up prices, with tiny training runs."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralforecast")

from isem_forecast.data import delivery_day  # noqa: E402
from isem_forecast.evaluate import walk_forward  # noqa: E402
from isem_forecast.lear import day_matrix, slot_of  # noqa: E402
from isem_forecast.neural import Neural, as_series  # noqa: E402

LOCAL = "Europe/Dublin"
TINY = dict(max_steps=5, mlp_units=[[16, 16]] * 3)  # fast, not accurate


def half_hours(first: date, last: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(first).tz_localize(LOCAL) - pd.Timedelta(hours=1)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(LOCAL) - pd.Timedelta(hours=1)
    return pd.date_range(start, end, freq="30min", inclusive="left").tz_convert("UTC")


def weekly_prices(first=date(2026, 1, 1), last=date(2026, 4, 30), noise=5.0, seed=0):
    times = half_hours(first, last)
    weekday = pd.to_datetime(delivery_day(times)).day_of_week
    rng = np.random.default_rng(seed)
    values = 80 + 40 * (slot_of(times) >= 36) + 10 * np.asarray(weekday)
    return pd.Series(values + rng.normal(0, noise, len(times)), index=times)


def one_day(prices, day):
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    return prices[prices.index < targets[0]], targets


def test_days_are_laid_end_to_end_48_steps_each():
    matrix = day_matrix(weekly_prices(date(2026, 3, 27), date(2026, 3, 31)))  # clocks change
    series = as_series(matrix, matrix.index)
    assert len(series) == 5 * 48
    assert (series.index[1:] - series.index[:-1] == pd.Timedelta("30min")).all()  # no gaps
    assert series.iloc[48] == matrix.iloc[1, 0]  # day 2 starts at step 48


@pytest.mark.parametrize("day", [date(2026, 3, 29), date(2026, 4, 2)])  # clocks forward; normal
def test_a_forecast_for_every_half_hour_of_the_day(day):
    prices = weekly_prices()
    history, targets = one_day(prices, day)
    forecast = Neural("nhits", **TINY)(history, targets)
    assert len(forecast) == len(targets) and forecast.notna().all()


def test_it_never_sees_the_day_it_forecasts():
    prices = weekly_prices()
    history, targets = one_day(prices, date(2026, 4, 20))
    changed = prices.copy()
    changed[changed.index >= targets[0]] += 1000.0
    first = Neural("nbeatsx", **TINY)(history, targets)
    again = Neural("nbeatsx", **TINY)(changed[changed.index < targets[0]], targets)
    pd.testing.assert_series_equal(first, again)


def test_it_retrains_once_a_week():
    prices = weekly_prices()
    model = Neural("nhits", refit_days=7, **TINY)
    walk_forward(prices, model, date(2026, 4, 1), date(2026, 4, 10))
    assert [t[0] for t in model.trainings] == [date(2026, 4, 1), date(2026, 4, 8)]


def test_no_forecast_until_there_are_enough_days():
    prices = weekly_prices(date(2026, 1, 1), date(2026, 1, 20))
    history, targets = one_day(prices, date(2026, 1, 20))
    assert Neural("nhits", min_days=21, **TINY)(history, targets).isna().all()


def test_no_forecast_without_the_days_wind():
    prices = weekly_prices()
    wind = pd.Series(2000.0, index=prices.index)
    wind = wind[np.asarray(delivery_day(wind.index)) < date(2026, 4, 20)]  # none for the day
    history, targets = one_day(prices, date(2026, 4, 20))
    assert Neural("nbeatsx", wind=wind, **TINY)(history, targets).isna().all()
