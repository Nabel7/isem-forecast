"""Tests for the DNN, on made-up prices where the right answer is known."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from isem_forecast.data import delivery_day  # noqa: E402
from isem_forecast.dnn import (  # noqa: E402
    DNN,
    SCALINGS,
    Scaling,
    Settings,
    held_back_weeks,
    in_groups,
)
from isem_forecast.lear import day_matrix, features, slot_of  # noqa: E402

LOCAL = "Europe/Dublin"
QUICK = Settings(hidden=(32,), dropout=0.0, learning_rate=0.01)  # small, so the tests are fast


def half_hours(first: date, last: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(first).tz_localize(LOCAL) - pd.Timedelta(hours=1)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(LOCAL) - pd.Timedelta(hours=1)
    return pd.date_range(start, end, freq="30min", inclusive="left").tz_convert("UTC")


def weekly_prices(first=date(2026, 1, 1), last=date(2026, 5, 31), noise=0.0, seed=0):
    times = half_hours(first, last)
    slot = slot_of(times)
    weekday = pd.to_datetime(delivery_day(times)).day_of_week
    rng = np.random.default_rng(seed)
    values = 80 + 40 * (slot >= 36) + 10 * np.asarray(weekday) + rng.normal(0, noise, len(times))
    return pd.Series(values, index=times)


def one_day(prices, day):
    targets = prices.index[np.asarray(delivery_day(prices.index)) == day]
    return prices[prices.index < targets[0]], targets


def test_whole_weeks_are_held_back():
    back = held_back_weeks(70)
    assert back.sum() % 7 == 0 and 0.15 < back.mean() < 0.35
    week = (69 - np.arange(70)) // 7
    for w in np.unique(week):
        assert len(set(back[week == w])) == 1  # all of a week, or none of it
    assert (held_back_weeks(70) == back).all()  # the same every time


@pytest.mark.parametrize("kind", SCALINGS)
def test_scalings_go_back_exactly(kind):
    values = np.random.default_rng(0).lognormal(4, 1, size=(50, 3))
    scale = Scaling(kind, values)
    assert np.allclose(scale.back(scale(values)), values)


def test_input_groups_pick_their_columns():
    prices = day_matrix(weekly_prices(date(2026, 1, 1), date(2026, 1, 31)))
    table = features(prices, None, [date(2026, 1, 20)])
    assert in_groups(table.columns, ("price_1d",)).sum() == 48
    assert in_groups(table.columns, ("price_7d", "weekday")).sum() == 48 + 7


def test_settings_survive_a_round_trip():
    settings = Settings(hidden=(120,), activation="selu", inputs=("price_1d", "weekday"))
    assert Settings.from_dict(settings.to_dict()) == settings


def test_it_learns_a_weekly_pattern():
    prices = weekly_prices()
    history, targets = one_day(prices, date(2026, 5, 20))
    forecast = DNN(QUICK, seeds=1)(history, targets)
    assert np.abs(forecast - prices[targets]).mean() < 5.0  # €/MWh, on prices of 80 to 180


def test_it_never_sees_the_day_it_forecasts():
    prices = weekly_prices(noise=5.0)
    history, targets = one_day(prices, date(2026, 5, 20))
    changed = prices.copy()
    changed[changed.index >= targets[0]] += 1000.0
    first = DNN(QUICK, seeds=1)(history, targets)
    again = DNN(QUICK, seeds=1)(changed[changed.index < targets[0]], targets)
    pd.testing.assert_series_equal(first, again)


def test_no_forecast_until_there_are_enough_days():
    prices = weekly_prices(date(2026, 1, 1), date(2026, 1, 25))
    history, targets = one_day(prices, date(2026, 1, 25))
    assert DNN(QUICK, min_days=28)(history, targets).isna().all()


def test_wind_adds_its_three_groups():
    times = half_hours(date(2026, 1, 1), date(2026, 1, 31))
    wind = pd.Series(1000.0, index=times)
    model = DNN(QUICK, wind)
    assert model.settings.inputs == QUICK.inputs + ("wind_0d", "wind_1d", "wind_7d")
    chosen = Settings(hidden=(32,), inputs=("price_1d", "wind_0d"))
    assert DNN(chosen, wind).settings.inputs == ("price_1d", "wind_0d")  # left as chosen
