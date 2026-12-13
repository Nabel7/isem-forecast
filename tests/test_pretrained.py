"""Tests for the TimesFM and Moirai adapters, with stand-ins for the models.

The real models are large, so each adapter is built without loading one (object.__new__)
and given a fake that records what it was asked and answers with known numbers.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from isem_forecast.pretrained import Moirai2, Pretrained, TimesFM3, TimesFM25

STEPS = 48


def ten_days():
    times = pd.date_range("2026-11-01 23:00", periods=10 * 48, freq="30min", tz="UTC")
    return pd.Series(np.arange(len(times), dtype=float), index=times)


def split(prices, days_of_history):
    return prices[: days_of_history * 48], prices.index[days_of_history * 48 :][:48]


class FakeTimesFM25:
    """Answers with the backcast first, as TimesFM 2.5 does when compiled with return_backcast."""

    def __init__(self):
        self.calls = []

    def _answer(self, n):
        quantiles = np.tile(np.arange(10, dtype=float), (n, 1))  # column k holds k
        quantiles[:-STEPS] = -1.0  # the backcast: must not be returned
        return np.zeros((1, n)), quantiles[None]

    def forecast(self, horizon, inputs):
        self.calls.append(("plain", inputs, None))
        return self._answer(len(inputs[0]) + horizon)

    def forecast_with_covariates(self, inputs, dynamic_numerical_covariates, xreg_mode):
        self.calls.append(("xreg", inputs, dynamic_numerical_covariates))
        return self._answer(len(inputs[0]) + STEPS)


class FakeTimesFM3:
    def __init__(self):
        self.calls = []

    def predict(self, context, horizon, past_future_covariates=None, **settings):
        self.calls.append((context, past_future_covariates))
        return SimpleNamespace(quantiles=np.tile(np.arange(9, dtype=float), (horizon, 1)))


def adapter(kind, fake):
    made = object.__new__(kind)
    made.model = fake
    return made


def test_timesfm25_returns_the_forecast_not_the_backcast():
    fake = FakeTimesFM25()
    history, targets = split(ten_days(), 9)
    forecaster = Pretrained(adapter(TimesFM25, fake), context_days=3)

    median = forecaster(history, targets)

    assert fake.calls[0][0] == "plain" and len(fake.calls[0][1][0]) == 3 * 48
    assert (median == 5.0).all()  # column 5 is the 50% quantile (column 0 is the mean)
    ranges = forecaster.ranges()
    assert (ranges["low"] == 1.0).all() and (ranges["high"] == 9.0).all()


def test_timesfm25_gives_xreg_the_wind_for_the_context_and_the_day():
    fake = FakeTimesFM25()
    prices = ten_days()
    wind = pd.Series(np.arange(len(prices), dtype=float) * 10, index=prices.index)
    history, targets = split(prices, 9)

    Pretrained(adapter(TimesFM25, fake), context_days=3, covariates={"wind": wind})(
        history, targets
    )

    kind, _, covariates = fake.calls[0]
    given = covariates["wind"][0]
    assert kind == "xreg" and len(given) == 4 * 48  # 3 days of context, then the day
    assert np.array_equal(given, wind[6 * 48 : 10 * 48].to_numpy())


def test_timesfm3_reads_covariates_as_rows_over_context_and_day():
    fake = FakeTimesFM3()
    prices = ten_days()
    wind = pd.Series(1.0, index=prices.index)
    history, targets = split(prices, 9)

    median = Pretrained(adapter(TimesFM3, fake), 3, {"wind": wind})(history, targets)

    context, covariates = fake.calls[0]
    assert len(context) == 3 * 48 and covariates.shape == (1, 4 * 48)
    assert (median == 4.0).all()  # the 50% quantile is the fifth of nine


def test_moirai2_refuses_covariates():
    prices = ten_days()
    history, targets = split(prices, 9)
    model = object.__new__(Moirai2)
    with pytest.raises(ValueError, match="no covariates"):
        Pretrained(model, 3, {"wind": pd.Series(1.0, index=prices.index)})(history, targets)


def test_a_gap_in_the_wind_skips_the_day():
    fake = FakeTimesFM3()
    prices = ten_days()
    wind = pd.Series(1.0, index=prices.index)
    wind.iloc[-10] = np.nan  # a hole in the day forecast
    history, targets = split(prices, 9)

    forecast = Pretrained(adapter(TimesFM3, fake), 3, {"wind": wind})(history, targets)

    assert forecast.isna().all() and not fake.calls


@pytest.mark.parametrize("kind, fake", [(TimesFM25, FakeTimesFM25), (TimesFM3, FakeTimesFM3)])
def test_wind_after_the_day_never_reaches_the_model(kind, fake):
    times = pd.date_range("2026-11-01 23:00", periods=12 * 48, freq="30min", tz="UTC")
    prices = pd.Series(np.arange(len(times), dtype=float), index=times)
    wind = pd.Series(np.arange(len(times), dtype=float) * 10, index=times)
    history, targets = split(prices, 9)  # forecast day 10 of 12
    later = wind.copy()
    later[later.index > targets[-1]] += 5000.0

    calls = []
    for covariate in (wind, later):
        model = fake()
        Pretrained(adapter(kind, model), 3, {"wind": covariate})(history, targets)
        calls.append(model.calls[0])

    for first, again in zip(calls[0], calls[1], strict=True):
        if isinstance(first, dict):
            first, again = first["wind"], again["wind"]
        assert np.array_equal(np.asarray(first, dtype=object), np.asarray(again, dtype=object))
