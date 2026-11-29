"""LEAR: the standard benchmark for day-ahead electricity prices, as a forecaster for walk_forward.

LEAR (Lasso Estimated AutoRegressive) is the model electricity price forecasting is measured
against: Lago, Marcjasz, De Schutter and Weron, "Forecasting day-ahead electricity prices: a
review of state-of-the-art algorithms, best practices and an open-access benchmark", Applied
Energy 293 (2021), which also published it in the epftoolbox package. This is a fresh
implementation of the model as that paper sets it out, for SEM's half-hours; epftoolbox's own
code isn't copied (it is AGPL; this package is MIT).

What it is: for each half-hour of the day, a straight-line formula. The price at 18:00
tomorrow is a weighted sum of

    prices      every half-hour of the days 1, 2, 3 and 7 days before (4 x 48 inputs)
    wind        EirGrid's wind forecast for every half-hour of the day itself, the day before
                and the week before (3 x 48), when given
    weekday     which day of the week it is (7 inputs, one of them 1)

That is 199 inputs on prices alone and 343 with wind, too many for the few months of data.
The lasso is what makes it work: while fitting, it charges a penalty for every weight that
isn't zero, so most come out at exactly zero and only the inputs that earn their place stay.
How heavy the penalty is gets chosen afresh for each half-hour by the Akaike information
criterion (AIC), which trades fit against the number of inputs kept.

Before fitting, every price and wind value is put on a tamer scale: centred on its median,
divided by its median absolute deviation, then passed through asinh, which squeezes the
spikes (Uniejewski, Weron and Ziel, 2018). Forecasts are turned back into €/MWh at the end.

Each day it is fitted again on the days just before, then forecasts the day. As in the
paper, it is fitted on several lengths of history, here the last 56 and the last 84 days
(and on prices alone also the last 364), and the forecasts averaged. The paper's longer
windows (3 and 4 years) need more history than the archive has.

Needs scikit-learn (the `gbm` extra): pip install -e ".[gbm]"
"""

import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

from .data import delivery_day

SLOTS = 48  # half-hours in a trading day; clock-change days are fitted to 48 (see day_matrix)
PRICE_LAGS = (1, 2, 3, 7)  # days back
WIND_LAGS = (0, 1, 7)  # the day itself, the day before, the week before
WINDOWS = (56, 84)  # days of history to fit on; the forecasts are averaged
MAD_TO_SD = 1.4826  # makes the median absolute deviation comparable to a standard deviation


def slot_of(times: pd.DatetimeIndex) -> np.ndarray:
    """The half-hour of the trading day: 23:00 Irish time is slot 0, 22:30 is slot 47."""
    local = times.tz_convert("Europe/Dublin") + pd.Timedelta(hours=1)
    return np.asarray(local.hour * 2 + local.minute // 30)


def day_matrix(series: pd.Series) -> pd.DataFrame:
    """One row per delivery day, one column per slot (0 to 47).

    The day the clocks go back has 50 half-hours: the repeated hour's two values for a slot
    are averaged. The day they go forward has 46: the two missing slots are filled from
    their neighbours. A day missing more than that is left incomplete (with NaN).
    """
    series = series.dropna()
    table = pd.DataFrame(
        {"day": delivery_day(series.index), "slot": slot_of(series.index), "value": series.values}
    )
    matrix = table.groupby(["day", "slot"])["value"].mean().unstack()
    matrix = matrix.reindex(columns=range(SLOTS))
    nearly = matrix.notna().sum(axis=1) >= SLOTS - 2
    matrix.loc[nearly] = matrix.loc[nearly].interpolate(axis=1, limit_direction="both").to_numpy()
    every_day = pd.date_range(min(matrix.index), max(matrix.index)).date
    return matrix.reindex(every_day)


def features(prices: pd.DataFrame, wind: pd.DataFrame | None, days) -> pd.DataFrame:
    """The inputs for each delivery day in `days`: one row per day (NaN where unknown)."""
    days = list(days)
    parts = []
    for lag in PRICE_LAGS:
        earlier = [d - timedelta(days=lag) for d in days]
        part = prices.reindex(earlier).set_axis(days)
        parts.append(part.add_prefix(f"price_{lag}d_"))
    if wind is not None:
        for lag in WIND_LAGS:
            earlier = [d - timedelta(days=lag) for d in days]
            part = wind.reindex(earlier).set_axis(days)
            parts.append(part.add_prefix(f"wind_{lag}d_"))
    weekday = pd.get_dummies(pd.to_datetime(pd.Index(days)).day_of_week).reindex(
        columns=range(7), fill_value=False
    )
    parts.append(weekday.set_axis(days).astype(float).add_prefix("weekday_"))
    return pd.concat(parts, axis=1)


class Scaler:
    """asinh of (value - median) / MAD, column by column; and back again."""

    def __init__(self, values: np.ndarray) -> None:
        self.median = np.median(values, axis=0)
        mad = np.median(np.abs(values - self.median), axis=0) * MAD_TO_SD
        self.mad = np.where(mad > 0, mad, 1.0)  # a constant column is left as it is

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return np.arcsinh((values - self.median) / self.mad)

    def back(self, values: np.ndarray) -> np.ndarray:
        return np.sinh(values) * self.mad + self.median


def fit_and_forecast(x_train, y_train, x_target, continuous) -> np.ndarray:
    """Fit one lasso per slot on (x_train, y_train) and forecast x_target (one row)."""
    from sklearn.linear_model import Lasso, LassoLarsIC

    x_train, x_target = x_train.copy(), x_target.copy()
    scale_x = Scaler(x_train[:, continuous])
    x_train[:, continuous] = scale_x(x_train[:, continuous])
    x_target[:, continuous] = scale_x(x_target[:, continuous])
    scale_y = Scaler(y_train)
    y = scale_y(y_train)

    forecast = np.empty(SLOTS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings on tiny penalties
        for slot in range(SLOTS):
            target = y[:, slot]
            # The noise level for the AIC is taken as the variance of what is being
            # forecast, as scikit-learn did when epftoolbox was written; its newer default
            # needs more days than inputs, which a 56-day window never has.
            chooser = LassoLarsIC(criterion="aic", noise_variance=np.var(target), max_iter=2500)
            penalty = max(float(chooser.fit(x_train, target).alpha_), 1e-6)
            model = Lasso(alpha=penalty, max_iter=2500).fit(x_train, target)
            forecast[slot] = model.predict(x_target)[0]
    return scale_y.back(forecast[None, :])[0]


class LEAR:
    """A forecaster for walk_forward: refits LEAR before every day, then forecasts it.

    wind       a wind forecast known before each auction (UTC index), or None
    windows    days of history to fit on, one fit each, forecasts averaged
    min_days   a window is used once it has this many days with every input known; with
               none ready, no forecast (NaN)
    """

    def __init__(self, wind=None, windows=WINDOWS, min_days=21) -> None:
        self.wind = day_matrix(wind) if wind is not None else None
        self.windows = windows
        self.min_days = min_days
        self.forecasts = []

    def __call__(self, history: pd.Series, targets: pd.DatetimeIndex) -> pd.Series:
        day = delivery_day(targets[:1])[0]
        prices = day_matrix(history)
        known_days = [d for d in prices.index if d < day]
        x_all = features(prices, self.wind, known_days + [day])
        y_all = prices.reindex(known_days)

        x_target = x_all.loc[[day]].to_numpy(dtype=float)
        nothing = pd.Series(np.nan, index=targets)
        if np.isnan(x_target).any():
            return nothing

        complete = x_all.loc[known_days].notna().all(axis=1) & y_all.notna().all(axis=1)
        usable = [d for d in known_days if complete[d]]
        continuous = np.array([not c.startswith("weekday_") for c in x_all.columns])

        each = []
        for window in self.windows:
            train = usable[-window:]
            if len(train) < self.min_days:
                continue
            x_train = x_all.loc[train].to_numpy(dtype=float)
            y_train = y_all.loc[train].to_numpy(dtype=float)
            each.append(fit_and_forecast(x_train, y_train, x_target, continuous))
        if not each:
            return nothing

        by_slot = np.mean(each, axis=0)
        forecast = pd.Series(by_slot[slot_of(targets)], index=targets)
        self.forecasts.append(forecast)
        return forecast
