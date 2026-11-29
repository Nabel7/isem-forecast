"""Walk-forward evaluation: forecast one day at a time, using only the past.

For each delivery day, the forecaster sees only the prices from before that day
starts, makes its forecast, and is scored against what actually happened. It is
the closest thing to how a forecast would have been used live, and every model
is judged the same way, so their scores can be compared.
"""

import math
from datetime import date

import pandas as pd

from .data import delivery_day


def walk_forward(prices: pd.Series, forecaster, start: date, end: date) -> pd.DataFrame:
    """Forecast every delivery day from start to end (inclusive), one day at a time.

    `forecaster` is any function taking (history, targets), like those in baselines.py.
    Returns one row per half-hour, indexed by UTC time, with columns
    delivery_day, actual and forecast.
    """
    day_of_each_half_hour = delivery_day(prices.index)
    every_day = sorted(day_of_each_half_hour.unique())  # each delivery day once, in order

    results = []
    for day in every_day:
        if day < start or day > end:
            continue

        targets = prices.index[day_of_each_half_hour == day]  # this day's half-hours
        history = prices[prices.index < targets[0]]  # only what was known before the day
        forecast = forecaster(history, targets)

        day_results = pd.DataFrame(
            {"delivery_day": day, "actual": prices[targets], "forecast": forecast}
        )
        results.append(day_results)

    return pd.concat(results)  # stack the days into one table


def errors(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Forecast minus actual: one column per method, one row per half-hour.

    `results` maps each method's name to its walk_forward() output.
    """
    columns = {}
    for name, method_results in results.items():
        columns[name] = method_results["forecast"] - method_results["actual"]
    table = pd.DataFrame(columns)

    # Keep only the half-hours every method forecast, so all are scored on the same ones.
    return table.dropna()


def summary(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each method's error in €/MWh, best first.

    MAE is the average size of the miss. RMSE is similar but punishes big misses more.
    """
    error = errors(results)
    mae = error.abs().mean()
    rmse = (error**2).mean() ** 0.5

    table = pd.DataFrame({"MAE": mae, "RMSE": rmse})
    return table.sort_values("MAE")


def mae_by_month(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean absolute error in €/MWh: one row per month, one column per method."""
    error = errors(results)
    month = [day.strftime("%Y-%m") for day in delivery_day(error.index)]
    return error.abs().groupby(month).mean()


def diebold_mariano(results: dict[str, pd.DataFrame], better: str, worse: str) -> dict:
    """Is `better` really more accurate than `worse`, or could the gap be luck?

    The Diebold-Mariano test, as electricity price forecasting uses it (epftoolbox's
    "multivariate" version): for each day, the difference between the two methods' average
    absolute miss over its half-hours; then how far the average of those differences is from
    zero, measured in standard errors. Days are treated as independent, which suits forecasts
    made once a day. Scored on the half-hours every method in `results` forecast.

    Returns the average daily difference (€/MWh, negative if `better` missed less), the test
    statistic, and the one-sided p-value: the chance of a gap this big if `better` were no
    more accurate than `worse`. Below 0.05 is the usual bar for "really better".

    Also the p-value with a Newey-West standard error (p_value_newey_west), which allows for
    the daily differences being alike from one day to the next (a calm week can suit one
    method for days running). It is the more careful of the two.
    """
    error = errors(results).abs()
    daily = error.groupby(delivery_day(error.index)).mean()
    difference = daily[better] - daily[worse]
    n = len(difference)
    statistic = difference.mean() / (difference.std(ddof=1) / n**0.5)
    careful = difference.mean() / newey_west_se(difference.to_numpy())
    return {
        "better": better,
        "worse": worse,
        "days": n,
        "mean_difference": round(float(difference.mean()), 3),
        "statistic": round(float(statistic), 3),
        "p_value": round(float(normal_below(statistic)), 4),
        "p_value_newey_west": round(float(normal_below(careful)), 4),
    }


def normal_below(z: float) -> float:
    """P(Z <= z) for a standard normal Z."""
    return 0.5 * (1 + math.erf(z / 2**0.5))


def newey_west_se(values, lags: int | None = None) -> float:
    """The standard error of the mean of `values`, allowing for correlation between nearby ones.

    Adds the covariance with the next `lags` values (by default the usual rule of thumb,
    4 x (n/100)^(2/9), 3 for 70 days), with weights falling off with distance (Bartlett).
    """
    values = [v - sum(values) / len(values) for v in values]
    n = len(values)
    lags = int(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    variance = sum(v * v for v in values) / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        pairs = zip(values[lag:], values[:-lag], strict=True)  # each value and the one `lag` back
        variance += 2 * weight * sum(a * b for a, b in pairs) / n
    return (variance / n) ** 0.5
