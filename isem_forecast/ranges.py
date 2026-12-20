"""Price ranges: how honest are they, and can past misses make them better?

Each model gives a low (10%), median (50%) and high (90%) price for every half-hour. If the
range is honest, the actual price lands inside it 80% of the time. This module scores that
(coverage, width, pinball loss) and tests two ways of repairing a range that is too narrow,
each using only what was known before the auction (the cut-off is 09:00 UTC on D-1):

- **Widening** (`rolling_widen`): stretch the range around its median by one factor, fitted
  on the last `window` days so that it would have held 80% there.
- **Quantile regression averaging, QRA** (`rolling_qra`): regress the actual price on the
  models' medians at the 10%, 50% and 90% quantiles, on the last `window` days.

For delivery day D, both use only days up to D-2 (pairs of forecast and actual price for
days before D-1), as issue #30 requires. Days without a full window behind them are not scored.

Frames used here are indexed by half-hour (UTC), with a `delivery_day` column and the
columns `actual`, `<method>`, `<method>_low` and `<method>_high`.
"""

import numpy as np
import pandas as pd

LEVELS = (0.1, 0.5, 0.9)
TARGET = 0.8  # the range should hold 80% of the time


# ---- scoring -------------------------------------------------------------------------


def coverage(actual: pd.Series, low: pd.Series, high: pd.Series) -> float:
    """Share of half-hours where the actual price fell inside [low, high]."""
    return float(((actual >= low) & (actual <= high)).mean())


def mean_width(low: pd.Series, high: pd.Series) -> float:
    """Average width of the range, in €/MWh."""
    return float((high - low).mean())


def pinball(actual: pd.Series, predicted: pd.Series, level: float) -> float:
    """Pinball (quantile) loss at `level`, in €/MWh; lower is better.

    A miss costs `level` per euro when the actual price is above the prediction and
    `1 - level` per euro when below, so the 90% quantile is punished more for being too low.
    """
    miss = actual - predicted
    return float(np.maximum(level * miss, (level - 1) * miss).mean())


def score_range(actual, low, median, high) -> dict:
    """Coverage, width, pinball loss at 10/50/90% and their mean, and MAE of the median."""
    p10 = pinball(actual, low, 0.1)
    p50 = pinball(actual, median, 0.5)
    p90 = pinball(actual, high, 0.9)
    return {
        "inside 80%": coverage(actual, low, high),
        "width": mean_width(low, high),
        "pinball 10%": p10,
        "pinball 50%": p50,
        "pinball 90%": p90,
        "pinball mean": (p10 + p50 + p90) / 3,
        "MAE": float((actual - median).abs().mean()),
    }


# ---- which days can be scored --------------------------------------------------------


def scored_days(days: list, window: int) -> list:
    """The delivery days with `window` full days of forecast/price pairs before D-1.

    For day D the pairs are days D-window-1 to D-2, so the first scored day is the
    (window + 2)th day of the test.
    """
    return sorted(days)[window + 1 :]


def past_days(days: list, day, window: int) -> list:
    """The `window` days ending at D-2 (D-1's price is not counted as known)."""
    days = sorted(days)
    position = days.index(day)
    return days[max(position - 1 - window, 0) : max(position - 1, 0)]


# ---- widening ------------------------------------------------------------------------


def widening_factor(actual, median, low, high, target: float = TARGET) -> float:
    """The factor k so that the range, stretched by k around its median, holds `target`.

    Each half-hour needs a factor of its own to just catch its price: the distance from the
    median to the price, over the distance from the median to the matching edge of the range.
    The factor that catches `target` of them is that list's `target` quantile.
    """
    actual, median, low, high = (np.asarray(x, dtype=float) for x in (actual, median, low, high))
    above = actual >= median
    edge = np.where(above, high - median, median - low)
    reach = np.where(above, actual - median, median - actual)
    safe = np.where(edge > 0, edge, 1.0)
    need = np.where(edge > 0, reach / safe, np.where(reach > 0, np.inf, 0.0))
    return float(np.quantile(need, target))


def widen(median, low, high, factor: float) -> pd.DataFrame:
    """The range stretched around its median by `factor`."""
    return pd.DataFrame(
        {
            "low": median - factor * (median - low),
            "median": median,
            "high": median + factor * (high - median),
        }
    )


def rolling_widen(frame: pd.DataFrame, method: str, window: int) -> pd.DataFrame:
    """Widened ranges for every scored day, each with a factor fitted on earlier days only.

    Returns low, median, high and the day's factor, indexed like the scored half-hours.
    """
    days = sorted(frame["delivery_day"].unique())
    parts = []
    for day in scored_days(days, window):
        past = frame[frame["delivery_day"].isin(past_days(days, day, window))]
        factor = widening_factor(
            past["actual"], past[method], past[f"{method}_low"], past[f"{method}_high"]
        )
        today = frame[frame["delivery_day"] == day]
        out = widen(today[method], today[f"{method}_low"], today[f"{method}_high"], factor)
        out["factor"] = factor
        parts.append(out)
    return pd.concat(parts)


# ---- quantile regression averaging ---------------------------------------------------


def fit_qra(actual: pd.Series, features: pd.DataFrame, level: float) -> np.ndarray:
    """Coefficients (constant first) of a quantile regression of `actual` on `features`."""
    from statsmodels.api import add_constant
    from statsmodels.regression.quantile_regression import QuantReg

    design = add_constant(features.to_numpy(dtype=float), has_constant="add")
    return QuantReg(actual.to_numpy(dtype=float), design).fit(q=level, max_iter=5000).params


def rolling_qra(frame: pd.DataFrame, methods: list[str], window: int) -> pd.DataFrame:
    """QRA low, median, high for every scored day, refitted each day on earlier days only.

    The three quantiles are fitted separately, so they can cross (low above median); each
    half-hour's three values are sorted to fix that.
    """
    days = sorted(frame["delivery_day"].unique())
    parts = []
    for day in scored_days(days, window):
        past = frame[frame["delivery_day"].isin(past_days(days, day, window))]
        today = frame[frame["delivery_day"] == day]
        design = np.column_stack([np.ones(len(today)), today[methods].to_numpy(dtype=float)])
        values = np.column_stack(
            [design @ fit_qra(past["actual"], past[methods], q) for q in LEVELS]
        )
        parts.append(
            pd.DataFrame(
                np.sort(values, axis=1), index=today.index, columns=["low", "median", "high"]
            )
        )
    return pd.concat(parts)
