"""NBEATSx and NHITS, neural networks built for forecasting, as forecasters for walk_forward.

Both come from Nixtla's NeuralForecast package (Apache-2.0), the standard open-source home
of these models; this file only feeds them SEM's data and runs them under the same rules as
every other method here.

- **N-BEATS** (Oreshkin et al., ICLR 2020): a deep stack of plain fully connected blocks. Each
  block reads the recent past and outputs two things: its part of the forecast, and its
  "backcast", the part of the past it has explained. The next block reads only what is left
  unexplained. The forecast is the sum of every block's part.
- **NBEATSx** (Olivares, Challu, Marcjasz, Weron and Dubrawski, International Journal of
  Forecasting, 2023) adds inputs known in advance, such as the wind forecast, and was
  developed and tested on day-ahead electricity prices.
- **NHITS** (Challu, Olivares et al., AAAI 2023) gives each block a different view of the
  past: early blocks see it coarsely (averaged or max-pooled over several half-hours) and
  forecast a coarse curve, filled in by interpolation; later blocks see finer detail. Faster,
  and better at long horizons.

How they are run here:

- **A day is 48 slots**, as for LEAR (lear.day_matrix): the clock-change days are fitted to 48,
  and the days are laid end to end as one series of 48 steps a day, so the forecast is always
  48 steps.
- **Inputs:** the last `input_days` days of prices (7 by default, 336 half-hours); the weekday;
  and, if given, the wind forecast for those days and for the day forecast.
- **Each window is rescaled on its own** (NeuralForecast's "robust" scaler: median and
  interquartile range of the input window), so a new price level looks like any other.
- **Retrained once a week** (`refit_days`) on the days before; every day in between it
  forecasts from the latest training with the newest prices. Retraining every day, as LEAR
  and the DNN do, would take about a minute a day per model.
- Trained on the CPU so results repeat exactly; the Mac's GPU is about twice as fast but its
  results vary slightly from run to run.

Needs the `neural` extra: pip install -e ".[neural]"
"""

import logging
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

from .data import delivery_day
from .lear import SLOTS, day_matrix, slot_of

KINDS = ("nbeatsx", "nhits")


def as_series(matrix: pd.DataFrame, days) -> pd.Series:
    """The given days of a day matrix, laid end to end: 48 steps a day.

    The time stamps are made up (midnight of each delivery day, then every 30 minutes, with
    no time zone), so the series is perfectly regular even across clock changes.
    """
    days = list(days)
    values = matrix.reindex(days).to_numpy().ravel()
    steps = pd.to_timedelta(np.arange(SLOTS) * 30, unit="min")
    stamps = [pd.Timestamp(d) + steps for d in days]
    return pd.Series(values, index=pd.DatetimeIndex(np.concatenate(stamps)))


def quiet() -> None:
    """Hush PyTorch Lightning's messages and warnings."""
    for name in ("pytorch_lightning", "lightning", "lightning_fabric", "lightning.pytorch"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="pytorch_lightning|lightning")


class Neural:
    """A forecaster for walk_forward, backed by NBEATSx or NHITS.

    kind         "nbeatsx" or "nhits"
    wind         a wind forecast known before each auction (UTC index), or None
    refit_days   retrain when the latest training is this many days old
    input_days   days of history the network reads for each forecast
    window       at most this many of the latest days to train on
    min_days     no forecast (NaN) until there are this many days in a row to train on
    max_steps    training steps (batches) per training
    seed         for the random start
    settings     anything else for the model (e.g. mlp_units, learning_rate)
    """

    def __init__(
        self,
        kind="nbeatsx",
        wind=None,
        refit_days=7,
        input_days=7,
        window=364,
        min_days=21,
        max_steps=1000,
        seed=1,
        accelerator="cpu",
        **settings,
    ) -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.refit_days, self.input_days = kind, refit_days, input_days
        self.window, self.min_days, self.max_steps, self.seed = window, min_days, max_steps, seed
        self.accelerator, self.settings = accelerator, settings
        self.wind = day_matrix(wind) if wind is not None else None
        self.exogenous = ["weekday"] + (["wind"] if wind is not None else [])
        self.fitted = None  # the NeuralForecast object of the latest training
        self.fitted_for = None  # the delivery day it was trained for
        self.trainings = []  # (delivery day, first and last day trained on), to see the schedule

    def model(self):
        from neuralforecast.models import NHITS, NBEATSx

        quiet()
        common = dict(
            h=SLOTS,
            input_size=self.input_days * SLOTS,
            futr_exog_list=self.exogenous,
            scaler_type="robust",
            max_steps=self.max_steps,
            random_seed=self.seed,
            accelerator=self.accelerator,
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
        )
        return (NBEATSx if self.kind == "nbeatsx" else NHITS)(**{**common, **self.settings})

    def frame(self, prices: pd.DataFrame, days) -> pd.DataFrame:
        """NeuralForecast's table for the given days: unique_id, ds, y and the inputs."""
        y = as_series(prices, days)
        table = pd.DataFrame({"unique_id": "ROI", "ds": y.index, "y": y.to_numpy()})
        table["weekday"] = table["ds"].dt.day_of_week / 6.0
        if self.wind is not None:
            table["wind"] = as_series(self.wind, days).to_numpy()
        return table

    def complete(self, prices: pd.DataFrame, day) -> bool:
        ok = day in prices.index and prices.loc[day].notna().all()
        if self.wind is not None:
            ok = ok and day in self.wind.index and self.wind.loc[day].notna().all()
        return bool(ok)

    def __call__(self, history: pd.Series, targets: pd.DatetimeIndex) -> pd.Series:
        from neuralforecast import NeuralForecast

        day = delivery_day(targets[:1])[0]
        nothing = pd.Series(np.nan, index=targets)
        prices = day_matrix(history)

        # The days in a row, ending the day before, with every input known.
        run = []
        d = day - timedelta(days=1)
        while len(run) < self.window and self.complete(prices, d):
            run.insert(0, d)
            d -= timedelta(days=1)
        wind_known = self.wind is None or (
            day in self.wind.index and self.wind.loc[day].notna().all()
        )
        if len(run) < max(self.min_days, self.input_days + 1) or not wind_known:
            return nothing

        stale = self.fitted_for is None or (day - self.fitted_for).days >= self.refit_days
        if stale:
            self.fitted = NeuralForecast(models=[self.model()], freq="30min")
            self.fitted.fit(self.frame(prices, run))
            self.fitted_for = day
            self.trainings.append((day, run[0], run[-1]))

        future = self.frame(prices.reindex(prices.index.union([day])), [day]).drop(columns="y")
        recent = self.frame(prices, run[-self.input_days :])
        out = self.fitted.predict(df=recent, futr_df=future)
        by_slot = out.iloc[:, -1].to_numpy()
        return pd.Series(by_slot[slot_of(targets)], index=targets)
