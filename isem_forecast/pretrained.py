"""More pre-trained forecasting models, next to Chronos-2: TimesFM (Google) and Moirai (Salesforce).

Like Chronos-2, each was trained on a large collection of time series of every kind and
forecasts a series it has never seen without being trained on it ("zero-shot"). Each is
wrapped here in an adapter with the same `predict_df` as Chronos-2's pipeline, so the same
forecaster (foundation.Chronos2, also available here as `Pretrained`) runs every one of them
under the same rules: the last `context_days` of prices, the wind forecast known before
the auction as a covariate if given, and the 10%, 50% and 90% quantiles back.

The models, and their licences (the code is Apache-2.0 for all of them; the licences below
are for the trained weights):

- **TimesFM 2.5** (google/timesfm-2.5-200m-pytorch; Das, Kong, Sen and Zhou, ICML 2024):
  a decoder-only transformer that reads the series in patches of 32 steps. It takes
  covariates only through "XReg": a linear regression of the price on the covariates over
  the context, with TimesFM forecasting what the regression leaves over. Apache-2.0.
- **TimesFM 3.0** (google/timesfm-3.0-pytorch, released 27 Nov 2026): reads several series
  at once ("variate attention"), so it takes covariates directly, as Chronos-2 does.
  **TimesFM Non-Commercial License v1.0.** It came out after every test day here, and we
  haven't found when its training data ends, so it may have seen the test period: its
  scores are unproven until that's known.
- **Moirai 2.0** (Salesforce/moirai-2.0-R-small; Liu et al., 2025): a small decoder-only
  model. It forecasts one series on its own: this version doesn't take covariates yet.
  **CC-BY-NC-4.0.**
- **Moirai 1.1** (Salesforce/moirai-1.1-R-base; Woo et al., ICML 2024): reads any number of
  series at once ("any-variate attention"), so it takes the wind forecast. It forecasts by
  drawing samples; the quantiles are those of 100 samples. **CC-BY-NC-4.0.**

The non-commercial weights are fine for these back-tests; using them on the site would need
a look at their licences first.

Needs the `pretrained` extra (TimesFM, and JAX for TimesFM 2.5's XReg), plus Moirai's
package installed without its pinned old versions of PyTorch and NumPy:

    pip install -e ".[pretrained]"
    zsh scripts/install_moirai.sh
"""

import warnings

import numpy as np
import pandas as pd

from .foundation import Chronos2

Pretrained = Chronos2  # the forecaster: it drives any model with Chronos-2's predict_df

# On a Mac, loading any of these models after LightGBM crashes Python (each brings its own
# copy of OpenMP, the library that spreads work over cores). foundation.load_model() imports
# LightGBM first on purpose, for notebooks that use both it and Chronos-2; with these models,
# load Chronos-2 with load_chronos2() instead, and don't use LightGBM in the same session.


def load_chronos2(device: str = "cpu"):
    """Chronos-2, loaded without LightGBM, so it can sit next to TimesFM and Moirai."""
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)


QUANTILES = [0.1, 0.5, 0.9]
NINE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # what TimesFM and Moirai return


def _split(df: pd.DataFrame, future_df: pd.DataFrame | None):
    """The price context and, for each covariate, its values over the context then the day."""
    target = df["target"].to_numpy(dtype=float)
    names = [c for c in df.columns if c not in ("item_id", "timestamp", "target")]
    covariates = {}
    for name in names:
        if future_df is None or name not in future_df:
            raise ValueError(f"covariate {name!r} has no values for the day forecast")
        covariates[name] = np.concatenate(
            [df[name].to_numpy(dtype=float), future_df[name].to_numpy(dtype=float)]
        )
    return target, covariates


def _table(low, median, high) -> pd.DataFrame:
    return pd.DataFrame({"0.1": low, "0.5": median, "0.9": high})


def _quiet():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)


class TimesFM25:
    """TimesFM 2.5 (Apache-2.0), with covariates through XReg."""

    name = "google/timesfm-2.5-200m-pytorch"

    def __init__(self, max_context: int = 2048):
        _quiet()
        import timesfm

        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.name)
        self.model.compile(
            timesfm.ForecastConfig(
                max_context=max_context,
                max_horizon=128,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,  # only if every price in the context is >= 0
                fix_quantile_crossing=True,
                return_backcast=True,  # XReg needs it; the forecast is the last steps
            )
        )

    def predict_df(self, df, future_df=None, prediction_length=48, quantile_levels=None):
        target, covariates = _split(df, future_df)
        h = prediction_length
        if covariates:
            _, q = self.model.forecast_with_covariates(
                inputs=[target],
                dynamic_numerical_covariates={k: [v] for k, v in covariates.items()},
                xreg_mode="xreg + timesfm",
            )
        else:
            _, q = self.model.forecast(horizon=h, inputs=[target])
        q = np.asarray(q)[0, -h:]  # columns: the mean, then the 10% to 90% quantiles
        return _table(q[:, 1], q[:, 5], q[:, 9])


class TimesFM3:
    """TimesFM 3.0 (non-commercial weights), with covariates read directly."""

    def __init__(self, device: str = "cpu"):
        _quiet()
        from timesfm import TimesFM3Forecaster

        self.model = TimesFM3Forecaster.from_pretrained(device=device)

    def predict_df(self, df, future_df=None, prediction_length=48, quantile_levels=None):
        target, covariates = _split(df, future_df)
        both = np.vstack(list(covariates.values())) if covariates else None
        out = self.model.predict(
            target,
            prediction_length,
            past_future_covariates=both,
            return_quantiles=True,
            use_symmetric_averaging=True,  # as in Google's own benchmark runs
        )
        q = np.asarray(out.quantiles)  # (steps, 9): the 10% to 90% quantiles
        return _table(q[:, 0], q[:, 4], q[:, 8])


class Moirai2:
    """Moirai 2.0 small (non-commercial weights). Prices only: no covariates in this version."""

    name = "Salesforce/moirai-2.0-R-small"

    def __init__(self, context_length: int = 28 * 48):
        _quiet()
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

        self.module = Moirai2Module.from_pretrained(self.name)
        self.context_length = context_length
        self.make = Moirai2Forecast

    def predict_df(self, df, future_df=None, prediction_length=48, quantile_levels=None):
        target, covariates = _split(df, future_df)
        if covariates:
            raise ValueError("Moirai 2.0 forecasts prices on their own: it takes no covariates")
        model = self.make(
            module=self.module,
            prediction_length=prediction_length,
            context_length=self.context_length,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
        q = np.asarray(model.predict(past_target=[target[:, None]]))[0]  # (9, steps)
        return _table(q[0], q[4], q[8])


class Moirai11:
    """Moirai 1.1 (non-commercial weights), with covariates. Quantiles from 100 samples."""

    def __init__(self, size: str = "base", context_length: int = 28 * 48, seed: int = 0):
        _quiet()
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

        self.module = MoiraiModule.from_pretrained(f"Salesforce/moirai-1.1-R-{size}")
        self.context_length, self.seed = context_length, seed
        self.make = MoiraiForecast

    def predict_df(self, df, future_df=None, prediction_length=48, quantile_levels=None):
        import torch
        from gluonts.dataset.common import ListDataset

        target, covariates = _split(df, future_df)
        model = self.make(
            module=self.module,
            prediction_length=prediction_length,
            context_length=self.context_length,
            patch_size=32,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=len(covariates),
            past_feat_dynamic_real_dim=0,
        )
        entry = {
            "start": pd.Period(pd.Timestamp(df["timestamp"].iloc[0]), freq="30min"),
            "target": target,
        }
        if covariates:
            entry["feat_dynamic_real"] = np.vstack(list(covariates.values()))
        torch.manual_seed(self.seed)  # the samples are random: the same seed, the same answer
        predictor = model.create_predictor(batch_size=1)
        forecast = next(iter(predictor.predict(ListDataset([entry], freq="30min"))))
        return _table(*(forecast.quantile(level) for level in QUANTILES))


MODELS = {"timesfm25": TimesFM25, "timesfm3": TimesFM3, "moirai2": Moirai2, "moirai11": Moirai11}
