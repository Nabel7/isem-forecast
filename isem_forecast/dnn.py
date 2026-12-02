"""DNN: the field's second standard benchmark, as a forecaster for walk_forward.

Lago, Marcjasz, De Schutter and Weron ("Forecasting day-ahead electricity prices: a review of
state-of-the-art algorithms, best practices and an open-access benchmark", Applied Energy 293,
2021) published two benchmarks in the epftoolbox package: LEAR (lear.py) and a deep neural
network (DNN). This is a fresh implementation of the DNN as epftoolbox sets it up, in PyTorch,
for SEM's half-hours; epftoolbox's code isn't copied (it is AGPL; this package is MIT).

What it is: a multilayer perceptron, a stack of layers where each neuron takes a weighted sum
of everything in the layer before and passes it through a bend (the activation function).
Unlike LEAR, which fits 48 separate straight-line formulas, one network forecasts all 48
half-hours of the day at once, and the bends let it learn effects that aren't straight lines
(wind lowering prices more when demand is low, say).

    inputs     the same candidates as LEAR (lear.features): prices 1, 2, 3 and 7 days back,
               the wind forecast for the day, the day before and the week before, the weekday;
               which groups are used is one of the settings
    2 hidden   50 to 500 neurons, then 25 to 400 (a second layer under 50 is dropped)
    layers
    output     48 numbers: the day's half-hours

How it is set up, as in epftoolbox:

- **The settings are searched for once**, on days before any day it is tested on: layer sizes,
  activation, dropout, batch normalisation, learning rate, L1 penalty, how inputs and prices are
  rescaled, and which input groups to use. The search tries hundreds of combinations with the
  tree-structured Parzen estimator (TPE, the method epftoolbox uses through hyperopt; here
  through optuna), each fitted once and scored on held-back weeks.
- **Every day it is trained again from scratch** with those settings, on the days before:
  Adam, mean absolute error as the loss, batches of 192 days, and early stopping: a quarter of
  the weeks are held back, and training stops once the miss on them hasn't improved for 20
  passes, keeping the best weights.
- Networks start from random weights, so the forecast is the average of a few networks
  started differently (`seeds`); epftoolbox's paper also averages several DNNs.

Needs PyTorch (the `foundation` extra has it) and optuna for the search (the `dnn` extra).
"""

import copy
import json
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .data import delivery_day
from .lear import SLOTS, Scaler, day_matrix, features, slot_of

PRICE_GROUPS = ("price_1d", "price_2d", "price_3d", "price_7d", "weekday")
WIND_GROUPS = ("wind_0d", "wind_1d", "wind_7d")
ACTIVATIONS = ("relu", "softplus", "tanh", "selu", "leaky_relu", "prelu", "sigmoid")
SCALINGS = ("std", "median", "asinh")
SETTINGS_FILE = Path(__file__).with_name("dnn_settings.json")

HELD_BACK = 0.25  # share of the weeks held back for early stopping
BATCH = 192  # days per step, as epftoolbox
PATIENCE = 20  # passes without improvement before stopping
MAX_EPOCHS = 1000


@dataclass
class Settings:
    """Everything the search chooses. The defaults are a reasonable start, not tuned."""

    hidden: tuple = (200, 100)  # neurons in each hidden layer
    activation: str = "relu"
    dropout: float = 0.1  # share of neurons switched off at random in each training step
    batch_norm: bool = False
    learning_rate: float = 1e-3
    l1: float = 0.0  # penalty on the size of the weights, as in the lasso (0: none)
    scale_x: str = "asinh"  # how inputs are rescaled: "std", "median" or "asinh"
    scale_y: str = "asinh"  # the same for the prices forecast
    inputs: tuple = field(default=PRICE_GROUPS)  # which input groups are used

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, values: dict) -> "Settings":
        values = dict(values)
        values["hidden"] = tuple(values["hidden"])
        values["inputs"] = tuple(values["inputs"])
        return cls(**values)

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "Settings":
        """The settings found by the last search (see search() and main())."""
        return cls.from_dict(json.loads(Path(path).read_text())["settings"])


class Scaling:
    """Rescale column by column, and back.

    std     mean 0, standard deviation 1
    median  median 0, median absolute deviation (x 1.4826) 1: as std, but spikes don't pull it
    asinh   median, then asinh, which squeezes the spikes (as LEAR; lear.Scaler)
    """

    def __init__(self, kind: str, values: np.ndarray) -> None:
        if kind not in SCALINGS:
            raise ValueError(f"unknown scaling {kind!r}")
        self.kind = kind
        if kind == "std":
            self.centre = values.mean(axis=0)
            spread = values.std(axis=0)
        else:
            robust = Scaler(values)
            self.centre, spread = robust.median, robust.mad
        self.spread = np.where(spread > 0, spread, 1.0)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        z = (values - self.centre) / self.spread
        return np.arcsinh(z) if self.kind == "asinh" else z

    def back(self, values: np.ndarray) -> np.ndarray:
        z = np.sinh(values) if self.kind == "asinh" else values
        return z * self.spread + self.centre


def in_groups(columns: pd.Index, groups) -> np.ndarray:
    """Which columns of lear.features belong to the given input groups."""
    return np.asarray(columns.str.rsplit("_", n=1).str[0].isin(list(groups)))


def held_back_weeks(n_days: int, share: float = HELD_BACK, seed: int = 0) -> np.ndarray:
    """Which of n_days training days are held back for early stopping: whole weeks, at random.

    Weeks are counted back from the latest day. Holding back whole weeks rather than single
    days keeps a held-back day's neighbours, which look much like it, out of training.
    """
    week = (n_days - 1 - np.arange(n_days)) // 7
    weeks = np.unique(week)
    n_back = max(1, round(share * len(weeks)))
    chosen = np.random.default_rng(seed).choice(weeks, size=n_back, replace=False)
    return np.isin(week, chosen)


def network(n_inputs: int, settings: Settings):
    """The multilayer perceptron: hidden layers, each a weighted sum, a bend, then optionally
    batch normalisation and dropout; and a last weighted sum giving the 48 half-hours."""
    from torch import nn

    bends = {
        "relu": nn.ReLU,
        "softplus": nn.Softplus,
        "tanh": nn.Tanh,
        "selu": nn.SELU,
        "leaky_relu": lambda: nn.LeakyReLU(0.001),
        "prelu": nn.PReLU,
        "sigmoid": nn.Sigmoid,
    }
    layers, width = [], n_inputs
    for neurons in settings.hidden:
        layers += [nn.Linear(width, neurons), bends[settings.activation]()]
        if settings.batch_norm:
            layers.append(nn.BatchNorm1d(neurons))
        if settings.dropout > 0:
            # SELU needs its own kind of dropout to keep its self-normalising property.
            kind = nn.AlphaDropout if settings.activation == "selu" else nn.Dropout
            layers.append(kind(settings.dropout))
        width = neurons
    layers.append(nn.Linear(width, SLOTS))
    return nn.Sequential(*layers)


def train(
    x: np.ndarray,
    y: np.ndarray,
    settings: Settings,
    seed: int = 0,
    patience: int = PATIENCE,
    record: list | None = None,
    keep_best: bool = True,
):
    """Train one network on rescaled inputs x and prices y (one row a day).

    Returns the network with its best weights, and the held-back miss (on the rescaled
    prices) those weights scored. If `record` is a list, each pass appends (miss on the
    training days, miss on the held-back weeks), to see how training went. keep_best=False
    keeps the weights from the last pass instead of the best one (only to see what early
    stopping is worth).
    """
    import torch

    torch.manual_seed(seed)
    back = held_back_weeks(len(x), seed=0)  # the same weeks for every seed and every setting
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    x_fit, y_fit = tensor(x[~back]), tensor(y[~back])
    x_back, y_back = tensor(x[back]), tensor(y[back])

    model = network(x.shape[1], settings)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    weights = [  # the weights of each layer, for the L1 penalty (not the biases)
        p for name, p in model.named_parameters() if name.endswith("weight") and p.dim() == 2
    ]
    order = torch.Generator().manual_seed(seed)

    best, best_state, waited = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(MAX_EPOCHS):
        model.train()
        for batch in torch.randperm(len(x_fit), generator=order).split(BATCH):
            if len(batch) < 2:  # batch normalisation needs at least two rows
                continue
            loss = (model(x_fit[batch]) - y_fit[batch]).abs().mean()
            if settings.l1 > 0:
                loss = loss + settings.l1 * sum(w.abs().sum() for w in weights)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            miss = (model(x_back) - y_back).abs().mean().item()
            if record is not None:
                record.append(((model(x_fit) - y_fit).abs().mean().item(), miss))
        if miss < best:
            best, best_state, waited = miss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    if keep_best:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


def predict(model, x: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float32)).numpy()


def training_data(prices: pd.DataFrame, wind, settings: Settings, day: date, window: int):
    """Rows for the latest `window` complete days before `day`, and the row for `day`.

    Returns (x_train, y_train, x_target, continuous, days); x_target is None if some input for
    `day` isn't known.
    """
    known = [d for d in prices.index if d < day]
    table = features(prices, wind, known + [day])
    table = table.loc[:, in_groups(table.columns, settings.inputs)]
    target = table.loc[[day]].to_numpy(dtype=float)
    y_all = prices.reindex(known)
    complete = table.loc[known].notna().all(axis=1) & y_all.notna().all(axis=1)
    days = [d for d in known if complete[d]][-window:]
    continuous = np.array([not c.startswith("weekday_") for c in table.columns])
    x_target = None if np.isnan(target).any() else target
    x_train = table.loc[days].to_numpy(dtype=float)
    y_train = y_all.loc[days].to_numpy(dtype=float)
    return x_train, y_train, x_target, continuous, days


def fit_and_forecast(x_train, y_train, x_target, continuous, settings: Settings, seeds: int):
    """Rescale, train `seeds` networks, and average their forecasts for x_target (€/MWh)."""
    x_train, x_target = x_train.copy(), x_target.copy()
    if continuous.any():
        scale_x = Scaling(settings.scale_x, x_train[:, continuous])
        x_train[:, continuous] = scale_x(x_train[:, continuous])
        x_target[:, continuous] = scale_x(x_target[:, continuous])
    scale_y = Scaling(settings.scale_y, y_train)
    y = scale_y(y_train)
    forecasts = []
    for seed in range(seeds):
        model, _ = train(x_train, y, settings, seed)
        forecasts.append(scale_y.back(predict(model, x_target))[0])
    return np.mean(forecasts, axis=0)


class DNN:
    """A forecaster for walk_forward: retrains the network before every day, then forecasts it.

    settings   from the search (Settings.load()) or made by hand
    wind       a wind forecast known before each auction (UTC index), or None; when given,
               the three wind groups are added to the settings' inputs, unless the
               settings already name some
    seeds      networks trained per day, started from different random weights; averaged
    window     at most this many of the latest complete days to train on
    min_days   no forecast (NaN) until there are this many complete days
    """

    def __init__(self, settings: Settings, wind=None, seeds=4, window=364, min_days=21) -> None:
        if wind is not None and not set(WIND_GROUPS) & set(settings.inputs):
            inputs = settings.inputs + WIND_GROUPS
            settings = Settings.from_dict({**settings.to_dict(), "inputs": inputs})
        self.settings = settings
        self.wind = day_matrix(wind) if wind is not None else None
        self.seeds, self.window, self.min_days = seeds, window, min_days

    def __call__(self, history: pd.Series, targets: pd.DatetimeIndex) -> pd.Series:
        day = delivery_day(targets[:1])[0]
        prices = day_matrix(history)
        x_train, y_train, x_target, continuous, days = training_data(
            prices, self.wind, self.settings, day, self.window
        )
        if x_target is None or len(days) < self.min_days:
            return pd.Series(np.nan, index=targets)
        settings, seeds = self.settings, self.seeds
        by_slot = fit_and_forecast(x_train, y_train, x_target, continuous, settings, seeds)
        return pd.Series(by_slot[slot_of(targets)], index=targets)


# ---- The search for settings -----------------------------------------------------------------


def held_back_miss(prices: pd.DataFrame, wind, settings: Settings, until: date, window=364):
    """What the search scores: train once on the complete days up to `until`, and return the
    mean absolute miss (€/MWh) on the held-back weeks."""
    x, y_raw, _, continuous, _ = training_data(
        prices, wind, settings, until + timedelta(days=1), window
    )
    if continuous.any():
        scale_x = Scaling(settings.scale_x, x[:, continuous])
        x = x.copy()
        x[:, continuous] = scale_x(x[:, continuous])
    scale_y = Scaling(settings.scale_y, y_raw)
    model, _ = train(x, scale_y(y_raw), settings, seed=0)
    back = held_back_weeks(len(x), seed=0)
    forecast = scale_y.back(predict(model, x[back]))
    return float(np.abs(forecast - y_raw[back]).mean())


def suggest(trial, groups=PRICE_GROUPS) -> Settings:
    """One combination of settings, drawn by optuna from epftoolbox's ranges."""
    first = trial.suggest_int("neurons1", 50, 500)
    second = trial.suggest_int("neurons2", 25, 400)
    inputs = tuple(g for g in groups if trial.suggest_categorical(f"use_{g}", [True, False]))
    use_l1 = trial.suggest_categorical("use_l1", [True, False])
    return Settings(
        hidden=(first, second) if second >= 50 else (first,),
        activation=trial.suggest_categorical("activation", list(ACTIVATIONS)),
        dropout=trial.suggest_float("dropout", 0.0, 0.9),
        batch_norm=trial.suggest_categorical("batch_norm", [True, False]),
        learning_rate=trial.suggest_float("learning_rate", 5e-4, 0.1, log=True),
        l1=trial.suggest_float("l1", 1e-5, 1.0, log=True) if use_l1 else 0.0,
        scale_x=trial.suggest_categorical("scale_x", list(SCALINGS)),
        scale_y=trial.suggest_categorical("scale_y", list(SCALINGS)),
        inputs=inputs,
    )


def search(prices: pd.Series, until: date, trials: int = 300, seed: int = 0):
    """Search for settings on prices up to `until` (prices only). Returns the optuna study."""
    import optuna

    matrix = day_matrix(prices[np.asarray(delivery_day(prices.index)) <= until])

    def objective(trial):
        settings = suggest(trial)
        if not settings.inputs:
            return float("inf")
        trial.set_user_attr("settings", settings.to_dict())
        return held_back_miss(matrix, None, settings, until)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def main() -> None:
    """Run the search and save the best settings: python -m isem_forecast.dnn --until 2026-09-08"""
    import argparse
    import time

    from .data import DATA_DIR, load_prices

    parser = argparse.ArgumentParser(description="Search for the DNN's settings.")
    parser.add_argument("--until", type=date.fromisoformat, required=True, help="last day used")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=SETTINGS_FILE)
    args = parser.parse_args()

    began = time.time()
    study = search(load_prices(args.data_dir.expanduser()), args.until, args.trials)
    best = study.best_trial
    record = {
        "settings": best.user_attrs["settings"],
        "held_back_mae": round(best.value, 2),
        "searched_until": args.until.isoformat(),
        "trials": args.trials,
        "minutes": round((time.time() - began) / 60, 1),
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
