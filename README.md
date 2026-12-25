# isem-forecast

[![CI](https://github.com/Nabel7/isem-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Nabel7/isem-forecast/actions/workflows/ci.yml)

Forecasting Irish day-ahead electricity prices (I-SEM), one day at a time, using only what was known before the auction.

The data comes from [isem-data](https://github.com/Nabel7/isem-data): half-hourly SEMO day-ahead prices, EirGrid wind and demand, and company order results.

## Results so far

Every method forecasts tomorrow's 48 half-hourly prices and is scored **walk-forward**: for each delivery day it sees only the prices from before that day, as a trader would have before the auction (11:00 Irish time the day before). All methods are scored on the same half-hours.

ROI day-ahead price, delivery days 14 Nov 2025 to 4 Nov 2026 (17,086 half-hours). The average price over the period was about €147/MWh.

| Method | What it predicts | MAE (€/MWh) | RMSE (€/MWh) |
|---|---|---|---|
| `week_average` | the average of the same half-hour on each of the last 7 days | **36.0** | **52.4** |
| `yesterday` | the same half-hour yesterday | 39.9 | 58.6 |
| `last_week` | the same half-hour 7 days ago | 47.0 | 70.5 |

MAE is the average size of the miss; RMSE is similar but punishes big misses more. Lower is better.

**These are the baselines: the bar any real model has to beat.** Errors are smallest in calm months (August: €20 for `week_average`) and largest when prices move fast (October: €64).

### Against the standard benchmark (LEAR)

`lear.py` is LEAR, the model the field measures itself against (Lago, Marcjasz, De Schutter and Weron, *Applied Energy*, 2021). It's written from the paper, not copied from epftoolbox. On the site's back-tests (`python -m isem_forecast.site --end 2026-11-17`), with p-values from a Diebold-Mariano test (`evaluate.diebold_mariano`):

| Test | Chronos-2 | LEAR | LightGBM | 7-day average |
|---|---|---|---|---|
| A year, prices only (6 Dec 2025 to 17 Nov 2026) | **28.5** | 32.3 | 38.0 | 37.5 |
| With the wind forecast (9 Sep to 17 Nov 2026, 70 days) | **36.3** | 51.0 | 46.6 | 66.3 |

MAE in €/MWh.
- **Prices only:** Chronos-2 beats LEAR (p < 0.001), and LEAR beats LightGBM and the 7-day average (both p < 0.001).
- **With wind:** Chronos-2 beats LEAR (p < 0.001), but LightGBM against LEAR could be luck (p = 0.12).
- **Averaging** the three wind models (€39.5) does worse than Chronos-2 alone (p = 0.008).
- **Reading the p-values:** each test is one-sided, asking whether the method that scored better really is better, and there are several (8 on the site alone) with no correction for running so many. So read them as a guide: a p below 0.001 is solid, one near 0.05 is not. `evaluate.diebold_mariano` also gives a Newey-West p-value, which allows for runs of days that suit one method, and is the more careful of the two.
- **LEAR is short of history here:** 56 to 84 days with the wind forecast, where the paper uses up to four years.

### Other pre-trained models (TimesFM, Moirai)

`pretrained.py` runs Google's TimesFM (2.5 and 3.0) and Salesforce's Moirai (2.0 and 1.1) under the same rules as Chronos-2: the last 28 days of prices, the wind forecast as it stood before the auction, no training on Irish data. Notebook 07 has the details.

| Test | Chronos-2 | TimesFM 3.0 | TimesFM 2.5 | Moirai 2.0 | LEAR |
|---|---|---|---|---|---|
| A year, prices only (6 Dec 2025 to 17 Nov 2026) | **28.5** | 28.5* | 29.6 | 29.1 | 32.3 |
| With the wind forecast (9 Sep to 17 Nov 2026, 70 days) | **36.3** | 37.7* | 38.1 | (no wind input) | 51.0 |

MAE in €/MWh. *TimesFM 3.0 may have seen these days in training (see below).
- **Pre-training is what wins, not one model:** the three pre-trained models that read the wind forecast are level with each other (p = 0.10 and 0.16), and all far ahead of LEAR.
- **Averaging** Chronos-2 and TimesFM 2.5, both with wind, scores €35.6, but the gain over Chronos-2 alone could be luck (p = 0.25).
- **Licences:** TimesFM 2.5's weights are Apache-2.0, like Chronos-2's. TimesFM 3.0's and Moirai's are for non-commercial use only.
- **TimesFM 3.0 may have seen the test days.** It came out on 27 Nov 2026, after every day tested here, and we haven't found when its training data ends. If that data includes 2026's SEM prices, its scores are flattered, so its year-long tie with Chronos-2 is unproven. The other models came out before the tests began.

## Running it

Put this project next to `isem-data`, with its data downloaded (`python -m isem_data --start 2025-11-07`):

```
Developer/
├── isem-data/       # collects the data into isem-data/data/
└── isem-forecast/   # reads it from there
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m isem_forecast        # prints the results table and the error by month
```

Use `--data-dir` if the data is somewhere else.

## The morning forecast

```bash
pip install -e ".[foundation,gbm]"
python -m isem_forecast.live --out forecasts/     # tomorrow's prices, from the archive as it stands now
```

Everything above looks back. `live.py` makes the forecast for real: run each morning before the 09:00 UTC cut-off, it writes `<day>.csv` (every half-hour: Chronos-2 + wind, TimesFM 2.5 + wind and LightGBM + wind with their 80% ranges, and `yesterday` and `week_average` as the bar to beat) and `<day>.json` (when it was made, whether that was before the cut-off, and exactly which prices and wind forecast went in). Each model's 80% range is widened by one factor, fitted on its last 28 saved days up to D-2 and recorded in the `.json` (`range_widening`). It takes about 15 seconds. Needs `pip install -e ".[foundation,gbm,pretrained]"`.

TimesFM 2.5 (Apache-2.0) joined on 5 Dec 2026, after notebook 07's wind test put it level with Chronos-2 (€38.1/MWh against €36.3, p = 0.16); TimesFM 3.0 scored a little better there, but its weights are for non-commercial use only and it may have seen the test days in training. TimesFM runs in a Python process of its own, because on a Mac it can't share one with LightGBM, and if it fails the other methods are still saved without it (listed in the `.json` as without a forecast).

If SEMO's wind forecast for the day isn't in the archive, it uses ENTSO-E's instead (values first seen by then, scaled to SEMO's level), and if neither is there it saves the forecast without wind: the three wind models are left empty and listed in the `.json`, and `yesterday` and `week_average` are still saved. A day without wind is shown but never counts towards the score.

**Save early, replace later.** GitHub starts the overnight runs hours late, at times no one can predict, so the first run that can make a forecast saves one straight away, whatever wind input it has. A later run before the cut-off replaces it only if its wind input is better (none, then ENTSO-E's, then SEMO's); the `.json` lists what it replaced (`replaced`). Which forecast stands is decided by the input alone, never by the prices forecast, and nothing is replaced after the cut-off. `--check` says whether a run has anything to do. (The rule before this waited for SEMO until three hours before the cut-off; on 26 Nov 2026 no run came in those hours, and 27 Nov got no forecast.)

Two things are different live from the tests, both measured on the wind test's days (Sep to Nov 2026, about 70 days):

| | Chronos-2 + wind | LightGBM + wind |
|---|---|---|
| As tested | €36.70 | €46.87 |
| Yesterday's prices hourly, from ENTSO-E (SEMO only publishes them after the day) | €36.43 | €46.94 |
| | | |
| As tested (06:15 wind forecast on D-1) | €36.90 | €47.20 |
| The wind forecast from the evening before, 12 hours older (SEMO lists each version about a day late) | €36.93 | €47.57 |

Average miss, €/MWh. Neither costs anything that matters (Chronos-2 on prices alone, with no wind forecast, is €47.18), so the live forecasts can be read against the tests. The two pairs were run over slightly different days (72 and 71), so their "as tested" figures differ a little.

## How it works

```
isem_forecast/
├── data.py        # load prices from isem-data; work out each half-hour's delivery day
├── baselines.py   # the simple forecasts above
├── evaluate.py    # walk-forward testing and scoring
├── foundation.py  # Chronos-2 as a forecaster, with optional covariates (needs the foundation extra)
├── gbm.py         # LightGBM: features known before the auction, refitted every day (needs the gbm extra)
├── site.py        # runs the Chronos-2 and LightGBM tests and writes the data for Open Power Lab's forecast page
├── live.py        # the morning forecast: tomorrow's prices, before the auction
└── __main__.py    # the command line: python -m isem_forecast
```

- **A forecaster is a function** `(history, targets) -> forecast`: it gets the prices known before the auction and the half-hours to forecast, and returns one price per half-hour. New models plug into the same evaluation.
- **No peeking.** For delivery day D, the history stops at the end of day D-1, which was known before D's auction. A test checks that no forecaster ever sees the day it is forecasting.
- **Delivery days run 23:00 to 23:00 Irish time**, as I-SEM trading days do.
- **Inputs as they stood before the auction.** `wind_forecast_before_auction()` takes, for each delivery day, the newest version of EirGrid's wind forecast published by 09:00 UTC the day before, never a later revision.

## Notebooks

- [01 Chronos-2, a first look](notebooks/01_chronos2_first_look.ipynb): Amazon's pre-trained forecasting model, given only the price history and no training. In the same day-by-day test, delivery days 14 Nov 2025 to 14 Nov 2026, its average miss was €28.7/MWh with 28 days of history (€28.4 with 90 days), against €37.5 for `week_average`. It was ahead in every month. Its 80% range held the actual price about 73% of the time, so it's a little overconfident. Its worst days are sudden price falls on windy days, which prices alone can't foresee. Needs `pip install -e ".[foundation,notebooks]"`.
- [02 Chronos-2 with the wind forecast](notebooks/02_chronos2_with_wind.ipynb): the same model, also given EirGrid's wind forecast **as it stood before each auction**, built from every saved version of SEMO's per-farm forecasts. Delivery days 9 Sep to 14 Nov 2026 (67 days): average miss €36.5/MWh with wind, against €46.9 on prices alone and €66.3 for `week_average`. Using EirGrid's later, revised forecast would have scored €35.6: peeking flatters it only a little here. Giving it measured wind for the past instead of the forecast made it worse (€40.2).
- [03 LightGBM against Chronos-2](notebooks/03_lightgbm_vs_chronos2.ipynb): a model fitted on Irish data alone (gradient-boosted trees, refitted every day on every day before), with the same inputs, on the same half-hours. Delivery days 9 Sep to 17 Nov 2026 (70 days): Chronos-2 + wind €36.3/MWh, LightGBM + wind €46.6, Chronos-2 on prices alone €47.3, LightGBM on prices alone €65.6, `week_average` €66.3. Over a year on prices alone: Chronos-2 €28.5, `week_average` €37.5, LightGBM €38.0. LightGBM's settings were fixed before testing, not tuned; its 80% range held only 47% of prices. Needs `pip install -e ".[foundation,gbm,notebooks]"`.
- [04 LEAR, step by step](notebooks/04_lear_step_by_step.ipynb): the field's standard benchmark built one piece at a time, to see how it works: a day as 48 slots, the inputs (and why the 7-day lag hardly matters on the SEM), median/MAD and asinh scaling, why ordinary least squares overfits with 343 inputs and 56 days, the lasso path and the AIC choice of penalty, what each half-hour's model keeps (3 to 7 inputs, nearly all yesterday's prices and the day's wind), and a check that the steps by hand match `LEAR`. Then the day-by-day test (9 Sep to 17 Nov 2026: Chronos-2 + wind €36.3/MWh, LEAR + wind €51.0, LEAR on prices alone €57.8, `week_average` €66.3), the Diebold-Mariano test by hand, with a Newey-West version, where LEAR misses, and five small changes to try. Takes about 8 minutes. Needs `pip install -e ".[foundation,gbm,notebooks]"`.
- [05 The DNN, step by step](notebooks/05_dnn_step_by_step.ipynb): the field's second standard benchmark, a small neural network (`dnn.py`, PyTorch), built one piece at a time: neurons and bends, the network the settings search chose (1,500 tries on days up to 8 Sep 2026 only), training with early stopping on held-back weeks, a forecast worked out by hand with matrix sums, a small search run live, and why several networks are averaged. Delivery days 9 Sep to 17 Nov 2026: Chronos-2 + wind €36.3/MWh, LEAR + wind €51.0, DNN + wind €53.2 (level with LEAR: p = 0.13), DNN on prices alone €66.2, `week_average` €66.3. Averaging the models doesn't beat Chronos-2. The DNN can't follow November's jump in prices well, partly because the bend the search chose (tanh) flattens out above the levels it trained on. Takes about 15 minutes. Needs `pip install -e ".[foundation,gbm,dnn,notebooks]"`.
- [06 NBEATSx and NHITS, step by step](notebooks/06_nbeatsx_and_nhits.ipynb): two networks built for forecasting, from Nixtla's NeuralForecast (`neural.py`), on default settings, retrained weekly. How they read a 7-day window of half-hours, rescale every window on its own, and build the forecast from blocks; a forecast taken apart into its stacks (trend, daily shape, the rest; NHITS's coarse-to-fine). Delivery days 9 Sep to 17 Nov 2026: NBEATSx + wind €54.4/MWh, NHITS + wind €54.7, level with LEAR (€51.0) and the DNN (€53.2), all far behind Chronos-2 (€36.3). They are the best of the four on calm days and in November's jump, thanks to the per-window rescaling, and worse on ordinary days. Takes about 35 minutes. Needs `pip install -e ".[foundation,gbm,dnn,neural,notebooks]"`.
- [07 TimesFM and Moirai, step by step](notebooks/07_timesfm_and_moirai.ipynb): the other well-known pre-trained models next to Chronos-2 (`pretrained.py`): what zero-shot means, how they read a series in patches and rescale each window, the flip trick, their ranges, and the three ways they take the wind forecast. TimesFM 2.5's XReg is rebuilt by hand and matches the package exactly. Delivery days 9 Sep to 17 Nov 2026: Chronos-2 + wind €36.3/MWh, TimesFM 3.0 + wind €37.7, TimesFM 2.5 + wind €38.1 (all three level), Moirai 2.0 on prices only €47.0, Moirai 1.1 €51.4 (worse with wind, €55.6), LEAR + wind €51.0. Over a year on prices only, TimesFM 3.0 and Chronos-2 tie at €28.5. Takes about 10 minutes. Needs `pip install -e ".[pretrained,foundation,notebooks]"` and `zsh scripts/install_moirai.sh`.
- [08 Price ranges](notebooks/08_price_ranges.ipynb): how often the 80% range holds the price, and two repairs fitted on past days only (a widening factor; quantile regression averaging of Chronos-2, TimesFM 2.5 and LEAR). On the 41 days from 8 Oct to 17 Nov 2026 the models' own ranges held 70% to 72% (LightGBM 48%); widening got 78% to 79% but wider; QRA was the narrowest and best on pinball loss, held 72%, and its median missed €2.2/MWh less than Chronos-2's (p = 0.12; 0.04 with Newey-West). Needs `pip install -e ".[ranges,notebooks]"`.

## What's next

From the [data exploration](https://github.com/Nabel7/isem-data/blob/main/notebooks/01_prices_and_drivers.ipynb): net demand (demand minus wind) is the strongest single driver of price, and prices roughly doubled over the year at the same net demand, probably because of gas prices.

- [ ] A model using forecast wind and the calendar (hour, weekday)
- [ ] A demand forecast, to use forecast net demand
- [x] Forecasts as they stood at auction time, not later revisions (wind, notebook 02)
- [x] A model fitted on Irish data (LightGBM) on the same days, with the same wind forecast (notebook 03)
- [x] LEAR, the standard benchmark: a linear model with automatic selection of inputs (`lear.py`)
- [x] The DNN, the second standard benchmark: a small neural network with searched settings (`dnn.py`, notebook 05)
- [x] NBEATSx and NHITS, networks built for forecasting (`neural.py`, notebook 06)
- [x] Other pre-trained models: TimesFM 2.5 and 3.0, Moirai 2.0 and 1.1 (`pretrained.py`, notebook 07)
- [ ] Price ranges calibrated with quantile regression averaging (QRA): every model's 80% range holds only 70% to 76% of the time
- [x] The models averaged together (no better than Chronos-2 alone, so far)
- [ ] Gas prices, to follow level shifts like 2026's

## Development

```bash
pre-commit install   # ruff lint + format on every commit
pytest -q            # tests use made-up prices and never need the real data
```

## License

MIT
