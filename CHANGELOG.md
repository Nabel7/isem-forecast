# Changelog

## 0.1.0 (Unreleased)

### Added
- Live forecast: each model's 80% range is widened by a factor fitted on its last 28 saved days up to D-2 (`widen_ranges` in `live.py`), recorded in the .json as `range_widening`. Medians are unchanged.
- Price ranges: `ranges.py` scores each model's 80% range (coverage, width, pinball loss) and tests two repairs using only days before D-1: a widening factor and quantile regression averaging (QRA) of Chronos-2, TimesFM 2.5 and LEAR. `notebooks/08_price_ranges.ipynb`, with `scripts/save_timesfm_wind_test.py` saving the wind test's forecasts to `notebooks/saved/`. The `ranges` extra installs statsmodels.
- Live forecast: a SEMO wind forecast published more than 24 hours before the cut-off gives way to ENTSO-E's when ENTSO-E's covers the day (`STALE_SEMO`). Such a forecast can be replaced by ENTSO-E or recent SEMO wind before the cut-off, and `semo_stale_published_utc` in the .json names the SEMO version it was preferred to.
- Walk-forward evaluation of day-ahead price forecasts: each delivery day is forecast using only the prices from before it, and every method is scored on the same half-hours (MAE and RMSE, overall and by month).
- Three baselines: `yesterday`, `last_week` and `week_average`.
- `python -m isem_forecast` scores them all on the data collected by isem-data.
- A first look at Chronos-2 (Amazon's pre-trained forecaster), zero-shot on prices only: `notebooks/01_chronos2_first_look.ipynb`. The `foundation` and `notebooks` extras install what it needs.
- EirGrid's wind forecast as it stood before each auction: `wind_forecast_before_auction()`, built from every saved version of SEMO's per-farm forecasts (newest version published by 09:00 UTC the day before, never a later revision). Also `load_wind()` for measured wind and EirGrid's latest revision.
- `foundation.py`: Chronos-2 as a walk-forward forecaster, with optional covariates, keeping its 10%-90% range for every forecast.
- Chronos-2 with the wind forecast: `notebooks/02_chronos2_with_wind.ipynb`.
- `python -m isem_forecast.site --out DIR` writes the data for Open Power Lab's Price forecasts page.
- `gbm.py`: LightGBM as a walk-forward forecaster, refitted every day on features known before the auction (time of day, weekday, earlier prices, the wind forecast), with 10% and 90% models for an 80% range. Tests check no feature ever comes from the day being forecast, including on clock-change days.
- LightGBM against Chronos-2: `notebooks/03_lightgbm_vs_chronos2.ipynb`. The `gbm` extra installs LightGBM and scikit-learn.
- `python -m isem_forecast.site` now scores LightGBM too, with two checks on its set-up, and prints its progress.

### Fixed
- Loading Chronos-2 loads LightGBM's OpenMP library first when LightGBM is installed. On a Mac, PyTorch's copy loading first made LightGBM crash as soon as it used several cores.
