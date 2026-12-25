"""The morning forecast: a delivery day's prices, made before its auction.

python -m isem_forecast.live --out ~/Developer/isem-live-forecasts/forecasts
python -m isem_forecast.live --day 2026-11-22 --out ...      # a particular day

Everything else in this package looks back: walk-forward tests over days already past,
with rules about what each forecast may see. This makes the forecast for real, each
morning, so it can be saved and time-stamped before the auction and scored afterwards.

What it uses, as it stands on the morning of D-1 (the day before delivery day D):

- Prices: SEMO's half-hours up to D-2. D-1's own prices were set by yesterday's auction,
  but SEMO only publishes them at about 01:00 after D-1; ENTSO-E has them, hourly, so each
  hour goes in as two equal half-hours. (In the wind test that costs Chronos-2 and LightGBM
  almost nothing: see the README.) If SEMO already has D-1, as when forecasting a past
  day, SEMO's are used.
  If ENTSO-E hasn't got D-1 either (it published no SEM prices after 16 Dec 2026, and
  18 and 19 Dec got no forecast), it is made at once from prices up to D-2: each method
  first forecasts D-1, takes that as D-1's prices, then forecasts D (`two_steps`). It
  counts like any other day, since it was made before the auction with less to go on,
  and `newest_price_day` in the .json says D-2. A later run before the cut-off that has
  D-1's prices replaces it (see "Save early, replace later" below).
- Wind: EirGrid's forecast for D in the newest version that is in the archive and was
  published by 09:00 UTC on D-1 (data.auction_cutoff, as in the tests). SEMO's report site
  only lists each version about a day late, so live this is usually the version from the
  evening of D-2, where the tests mostly had the one from 06:15 on D-1. Twelve hours older
  costs almost nothing (see the README). The version used is recorded with the forecast.
  If no version covers all of D, it's made at once with the backup, ENTSO-E's wind
  forecast (backup_wind.py: values first seen by then, scaled to SEMO's level), and
  counts like any other day; `wind_source` in the .json says which was used. With
  neither, it's made without wind: the two wind models give no forecast (left empty, and
  listed in the .json), and yesterday and week_average are still saved. Such a day is
  shown but never counts towards the score. (SEMO listed no new version for two days or
  more on 20-23 Nov and again from 23 Nov 2026.)
  A SEMO version more than STALE_SEMO (24 hours) older than the cut-off is used only if
  ENTSO-E's isn't there: from 4 Dec 2026 SEMO listed its versions about a day later than
  usual, and over 19 Nov to 7 Dec ENTSO-E's forecast missed the actual wind by 476 MW on
  average, against 552 MW for SEMO's from 27 hours before the cut-off and 584 MW from 39
  hours (342 MW for one from 3 hours before).

It writes two files to --out, named after the day:

    2026-11-22.csv    timestamp_utc, method, low, median, high (one row per half-hour
                      and method; low and high are the 10% and 90% of the range, for the
                      three models that give one)
    2026-11-22.json   when it was made and saved, the cut-off, whether it was saved in time, which
                      wind forecast and prices went in, and the versions of the models

The ranges are widened. Live, the models' own 80% ranges held the price only 58% of the
time (Chronos-2, 25 Nov to 23 Dec 2026), so each is stretched around its median by one
factor: the one that would have made it hold 80% over the last WIDEN_DAYS saved days up to
D-2 (`widen_ranges`, from ranges.py and notebook 08). The medians don't change. LightGBM's is
widened too, though notebook 08 found it very wide once repaired: a wide range that is
honest beats one labelled 80% that holds half the time. The
factors are in the .json (`range_widening`), so the model's own range can be worked back.

The models: Chronos-2 and TimesFM 2.5 (pre-trained, both given the wind forecast) and
LightGBM (fitted on Irish data), with `yesterday` and `week_average` as the bar to beat.
TimesFM 2.5 was added on 5 Dec 2026, after the wind test (notebook 07): €38.1/MWh there,
level with Chronos-2's €36.3. It runs in a Python process of its own (see
`timesfm25_apart`), and if it fails, the others are still saved without it.

Save early, replace later. GitHub starts the overnight runs hours late, at times no one
can predict, so the first run that can make a forecast saves one, even with the backup
wind or none, or prices only to D-2. A later run before the cut-off replaces it only if
its inputs are better: one of them better and neither worse (WIND_INPUTS: none, then
ENTSO-E's, then SEMO's; PRICE_INPUTS: to D-2, then to D-1). The .json lists what it
replaced (`replaced`). Which forecast stands is decided by the inputs alone, never by the
prices forecast, and nothing is replaced after the cut-off: the record is only worth
something if nothing in it can be redone after the fact. (On 26 Nov 2026 the runs came
at 02:23, 03:43, 05:21 and 09:47 UTC, none in the hours when the old rule allowed the
backup, and 27 Nov got no forecast.)
"""

import argparse
import json
import math
import multiprocessing
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from .backup_wind import entsoe_backup
from .baselines import BASELINES
from .data import (
    DATA_DIR,
    THIS_PROJECT,
    auction_cutoff,
    load_prices,
    wind_forecast_before_auction,
)
from .ranges import widen, widening_factor

LOCAL_TIME = "Europe/Dublin"
CONTEXT_DAYS = 28  # as in the tests (site.py)

# The methods, in the order they're written. The two baselines are the bar to beat.
METHODS = ["chronos2_wind", "timesfm25_wind", "lightgbm_wind", "yesterday", "week_average"]
COLUMNS = ["timestamp_utc", "method", "low", "median", "high"]


WIND_METHODS = ["chronos2_wind", "timesfm25_wind", "lightgbm_wind"]

# The wind inputs, worst first. A saved forecast is replaced before the cut-off only by one
# with a better input (see the top of this file).
# From worst to best. "SEMO (stale)" is SEMO's from more than STALE_SEMO before the cut-off.
WIND_INPUTS = ["none", "SEMO (stale)", "ENTSO-E", "SEMO"]
STALE_SEMO = pd.Timedelta(hours=24)
# The newest prices a forecast had, worse first: to D-2 means D-1 was forecast first.
PRICE_INPUTS = ["D-2", "D-1"]


WIDEN_DAYS = 28  # the window tested in notebook 08
WIDEN_MIN_DAYS = 7  # with fewer saved days than this, a method's range is left as it is


class NotReady(RuntimeError):
    """Something the forecast needs isn't in the archive yet."""


def half_hours_of(day: date) -> pd.DatetimeIndex:
    """Delivery day `day`'s half-hours in UTC: 23:00 Irish time the evening before to
    23:00 on the day (46, 48 or 50 of them)."""
    start = pd.Timestamp(day).tz_localize(LOCAL_TIME) - pd.Timedelta(hours=1)
    # Midnight the next day minus an hour, not midnight plus 23 hours: on the day the
    # clocks go back those differ, and the day has 25 hours.
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(LOCAL_TIME) - pd.Timedelta(hours=1)
    return pd.date_range(start, end, freq="30min", inclusive="left").tz_convert("UTC")


def load_entsoe_hours(data_dir: Path = DATA_DIR) -> pd.Series:
    """ENTSO-E's hourly day-ahead prices (isem-data's entsoe_prices), indexed by UTC hour."""
    path = data_dir / "entsoe_prices.parquet"
    if not path.exists():
        return pd.Series(dtype=float)
    table = pd.read_parquet(path)
    table = table[table["series"] == "dam_price_eur_mwh"]
    return table.set_index("timestamp_utc")["value"].sort_index()


def history_before(day: date, data_dir: Path = DATA_DIR) -> tuple[pd.Series, dict]:
    """Every half-hourly price known on the morning before `day`'s auction, and where the
    newest day came from. If neither SEMO nor ENTSO-E has D-1 yet, that is D-2."""
    prices = load_prices(data_dir)
    yesterday, before = (
        half_hours_of(day - timedelta(days=1)),
        half_hours_of(day - timedelta(days=2)),
    )
    if not before.isin(prices.index).all():
        raise NotReady(f"SEMO's prices for {day - timedelta(days=2)} aren't in the archive yet")
    if yesterday.isin(prices.index).all():
        source = "SEMO (half-hourly)"
    else:
        hours = load_entsoe_hours(data_dir).reindex(yesterday.floor("h"))
        if hours.isna().any():
            history = prices[prices.index < yesterday[0]].rename("price")
            return history, {
                "newest_price_day": str(day - timedelta(days=2)),
                "newest_price_source": (
                    f"SEMO (half-hourly); ENTSO-E had no prices for {day - timedelta(days=1)}, "
                    "so each method forecast that day first"
                ),
            }
        prices = pd.concat(
            [prices[prices.index < yesterday[0]], pd.Series(hours.values, yesterday)]
        )
        source = "ENTSO-E (hourly, each hour as two equal half-hours)"
    history = prices[prices.index < half_hours_of(day)[0]].rename("price")
    return history, {
        "newest_price_day": str(day - timedelta(days=1)),
        "newest_price_source": source,
    }


def two_steps(step, history: pd.Series, gap: pd.DatetimeIndex, targets: pd.DatetimeIndex):
    """`step(history, targets)`, a method's range (low, median, high) for `targets` or
    None. If `gap` (D-1's half-hours, missing from `history`) isn't empty, the method first
    forecasts the gap, takes its median as the gap's prices, then forecasts `targets`. A
    method that can't forecast the gap gives None."""
    if len(gap):
        first = step(history, gap)
        if first is None or first["median"].isna().any():
            return None
        history = pd.concat([history, first["median"].rename(history.name)])
    return step(history, targets)


def _timesfm25_here(history: pd.Series, targets: pd.DatetimeIndex, wind: pd.Series):
    """TimesFM 2.5's forecast with wind, as in the wind test: its 10%, 50% and 90%
    (low, median, high) for each half-hour of `targets`, or None if it declined."""
    from .pretrained import Pretrained, TimesFM25

    forecaster = Pretrained(TimesFM25(), CONTEXT_DAYS, {"wind": wind})
    forecaster(history, targets)
    return forecaster.ranges().reindex(targets) if forecaster.forecasts else None


def timesfm25_apart(history: pd.Series, targets: pd.DatetimeIndex, wind: pd.Series):
    """_timesfm25_here, in a fresh Python process of its own.

    On a Mac, TimesFM and LightGBM can't share a process: each brings its own copy of
    OpenMP, the library that spreads work over cores, and whichever loads second hangs or
    crashes Python (tried both ways, 5 Dec 2026). A fresh process ("spawn") loads only
    TimesFM's. It costs a few seconds."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(_timesfm25_here, (history, targets, wind))


def make(
    day: date, data_dir: Path = DATA_DIR, model=None, now=None, make_gbm=None, timesfm=None
) -> tuple[pd.DataFrame, dict]:
    """The forecast for `day`: a table (COLUMNS) and what went into it.

    `model` is Chronos-2 (loaded if not given), `make_gbm` builds LightGBM's models
    (LightGBM's own if not given) and `timesfm` makes TimesFM 2.5's forecast
    (`timesfm25_apart` if not given); tests pass stand-ins for all three."""
    now = now or pd.Timestamp.now(tz="UTC")
    cutoff = auction_cutoff(day)
    targets = half_hours_of(day)
    history, prices_used = history_before(day, data_dir)

    honest = wind_forecast_before_auction(data_dir)
    wind_for_day = honest.reindex(targets)
    have_wind = not wind_for_day["forecast_mw"].isna().any()
    known = honest["forecast_mw"]
    wind_used = {
        "wind_source": "SEMO" if have_wind else None,
        "wind_forecast_published_utc": (
            f"{wind_for_day['published_utc'].iloc[0]:%Y-%m-%dT%H:%MZ}" if have_wind else None
        ),
    }
    stale = have_wind and cutoff - wind_for_day["published_utc"].iloc[0] > STALE_SEMO
    if not have_wind or stale:
        backup = entsoe_backup(targets, known, min(now, cutoff), data_dir)
        if backup is not None:
            values, backup_used = backup
            if stale:  # say which SEMO version it was preferred to
                backup_used["semo_stale_published_utc"] = wind_used["wind_forecast_published_utc"]
            wind_used = backup_used
            known = values.combine_first(known.drop(targets, errors="ignore")).sort_index()
            have_wind = True

    # Without D-1's prices, D-1 is forecast first, and the wind models need its wind too.
    gap = pd.DatetimeIndex([])
    if prices_used["newest_price_day"] == str(day - timedelta(days=2)):
        gap = half_hours_of(day - timedelta(days=1))
        if have_wind and known.reindex(gap).isna().any():
            backup = entsoe_backup(gap, known, min(now, cutoff), data_dir)
            if backup is not None:
                known = known.combine_first(backup[0]).sort_index()

    empty = pd.DataFrame(
        {"low": float("nan"), "median": float("nan"), "high": float("nan")}, index=targets
    )
    parts = []
    if have_wind:
        # Imported here so the package's other commands work without these extras installed.
        from .foundation import Chronos2, load_model
        from .gbm import LightGBM

        # TimesFM first, in a process of its own, before this one loads PyTorch and LightGBM.
        def timesfm_step(past, these):
            return (timesfm or timesfm25_apart)(past, these, known)

        try:
            timesfm_band = two_steps(timesfm_step, history, gap, targets)
        except Exception as problem:  # an extra: the rest still stand without it
            print(f"TimesFM 2.5 gave no forecast ({type(problem).__name__}: {problem})")
            timesfm_band = None
        chronos = Chronos2(model or load_model(), CONTEXT_DAYS, {"wind": known})
        gbm = LightGBM(known, make_model=make_gbm)
        for name, forecaster in [("chronos2_wind", chronos), ("lightgbm_wind", gbm)]:

            def step(past, these, forecaster=forecaster):
                forecaster(past, these)
                return forecaster.ranges().reindex(these) if forecaster.forecasts else None

            band = two_steps(step, history, gap, targets)
            if band is None:  # the model declined (a gap in its inputs): say so, don't guess
                band = empty
            parts.append(band.reindex(targets).assign(method=name))
        band = empty if timesfm_band is None else timesfm_band.reindex(targets)
        parts.insert(1, band.assign(method="timesfm25_wind"))
    else:  # no wind forecast by now: the wind models give none, the rest still count
        parts += [empty.assign(method=name) for name in WIND_METHODS]
    for name in ["yesterday", "week_average"]:

        def baseline(past, these, name=name):
            median = BASELINES[name](past, these)
            return pd.DataFrame(
                {"low": float("nan"), "median": median, "high": float("nan")}, index=these
            )

        band = two_steps(baseline, history, gap, targets)
        parts.append((empty if band is None else band).assign(method=name))
    table = pd.concat(parts).rename_axis("timestamp_utc").reset_index()[COLUMNS]

    meta = {
        "day": str(day),
        "made_at_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}",
        "cutoff_utc": f"{cutoff:%Y-%m-%dT%H:%MZ}",
        "in_time": bool(now <= cutoff),
        **wind_used,
        **prices_used,
        "methods_without_forecast": sorted(
            m for m in METHODS if table.loc[table["method"] == m, "median"].isna().any()
        ),
        "context_days": CONTEXT_DAYS,
        "versions": versions(),
    }
    return table, meta


def past_ranges(day: date, out: Path, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Every range saved in `out` for the days up to D-2, as the model gave it (any widening
    undone), with the actual price. Only forecasts saved in time, and only days SEMO has
    every price for."""
    prices = load_prices(data_dir)
    parts = []
    for info in sorted(out.glob("*.json")):
        meta = json.loads(info.read_text())
        past = date.fromisoformat(meta["day"])
        if past > day - timedelta(days=2) or not meta["in_time"]:
            continue
        table = pd.read_csv(info.with_suffix(".csv"), parse_dates=["timestamp_utc"])
        table["actual"] = table["timestamp_utc"].map(prices)
        if table["actual"].isna().any():
            continue
        used = {m: w["factor"] for m, w in meta.get("range_widening", {}).items()}
        factor = table["method"].map(used).astype(float).fillna(1.0)
        for side in ["low", "high"]:
            table[side] = table["median"] + (table[side] - table["median"]) / factor
        parts.append(table.assign(day=past))
    if not parts:
        return pd.DataFrame(columns=[*COLUMNS, "actual", "day"])
    return pd.concat(parts, ignore_index=True).dropna(subset=["low", "median", "high"])


def widen_ranges(
    table: pd.DataFrame, day: date, out: Path, data_dir: Path = DATA_DIR
) -> tuple[pd.DataFrame, dict]:
    """`table` with each model's range widened by a factor fitted on its last WIDEN_DAYS
    saved days up to D-2, and the factors used. Never narrows a range, and leaves alone a
    method with fewer than WIDEN_MIN_DAYS days behind it. The medians are untouched."""
    record = past_ranges(day, out, data_dir)
    table, used = table.copy(), {}
    for method in WIND_METHODS:
        past = record[record["method"] == method]
        days = sorted(past["day"].unique())[-WIDEN_DAYS:]
        rows = table["method"] == method
        if len(days) < WIDEN_MIN_DAYS or table.loc[rows, "median"].isna().any():
            continue
        past = past[past["day"].isin(days)]
        factor = widening_factor(past["actual"], past["median"], past["low"], past["high"])
        if not math.isfinite(factor):  # ranges of no width: no factor can stretch them
            continue
        factor = round(max(factor, 1.0), 4)
        today = table[rows]
        wider = widen(today["median"], today["low"], today["high"], factor)
        table.loc[rows, ["low", "high"]] = wider[["low", "high"]]
        used[method] = {"factor": factor, "days": len(days), "to": str(days[-1])}
    return table, used


def versions() -> dict:
    """The model packages' versions and this code's commit, so any forecast can be redone."""
    found = {"model": "amazon/chronos-2", "timesfm_model": "google/timesfm-2.5-200m-pytorch"}
    for package in ["chronos-forecasting", "timesfm", "jax", "lightgbm", "torch"]:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=THIS_PROJECT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        found["isem_forecast_commit"] = commit
    except (OSError, subprocess.CalledProcessError):
        pass
    return found


def wind_input(meta: dict) -> str:
    """Which of WIND_INPUTS a forecast was made with, from its .json. (Forecasts saved
    before `wind_source` was recorded all had SEMO's.)"""
    if meta.get("wind_forecast_published_utc") is None:
        return "none"
    if meta.get("wind_source") not in (None, "SEMO"):
        return "ENTSO-E"
    if "cutoff_utc" not in meta:
        return "SEMO"
    age = pd.Timestamp(meta["cutoff_utc"]) - pd.Timestamp(meta["wind_forecast_published_utc"])
    return "SEMO (stale)" if age > STALE_SEMO else "SEMO"


def price_input(meta: dict) -> str:
    """Which of PRICE_INPUTS a forecast was made with, from its .json: "D-1" if it had the
    prices of the day before delivery, "D-2" if it had to forecast them first."""
    yesterday = date.fromisoformat(meta["day"]) - timedelta(days=1)
    return "D-1" if meta.get("newest_price_day", str(yesterday)) == str(yesterday) else "D-2"


def describe(meta: dict) -> str:
    """A forecast's inputs in words, for the log."""
    return f"{wind_input(meta)} wind, prices to {price_input(meta)}"


def saved_meta(day: date, out: Path) -> dict | None:
    """The .json of the forecast already saved for `day` in `out`, if there is one."""
    info = out / f"{day}.json"
    return json.loads(info.read_text()) if info.exists() else None


def can_improve(saved: dict, now) -> bool:
    """Could a forecast made `now` still replace `saved`? Only before the cut-off, and
    only if `saved` lacks a recent SEMO wind forecast or D-1's prices."""
    best = wind_input(saved) == WIND_INPUTS[-1] and price_input(saved) == PRICE_INPUTS[-1]
    return now < pd.Timestamp(saved["cutoff_utc"]) and not best


def inputs(meta: dict) -> tuple[int, int]:
    """How good a forecast's wind and price inputs are (higher is better)."""
    return WIND_INPUTS.index(wind_input(meta)), PRICE_INPUTS.index(price_input(meta))


def better(meta: dict, saved: dict, now=None) -> bool:
    """Are `meta`'s inputs better than `saved`'s (one better, neither worse), and is it
    still before the cut-off at `now` (by default, when `meta` was made)?"""
    now = pd.Timestamp(meta["made_at_utc"]) if now is None else now
    new, old = inputs(meta), inputs(saved)
    no_worse = all(n >= o for n, o in zip(new, old, strict=True))
    return can_improve(saved, now) and no_worse and new != old


def save(table: pd.DataFrame, meta: dict, out: Path, now=None) -> tuple[Path, Path]:
    """Write the day's two files. If the day already has a forecast, replaces it only if
    this one is better (see `better`), listing the one it replaced in `replaced`.

    `in_time` and the replace rule go by the time of saving (`now`, the clock by default),
    not by when the run started: a run can take minutes, and one that starts just before
    the cut-off and saves after it is late, and replaces nothing."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    meta = {
        **meta,
        "saved_at_utc": f"{now:%Y-%m-%dT%H:%M:%SZ}",
        "in_time": bool(meta["in_time"] and now <= pd.Timestamp(meta["cutoff_utc"])),
    }
    out.mkdir(parents=True, exist_ok=True)
    csv, info = out / f"{meta['day']}.csv", out / f"{meta['day']}.json"
    if csv.exists() or info.exists():
        saved = saved_meta(meta["day"], out)
        if saved is None or not better(meta, saved, now):
            raise FileExistsError(
                f"{meta['day']} already has a forecast in {out}; it is replaced only before "
                "the cut-off, by one with better inputs"
            )
        meta = {
            **meta,
            "replaced": saved.get("replaced", [])
            + [
                {
                    "made_at_utc": saved["made_at_utc"],
                    "wind_input": wind_input(saved),
                    "price_input": price_input(saved),
                }
            ],
        }
    table.to_csv(csv, index=False, float_format="%.2f", date_format="%Y-%m-%dT%H:%MZ")
    info.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return csv, info


def tomorrow_in_ireland(now: datetime | None = None) -> date:
    now = now or datetime.now(timezone.utc)
    return pd.Timestamp(now).tz_convert(LOCAL_TIME).date() + timedelta(days=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Forecast a delivery day's prices before its auction."
    )
    parser.add_argument("--day", type=date.fromisoformat, help="delivery day (default: tomorrow)")
    parser.add_argument("--out", type=Path, required=True, help="folder to save the forecast in")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="isem-data's data folder")
    parser.add_argument(
        "--check",
        action="store_true",
        help="only say whether there's work to do: exit 0 if so, 3 if the saved forecast stands",
    )
    args = parser.parse_args()
    day = args.day or tomorrow_in_ireland()
    out = args.out.expanduser()
    saved = saved_meta(day, out)
    if saved is not None and not can_improve(saved, pd.Timestamp.now(tz="UTC")):
        print(f"{day} already has a forecast in {out}; nothing to do")
        sys.exit(3 if args.check else 0)
    if args.check:
        print(f"{day}: " + ("no forecast yet" if saved is None else "can still be improved"))
        return
    try:
        table, meta = make(day, args.data_dir.expanduser())
    except NotReady as reason:
        sys.exit(f"Not ready to forecast {day}: {reason}")
    if saved is not None and not better(meta, saved):
        print(
            f"{day}: the saved forecast ({describe(saved)}) stands; this one's inputs are "
            f"no better ({describe(meta)})"
        )
        return
    try:
        table, meta["range_widening"] = widen_ranges(table, day, out, args.data_dir.expanduser())
    except Exception as problem:  # an extra: a forecast with its own ranges beats none
        print(f"The ranges weren't widened ({type(problem).__name__}: {problem})")
    try:
        csv, info = save(table, meta, out)
    except FileExistsError:  # the cut-off passed while it ran: the saved forecast stands
        print(f"{day}: the cut-off passed while this ran; the saved forecast stands")
        return
    meta = json.loads(info.read_text())  # with in_time as of saving
    if saved is not None:
        print(
            f"{day}: replaced the forecast made {saved['made_at_utc']} "
            f"({describe(saved)}) with one using {describe(meta)}"
        )
    late = "" if meta["in_time"] else f" (LATE: after the {meta['cutoff_utc']} cut-off)"
    medians = table.groupby("method")["median"].mean().reindex(METHODS)
    print(f"{day}: saved {csv}{late}")
    if meta["wind_forecast_published_utc"] is None:
        print("No wind forecast: saved without the wind models, so this day won't count.")
    elif meta["wind_source"] != "SEMO":
        why = "out of date" if meta.get("semo_stale_published_utc") else "missing"
        print(f"SEMO's wind forecast was {why}: used the backup, {meta['wind_source']}.")
    if price_input(meta) == "D-2":
        print(f"No prices for {day - timedelta(days=1)} yet: each method forecast it first.")
    widened = meta.get("range_widening", {})
    print(
        "Ranges widened by: "
        + (", ".join(f"{m} x{w['factor']:.2f}" for m, w in widened.items()) or "nothing")
    )
    print(
        "Average forecast, €/MWh: "
        + ", ".join(f"{m} {v:.2f}" if v == v else f"{m} none" for m, v in medians.items())
    )


if __name__ == "__main__":
    main()
