"""Tests for the morning forecast, on a small made-up archive.

Chronos-2, TimesFM 2.5 and LightGBM are replaced by stand-ins (as in test_foundation.py,
test_pretrained.py and test_gbm.py), so the tests need none of the models installed."""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from isem_forecast import live

DAY = date(2026, 11, 22)  # the delivery day forecast in these tests
FIRST = DAY - timedelta(days=40)


class FakeTrees:
    """Stands in for LightGBM: always forecasts a change of +5 (range +1 to +9)."""

    def __init__(self, objective, alpha, params):
        self.alpha = alpha

    def fit(self, features, target):
        return self

    def predict(self, features):
        return np.full(len(features), {None: 5.0, 0.1: 1.0, 0.9: 9.0}[self.alpha])


class FakeModel:
    def predict_df(self, df, future_df=None, prediction_length=None, quantile_levels=None):
        return pd.DataFrame({"0.1": [90.0] * prediction_length, "0.5": 100.0, "0.9": 110.0})


def fake_timesfm(history, targets, wind):
    """Stands in for TimesFM 2.5 in its own process: always 95 (range 85 to 105)."""
    assert history.index[-1] < targets[0] and wind.reindex(targets).notna().all()
    return pd.DataFrame({"low": 85.0, "median": 95.0, "high": 105.0}, index=targets)


@pytest.fixture(autouse=True)
def no_real_timesfm(monkeypatch):
    """Every test gets the stand-in, unless it passes its own."""
    monkeypatch.setattr(live, "timesfm25_apart", fake_timesfm)


def price(t):  # a made-up price with a daily shape, so the models have something to learn
    return 100.0 + 30.0 * ((t.hour + 1) % 24 > 16)


def archive(
    tmp_path, semo_to=DAY - timedelta(days=2), entsoe_to=DAY - timedelta(days=1), wind_to=DAY
):
    """A data folder like isem-data's: SEMO's prices to `semo_to`, ENTSO-E's hours to
    `entsoe_to`, and a wind forecast version published at 06:14 UTC the day before each
    day to `wind_to`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    days = lambda last: [FIRST + timedelta(days=i) for i in range((last - FIRST).days + 1)]  # noqa: E731
    times = pd.DatetimeIndex([t for d in days(semo_to) for t in live.half_hours_of(d)])
    pd.DataFrame(
        {
            "timestamp_utc": times,
            "region": "ROI",
            "series": "dam_price_eur_mwh",
            "value": [price(t) for t in times],
        }
    ).to_parquet(tmp_path / "prices.parquet")

    hours = pd.DatetimeIndex(
        [t for d in days(entsoe_to) for t in live.half_hours_of(d) if t.minute == 0]
    )
    pd.DataFrame(
        {
            "timestamp_utc": hours,
            "region": "SEM",
            "series": "dam_price_eur_mwh",
            "value": [price(t) + 1 for t in hours],
        }
    ).to_parquet(tmp_path / "entsoe_prices.parquet")

    folder = tmp_path / "wind_unit_forecasts"
    folder.mkdir()
    for d in days(wind_to):
        published = pd.Timestamp(d - timedelta(days=1), tz="UTC") + pd.Timedelta(
            hours=6, minutes=14
        )
        quarter_hours = pd.date_range(
            live.half_hours_of(d)[0], periods=len(live.half_hours_of(d)) * 2, freq="15min"
        )
        pd.DataFrame(
            {
                "published_utc": published,
                "timestamp_utc": quarter_hours,
                "unit": "WF1",
                "forecast_mw": 1500.0,
            }
        ).to_parquet(folder / f"{published.date()}.parquet")
    return tmp_path


# --- the day's half-hours ---


def test_a_delivery_day_runs_23_00_to_23_00_irish_time():
    times = live.half_hours_of(date(2026, 11, 22))
    assert len(times) == 48
    assert times[0] == pd.Timestamp("2026-11-21 23:00", tz="UTC")
    assert len(live.half_hours_of(date(2026, 10, 25))) == 50  # clocks go back
    assert len(live.half_hours_of(date(2026, 3, 29))) == 46  # clocks go forward
    assert live.half_hours_of(date(2026, 8, 1))[0] == pd.Timestamp("2026-07-31 22:00", tz="UTC")


def test_tomorrow_is_by_the_date_in_ireland():
    assert live.tomorrow_in_ireland(pd.Timestamp("2026-11-21 08:00", tz="UTC")) == date(
        2026, 11, 22
    )
    # 23:30 UTC on 31 Jul is already 1 Aug in Ireland, so tomorrow is 2 Aug.
    assert live.tomorrow_in_ireland(pd.Timestamp("2026-07-31 23:30", tz="UTC")) == date(2026, 8, 2)


# --- the history it may see ---


def test_yesterday_comes_from_entso_e_hourly_when_semo_hasnt_published_it(tmp_path):
    history, used = live.history_before(DAY, archive(tmp_path))
    yesterday = live.half_hours_of(DAY - timedelta(days=1))
    assert used["newest_price_source"].startswith("ENTSO-E")
    assert history.index[-1] == yesterday[-1]  # nothing from the day itself
    assert (
        history[yesterday] == [price(t.floor("h")) + 1 for t in yesterday]
    ).all()  # each hour twice
    assert history.index.is_monotonic_increasing and not history.index.has_duplicates


def test_semos_half_hours_are_used_when_semo_has_yesterday(tmp_path):
    history, used = live.history_before(DAY, archive(tmp_path, semo_to=DAY))
    assert used["newest_price_source"].startswith("SEMO")
    assert history.index[-1] < live.half_hours_of(DAY)[0]  # SEMO's own day D is left out


def test_without_entso_e_for_yesterday_the_history_ends_the_day_before(tmp_path):
    history, used = live.history_before(DAY, archive(tmp_path, entsoe_to=DAY - timedelta(days=2)))
    assert history.index[-1] == live.half_hours_of(DAY - timedelta(days=2))[-1]
    assert used["newest_price_day"] == str(DAY - timedelta(days=2))
    assert "ENTSO-E had no prices for 2026-11-21" in used["newest_price_source"]


def test_not_ready_without_semo_for_the_day_before_yesterday(tmp_path):
    with pytest.raises(live.NotReady, match="SEMO"):
        live.history_before(DAY, archive(tmp_path, semo_to=DAY - timedelta(days=3)))


# --- the forecast ---


def test_the_forecast_has_every_method_for_every_half_hour(tmp_path):
    made = pd.Timestamp("2026-11-21 07:40", tz="UTC")
    table, meta = live.make(DAY, archive(tmp_path), model=FakeModel(), make_gbm=FakeTrees, now=made)

    assert list(table.columns) == live.COLUMNS
    assert table.groupby("method").size().to_dict() == {m: 48 for m in live.METHODS}
    chronos = table[table["method"] == "chronos2_wind"]
    assert (chronos[["low", "median", "high"]].to_numpy() == [90.0, 100.0, 110.0]).all()
    timesfm = table[table["method"] == "timesfm25_wind"]
    assert (timesfm[["low", "median", "high"]].to_numpy() == [85.0, 95.0, 105.0]).all()
    assert table["method"].unique().tolist() == live.METHODS  # written in this order
    lightgbm = table[table["method"] == "lightgbm_wind"]
    assert lightgbm["median"].notna().all() and (lightgbm["low"] <= lightgbm["high"]).all()
    assert meta["in_time"] is True and meta["cutoff_utc"] == "2026-11-21T09:00Z"
    assert meta["wind_forecast_published_utc"] == "2026-11-21T06:14Z"
    assert meta["methods_without_forecast"] == []


def test_if_timesfm_fails_the_others_are_still_saved(tmp_path, capsys):
    def broken(history, targets, wind):
        raise ImportError("No module named 'timesfm'")

    made = pd.Timestamp("2026-11-21 07:40", tz="UTC")
    table, meta = live.make(
        DAY, archive(tmp_path), model=FakeModel(), make_gbm=FakeTrees, now=made, timesfm=broken
    )
    counts = table.groupby("method")["median"].count().to_dict()
    assert counts == {**{m: 48 for m in live.METHODS}, "timesfm25_wind": 0}
    assert meta["methods_without_forecast"] == ["timesfm25_wind"]
    assert "TimesFM 2.5 gave no forecast (ImportError" in capsys.readouterr().out


def test_a_forecast_made_after_the_cut_off_says_so(tmp_path):
    late = pd.Timestamp("2026-11-21 09:05", tz="UTC")
    _, meta = live.make(DAY, archive(tmp_path), model=FakeModel(), make_gbm=FakeTrees, now=late)
    assert meta["in_time"] is False


@pytest.mark.parametrize("made", ["2026-11-21 02:00", "2026-11-21 08:59", "2026-11-21 10:00"])
def test_without_any_wind_forecast_it_is_made_at_once_without_the_wind_models(tmp_path, made):
    def no_model():
        raise AssertionError("Chronos-2 shouldn't be loaded without a wind forecast")

    table, meta = live.make(
        DAY,
        archive(tmp_path, wind_to=DAY - timedelta(days=1)),
        model=None,
        make_gbm=no_model,
        now=pd.Timestamp(made, tz="UTC"),
    )
    assert table.groupby("method").size().to_dict() == {m: 48 for m in live.METHODS}
    by_method = table.groupby("method")["median"]
    assert by_method.count().to_dict() == {
        "chronos2_wind": 0,
        "timesfm25_wind": 0,
        "lightgbm_wind": 0,
        "yesterday": 48,
        "week_average": 48,
    }
    assert meta["methods_without_forecast"] == ["chronos2_wind", "lightgbm_wind", "timesfm25_wind"]
    assert meta["wind_forecast_published_utc"] is None
    assert meta["in_time"] is (made < "2026-11-21 09:00")


def test_a_forecast_without_wind_saves_with_empty_wind_columns(tmp_path):
    table, meta = live.make(
        DAY,
        archive(tmp_path, wind_to=DAY - timedelta(days=1)),
        now=pd.Timestamp("2026-11-21 07:00", tz="UTC"),
    )
    csv, info = save(table, meta, tmp_path / "forecasts")
    saved = pd.read_csv(csv)
    assert saved.loc[saved["method"] == "chronos2_wind", "median"].isna().all()
    assert saved.loc[saved["method"] == "week_average", "median"].notna().all()
    assert '"wind_forecast_published_utc": null' in info.read_text()


def test_a_forecast_with_semos_wind_and_yesterdays_prices_is_never_replaced(tmp_path):
    table, meta = live.make(
        DAY,
        archive(tmp_path),
        model=FakeModel(),
        make_gbm=FakeTrees,
        now=pd.Timestamp("2026-11-21 03:00", tz="UTC"),
    )
    out = tmp_path / "forecasts"
    save(table, meta, out)
    assert not live.can_improve(
        live.saved_meta(DAY, out), pd.Timestamp("2026-11-21 04:00", tz="UTC")
    )
    with pytest.raises(FileExistsError, match="better inputs"):
        save(table, {**meta, "made_at_utc": "2026-11-21T04:00:00Z"}, out)
    assert sorted(p.name for p in out.iterdir()) == ["2026-11-22.csv", "2026-11-22.json"]


# --- the backup wind forecast (ENTSO-E's) ---


def entsoe_wind(data_dir, first_seen, ie_to=DAY, ni_to=DAY, ie=1000.0, ni=250.0):
    """ENTSO-E's wind forecast as isem-data saves it: hourly, per region, each value first
    seen at `first_seen`, for every day from FIRST to `ie_to` (Ireland) and `ni_to` (NI)."""
    rows = []
    for region, last, mw in [("IE", ie_to, ie), ("NI", ni_to, ni)]:
        for d in range((last - FIRST).days + 1):
            for t in live.half_hours_of(FIRST + timedelta(days=d)):
                if t.minute == 0:
                    rows.append((pd.Timestamp(first_seen, tz="UTC"), t, region, mw))
    pd.DataFrame(
        rows, columns=["first_seen_utc", "timestamp_utc", "region", "forecast_mw"]
    ).to_parquet(data_dir / "entsoe_wind_forecasts.parquet")
    return data_dir


def test_without_semos_wind_it_uses_entsoes_and_the_day_counts(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=1))
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    table, meta = live.make(
        DAY,
        data,
        model=FakeModel(),
        make_gbm=FakeTrees,
        now=pd.Timestamp("2026-11-21 06:30", tz="UTC"),
    )
    assert meta["methods_without_forecast"] == []  # so it counts
    assert meta["wind_source"] == "ENTSO-E"
    assert meta["wind_forecast_published_utc"] == "2026-11-20T19:00Z"  # when it was first seen
    assert meta["entsoe_scale_to_semo"] == 1.2  # SEMO's 1,500 MW against ENTSO-E's 1,250
    assert table.groupby("method")["median"].count().to_dict() == {m: 48 for m in live.METHODS}


def test_the_backup_is_scaled_and_northern_ireland_estimated_when_missing(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=1))
    entsoe_wind(data, first_seen="2026-11-20 19:00", ni_to=DAY - timedelta(days=1))
    targets = live.half_hours_of(DAY)
    semo = live.wind_forecast_before_auction(data)["forecast_mw"]
    values, info = live.entsoe_backup(
        targets, semo, pd.Timestamp("2026-11-21 06:30", tz="UTC"), data
    )
    assert info["wind_source"] == "ENTSO-E (Northern Ireland estimated)"
    assert info["entsoe_ni_estimated"] is True
    assert len(values) == 48 and values.round(6).eq(1500.0).all()  # (1000 + 1000 x 0.25) x 1.2


def test_backup_values_first_seen_after_the_cut_off_are_not_used(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=1))
    entsoe_wind(data, first_seen="2026-11-21 09:30")  # after the 09:00 cut-off
    _, meta = live.make(DAY, data, now=pd.Timestamp("2026-11-21 10:00", tz="UTC"))
    assert meta["wind_forecast_published_utc"] is None
    assert meta["methods_without_forecast"] == ["chronos2_wind", "lightgbm_wind", "timesfm25_wind"]


def test_the_backup_is_used_at_once_however_early(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=1))
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    _, meta = live.make(
        DAY,
        data,
        model=FakeModel(),
        make_gbm=FakeTrees,
        now=pd.Timestamp("2026-11-21 02:00", tz="UTC"),
    )
    assert meta["wind_source"] == "ENTSO-E"


def test_semos_wind_is_used_when_it_is_there(tmp_path):
    data = archive(tmp_path)
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    _, meta = live.make(
        DAY,
        data,
        model=FakeModel(),
        make_gbm=FakeTrees,
        now=pd.Timestamp("2026-11-21 07:00", tz="UTC"),
    )
    assert meta["wind_source"] == "SEMO"


# --- save early, replace later ---


def save(table, meta, out, at=None):
    """live.save, saving at `at` (by default the moment the forecast was made), not now."""
    when = pd.Timestamp(at, tz="UTC") if at else pd.Timestamp(meta["made_at_utc"])
    return live.save(table, meta, out, now=when)


def forecast(data, made):
    return live.make(
        DAY, data, model=FakeModel(), make_gbm=FakeTrees, now=pd.Timestamp(made, tz="UTC")
    )


def old_semo_version(data_dir, published):
    """Adds a SEMO version published at `published` that covers DAY (with wind_to=DAY - 2,
    the newest version in the archive, as SEMO's four-day versions always cover DAY)."""
    published = pd.Timestamp(published, tz="UTC")
    start = live.half_hours_of(DAY - timedelta(days=1))[0]  # it covers the day before too
    quarter_hours = pd.date_range(
        start, live.half_hours_of(DAY)[-1] + pd.Timedelta("15min"), freq="15min"
    )
    pd.DataFrame(
        {
            "published_utc": published,
            "timestamp_utc": quarter_hours,
            "unit": "WF1",
            "forecast_mw": 1500.0,
        }
    ).to_parquet(data_dir / "wind_unit_forecasts" / "old-version.parquet")


def test_a_stale_semo_version_gives_way_to_entsoes(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=2))
    old_semo_version(data, "2026-11-19 18:14")  # 38.8 hours before the 09:00 cut-off
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    _, meta = forecast(data, "2026-11-21 01:30")
    assert meta["wind_source"] == "ENTSO-E"
    assert meta["semo_stale_published_utc"] == "2026-11-19T18:14Z"
    assert live.wind_input(meta) == "ENTSO-E"


def test_a_stale_semo_version_is_used_when_entsoes_is_not_there(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=2))
    old_semo_version(data, "2026-11-19 18:14")
    _, meta = forecast(data, "2026-11-21 01:30")
    assert meta["wind_source"] == "SEMO" and meta["methods_without_forecast"] == []
    assert live.wind_input(meta) == "SEMO (stale)"
    assert live.can_improve(meta, pd.Timestamp("2026-11-21 05:00", tz="UTC"))


def test_a_semo_version_under_a_day_old_is_kept_over_entsoes(tmp_path):
    data = archive(tmp_path, wind_to=DAY - timedelta(days=2))
    old_semo_version(data, "2026-11-20 12:15")  # 20.75 hours before the cut-off
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    _, meta = forecast(data, "2026-11-21 01:30")
    assert meta["wind_source"] == "SEMO" and live.wind_input(meta) == "SEMO"


def test_a_stale_semo_forecast_is_replaced_once_entsoes_arrives(tmp_path):
    out = tmp_path / "forecasts"
    early = archive(tmp_path / "early", wind_to=DAY - timedelta(days=2))
    old_semo_version(early, "2026-11-19 18:14")
    save(*forecast(early, "2026-11-21 01:30"), out)
    later = archive(tmp_path / "later", wind_to=DAY - timedelta(days=2))
    old_semo_version(later, "2026-11-19 18:14")
    entsoe_wind(later, first_seen="2026-11-21 03:00")
    save(*forecast(later, "2026-11-21 05:30"), out)
    saved = live.saved_meta(DAY, out)
    assert saved["wind_source"] == "ENTSO-E"
    assert saved["replaced"] == [
        {"made_at_utc": "2026-11-21T01:30:00Z", "wind_input": "SEMO (stale)", "price_input": "D-1"}
    ]


def test_a_backup_forecast_is_replaced_before_the_cut_off_once_semos_wind_arrives(tmp_path):
    out = tmp_path / "forecasts"
    early = archive(tmp_path / "early", wind_to=DAY - timedelta(days=1))
    entsoe_wind(early, first_seen="2026-11-20 19:00")
    save(*forecast(early, "2026-11-21 02:20"), out)
    assert live.can_improve(live.saved_meta(DAY, out), pd.Timestamp("2026-11-21 06:00", tz="UTC"))

    later = archive(tmp_path / "later")  # SEMO's wind forecast is in by now
    _, info = save(*forecast(later, "2026-11-21 06:30"), out)
    saved = live.saved_meta(DAY, out)
    assert saved["wind_source"] == "SEMO" and saved["in_time"] is True
    assert saved["replaced"] == [
        {"made_at_utc": "2026-11-21T02:20:00Z", "wind_input": "ENTSO-E", "price_input": "D-1"}
    ]
    assert not live.can_improve(saved, pd.Timestamp("2026-11-21 07:00", tz="UTC"))


def test_none_is_replaced_by_entsoe_and_then_by_semo_and_both_are_listed(tmp_path):
    out = tmp_path / "forecasts"
    save(
        *forecast(archive(tmp_path / "a", wind_to=DAY - timedelta(days=1)), "2026-11-21 02:00"), out
    )
    backup = archive(tmp_path / "b", wind_to=DAY - timedelta(days=1))
    entsoe_wind(backup, first_seen="2026-11-21 03:00")
    save(*forecast(backup, "2026-11-21 04:00"), out)
    save(*forecast(archive(tmp_path / "c"), "2026-11-21 08:00"), out)
    assert [r["wind_input"] for r in live.saved_meta(DAY, out)["replaced"]] == ["none", "ENTSO-E"]


def test_a_forecast_no_better_than_the_saved_one_does_not_replace_it(tmp_path):
    out = tmp_path / "forecasts"
    data = archive(tmp_path / "a", wind_to=DAY - timedelta(days=1))
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    save(*forecast(data, "2026-11-21 02:00"), out)
    with pytest.raises(FileExistsError):
        save(*forecast(data, "2026-11-21 05:00"), out)  # ENTSO-E again: same input
    assert "replaced" not in live.saved_meta(DAY, out)


def test_nothing_is_replaced_after_the_cut_off(tmp_path):
    out = tmp_path / "forecasts"
    save(
        *forecast(archive(tmp_path / "a", wind_to=DAY - timedelta(days=1)), "2026-11-21 02:00"), out
    )
    assert not live.can_improve(
        live.saved_meta(DAY, out), pd.Timestamp("2026-11-21 09:00", tz="UTC")
    )
    with pytest.raises(FileExistsError):
        save(*forecast(archive(tmp_path / "b"), "2026-11-21 09:30"), out)
    assert live.saved_meta(DAY, out)["wind_forecast_published_utc"] is None


def test_forecasts_saved_before_wind_source_was_recorded_count_as_semos():
    assert live.wind_input({"wind_forecast_published_utc": "2026-11-21T06:14Z"}) == "SEMO"
    assert live.wind_input({"wind_forecast_published_utc": None}) == "none"
    assert (
        live.wind_input(
            {
                "wind_forecast_published_utc": "x",
                "wind_source": "ENTSO-E (Northern Ireland estimated)",
            }
        )
        == "ENTSO-E"
    )


def test_a_run_that_starts_before_the_cut_off_but_saves_after_it_is_late(tmp_path):
    table, meta = forecast(archive(tmp_path), "2026-11-21 08:58")
    assert meta["in_time"] is True  # as made
    _, info = save(table, meta, tmp_path / "forecasts", at="2026-11-21 09:03")
    saved = json.loads(info.read_text())
    assert saved["in_time"] is False and saved["saved_at_utc"] == "2026-11-21T09:03:00Z"


def test_nothing_is_replaced_by_a_run_that_saves_after_the_cut_off(tmp_path):
    out = tmp_path / "forecasts"
    save(
        *forecast(archive(tmp_path / "a", wind_to=DAY - timedelta(days=1)), "2026-11-21 02:00"), out
    )
    later = forecast(archive(tmp_path / "b"), "2026-11-21 08:58")  # SEMO's wind: better
    with pytest.raises(FileExistsError):
        save(*later, out, at="2026-11-21 09:03")
    assert live.saved_meta(DAY, out)["wind_forecast_published_utc"] is None


def test_the_backups_scale_uses_only_days_before_the_day(tmp_path):
    data = archive(tmp_path)  # SEMO's forecast covers the day too
    entsoe_wind(data, first_seen="2026-11-20 19:00")
    targets = live.half_hours_of(DAY)
    semo = live.wind_forecast_before_auction(data)["forecast_mw"]
    changed = semo.copy()
    changed[changed.index >= targets[0]] *= 3.0  # the day itself and after
    seen_by = pd.Timestamp("2026-11-21 06:30", tz="UTC")
    first, info = live.entsoe_backup(targets, semo, seen_by, data)
    again, info_again = live.entsoe_backup(targets, changed, seen_by, data)
    pd.testing.assert_series_equal(first, again)
    assert info == info_again


# --- without ENTSO-E's prices for the day before ---


def test_without_yesterdays_prices_each_method_forecasts_yesterday_first(tmp_path):
    calls = []

    def counting_timesfm(history, targets, wind):
        calls.append(targets[0])
        return fake_timesfm(history, targets, wind)

    data = archive(tmp_path, entsoe_to=DAY - timedelta(days=2))
    table, meta = live.make(
        DAY,
        data,
        model=FakeModel(),
        make_gbm=FakeTrees,
        now=pd.Timestamp("2026-11-21 02:00", tz="UTC"),
        timesfm=counting_timesfm,
    )
    assert calls == [live.half_hours_of(DAY - timedelta(days=1))[0], live.half_hours_of(DAY)[0]]
    assert table.groupby("method")["median"].count().to_dict() == {m: 48 for m in live.METHODS}
    assert meta["methods_without_forecast"] == [] and meta["in_time"] is True
    assert meta["newest_price_day"] == str(DAY - timedelta(days=2))
    assert live.price_input(meta) == "D-2"
    # `yesterday` forecasts D-1 as D-2, then D as that: D-2's prices.
    yesterday = table[table["method"] == "yesterday"].set_index("timestamp_utc")["median"]
    two_days_back = [price(t - pd.Timedelta(days=2)) for t in yesterday.index]
    assert yesterday.tolist() == two_days_back


def test_a_two_day_forecast_is_replaced_once_yesterdays_prices_arrive(tmp_path):
    out = tmp_path / "forecasts"
    early = archive(tmp_path / "a", entsoe_to=DAY - timedelta(days=2))
    save(*forecast(early, "2026-11-21 01:30"), out)
    assert live.can_improve(live.saved_meta(DAY, out), pd.Timestamp("2026-11-21 05:00", tz="UTC"))
    save(*forecast(archive(tmp_path / "b"), "2026-11-21 05:00"), out)
    saved = live.saved_meta(DAY, out)
    assert live.price_input(saved) == "D-1"
    assert saved["replaced"] == [
        {"made_at_utc": "2026-11-21T01:30:00Z", "wind_input": "SEMO", "price_input": "D-2"}
    ]
    assert not live.can_improve(saved, pd.Timestamp("2026-11-21 06:00", tz="UTC"))


def test_better_wind_does_not_replace_a_forecast_that_had_yesterdays_prices(tmp_path):
    out = tmp_path / "forecasts"
    backup = archive(tmp_path / "a", wind_to=DAY - timedelta(days=1))
    entsoe_wind(backup, first_seen="2026-11-20 19:00")
    save(*forecast(backup, "2026-11-21 02:00"), out)  # ENTSO-E's wind, D-1's prices
    later = archive(tmp_path / "b", entsoe_to=DAY - timedelta(days=2))  # SEMO's wind, D-2
    with pytest.raises(FileExistsError):
        save(*forecast(later, "2026-11-21 05:00"), out)
    assert live.price_input(live.saved_meta(DAY, out)) == "D-1"


def test_forecasts_saved_before_this_had_yesterdays_prices():
    assert live.price_input({"day": "2026-11-22"}) == "D-1"


# --- widening the ranges ---


def saved_record(out, n_days, half_width=1.0, miss=10.0, last=DAY - timedelta(days=2), **extra):
    """`n_days` saved forecasts up to `last`, whose medians are all `miss` below the price."""
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n_days):
        day = last - timedelta(days=i)
        times = live.half_hours_of(day)
        median = np.array([price(t) for t in times]) - miss
        pd.DataFrame(
            {
                "timestamp_utc": times,
                "method": "chronos2_wind",
                "low": median - half_width,
                "median": median,
                "high": median + half_width,
            }
        ).to_csv(out / f"{day}.csv", index=False, date_format="%Y-%m-%dT%H:%MZ")
        (out / f"{day}.json").write_text(json.dumps({"day": str(day), "in_time": True, **extra}))


def raw_forecast():
    return pd.DataFrame(
        {
            "timestamp_utc": live.half_hours_of(DAY),
            "method": "chronos2_wind",
            "low": 98.0,
            "median": 100.0,
            "high": 103.0,
        }
    )


def test_ranges_are_widened_by_the_factor_that_would_have_held_the_past(tmp_path):
    data, out = archive(tmp_path), tmp_path / "forecasts"
    saved_record(out, 10)  # 10 off, with a range of 1 either side: needs a factor of 10
    table, used = live.widen_ranges(raw_forecast(), DAY, out, data)
    assert used == {"chronos2_wind": {"factor": 10.0, "days": 10, "to": "2026-11-20"}}
    assert (table[["low", "median", "high"]].to_numpy() == [80.0, 100.0, 130.0]).all()


def test_past_widening_is_undone_before_fitting(tmp_path):
    data, out = archive(tmp_path), tmp_path / "forecasts"
    # saved 4 wide after a factor of 4, so the model's own range was 1: still a factor of 10
    saved_record(out, 10, half_width=4.0, range_widening={"chronos2_wind": {"factor": 4.0}})
    _, used = live.widen_ranges(raw_forecast(), DAY, out, data)
    assert used["chronos2_wind"]["factor"] == 10.0


def test_the_factor_uses_nothing_after_d_minus_2_and_no_late_forecast(tmp_path):
    data, out = archive(tmp_path, semo_to=DAY), tmp_path / "forecasts"
    saved_record(out, 10)
    before = live.widen_ranges(raw_forecast(), DAY, out, data)[1]
    saved_record(out, 2, miss=500.0, last=DAY)  # D and D-1, though SEMO's prices are there
    saved_record(out, 1, miss=500.0, last=DAY - timedelta(days=15), in_time=False)
    assert live.widen_ranges(raw_forecast(), DAY, out, data)[1] == before


def test_only_the_last_28_days_are_used(tmp_path):
    data, out = archive(tmp_path), tmp_path / "forecasts"
    saved_record(out, 36, miss=500.0)
    saved_record(out, live.WIDEN_DAYS)  # overwrites the newest 28
    used = live.widen_ranges(raw_forecast(), DAY, out, data)[1]["chronos2_wind"]
    assert used["factor"] == 10.0 and used["days"] == 28


def test_a_short_record_or_a_wide_enough_range_is_left_alone(tmp_path):
    data = archive(tmp_path)
    saved_record(tmp_path / "short", live.WIDEN_MIN_DAYS - 1)
    table, used = live.widen_ranges(raw_forecast(), DAY, tmp_path / "short", data)
    assert used == {} and table.equals(raw_forecast())
    saved_record(tmp_path / "wide", 10, half_width=50.0)
    table, used = live.widen_ranges(raw_forecast(), DAY, tmp_path / "wide", data)
    assert used["chronos2_wind"]["factor"] == 1.0  # never narrower
    assert table["low"].eq(98.0).all() and table["high"].eq(103.0).all()


@pytest.mark.parametrize("flat", [2, 10])  # a factor of infinity, then NaN
def test_ranges_of_no_width_are_left_alone_and_still_save(tmp_path, flat):
    data, out = archive(tmp_path), tmp_path / "forecasts"
    saved_record(out, 10)
    saved_record(out, flat, half_width=0.0)
    table, used = live.widen_ranges(raw_forecast(), DAY, out, data)
    assert table["low"].notna().all()
    assert all(np.isfinite(w["factor"]) for w in used.values())
    if flat == 10:
        assert used == {} and table.equals(raw_forecast())
