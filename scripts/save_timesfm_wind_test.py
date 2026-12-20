"""Re-run TimesFM 2.5 + wind over the wind test and save its forecasts with the other methods'.

The site's halfhours.csv (isem_forecast.site) holds the wind test's forecasts for Chronos-2,
LightGBM and LEAR but not for TimesFM 2.5, which joined later (notebook 07 keeps them only in
memory). This runs it once, the same way as notebook 07 (28 days of prices, wind forecast as
known before each auction, walk-forward), and writes everything notebook 08 needs to
notebooks/saved/wind_test_forecasts.csv. No training: TimesFM is used as it comes.

    python scripts/save_timesfm_wind_test.py PATH/TO/halfhours.csv

Run it in a Python process without LightGBM (see pretrained.py).
"""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

from isem_forecast.data import load_prices, wind_forecast_before_auction
from isem_forecast.evaluate import walk_forward
from isem_forecast.pretrained import Pretrained, TimesFM25

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "saved" / "wind_test_forecasts.csv"
START, END = date(2026, 9, 9), date(2026, 11, 17)  # the wind test's 70 delivery days


def main(site_file: Path) -> None:
    saved = pd.read_csv(site_file, parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    prices = load_prices()
    wind = wind_forecast_before_auction()["forecast_mw"]
    method = Pretrained(TimesFM25(), 28, {"wind": wind})
    run = walk_forward(prices, method, START, END)
    band = method.ranges().reindex(saved.index)
    out = saved[
        [
            "actual",
            "chronos2_wind",
            "chronos2_wind_low",
            "chronos2_wind_high",
            "lightgbm_wind",
            "lightgbm_wind_low",
            "lightgbm_wind_high",
            "lear_wind",
        ]
    ].copy()
    out["timesfm25_wind"] = band["median"]
    out["timesfm25_wind_low"] = band["low"]
    out["timesfm25_wind_high"] = band["high"]
    out.insert(0, "delivery_day", run["delivery_day"].reindex(out.index))
    check = (prices.reindex(out.index) - saved["actual"]).abs().max()
    print(f"actual prices differ from the site file by at most {check:.3f}")
    mae = (out["timesfm25_wind"] - out["actual"]).abs().mean()
    print(f"TimesFM 2.5 + wind MAE on {len(out)} half-hours: {mae:.2f} (notebook 07: 38.1)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.rename_axis("timestamp_utc").to_csv(OUT, float_format="%.2f", date_format="%Y-%m-%dT%H:%MZ")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
