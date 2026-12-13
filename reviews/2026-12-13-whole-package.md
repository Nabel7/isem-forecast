# Leakage review: the whole package (13 Dec 2026)

The first run of the `leakage-critic` agent, on the whole `isem_forecast` package as on main at `d1dd001` (data.py, evaluate.py, baselines.py, foundation.py, pretrained.py, gbm.py, lear.py, backup_wind.py, site.py, live.py; neural.py and dnn.py skipped, as they feed neither the site nor the live forecast). Notebooks were out of scope. The findings below were each checked against the code afterwards; notes in *italics* are from that check.

## What it ran

- `pytest -q`: 87 passed.
- **Perturbation tests on the real archive:** `week_average`, LEAR and LightGBM, walk-forward on three ordinary days and both clock-change days (29 Mar 2026, 46 half-hours; 25 Oct 2026, 50). Every price from D onward was rewritten (x3 + 50) and every wind value after D (x2 + 500). The forecast for D moved by exactly 0 in every case.
- **Wind honesty:** for all 126 days in `wind_forecast_before_auction()`, the version used was published by the cut-off. Median age 2.8 hours, maximum 38.7.
- **Live inputs:** `live.half_hours_of` matches the data's own half-hours on both clock-change days. `history_before` matches the walk-forward's history. ENTSO-E's hourly prices equal the hourly mean of SEMO's half-hours (largest gap €0.005/MWh).

It loaded no pre-trained models: Chronos-2 and TimesFM were checked by reading the code and the existing tests.

## Critical

None found.

## Important

1. **`in_time` and the replace-before-the-cut-off rule use the time the run started, not when it saved.** In `live.make`, `now` is read at the start, and `better` and `can_improve` use `made_at_utc`. A run that starts at 08:58 UTC and saves at 09:03 would be marked in time, and could replace a saved forecast after the cut-off. The inputs stay honest (wind is filtered by publish time). *Checked: true in the code. No live forecast is affected so far: the closest run started 74 minutes before the cut-off (3 Dec). Fix: read the clock again in `save()` and decide `in_time` and replacing from that.*
2. **Live and back-test inputs differ**, which is documented but not measured in the code. Live, D-1's prices are ENTSO-E's hourly ones (each hour used for both half-hours), and the wind version is usually around 12 hours older, or ENTSO-E's. The site's back-tests cover neither. The README says these cost "almost nothing", but nothing in the package reproduces that figure.
3. **The 24-hour stale-SEMO rule was chosen on 19 Nov to 7 Dec**, partly the same days as the live record. It's a rule about the wind input, not tuned on prices, so it can't inflate price scores much, but those live days aren't fully out of sample for it.
4. **TimesFM 3.0 could have been trained on the test period.** It was released on 27 Nov 2026 (`pretrained.py`), after the tests, and its training cut-off isn't stated. The year-long tie with Chronos-2 (€28.5/MWh) is unproven until that's known. *It's research only and not in the live forecast. The other models' release dates come before the tests, but the reviewer gave those from memory, not from the repo.*
5. **The Diebold-Mariano tests are one-sided, with the direction set after seeing which method won** (`site.py`, `pairs`). That's 13 tests, with no correction for multiple tests. *Checked: the site runs 8, not 13; the reviewer miscounted.* The site's `meta.json` (made 29 Nov) predates the Newey-West p-value. Read the p-values as a guide.
6. **Settings chosen on the reported days:** context length 28 (notebook 01, same year; 90 days was slightly better, so it wasn't picked to flatter). LightGBM's settings were fixed beforehand. LEAR's windows follow the paper, with no record of others tried. Nothing traced to a flattering choice.
7. **README and site use different day ranges:** notebook 01's 14 Nov 2025 to 14 Nov 2026 (€28.7) against the site's 6 Dec 2025 to 17 Nov 2026 (€28.5).
8. **Tests don't pin the rule everywhere.** There are invariance tests for the walk-forward, LEAR and LightGBM. There are none for:
   - Chronos-2 or TimesFM (change D's prices, the forecast for D shouldn't move);
   - later-day wind leaking into LightGBM or LEAR;
   - the ENTSO-E backup's scaling using only days before D;
   - `site.py` end to end.
9. **Minor:** `baselines.py` says the auction closes at "11:00 UTC"; it's 11:00 Irish time. *Checked: true.*

## Verdict: PASS
