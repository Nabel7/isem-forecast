# Leakage review: branch live-range-widening (2026-12-25)

Verdict: PASS. No Critical items. Reviewed at fa13988; the fix for item 1 came after.

Checked: moving the prices of D-1 and D by €1,000 leaves the widened range for D unchanged, moving D-2's changes it; late forecasts and days without every SEMO price are left out; past widening is undone correctly and doesn't compound (factors within 0.0003 over 50 refits); the factor never affects which saved forecast stands; medians, and so MAE, are identical. Not checked: a full run with the models, and clock-change days (none saved yet).

Important, and what was done:
1. A record with many zero-width ranges gives a factor of NaN, which got past the guard and would have lost the day's forecast. Fixed (`math.isfinite`), with a test.
2. The site's live "inside 80% range" pools days before and after the widening. Left: a site change, to follow.
3. Coverage improves, sharpness doesn't always: on live days TimesFM 2.5's pinball loss got worse (8.90 to 9.38, 8 days). LightGBM is widened although notebook 08 says its range isn't worth repairing. Kept; the reason is now in `live.py`.
4. The replay days prompted the change, so they are a back-test, not a live result. Stated in the pull request.
5. `WIDEN_MIN_DAYS = 7` wasn't tested. Left: every model already has more than that. The window counts saved days, not calendar days.
6. The isem-live-forecasts README should say the ranges are widened. Left: to follow.
