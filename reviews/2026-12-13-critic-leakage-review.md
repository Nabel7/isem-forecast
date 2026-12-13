# Leakage review: the fixes in 92b2ed0 (13 Dec 2026)

The second run of the `leakage-critic` agent, on the commit that fixed the first review's findings ([2026-12-13-whole-package.md](2026-12-13-whole-package.md)). Notes in *italics* are from checking its findings afterwards, and say what was done.

## What it ran

- `pytest -q`: 95 passed.
- **Planted leaks:** it removed the guard that keeps the ENTSO-E backup's scaling to days before D, and made `in_time` ignore the save time. In each case the new test failed, as it should. *Before this, each of the five new "later data changes nothing" tests was also run with the change moved onto D itself, which the models may use. All five failed, so each one would catch a leak. The LightGBM test only did this after it was made to compare the features of D's rows too.*

## Critical

None found.

## Important

1. **TimesFM 3.0 was still shown as a clean result:** bold in the README's year row, and "scored a little better" without a caveat. Notebook 07 has no caveat either. *Fixed in the README: Chronos-2 is bold instead, TimesFM 3.0's scores are starred with a note, and the caveat is added where it's mentioned. Notebook 07 is left as it is.*
2. **The Chronos-2 test's docstring said it changes the day's prices; it changes only later wind.** The day's prices never reach a forecaster, because `walk_forward` cuts the history before it. *Fixed: the docstring now says so.*
3. **A run that starts before the cut-off and tries to replace a forecast after it** now stops with an uncaught `FileExistsError`. That's right for the record, but it shows as a failed job. *Fixed: `main` prints that the cut-off passed while it ran, and that the saved forecast stands.* Not changed: at exactly 09:00:00 a forecast counts as in time, but can't replace one. The csv and json aren't written atomically.
4. **The p-value note's numbers weren't checked.** *Checked: the site runs 8 tests, not the 13 the first review counted. Corrected in the README, and noted in the first review.*
5. **The D-1 hourly prices from ENTSO-E:** unchanged here, and no new result depends on them.

## Verdict: PASS
