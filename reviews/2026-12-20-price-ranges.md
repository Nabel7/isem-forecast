# Leakage review: branch price-ranges (2026-12-20)

Verdict: PASS. No Critical items.

Checked: D-1 and D prices do not move the widening or QRA output for D; D-2 prices do; fit window is exactly the 28 (or 56) days ending at D-2; all methods scored on the same half-hours; the saved CSV matches the site's 70 days and notebook 07's MAEs (Chronos-2 36.29, TimesFM 2.5 38.13, LEAR 51.01).

Important, and what was done:
1. The three QRA models and Chronos-2 as the benchmark were chosen on the same test days. Left; stated in the notebook's "What we found".
2. Newey-West p (0.04) is smaller than the plain p (0.12). Left; the gain is described as not proven.
3. Live has no LEAR, so the tested QRA is not the live one. Left; recommendation is a shadow run first.
4. Edge cases (missing days would stretch the window; zero-width ranges). Left; no gaps in this data.
5. No test for D-1 in QRA. Fixed: test added.
