# isem-forecast

Read README.md first. The rule above all others: a forecast for delivery day D may use only what was published by the cut-off, 09:00 UTC on D-1 (`data.auction_cutoff`).

## Leakage review before results are trusted

Any change that adds or alters a forecaster, its inputs, the walk-forward, the scoring or the live forecast gets a review by the `leakage-critic` agent (`.claude/agents/leakage-critic.md`) **before** its pull request is opened:

1. Commit the change on its branch, then run the `leakage-critic` agent. Give it only what to review (the branch, or the files). Don't explain the code or why it was written that way: it reviews from scratch on purpose.
2. If its verdict is NEEDS FIXES, fix every Critical item and run a new review. Stop after three rounds and ask Nab.
3. Save its final report as `reviews/<YYYY-MM-DD>-<branch>.md` in the pull request, and put the verdict in the pull request's description.

Important items don't block, but say in the pull request which ones you fixed and which you left.
