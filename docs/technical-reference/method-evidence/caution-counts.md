# The caution for poor overlap

An estimate carries the [`poor_overlap` caution](../../user-guide/reading-output.md#cautions)
when a group that seldom gets the treatment, or seldom follows the plan, could have changed the
answer. This study asks two questions about that
[check](../validation-methods.md#what-can-make-an-interval-miss): do intervals without the caution
cover, and does the caution stay quiet on sound data? Both gates passed for fits with one visit,
several visits and clustered rows. The study gives no method a validation, and it does not bound
the coverage of a fit of yours.

## Results

The run drew 198,696 samples from 37 laws. Each fit requests two means and
their difference. Coverage uses shown intervals only. The silent coverage column uses the first
2,000 silent intervals per estimate, or all of them if fewer were available.

| laws | estimates | what the caution did | coverage of its silent intervals |
| --- | --- | --- | --- |
| 21 with thin data | the 43 estimates marked at least once | marked 14% to 100% of the intervals. Coverage by estimate ranges from 0.37 to 1.00 | 0.95 or more where observed, except in `G1`. 11 of 43 cells had no silent interval |
| 15 sound | all 45 | marked at most 1.04% of the samples | 0.9375 to 0.9665 |
| `F16`, a group that neither model contains | the mean and the difference it decides | never fired | 0.01 and 0.07 |

- **Law `G1` keeps a weak spot.** In 562 of 10,000 samples, the treated mean and difference
  carry no `poor_overlap` caution. Their intervals cover 0.888 and 0.895 respectively.
  Of those 562, 551 carry only `limits_bind`, 4 only `few_rows`, and 7 both.
- **No caution of any kind.** Outside `F16`, 224,759 intervals carry none, and they cover 0.952.
- **What no check can see.** In `F16` a group differs in treatment and outcome, and both models
  miss it. Cautions read the data and the fitted models, so they stay silent. Only knowledge of
  the subject can name such a group.

## Design

Each law ran until every estimate had 2,000 intervals without the caution, and at most 10,000
samples. The gates and the reading of a failure were fixed before the run.

- **Protection.** Among the first 2,000 silent intervals at least 1,766 must cover, so that the
  one-sided exact 95% limit lies at 0.87 or above. With fewer silent intervals, their misses may be
  at most 4% of the samples. This gate covers the 36 laws other than `F16`.
- **Quiet.** In each sound law the caution fires in at most 10% of the samples.
- **Controls.** With the caution switched off, each of nine named thin laws must fail the
  protection gate. With the caution always on, the sound laws must fail the quiet gate. Both did.

The rows record 26 refused fits, all in the law `level`. They count as samples without an
interval. The rows do not record why a fit was refused.

The first 100 samples per law contain 11,100 estimate records. In 52 of those samples
from `rule`, the study withheld the rule mean and recorded `poor_overlap`. The committed rows
predate the [change to these intervals](level-means.md) and give no coverage for those 52.

The [rows, verdicts and run record](https://github.com/esbraun/cleverly-tmle/tree/main/tests/canonical/caution_counts)
are committed. `tests/unit/test_caution_counts_rows.py` recomputes every gate from the rows, and
`tests/studies/caution_counts.py` holds the laws. No other package computes these counts, so the
study has no comparator.
