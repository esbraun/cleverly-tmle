# The caution for poor overlap

An estimate carries the [`poor_overlap` caution](../../user-guide/reading-output.md#cautions)
when a group that seldom gets the treatment, or seldom follows the plan, could have changed the
answer. This study asks two questions about that
[check](../validation-methods.md#what-can-make-an-interval-miss): do intervals without the caution
cover, and does the caution stay quiet on sound data? Both gates passed for fits with one visit,
several visits and clustered rows. The study gives no method a validation, and it does not bound
the coverage of a fit of yours.

## Results

The run drew 198,696 samples from 37 laws. Each sample is fitted once, and the fit reports two
means and their difference, so a law has three estimates.

| laws | estimates | what the caution did | coverage of its silent intervals |
| --- | --- | --- | --- |
| 21 with thin data | the means and differences that the thin group decides | marked 14% to 100% of the intervals. All intervals together cover 0.37 to 1.00 | 0.95 or more, except in law `G1` |
| 15 sound | all 45 | marked at most 1% of the samples | 0.938 to 0.966 |
| `F16`, a group that neither model contains | the mean and the difference it decides | never fired | 0.01 and 0.07 |

- **Law `G1` keeps a weak spot.** Of 10,000 samples, 562 carry no `poor_overlap` caution, and
  their intervals cover 0.888 for the mean and 0.895 for the difference. Each of them carries
  another caution: `limits_bind` in 558 and `few_rows` in 4.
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

In 26 samples of the law `level` nobody had the rare treatment level. The library refused these
fits, and they count as samples without an interval.

The first 100 samples of each law were fitted again with the code that prints the cautions. The
caution fired on the same intervals in all 11,100 readings. In 52 samples of the law `rule` the
library now shows an [interval that it withheld before](level-means.md). All 52 cover and carry
both `poor_overlap` and `few_events`.

The [rows, verdicts and run record](https://github.com/esbraun/cleverly-tmle/tree/main/tests/canonical/caution_counts)
are committed. `tests/unit/test_caution_counts_rows.py` recomputes every gate from the rows, and
`tests/studies/caution_counts.py` holds the laws. No other package computes these counts, so the
study has no comparator.
