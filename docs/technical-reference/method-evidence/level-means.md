# Binary rule means with a constant final level

A rule can treat few people, and all its followers at one final treatment level can have the
same outcome. The library then [widens the interval](../inference.md#a-binary-rule-mean-with-a-constant-final-level)
of the mean. This study asks whether the wider interval covers the mean in such samples. All
six laws passed the coverage gate. Everyday laws pay about a fifth more length. A law with two visits or
with heavy weights can pay 2.5 to 3.5 times the ordinary length.

In the seven-follower example in
`tests/unit/test_level_mean.py`, the ordinary standard error is about .0201.
The [allowance](../inference.md#a-binary-rule-mean-with-a-constant-final-level)
raises it to .0249 and the interval spans .369 to .466. One follower with weight
40 can raise the width to .280 in the weighted example.

## Results

Each row reads 2,000 samples, and 4,000 for the rule that treats half the people. A sample
enters on its outcomes before the fit. Coverage refers to the mean in the whole population.

| law | coverage | mean length | ordinary coverage | ordinary length |
| --- | --- | --- | --- | --- |
| one visit, logistic `TMLE` | 0.986 | 0.095 | 0.958 | 0.078 |
| one visit, pooled five-fold `LTMLE` | 0.985 | 0.095 | 0.955 | 0.078 |
| a rule that treats half the people | 1.000 (3,999 of 4,000) | 0.126 | 0.919 | 0.076 |
| two visits, wrong second treatment model | 1.000 | 0.349 | 0.839 | 0.100 |
| six rows of weight 30 with one outcome | 1.000 | 0.341 | 0.529 | 0.134 |
| four followers, fixed design | 0.992 | 0.025 | 0.621 | 0.012 |

- **The gate.** The lower end of a two-sided exact 99% interval for coverage must lie above
  0.92. The rule that treats half the people must also stay under 2.5 times the ordinary mean
  length, and it reads 1.67.
- **The share of people the rule treats matters.** In 1,000 samples with two visits, the
  allowance without it covers 0.923 and with it 1.000. It gains 77 samples and loses none.
- **The ordinary interval fails where it should.** With four followers it covers 0.651 of
  1,000 samples.
- **Fits without a constant level do not change.** The run manifest records that 32
  control fits equal those of the version before, byte for byte.
- **Withheld samples.** The targeting step had no finite solution in one sample of the first
  law. Its interval is withheld and counts as a miss.

The [declaration, rows and verdicts](https://github.com/esbraun/cleverly-tmle/tree/main/tests/canonical/level_means)
are committed, and `tests/unit/test_level_means_design.py` recomputes the verdicts. The study
covers logistic and linear learners at 400 to 5,656 rows. It gives no general guarantee for
samples selected on their outcomes.

## What to check on your fit

Inspect the treatment and retention probabilities, especially at earlier visits.
If high-risk people seldom follow the rule, the allowance can be too small.
Use `result.assess()` to [check your learners](../nuisance-learners.md#checks-of-one-fits-learners)
and `result.check_interval()` to explore a law fitted to your data. Neither check
establishes exchangeability or validates the interval for your population.
