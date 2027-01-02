# Binary rule means with a constant final level

The conditional study is declared in `tests/canonical/level_means/README.md` and has
no registered results yet. In the seven-follower example in
`tests/unit/test_level_mean.py`, the ordinary standard error is about .0201.
The [allowance](../inference.md#a-binary-rule-mean-with-a-constant-final-level)
raises it to .0249 and the interval spans .369 to .466. One follower with weight
40 can raise the width to .280 in the weighted example.

## What the study will check

Each sample enters on its outcomes before fitting. Coverage refers to the original
population mean on those selected samples. The six coverage cells use point logistic
TMLE, pooled five-fold LTMLE, a rule treating half the population, a misspecified
second treatment model, six heavy rows and four followers. Each needs the lower
endpoint of a two-sided exact 99% coverage interval above .92. The half-treated cell
also limits mean width to 2.5 times the ordinary width.

A paired control requires at least eight rescues in 1000 draws and no losses when
plan mass is included. Another requires the ordinary interval's upper coverage endpoint
below .92 on the four-follower law. Cell 0 compares 32 no-hit fits with the parent
byte for byte. It can include both `influence_curve` and `sparse_arm_plugin` statuses.
Every comparison includes the status and support label.

## What to check on your fit

Inspect the treatment and retention probabilities, especially at earlier visits.
If high-risk people seldom follow the rule, the allowance can be too small.
Use `result.assess()` to [check your learners](../nuisance-learners.md#checks-of-one-fits-learners)
and `result.check_interval()` to explore a law fitted to your data. Neither check
establishes exchangeability or validates the interval for your population.
