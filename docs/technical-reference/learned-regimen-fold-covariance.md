# Covariance between folds of a learned regimen

**Provisional design.** No sizing pilot or registered study has run. The
[learned regimen](longitudinal-tmle.md#learned-regimens) targets the average value
of its own fold rules, weighted by fold size. The interval reads experimental even
with the covariance term. No comparator supplies this variance.

The two calibration laws come from the [two-node](method-evidence/learned-regimen-ltmle.md) and
[three-node](method-evidence/learned-regimen-ltmle-three-node.md) studies. Each replication refits the
rules on the training rows and integrates their value under the generating law.
When neither decisions nor intermediate covariates transmit a treatment effect,
all rules have the same value. A bounded continuous response then has ten times
the corresponding binary mean.

The design compares coverage and the mean standard error divided by the standard
deviation of estimation errors. The primary run uses a separate stream of samples.
Other cells vary the effects, fold count, sample size, rarity of treatment,
outcome scale, known treatment and retention probabilities, and censoring.
Reporting cells vary the learners and examine a rare arm with known probabilities.
Two negative controls omit the term or replace its products with squares.

The ordinary coverage denominator includes intervals returned after a pair failed.
The study also counts withheld intervals and refusals by cause and measures plug-in
coverage over all completed fits. Each gated miss requires diagnosis. The
[declaration and driver](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x335_fold_covariance/run.py)
give the provisional sizes and decision rules.

## How to read the study

The primary sample has 2,000 rows and ten folds. It uses its own seeds and the
two-node law with no effect. Its coverage floor is 90%. Bias must lie within
a quarter of the standard deviation of the errors. The standard error must
also pass the study's sanity check.

The other gated cells use 99% intervals for coverage and the standard error
ratio. The lower coverage endpoint must reach 92%. The ratio interval must
lie inside 0.93 to 1.07 except in U8, where the study only reports it.

| Cells | What changes |
| --- | --- |
| P1 and P2 | The two standing calibration laws also have a coverage ceiling of 98%. A ratio interval wholly above one with a lower endpoint at most 1.07 can qualify as conservative when coverage passes. The study records that shortfall separately. |
| U1 to U5 | Two decisions with no effect, small effects or an effect at just one decision |
| U6 and U9 | Three decisions with no effect or a constant small effect |
| U7 and U8 | Five folds with no effect, at 2,000 and 500 rows |
| R1 | Rare treatment at both decisions |
| O1 to O3 | A continuous outcome between zero and ten, known probabilities or no censoring |

More than 2% of attempts without an interval makes a cell red. A gated cell
also needs investigation if more than 2% of the intervals use the fallback.
The study cannot establish that the fit used the right probabilities on the
rare treatment law. An independent regression calculation checks those probabilities.

The [provisional declaration](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/learned_regimen_fold_covariance.py)
sets out what each miss means. The sizing pilot uses separate seeds. It may
change how many samples the study draws. The acceptance limits stay fixed.
