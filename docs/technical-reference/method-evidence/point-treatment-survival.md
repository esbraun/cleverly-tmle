# Point-treatment survival

**Recorded before** the range-logit, MOVER and skew-t interval scales. The committed intervals are
symmetric Wald intervals, while the estimator now forms them on the scale that fits each estimate.
Recomputing the committed bounded level intervals on the range-logit scale turns no passing
coverage-gated verdict red. A MOVER contrast interval is built from those level intervals and is
asymptotically the Wald interval, and the skew-t interval uses a t quantile and a skew term of
order 1/n, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired screen of the first five draws of each
cell at both versions moves each estimate by less than 0.0001 standard errors and a cell's average
standard error by less than 0.01 percent, and changes the coverage of no interval, so the result
stands.

The run also predates a count of the rows behind a Student $t$ that skips curve values of
rounding size ([small-sample scale](../inference.md#small-sample-scale), X327). One replicate of every
phase on both versions moves the multiplier of an interval by at most 3.4e-4 relative, and ten
replicates of the primary phase change no coverage flag, so the result stands.

This study validates longitudinal TMLE on a held design. The design has one baseline treatment,
held over every visit, and it reads one follow-up time and one event code per unit
(`TimeToEvent`). The sections
[one baseline treatment held over the nodes](../longitudinal-tmle.md#one-baseline-treatment-held-over-the-nodes)
and [time-to-event input](../longitudinal-tmle.md#time-to-event-input) state the estimator and its
exact-law evidence.

The law is `make_point_survival`. `W1` is Bernoulli(0.5), `W2` is uniform on `0..3`, and the arm is
binary. The discrete-time hazards depend on the visit, the arm and `W`, and dropout at each visit
depends on the arm and `W`. Every truth is an exact finite sum. Every efficiency bound is the
exact standard deviation of the efficient influence function over the law's support.

The study pairs each fit with R `survtmle` 1.1.1, `method = "mean"` (Benkeser, Carone and Gilbert
2018), on the same samples.

## Three-arm width limits

For the visit-3 risk difference, arms 2 and 0 are the third and the first treatment level in the
data's order. With Wald inference in either direction, each separate terminal outcome regression
may use up to 31 columns with at least 348 effective plan rows and 41 effective events or
non-events, whichever is fewer. The regressions at visits 1 and 2 keep their
[tighter limits](../inference.md#width-of-a-longitudinal-regression).

Every fit in the study had 31 columns at visit 3. No smaller width was tested, and no fit was at
both limits at once. Both limits come from arm 2. Arm 0 never had fewer than 443 plan rows or
63 events. The opposite direction is the same number with its sign changed, and was not studied
separately.

The limits were set so that all but eight of the 1,600 fits qualify. They apply to the difference
alone. The study used an earlier interval calculation. You choose and validate your nuisance
fits with the assessment tools.

## What was compared

| setting | `cleverly` | R `survtmle` |
| --- | --- | --- |
| datasets | 1,600 samples of 2,000 rows for each scenario | the identical rows |
| scenarios | `survival`: five visits, the risks of both arms and their difference at visits 1, 3 and 5. `competing`: four visits and two causes, the incidences and their differences at visits 2 and 4 | the same |
| treatment model | a logistic regression on `W1 + W2` | `glm.trt = "W1 + W2"` |
| censoring model | a logistic regression on the arm, `W1` and `W2` at each visit | one pooled `glm` with one intercept and three slopes for each visit, which factorises by visit into the same model |
| sequential regressions | a quasibinomial regression on `W1 + W2` for each arm. The hazard is logistic in the visit, the arm and `W`, so the iterated means are misspecified on purpose | `glm.ftime = "trt * (W1 + W2)"` |
| targeting | the intercept of each node, with the clever covariate in the loss weight | one logistic fluctuation for each cause on the clever covariate, in one call for each arm (`trtOfInterest`) |
| intervals | pointwise 95% Wald from the influence curve | the same, from the `survtmle` influence curve |

The two targeting submodels differ, but both solve the same equations along different paths. The
paired rows therefore read under the default margins.

The comparator calls `survtmle` once per arm. In a call with both arms, `survtmle` 1.1.1's mean
method builds the observed data's clever covariates from the copy of the data set to the first
arm (`makeWideDataList.R` reads `dataList[[2]]`), so arm 1 is weighted by the censoring survival
predicted under arm 0. Dropout here depends on the arm, so arm 1's fluctuation and influence curve
are wrong after visit 1. The first registered run made that call: its arm-1 standard errors ran 1
to 5 percent below this package's while arm 0 agreed within 0.04 percent, and eight of its arm-1
and contrast rows read `superior` on coverage for that reason. The runner still makes the
both-arm call as a witness, and `reference-witness.csv` compares it with the per-arm calls. Arm 0,
and both arms at visit 1, must agree to fitting tolerance, and arm 1's standard error after visit
1 must differ (`tests/unit/test_point_survival_method_study.py`).

The `initial_estimate` column is not one quantity on the two sides. Here it is the mean of the
node-1 regression, which is fitted on pseudo-outcomes that the later nodes already targeted. The
`survtmle` value is a second call with `Gcomp = TRUE`, which is the fully untargeted recursion. No
verdict reads the column.

Four replications of `competing` (189, 1,008, 1,302 and 1,398) have one sequential regression with
quasi-complete separation. One `W1` cell has no event of one cause at one node, so the coefficient
diverges while the deviance settles. The quasibinomial learner keeps the last iterate with a
warning, as R's `glm` does. The first declared run stopped on replication 189 and published
nothing, and the study re-ran under a fresh declaration.

The study's coverage results do not certify the regression models for another population.
You choose and validate the learners on your data. Use the
[learner checks](../nuisance-learners.md#checks-of-one-fits-learners) to assess calibration
at each visit, even when an interval reads `supported`.

## Accuracy against known truth

The intervals describe Monte Carlo uncertainty. The chosen tolerances limit absolute bias and paired
differences. A pass need not establish relative accuracy or the sign of a small effect.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, death @ t=2]` | difference in cumulative incidence of death between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 2. Target -0.074540. Bias tolerance ±0.003444 probability units. | `cleverly` | -0.000917 to 0.000859 | 0.9387 | 0.9816 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, death @ t=2]` | difference in cumulative incidence of death between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 2. Target -0.074540. Bias tolerance ±0.003443 probability units. | R `survtmle` | -0.000917 to 0.000859 | 0.9387 | 0.9817 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, death @ t=4]` | difference in cumulative incidence of death between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 4. Target -0.130595. Bias tolerance ±0.004516 probability units. | `cleverly` | -0.000931 to 0.0014 | 0.9463 | 0.9951 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, death @ t=4]` | difference in cumulative incidence of death between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 4. Target -0.130595. Bias tolerance ±0.004515 probability units. | R `survtmle` | -0.000930 to 0.0014 | 0.9463 | 0.9952 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, relapse @ t=2]` | difference in cumulative incidence of relapse between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 2. Target -0.004613. Bias tolerance ±0.003883 probability units. | `cleverly` | -0.0012 to 0.000758 | 0.9481 | 0.9765 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, relapse @ t=2]` | difference in cumulative incidence of relapse between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 2. Target -0.004613. Bias tolerance ±0.003883 probability units. | R `survtmle` | -0.0012 to 0.000759 | 0.9481 | 0.9764 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, relapse @ t=4]` | difference in cumulative incidence of relapse between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 4. Target +0.003378. Bias tolerance ±0.005129 probability units. The bias tolerance includes the null. | `cleverly` | -0.0023 to 0.000375 | 0.9463 | 0.9869 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, relapse @ t=4]` | difference in cumulative incidence of relapse between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 4. Target +0.003378. Bias tolerance ±0.005128 probability units. The bias tolerance includes the null. | R `survtmle` | -0.0023 to 0.000374 | 0.9463 | 0.9869 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, death @ t=2]` | cumulative incidence of death under the plan assign arm 0 at baseline and hold it at horizon t = 2. Target +0.131933. Bias tolerance ±0.002872 probability units. | `cleverly` | -0.000915 to 0.000567 | 0.9394 | 0.9781 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, death @ t=2]` | cumulative incidence of death under the plan assign arm 0 at baseline and hold it at horizon t = 2. Target +0.131933. Bias tolerance ±0.002871 probability units. | R `survtmle` | -0.000913 to 0.000568 | 0.9400 | 0.9781 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, death @ t=4]` | cumulative incidence of death under the plan assign arm 0 at baseline and hold it at horizon t = 4. Target +0.241483. Bias tolerance ±0.003673 probability units. | `cleverly` | -0.0017 to 0.000157 | 0.9444 | 0.9888 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, death @ t=4]` | cumulative incidence of death under the plan assign arm 0 at baseline and hold it at horizon t = 4. Target +0.241483. Bias tolerance ±0.003672 probability units. | R `survtmle` | -0.0017 to 0.000158 | 0.9444 | 0.9889 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, relapse @ t=2]` | cumulative incidence of relapse under the plan assign arm 0 at baseline and hold it at horizon t = 2. Target +0.122956. Bias tolerance ±0.002722 probability units. | `cleverly` | -0.000655 to 0.000749 | 0.9481 | 0.9940 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, relapse @ t=2]` | cumulative incidence of relapse under the plan assign arm 0 at baseline and hold it at horizon t = 2. Target +0.122956. Bias tolerance ±0.002722 probability units. | R `survtmle` | -0.000654 to 0.000750 | 0.9487 | 0.9939 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, relapse @ t=4]` | cumulative incidence of relapse under the plan assign arm 0 at baseline and hold it at horizon t = 4. Target +0.225856. Bias tolerance ±0.003597 probability units. | `cleverly` | -0.000362 to 0.0015 | 0.9487 | 0.9831 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, relapse @ t=4]` | cumulative incidence of relapse under the plan assign arm 0 at baseline and hold it at horizon t = 4. Target +0.225856. Bias tolerance ±0.003597 probability units. | R `survtmle` | -0.000360 to 0.0015 | 0.9481 | 0.9832 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, death @ t=2]` | cumulative incidence of death under the plan assign arm 1 at baseline and hold it at horizon t = 2. Target +0.057393. Bias tolerance ±0.001870 probability units. | `cleverly` | -0.000686 to 0.000279 | 0.9444 | 1.0083 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, death @ t=2]` | cumulative incidence of death under the plan assign arm 1 at baseline and hold it at horizon t = 2. Target +0.057393. Bias tolerance ±0.001870 probability units. | R `survtmle` | -0.000684 to 0.000281 | 0.9444 | 1.0082 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, death @ t=4]` | cumulative incidence of death under the plan assign arm 1 at baseline and hold it at horizon t = 4. Target +0.110888. Bias tolerance ±0.002593 probability units. | `cleverly` | -0.0012 to 0.000112 | 0.9525 | 1.0267 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, death @ t=4]` | cumulative incidence of death under the plan assign arm 1 at baseline and hold it at horizon t = 4. Target +0.110888. Bias tolerance ±0.002592 probability units. | R `survtmle` | -0.0012 to 0.000114 | 0.9525 | 1.0265 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, relapse @ t=2]` | cumulative incidence of relapse under the plan assign arm 1 at baseline and hold it at horizon t = 2. Target +0.118343. Bias tolerance ±0.002664 probability units. | `cleverly` | -0.000883 to 0.000491 | 0.9431 | 0.9975 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, relapse @ t=2]` | cumulative incidence of relapse under the plan assign arm 1 at baseline and hold it at horizon t = 2. Target +0.118343. Bias tolerance ±0.002664 probability units. | R `survtmle` | -0.000882 to 0.000492 | 0.9431 | 0.9976 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, relapse @ t=4]` | cumulative incidence of relapse under the plan assign arm 1 at baseline and hold it at horizon t = 4. Target +0.229234. Bias tolerance ±0.003630 probability units. | `cleverly` | -0.0013 to 0.000554 | 0.9537 | 0.9992 | pass |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, relapse @ t=4]` | cumulative incidence of relapse under the plan assign arm 1 at baseline and hold it at horizon t = 4. Target +0.229234. Bias tolerance ±0.003629 probability units. | R `survtmle` | -0.0013 to 0.000555 | 0.9544 | 0.9991 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=1]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 1. Target -0.043564. Bias tolerance ±0.003499 probability units. | `cleverly` | -0.0010 to 0.000776 | 0.9619 | 1.0251 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=1]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 1. Target -0.043564. Bias tolerance ±0.003499 probability units. | R `survtmle` | -0.0010 to 0.000776 | 0.9619 | 1.0248 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=3]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 3. Target -0.106926. Bias tolerance ±0.005467 probability units. | `cleverly` | -0.0015 to 0.0013 | 0.9463 | 0.9948 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=3]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 3. Target -0.106926. Bias tolerance ±0.005465 probability units. | R `survtmle` | -0.0015 to 0.0013 | 0.9463 | 0.9947 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=5]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 5. Target -0.140526. Bias tolerance ±0.006176 probability units. | `cleverly` | -0.0026 to 0.000558 | 0.9450 | 0.9824 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=5]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 5. Target -0.140526. Bias tolerance ±0.006174 probability units. | R `survtmle` | -0.0026 to 0.000559 | 0.9450 | 0.9825 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=1]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 1. Target +0.132559. Bias tolerance ±0.002645 probability units. | `cleverly` | -0.000572 to 0.000792 | 0.9637 | 1.0474 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=1]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 1. Target +0.132559. Bias tolerance ±0.002645 probability units. | R `survtmle` | -0.000572 to 0.000792 | 0.9637 | 1.0471 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=3]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 3. Target +0.366560. Bias tolerance ±0.004013 probability units. | `cleverly` | -0.0010 to 0.0011 | 0.9569 | 0.9999 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=3]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 3. Target +0.366560. Bias tolerance ±0.004012 probability units. | R `survtmle` | -0.0010 to 0.0010 | 0.9569 | 1.0000 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=5]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 5. Target +0.557201. Bias tolerance ±0.004205 probability units. | `cleverly` | -0.000624 to 0.0015 | 0.9506 | 1.0061 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=5]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 5. Target +0.557201. Bias tolerance ±0.004204 probability units. | R `survtmle` | -0.000628 to 0.0015 | 0.9506 | 1.0065 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=1]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 1. Target +0.088995. Bias tolerance ±0.002346 probability units. | `cleverly` | -0.000622 to 0.000589 | 0.9406 | 0.9728 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=1]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 1. Target +0.088995. Bias tolerance ±0.002346 probability units. | R `survtmle` | -0.000622 to 0.000588 | 0.9406 | 0.9725 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=3]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 3. Target +0.259634. Bias tolerance ±0.003743 probability units. | `cleverly` | -0.0011 to 0.000850 | 0.9475 | 0.9878 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=3]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 3. Target +0.259634. Bias tolerance ±0.003742 probability units. | R `survtmle` | -0.0011 to 0.000849 | 0.9475 | 0.9877 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=5]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 5. Target +0.416675. Bias tolerance ±0.004443 probability units. | `cleverly` | -0.0017 to 0.000572 | 0.9469 | 0.9879 | pass |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=5]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 5. Target +0.416675. Bias tolerance ±0.004442 probability units. | R `survtmle` | -0.0017 to 0.000569 | 0.9475 | 0.9876 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `survtmle` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, death @ t=2]` | difference in cumulative incidence of death between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 2. Target -0.074540. Paired tolerance ±0.002066 probability units. Monte Carlo interval -0.000003 to 0.000002. | -3.898e-07 | 0.000189 | 1.0005 | 0 | different estimator | 0.000150 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, death @ t=4]` | difference in cumulative incidence of death between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 4. Target -0.130595. Paired tolerance ±0.002709 probability units. Monte Carlo interval -0.000006 to 0.000003. | -0.000001 | 0.000393 | 1.0005 | 0 | different estimator | 0.000184 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, relapse @ t=2]` | difference in cumulative incidence of relapse between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 2. Target -0.004613. Paired tolerance ±0.002330 probability units. Monte Carlo interval -0.000003 to 0.000002. | -4.354e-07 | 0.000187 | 1.0003 | 0 | different estimator | 0.000285 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `ate_regimen[arm1 vs arm0, relapse @ t=4]` | difference in cumulative incidence of relapse between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 4. Target +0.003378. Paired tolerance ±0.003077 probability units. Monte Carlo interval -0.000004 to 0.000006. | 6.353e-07 | 0.000206 | 1.0004 | 0 | different estimator | 0.000318 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, death @ t=2]` | cumulative incidence of death under the plan assign arm 0 at baseline and hold it at horizon t = 2. Target +0.131933. Paired tolerance ±0.001723 probability units. Monte Carlo interval -0.000004 to 5.500e-07. | -0.000002 | 0.000896 | 1.0004 | -0.000625 | different estimator | 0.000153 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, death @ t=4]` | cumulative incidence of death under the plan assign arm 0 at baseline and hold it at horizon t = 4. Target +0.241483. Paired tolerance ±0.002203 probability units. Monte Carlo interval -0.000005 to 0.000003. | -0.000001 | 0.000496 | 1.0005 | 0 | different estimator | 0.000195 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, relapse @ t=2]` | cumulative incidence of relapse under the plan assign arm 0 at baseline and hold it at horizon t = 2. Target +0.122956. Paired tolerance ±0.001633 probability units. Monte Carlo interval -0.000003 to 0.000001. | -7.539e-07 | 0.000462 | 1.0003 | -0.000625 | different estimator | 0.000291 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm0, relapse @ t=4]` | cumulative incidence of relapse under the plan assign arm 0 at baseline and hold it at horizon t = 4. Target +0.225856. Paired tolerance ±0.002158 probability units. Monte Carlo interval -0.000005 to 0.000002. | -0.000002 | 0.000877 | 1.0004 | 0.000625 | different estimator | 0.000205 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, death @ t=2]` | cumulative incidence of death under the plan assign arm 1 at baseline and hold it at horizon t = 2. Target +0.057393. Paired tolerance ±0.001122 probability units. Monte Carlo interval -0.000003 to -4.503e-07. | -0.000002 | 0.0017 | 1.0004 | 0 | different estimator | 0.000172 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, death @ t=4]` | cumulative incidence of death under the plan assign arm 1 at baseline and hold it at horizon t = 4. Target +0.110888. Paired tolerance ±0.001555 probability units. Monte Carlo interval -0.000005 to 3.296e-07. | -0.000002 | 0.0014 | 1.0004 | 0 | different estimator | 0.000223 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, relapse @ t=2]` | cumulative incidence of relapse under the plan assign arm 1 at baseline and hold it at horizon t = 2. Target +0.118343. Paired tolerance ±0.001598 probability units. Monte Carlo interval -0.000003 to 9.971e-07. | -0.000001 | 0.000744 | 1.0005 | 0 | different estimator | 0.000178 vs 0.0500 | equivalent |
| four visits, two competing causes, a held binary treatment, visit dropout | `cif_regimen[arm1, relapse @ t=4]` | cumulative incidence of relapse under the plan assign arm 1 at baseline and hold it at horizon t = 4. Target +0.229234. Paired tolerance ±0.002178 probability units. Monte Carlo interval -0.000005 to 0.000002. | -0.000001 | 0.000578 | 1.0004 | -0.000625 | different estimator | 0.000561 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=1]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 1. Target -0.043564. Paired tolerance ±0.002099 probability units. Monte Carlo interval -1.558e-07 to 2.436e-07. | 4.390e-08 | 0.000021 | 1.0000 | 0 | different estimator | 0.000019 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=3]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 3. Target -0.106926. Paired tolerance ±0.003280 probability units. Monte Carlo interval -0.000005 to 0.000006. | 3.167e-07 | 0.000097 | 1.0004 | 0 | different estimator | 0.000247 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `ate_regimen[arm1 vs arm0 @ t=5]` | difference in cumulative risk between the plans "assign arm 1 at baseline and hold it" against "assign arm 0 at baseline and hold it" at horizon t = 5. Target -0.140526. Paired tolerance ±0.003705 probability units. Monte Carlo interval -0.000008 to 0.000005. | -0.000002 | 0.000422 | 1.0005 | 0 | different estimator | 0.000219 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=1]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 1. Target +0.132559. Paired tolerance ±0.001587 probability units. Monte Carlo interval -1.859e-07 to 1.881e-07. | 1.083e-09 | 6.822e-07 | 1.0000 | 0 | different estimator | 0.000023 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=3]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 3. Target +0.366560. Paired tolerance ±0.002407 probability units. Monte Carlo interval -0.000003 to 0.000004. | 4.473e-07 | 0.000186 | 1.0004 | 0 | different estimator | 0.000215 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm0 @ t=5]` | cumulative risk under the plan assign arm 0 at baseline and hold it at horizon t = 5. Target +0.557201. Paired tolerance ±0.002523 probability units. Monte Carlo interval -6.135e-07 to 0.000009. | 0.000004 | 0.0016 | 1.0006 | 0 | different estimator | 0.000894 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=1]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 1. Target +0.088995. Paired tolerance ±0.001408 probability units. Monte Carlo interval -3.921e-08 to 1.292e-07. | 4.498e-08 | 0.000032 | 1.0000 | 0 | different estimator | 0.000510 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=3]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 3. Target +0.259634. Paired tolerance ±0.002245 probability units. Monte Carlo interval -0.000003 to 0.000004. | 7.640e-07 | 0.000340 | 1.0004 | 0 | different estimator | 0.000449 vs 0.0500 | equivalent |
| five visits, a binary baseline treatment held over every node, visit dropout | `risk_regimen[arm1 @ t=5]` | cumulative risk under the plan assign arm 1 at baseline and hold it at horizon t = 5. Target +0.416675. Paired tolerance ±0.002665 probability units. Monte Carlo interval -0.000002 to 0.000007. | 0.000002 | 0.000929 | 1.0004 | -0.000625 | different estimator | 0.000682 vs 0.0500 | equivalent |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `clustered_inference` | `clustered_t5__cluster_robust` | positive | arm-0 risk at visit 5, 25 clusters of 80 that share W: in-sample LTMLE (one fold) with a cluster-robust interval for that risk | SE-ratio and coverage intervals both stay inside their calibration bands | coverage 0.9385 to 0.9662, SE ratio 0.9560 to 1.0478, paired coverage gain 0.0838 to 0.1237 | pass |
| `clustered_inference` | `clustered_t5__iid_control` | control | arm-0 risk at visit 5, 25 clusters of 80 that share W: the identical rows, point estimates, and influence curves treated as independent | the SE-ratio upper endpoint must not exceed the declared IID-control ceiling | coverage 0.8263 to 0.8728, SE ratio 0.7084 to 0.7747, paired coverage gain 0.0838 to 0.1237 | pass |
| `double_robustness` | `survival_t5__both_correct` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: both the outcome regression and the treatment mechanism are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0011 to 0.0026, margin 0.0062, SE ratio 0.9769 | pass |
| `double_robustness` | `survival_t5__both_wrong` | control | difference of arm 1 and arm 0 at visit 5, five-visit held law: both nuisances are misspecified | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.0316 to 0.0352, margin 0.0061, SE ratio 0.9909 | pass |
| `double_robustness` | `survival_t5__mechanism_correct` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: only the treatment and censoring mechanisms are correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0016 to 0.0020, margin 0.0061, SE ratio 1.0083 | pass |
| `double_robustness` | `survival_t5__outcome_correct` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: only the outcome regression is correctly specified | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0024 to 0.0012, margin 0.0062, SE ratio 0.9626 | pass |
| `interval_calibration` | `competing_t4__correctly_specified` | positive | difference in the death incidence at visit 4, two causes: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9421 to 0.9689, SE ratio 0.9662 to 1.0596, empirical efficiency ratio 0.9429 to 1.0341, reported efficiency ratio 0.9976 to 1.0008 | pass |
| `interval_calibration` | `competing_t4__noise_control` | control | difference in the death incidence at visit 4, two causes: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8039 to 0.8529, SE ratio 0.6808 to 0.7449, empirical efficiency ratio 1.3415 to 1.4677, reported efficiency ratio 0.9976 to 1.0008 | pass |
| `interval_calibration` | `competing_t4__shrunken_se_control` | control | difference in the death incidence at visit 4, two causes: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8078 to 0.8564, SE ratio 0.6775 to 0.7423, empirical efficiency ratio 0.9421 to 1.0325, reported efficiency ratio 0.6983 to 0.7005 | pass |
| `interval_calibration` | `continuous_t4__correctly_specified` | positive | difference at grid time 3, exponential event time, visit dropout: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9293 to 0.9592, SE ratio 0.9411 to 1.0294, empirical efficiency ratio 0.9708 to 1.0618, reported efficiency ratio 0.9986 to 1.0000 | pass |
| `interval_calibration` | `continuous_t4__noise_control` | control | difference at grid time 3, exponential event time, visit dropout: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8012 to 0.8505, SE ratio 0.6567 to 0.7199, empirical efficiency ratio 1.3880 to 1.5217, reported efficiency ratio 0.9986 to 1.0000 | pass |
| `interval_calibration` | `continuous_t4__shrunken_se_control` | control | difference at grid time 3, exponential event time, visit dropout: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7888 to 0.8393, SE ratio 0.6588 to 0.7212, empirical efficiency ratio 0.9702 to 1.0616, reported efficiency ratio 0.6990 to 0.7000 | pass |
| `interval_calibration` | `end_of_study__correctly_specified` | positive | held end-of-study difference after two censoring nodes: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9307 to 0.9603, SE ratio 0.9306 to 1.0218, empirical efficiency ratio 0.9786 to 1.0746, reported efficiency ratio 0.9993 to 1.0005 | pass |
| `interval_calibration` | `end_of_study__noise_control` | control | held end-of-study difference after two censoring nodes: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8111 to 0.8594, SE ratio 0.6739 to 0.7385, empirical efficiency ratio 1.3542 to 1.4837, reported efficiency ratio 0.9993 to 1.0005 | pass |
| `interval_calibration` | `end_of_study__shrunken_se_control` | control | held end-of-study difference after two censoring nodes: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7914 to 0.8417, SE ratio 0.6516 to 0.7139, empirical efficiency ratio 0.9805 to 1.0742, reported efficiency ratio 0.6995 to 0.7004 | pass |
| `interval_calibration` | `rmst_5__correctly_specified` | positive | RMST difference up to visit 5, five-visit held law: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9429 to 0.9546, SE ratio 0.9842 to 1.0206, empirical efficiency ratio 0.9795 to 1.0156, reported efficiency ratio 0.9993 to 1.0001 | pass |
| `interval_calibration` | `rmst_5__noise_control` | control | RMST difference up to visit 5, five-visit held law: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8262 to 0.8458, SE ratio 0.6983 to 0.7248, empirical efficiency ratio 1.3793 to 1.4316, reported efficiency ratio 0.9993 to 1.0002 | pass |
| `interval_calibration` | `rmst_5__shrunken_se_control` | control | RMST difference up to visit 5, five-visit held law: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8226 to 0.8423, SE ratio 0.6885 to 0.7144, empirical efficiency ratio 0.9794 to 1.0164, reported efficiency ratio 0.6995 to 0.7001 | pass |
| `interval_calibration` | `survival_t5__correctly_specified` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9416 to 0.9534, SE ratio 0.9774 to 1.0144, empirical efficiency ratio 0.9857 to 1.0229, reported efficiency ratio 0.9996 to 1.0002 | pass |
| `interval_calibration` | `survival_t5__noise_control` | control | difference of arm 1 and arm 0 at visit 5, five-visit held law: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8181 to 0.8380, SE ratio 0.6835 to 0.7098, empirical efficiency ratio 1.4086 to 1.4628, reported efficiency ratio 0.9996 to 1.0002 | pass |
| `interval_calibration` | `survival_t5__shrunken_se_control` | control | difference of arm 1 and arm 0 at visit 5, five-visit held law: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8196 to 0.8395, SE ratio 0.6840 to 0.7097, empirical efficiency ratio 0.9862 to 1.0231, reported efficiency ratio 0.6997 to 0.7001 | pass |
| `interval_calibration` | `three_arm_t3__correctly_specified` | positive | difference of arm 2 and arm 0 at visit 3, three arms with L_t: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9314 to 0.9608, SE ratio 0.9513 to 1.0400, empirical efficiency ratio 0.9610 to 1.0509, reported efficiency ratio 0.9986 to 1.0004 | pass |
| `interval_calibration` | `three_arm_t3__noise_control` | control | difference of arm 2 and arm 0 at visit 3, three arms with L_t: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8045 to 0.8535, SE ratio 0.6770 to 0.7410, empirical efficiency ratio 1.3486 to 1.4764, reported efficiency ratio 0.9986 to 1.0004 | pass |
| `interval_calibration` | `three_arm_t3__shrunken_se_control` | control | difference of arm 2 and arm 0 at visit 3, three arms with L_t: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.7888 to 0.8393, SE ratio 0.6661 to 0.7270, empirical efficiency ratio 0.9627 to 1.0506, reported efficiency ratio 0.6990 to 0.7003 | pass |
| `interval_calibration` | `weighted_t5__correctly_specified` | positive | difference at visit 5 under the weight 1 + W1 / 2: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9421 to 0.9689, SE ratio 0.9807 to 1.0762, empirical efficiency ratio 0.9300 to 1.0204, reported efficiency ratio 1.0000 to 1.0015 | **fail** |
| `interval_calibration` | `weighted_t5__noise_control` | control | difference at visit 5 under the weight 1 + W1 / 2: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8085 to 0.8570, SE ratio 0.6797 to 0.7429, empirical efficiency ratio 1.3471 to 1.4722, reported efficiency ratio 0.9999 to 1.0014 | pass |
| `interval_calibration` | `weighted_t5__shrunken_se_control` | control | difference at visit 5 under the weight 1 + W1 / 2: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8197 to 0.8670, SE ratio 0.6875 to 0.7533, empirical efficiency ratio 0.9299 to 1.0187, reported efficiency ratio 0.7000 to 0.7010 | pass |
| `power` | `survival_t5__alternative` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: the same test applied to a law with a real effect | rejection lower bound clears the minimum power | rejection 1, 0.9934 to 1 | pass |
| `root_n_and_efficiency` | `survival_t5__n_1000` | control | difference of arm 1 and arm 0 at visit 5, five-visit held law: bias, coverage and SE calibration at n = 1,000 | coverage interval lies below nominal or clears the declared floor | bias -0.0010, coverage 0.9462 to 0.9805, SE ratio 1.0472 | pass |
| `root_n_and_efficiency` | `survival_t5__n_2000` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000173, coverage 0.9311 to 0.9708, SE ratio 0.9952 | pass |
| `root_n_and_efficiency` | `survival_t5__n_8000` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias -0.000019, coverage 0.9401 to 0.9767, SE ratio 1.0043 | pass |
| `root_n_rate` | `survival_t5__empirical_sd` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5236 to -0.4440 | pass |
| `root_n_rate` | `survival_t5__reported_se` | positive | difference of arm 1 and arm 0 at visit 5, five-visit held law: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5007 to -0.4993 | pass |
| `simultaneous_coverage` | `all_reported__pointwise_joint_control` | control | every parameter the calibration fit reports: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.6526 to 0.6775 | pass |
| `simultaneous_coverage` | `all_reported__simultaneous_band` | positive | every parameter the calibration fit reports: the max-t multiplier band over every estimand the law reports, from the same-row centered influence curves | joint coverage interval inside the calibration coverage band | joint coverage 0.9453 to 0.9567 | pass |
<!-- /generated -->

The positive cells fit the saturated cell means, which are correct on these finite laws. Each
calibration label reads one estimand on one law.

| label | estimand |
| --- | --- |
| `survival_t5` | the difference of the two arm risks at visit 5 |
| `rmst_5` | the difference of the restricted mean survival times at visit 5, on the `survival_t5` fits |
| `competing_t4` | the difference of the death incidences at visit 4 |
| `three_arm_t3` | arm 2 against arm 0 at visit 3, with a binary covariate measured at each visit, on the wide layout |
| `continuous_t4` | the difference at grid time 3, with an exponential event time binned onto the grid |
| `end_of_study` | the difference of the held end-of-study means after two censoring nodes |
| `weighted_t5` | the visit-5 difference on the law tilted by the weight `1 + W1 / 2` |
| `clustered_t5` | the arm-0 risk at visit 5 on 25 clusters of 80 rows that share `W` |

The `weighted_t5__correctly_specified` calibration cell is red on its SE-ratio band. The SE ratio
is 1.027, and its 99% interval is 0.981 to 1.076 against an upper bound of 1.07. The coverage is
0.957. The reported standard error is the weighted efficiency bound to 0.07% (ratio 1.0007). The
empirical spread is 2.5% below the bound, and its interval, 0.930 to 1.020, contains the bound.

The diagnostic
[`tests/diagnostics/x13_weighted_calibration/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x13_weighted_calibration)
refits the cell on 1,000 fresh draws, and its module records the seeds and the command. It reads
an SE ratio of 1.022, inside the band, an empirical efficiency ratio of 0.979, a reported
efficiency ratio of 1.000 and a coverage of 0.957. The diagnosis finds no defect: at 1,600
replications the interval reaches past the band from a point of 1.027. By the declared route the
cell stays red under `reporting`, with the owner row `X13-finite-sample`.

On the five-visit unit grid, `rmst_5` measured the Wald interval for the RMST difference up to
visit 5, static arm 1 minus arm 0. For an eligible in-sample `LTMLE` fit with treatment held from
baseline, `G14.survival` supports that difference (`restricted_mean_difference`) whether computed
with `result.rmst(arm, 5, versus=reference)` or stored by
`RegimeContrast(..., restricted_horizons=(5,))`. Reversing the arms negates the difference and
exchanges the interval endpoints after negation. The same reflection gives the difference in
restricted mean time lost with one event type.

Stopping at visit 4 omits the visit-4 risk difference from the sum, changing its variance in
general. Other cut-offs, other grid spacings and percentile intervals lack calibration here.
The same holds for the risks: rows whose cells scored the visit-5 difference alone, such as `G15`,
support that difference and leave each arm's risk `experimental`
([targets](../longitudinal-tmle.md#which-estimates-a-support-row-covers)).
Each arm's own RMST also reads `experimental` because a bias common to both arms cancels in
the difference.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1600 | primary replications per scenario |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 42 | implementation-estimand tests against the truth |
| `independent_tests_passed` | 42 | of those, passing |
| `paired_tests_total` | 21 | paired comparisons with `survtmle` |
| `paired_tests_passed` | 21 | of those, passing |
| `property_cells_total` | 35 | repeated-sampling property cells |
| `property_cells_passed` | 34 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0538 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9387 | lowest measured primary-study coverage |
| `min_se_ratio_ci_lower` | 0.9281 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0992 | highest bootstrap primary SE-ratio endpoint |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | lower limit for the coverage interval of positive `interval_calibration`, `clustered_inference` and `simultaneous_coverage` cells |
| `margin:calibration_coverage_upper` | 0.9800 | upper limit for the coverage interval of positive `interval_calibration`, `clustered_inference` and `simultaneous_coverage` cells |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:calibration_se_ratio_lower` | 0.9300 | lower limit for the SE ratio interval of positive `interval_calibration` and `clustered_inference` cells |
| `margin:calibration_se_ratio_upper` | 1.0700 | upper limit for the SE ratio interval of positive `interval_calibration` and `clustered_inference` cells |
| `margin:clustered_coverage_gain` | 0.0300 | paired coverage-gain floor |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:efficiency_ratio_lower` | 0.9000 | efficiency-ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | efficiency-ratio upper bound |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:iid_control_se_ceiling` | 0.8000 | IID-control SE-ratio ceiling |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:type_i_ceiling` | 0.1000 | the rate a positive cell must bound and a control must exceed |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 16 | the same bound, in primary replications |
| `margin:reference_failure_bound` | 0.0100 | declared share of replications a cell of R `survtmle` may lose to a recordable fitting failure |
| `margin:reference_failures_allowed` | 16 | the same bound, in primary replications |

## Limitations

| limit | what it means for use |
| --- | --- |
| one baseline treatment on finite laws | the evidence covers binary and three-arm baseline treatments on discrete covariates. A continuous dose has fast-tier evidence only |
| the paired rows are not an exactness check | the targeting submodels differ by construction, so the pairs read under the default margins |
| per-horizon targeting | each horizon has its own backward pass, so the curve is not constrained to be monotone. [Hazard-based survival targeting](../longitudinal-tmle.md#hazard-based-survival-targeting) covers hazard-based and whole-curve targeting |
| discrete time | a continuous event time is binned onto a declared grid. The `continuous_t4` cell measures the binned parameter, not a continuous-time one |
| one calibration cell is red under `reporting` | the `weighted_t5` SE-ratio interval reaches past its band. The reported standard error equals the efficiency bound. The `X13-finite-sample` owner holds it |
| `survtmle`'s `bounds=` | paired in the [node-bounds study](survival-node-bounds.md), whose comparison with R `survtmle` 1.1.1 passes |

## Scope of the checks

Only the weighted five-visit calibration missed the SE ratio criterion (0.9807 to 1.0762). The
ordinary fit passed. The in-sample three-arm calibration checked only the visit 3 difference of
arm 2 minus arm 0. Weighted, continuous-time and end-of-study differences give no separate
arm-risk evidence.

For the visit-3 Wald risk difference between arms 2 and 0 in either direction (third and first
treatment levels in data order), each separate terminal outcome regression may use up to 31
columns with at least 348 effective plan rows and 41 effective events or non-events, whichever is
fewer. The regressions at visits 1 and 2 keep their tighter limits.

The three-arm study measured 2 minus 0 on simulated samples of 2,000 people. Every fit in the
study had 31 columns at visit 3. No smaller width was tested, and no fit was at both limits at
once. Both limits come from arm 2. Arm 0 never had fewer than 443 plan rows or 63 events. The
opposite direction is the same number with its sign changed, and was not studied separately.

Eight of the 1,600 fits fell outside these limits. The exception concerns the contrast alone and
used an earlier interval calculation.

For the clustered survival fits, the study used at least 25 equal clusters with equal total
weights.

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/point_survival/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. Run `python -m tests.canonical.point_survival.regenerate` to regenerate the artifacts. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/point_survival/replicates.parquet)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/point_survival/properties.csv)
carry every published row.
