# The width of in-sample outcome regressions

**Recorded before** X313, the new arm interval of a clustered estimate. A paired probe of 200 draws
moves the mean standard error of a clustered cell by factors of 0.953 to 1, and the forecast turns no
interval verdict red, so the result stands. The
[recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

X426 can widen binary mean, difference and ratio intervals with missing outcomes.
The exploratory width ratio of .984228 was below 1.07.
X441 can further widen an arm interval for a group without responses.
The missing-outcome arm intervals are diagnostic.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). 646 committed draws were fitted at both versions:
600 ordinary ones, 300 of each cell read, and 46 chosen because they may come near the floor. The
change moves 1 of the chosen ones and no ordinary one, and shifts an estimate by less than 0.0001
standard errors. No sampled interval changes whether it covers, so the result stands.

The run also predates the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 1e-13 relative, so the result stands.

This study measures how many columns the outcome regression of an in-sample point TMLE
(`cross_fit=False`) may hold before its 95% interval is too narrow. It checks the
limits of the support label: one column per 50 effective rows or clusters, and .20 columns per
cluster where treatment shares do not differ between clusters. The first limit comes from the
formula for the loss, not from this study. [Width of an in-sample outcome
model](../inference.md#width-of-an-in-sample-outcome-model) states the rule and its derivation.

**No canonical implementation is compared.** The interval is the package's own, and each cell is read
against an exact truth. A zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| fit | `TMLE(cross_fit=False)` with one parametric outcome learner, every other option at its default |
| laws | independent standard normal covariates that enter through their scaled sum, or a decaying spectrum for ridge; clusters of 20 rows with a random mean each |
| outcome regressions | correctly specified, or a constant arm difference with irrelevant covariates in the clustered laws; unpenalized least squares or logistic regression, except in the ridge designs |
| mechanisms | the treated share in the randomized designs, and a logistic regression on every covariate in `confounded`, `skedastic`, `mechanism`, `learned_rule` and the clustered designs at a limit |
| designs inside or at a limit | 22, of which 19 at or near one, from 800 to 8,000 rows and from 40 to 200 clusters, R = 20,000 each |
| designs past a limit | 7 controls, R = 8,000 each, and 2 reported ridge designs |
| truth | closed form or Gauss-Hermite quadrature; for the learned rule, the value of the rule that each replicate learned |
| primary budget | 2,800 replications of `logistic_1k` for the ATE and both arm means, on their own stream |
| calibration budget | the pooled rule of `tests/studies/repeated_sizing.py` on a pilot of 2,000 to 12,000 draws a design (`tests/studies/in_sample_design_width_pilot.csv`) |
| seeds | `seed=20267752` and `resampling_seed=20267753` |
| policy | gated: no red result was predicted |

The laws, designs, budgets, controls and seeds were fixed before the run.
`tests/unit/test_in_sample_design_width_design.py` recomputes the truths, the counted columns, the
matched rows and the pass probabilities. The reading of a red cell was declared in
`tests/canonical/in_sample_design_width/regenerate.py`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a correct logistic regression, 20 columns on 1,000 rows, treatment randomized to half the rows | `ate` | average treatment effect | `cleverly` | -0.0011 to 0.0017 | 0.9525 | 0.9975 | pass |
| a correct logistic regression, 20 columns on 1,000 rows, treatment randomized to half the rows | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.0017 to 0.000357 | 0.9571 | 0.9973 | pass |
| a correct logistic regression, 20 columns on 1,000 rows, treatment randomized to half the rows | `ey1` | counterfactual mean under treatment | `cleverly` | -0.0014 to 0.000688 | 0.9525 | 1.0070 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | at each limit, are the SE-ratio interval inside 0.93 to 1.07, the coverage interval inside 0.92 to 0.98 and the standardized bias inside $\pm 0.25$ | `narrow_past_limit`: six designs past the limit must read an SE ratio below 0.93 or 0.95 |
| `learned_rule_bias` | is a rule that is learned and scored on the same rows biased upward past its studied width | the bias interval must lie above 0.25 SD |
| `label_supported`, `inside_limit` | does the label keep at least 99% of the draws at a limit | the designs of `names_width` |
| `names_width` | does the label name the width on every draw past a limit | the designs of `inside_limit` |
| `arm_means`, `penalty_contrast` | readings with no verdict: the arm means at the limits, and two ridge penalties at a quarter of a column per row | none |

Where a design fixes its units, the three label families read the same answer on every draw. There they
test the reader of the width and not a statistical claim.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `arm_means` | `by_arm_2k__ey0` | diagnostic | a logistic regression in each arm, 18 columns on 2,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9412 to 0.9495, SE ratio 0.9852 | reported |
| `arm_means` | `by_arm_2k__ey1` | diagnostic | a logistic regression in each arm, 18 columns on 2,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9450 to 0.9530, SE ratio 0.9975 | reported |
| `arm_means` | `by_row_100__ey0` | diagnostic | 20 columns on 100 clusters of 20 rows, treatment randomized by row: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9434 to 0.9515, SE ratio 1.0057 | reported |
| `arm_means` | `by_row_100__ey1` | diagnostic | 20 columns on 100 clusters of 20 rows, treatment randomized by row: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9465 to 0.9544, SE ratio 1.0108 | reported |
| `arm_means` | `confounded_4k__ey0` | diagnostic | a correct logistic regression and a fitted logistic mechanism under confounding, 80 columns on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9474 to 0.9553, SE ratio 1.0069 | reported |
| `arm_means` | `confounded_4k__ey1` | diagnostic | a correct logistic regression and a fitted logistic mechanism under confounding, 80 columns on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9469 to 0.9548, SE ratio 0.9997 | reported |
| `arm_means` | `confounded_8k__ey0` | diagnostic | a correct logistic regression and a fitted logistic mechanism under confounding, 160 columns on 8,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9478 to 0.9557, SE ratio 1.0055 | reported |
| `arm_means` | `confounded_8k__ey1` | diagnostic | a correct logistic regression and a fitted logistic mechanism under confounding, 160 columns on 8,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9458 to 0.9538, SE ratio 0.9949 | reported |
| `arm_means` | `logistic_1k__ey0` | diagnostic | a correct logistic regression, 20 columns on 1,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9483 to 0.9561, SE ratio 1.0065 | reported |
| `arm_means` | `logistic_1k__ey1` | diagnostic | a correct logistic regression, 20 columns on 1,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9453 to 0.9533, SE ratio 0.9895 | reported |
| `arm_means` | `logistic_4k__ey0` | diagnostic | a correct logistic regression, 80 columns on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9424 to 0.9506, SE ratio 0.9854 | reported |
| `arm_means` | `logistic_4k__ey1` | diagnostic | a correct logistic regression, 80 columns on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9420 to 0.9503, SE ratio 0.9899 | reported |
| `arm_means` | `logistic_8k__ey0` | diagnostic | a correct logistic regression, 160 columns on 8,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9442 to 0.9523, SE ratio 0.9819 | reported |
| `arm_means` | `logistic_8k__ey1` | diagnostic | a correct logistic regression, 160 columns on 8,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9429 to 0.9511, SE ratio 0.9835 | reported |
| `arm_means` | `mechanism_4k__ey0` | diagnostic | a constant outcome model and a mechanism with 200 columns on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9502 to 0.9578, SE ratio 1.0101 | reported |
| `arm_means` | `mechanism_4k__ey1` | diagnostic | a constant outcome model and a mechanism with 200 columns on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9469 to 0.9548, SE ratio 1.0028 | reported |
| `arm_means` | `missing_2k__ey0` | diagnostic | a correct logistic regression with outcomes missing at random, 22 columns on 2,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9420 to 0.9502, SE ratio 0.9812 | reported |
| `arm_means` | `missing_2k__ey1` | diagnostic | a correct logistic regression with outcomes missing at random, 22 columns on 2,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9469 to 0.9548, SE ratio 0.9936 | reported |
| `arm_means` | `narrow_logistic_1k__ey0` | diagnostic | a correct logistic regression, 3 columns on 1,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9450 to 0.9530, SE ratio 0.9977 | reported |
| `arm_means` | `narrow_logistic_1k__ey1` | diagnostic | a correct logistic regression, 3 columns on 1,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9453 to 0.9534, SE ratio 1.0010 | reported |
| `arm_means` | `narrow_ols_1k__ey0` | diagnostic | least squares, 3 columns on 1,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9444 to 0.9525, SE ratio 0.9996 | reported |
| `arm_means` | `narrow_ols_1k__ey1` | diagnostic | least squares, 3 columns on 1,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9468 to 0.9548, SE ratio 1.0092 | reported |
| `arm_means` | `ols_1k__ey0` | diagnostic | least squares, 20 columns on 1,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9465 to 0.9544, SE ratio 1.0037 | reported |
| `arm_means` | `ols_1k__ey1` | diagnostic | least squares, 20 columns on 1,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9457 to 0.9537, SE ratio 1.0019 | reported |
| `arm_means` | `ols_4k__ey0` | diagnostic | least squares, 80 columns on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9449 to 0.9529, SE ratio 0.9960 | reported |
| `arm_means` | `ols_4k__ey1` | diagnostic | least squares, 80 columns on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9461 to 0.9540, SE ratio 0.9976 | reported |
| `arm_means` | `products_4k__ey0` | diagnostic | a logistic regression with treatment-by-covariate products and a tenth of the rows treated, 7 columns within each treatment group, on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9462 to 0.9541, SE ratio 1.0036 | reported |
| `arm_means` | `products_4k__ey1` | diagnostic | a logistic regression with treatment-by-covariate products and a tenth of the rows treated, 7 columns within each treatment group, on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9436 to 0.9518, SE ratio 0.9797 | reported |
| `arm_means` | `quadratic_4k__ey0` | diagnostic | a logistic regression on every square and product of 7 covariates, 35 columns within each treatment group, on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9433 to 0.9515, SE ratio 0.9906 | reported |
| `arm_means` | `quadratic_4k__ey1` | diagnostic | a logistic regression on every square and product of 7 covariates, 35 columns within each treatment group, on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9454 to 0.9534, SE ratio 0.9956 | reported |
| `arm_means` | `ridge_1k__ey0` | diagnostic | ridge regression on a decaying spectrum, 20 columns on 1,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9469 to 0.9548, SE ratio 0.9982 | reported |
| `arm_means` | `ridge_1k__ey1` | diagnostic | ridge regression on a decaying spectrum, 20 columns on 1,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9464 to 0.9544, SE ratio 0.9945 | reported |
| `arm_means` | `site_100__ey0` | diagnostic | 20 columns on 100 clusters of 20 rows whose treatment shares differ too little for the test to see: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9464 to 0.9544, SE ratio 1.0096 | reported |
| `arm_means` | `site_100__ey1` | diagnostic | 20 columns on 100 clusters of 20 rows whose treatment shares differ too little for the test to see: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9441 to 0.9523, SE ratio 1.0029 | reported |
| `arm_means` | `skedastic_4k__ey0` | diagnostic | least squares with error variance and treatment share that depend on the covariates, 80 columns on 4,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9472 to 0.9551, SE ratio 1.0073 | reported |
| `arm_means` | `skedastic_4k__ey1` | diagnostic | least squares with error variance and treatment share that depend on the covariates, 80 columns on 4,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9549 to 0.9622, SE ratio 1.0155 | reported |
| `arm_means` | `weighted_2k__ey0` | diagnostic | a correct logistic regression with sampling weights, 31 columns on 2,000 rows: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9458 to 0.9538, SE ratio 0.9909 | reported |
| `arm_means` | `weighted_2k__ey1` | diagnostic | a correct logistic regression with sampling weights, 31 columns on 2,000 rows: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9459 to 0.9539, SE ratio 0.9923 | reported |
| `arm_means` | `whole_200__ey0` | diagnostic | 4 columns on 200 clusters treated whole: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9469 to 0.9548, SE ratio 1.0155 | reported |
| `arm_means` | `whole_200__ey1` | diagnostic | 4 columns on 200 clusters treated whole: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9443 to 0.9524, SE ratio 1.0033 | reported |
| `arm_means` | `whole_40__ey0` | diagnostic | 3 columns on 40 clusters treated whole, t reference: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9511 to 0.9587, SE ratio 1.0248 | reported |
| `arm_means` | `whole_40__ey1` | diagnostic | 3 columns on 40 clusters treated whole, t reference: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9479 to 0.9558, SE ratio 1.0200 | reported |
| `arm_means` | `whole_80__ey0` | diagnostic | 3 columns on 80 clusters treated whole, normal reference: the interval of the arm-0 mean | none. The row is a reading and states no verdict | coverage 0.9409 to 0.9492, SE ratio 1.0103 | reported |
| `arm_means` | `whole_80__ey1` | diagnostic | 3 columns on 80 clusters treated whole, normal reference: the interval of the arm-1 mean | none. The row is a reading and states no verdict | coverage 0.9398 to 0.9483, SE ratio 1.0066 | reported |
| `inside_limit` | `by_arm_2k` | positive | a logistic regression in each arm, 18 columns on 2,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9996 to 1.0000 | pass |
| `inside_limit` | `by_row_100` | positive | 20 columns on 100 clusters of 20 rows, treatment randomized by row: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9998 | pass |
| `inside_limit` | `confounded_4k` | positive | a correct logistic regression and a fitted logistic mechanism under confounding, 80 columns on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `confounded_8k` | positive | a correct logistic regression and a fitted logistic mechanism under confounding, 160 columns on 8,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `logistic_1k` | positive | a correct logistic regression, 20 columns on 1,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `logistic_4k` | positive | a correct logistic regression, 80 columns on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `logistic_8k` | positive | a correct logistic regression, 160 columns on 8,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `mechanism_4k` | positive | a constant outcome model and a mechanism with 200 columns on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `missing_2k` | positive | a correct logistic regression with outcomes missing at random, 22 columns on 2,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `narrow_logistic_1k` | positive | a correct logistic regression, 3 columns on 1,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `narrow_ols_1k` | positive | least squares, 3 columns on 1,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `ols_1k` | positive | least squares, 20 columns on 1,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `ols_4k` | positive | least squares, 80 columns on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `products_4k` | positive | a logistic regression with treatment-by-covariate products and a tenth of the rows treated, 7 columns within each treatment group, on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9956 to 0.9977 | pass |
| `inside_limit` | `quadratic_4k` | positive | a logistic regression on every square and product of 7 covariates, 35 columns within each treatment group, on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `ridge_1k` | positive | ridge regression on a decaying spectrum, 20 columns on 1,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `site_100` | positive | 20 columns on 100 clusters of 20 rows whose treatment shares differ too little for the test to see: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `skedastic_4k` | positive | least squares with error variance and treatment share that depend on the covariates, 80 columns on 4,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `weighted_2k` | positive | a correct logistic regression with sampling weights, 31 columns on 2,000 rows: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9966 to 0.9984 | pass |
| `inside_limit` | `whole_200` | positive | 4 columns on 200 clusters treated whole: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `whole_40` | positive | 3 columns on 40 clusters treated whole, t reference: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `whole_80` | positive | 3 columns on 80 clusters treated whole, normal reference: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `interval_calibration` | `by_arm_2k__correctly_specified` | positive | a logistic regression in each arm, 18 columns on 2,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9431 to 0.9513, SE ratio 0.9801 to 1.0057 | pass |
| `interval_calibration` | `by_row_100__correctly_specified` | positive | 20 columns on 100 clusters of 20 rows, treatment randomized by row: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9453 to 0.9534, SE ratio 0.9907 to 1.0165 | pass |
| `interval_calibration` | `confounded_4k__correctly_specified` | positive | a correct logistic regression and a fitted logistic mechanism under confounding, 80 columns on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9464 to 0.9543, SE ratio 0.9799 to 1.0052 | pass |
| `interval_calibration` | `confounded_8k__correctly_specified` | positive | a correct logistic regression and a fitted logistic mechanism under confounding, 160 columns on 8,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9451 to 0.9531, SE ratio 0.9819 to 1.0075 | pass |
| `interval_calibration` | `logistic_1k__correctly_specified` | positive | a correct logistic regression, 20 columns on 1,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9428 to 0.9510, SE ratio 0.9740 to 0.9993 | pass |
| `interval_calibration` | `logistic_4k__correctly_specified` | positive | a correct logistic regression, 80 columns on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9421 to 0.9504, SE ratio 0.9691 to 0.9942 | pass |
| `interval_calibration` | `logistic_8k__correctly_specified` | positive | a correct logistic regression, 160 columns on 8,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9407 to 0.9490, SE ratio 0.9641 to 0.9891 | pass |
| `interval_calibration` | `mechanism_4k__correctly_specified` | positive | a constant outcome model and a mechanism with 200 columns on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9486 to 0.9564, SE ratio 0.9974 to 1.0236 | pass |
| `interval_calibration` | `missing_2k__correctly_specified` | positive | a correct logistic regression with outcomes missing at random, 22 columns on 2,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9436 to 0.9517, SE ratio 0.9720 to 0.9974 | pass |
| `interval_calibration` | `narrow_logistic_1k__correctly_specified` | positive | a correct logistic regression, 3 columns on 1,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9449 to 0.9530, SE ratio 0.9826 to 1.0080 | pass |
| `interval_calibration` | `narrow_ols_1k__correctly_specified` | positive | least squares, 3 columns on 1,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9469 to 0.9548, SE ratio 0.9902 to 1.0158 | pass |
| `interval_calibration` | `ols_1k__correctly_specified` | positive | least squares, 20 columns on 1,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9419 to 0.9502, SE ratio 0.9698 to 0.9955 | pass |
| `interval_calibration` | `ols_4k__correctly_specified` | positive | least squares, 80 columns on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9430 to 0.9512, SE ratio 0.9729 to 0.9986 | pass |
| `interval_calibration` | `products_4k__correctly_specified` | positive | a logistic regression with treatment-by-covariate products and a tenth of the rows treated, 7 columns within each treatment group, on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9442 to 0.9523, SE ratio 0.9710 to 0.9962 | pass |
| `interval_calibration` | `quadratic_4k__correctly_specified` | positive | a logistic regression on every square and product of 7 covariates, 35 columns within each treatment group, on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9448 to 0.9528, SE ratio 0.9773 to 1.0026 | pass |
| `interval_calibration` | `ridge_1k__correctly_specified` | positive | ridge regression on a decaying spectrum, 20 columns on 1,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9450 to 0.9530, SE ratio 0.9737 to 0.9991 | pass |
| `interval_calibration` | `site_100__correctly_specified` | positive | 20 columns on 100 clusters of 20 rows whose treatment shares differ too little for the test to see: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9439 to 0.9520, SE ratio 0.9875 to 1.0134 | pass |
| `interval_calibration` | `skedastic_4k__correctly_specified` | positive | least squares with error variance and treatment share that depend on the covariates, 80 columns on 4,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9499 to 0.9576, SE ratio 0.9959 to 1.0219 | pass |
| `interval_calibration` | `weighted_2k__correctly_specified` | positive | a correct logistic regression with sampling weights, 31 columns on 2,000 rows: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9421 to 0.9504, SE ratio 0.9640 to 0.9891 | pass |
| `interval_calibration` | `whole_200__correctly_specified` | positive | 4 columns on 200 clusters treated whole: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9454 to 0.9534, SE ratio 0.9907 to 1.0162 | pass |
| `interval_calibration` | `whole_40__correctly_specified` | positive | 3 columns on 40 clusters treated whole, t reference: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9532 to 0.9607, SE ratio 0.9961 to 1.0234 | pass |
| `interval_calibration` | `whole_80__correctly_specified` | positive | 3 columns on 80 clusters treated whole, normal reference: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9421 to 0.9503, SE ratio 0.9885 to 1.0155 | pass |
| `label_supported` | `by_arm_2k` | positive | a logistic regression in each arm, 18 columns on 2,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9996 to 1.0000 | pass |
| `label_supported` | `by_row_100` | positive | 20 columns on 100 clusters of 20 rows, treatment randomized by row: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9998 | pass |
| `label_supported` | `confounded_4k` | positive | a correct logistic regression and a fitted logistic mechanism under confounding, 80 columns on 4,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9995 to 1.0000 | pass |
| `label_supported` | `confounded_8k` | positive | a correct logistic regression and a fitted logistic mechanism under confounding, 160 columns on 8,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `logistic_1k` | positive | a correct logistic regression, 20 columns on 1,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `logistic_4k` | positive | a correct logistic regression, 80 columns on 4,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `logistic_8k` | positive | a correct logistic regression, 160 columns on 8,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `mechanism_4k` | diagnostic | a constant outcome model and a mechanism with 200 columns on 4,000 rows: the share of draws whose interval reads `supported` | none. The row is a reading and states no verdict | share 0.9997 to 1 | reported |
| `label_supported` | `missing_2k` | positive | a correct logistic regression with outcomes missing at random, 22 columns on 2,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `narrow_logistic_1k` | positive | a correct logistic regression, 3 columns on 1,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `products_4k` | positive | a logistic regression with treatment-by-covariate products and a tenth of the rows treated, 7 columns within each treatment group, on 4,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9956 to 0.9977 | pass |
| `label_supported` | `quadratic_4k` | positive | a logistic regression on every square and product of 7 covariates, 35 columns within each treatment group, on 4,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `site_100` | positive | 20 columns on 100 clusters of 20 rows whose treatment shares differ too little for the test to see: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `weighted_2k` | positive | a correct logistic regression with sampling weights, 31 columns on 2,000 rows: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9960 to 0.9980 | pass |
| `label_supported` | `whole_200` | positive | 4 columns on 200 clusters treated whole: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `label_supported` | `whole_40` | diagnostic | 3 columns on 40 clusters treated whole, t reference: the share of draws whose interval reads `supported` | none. The row is a reading and states no verdict | share 0.9239 to 0.9334 | reported |
| `label_supported` | `whole_80` | positive | 3 columns on 80 clusters treated whole, normal reference: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9979 to 0.9993 | pass |
| `learned_rule_bias` | `learned_rule` | control | a rule learned and evaluated on the same 2,000 rows from 39 columns: the value of the learned rule | the 99% interval of the standardized bias must lie above 0.25 | bias 0.0274 to 0.0283, margin 0.0037 | pass |
| `names_width` | `learned_rule` | positive | a rule learned and evaluated on the same 2,000 rows from 39 columns: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `names_width` | `logistic_quarter` | positive | a correct logistic regression, 250 columns on 1,000 rows: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `names_width` | `logistic_tenth` | positive | a correct logistic regression, 100 columns on 1,000 rows: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `names_width` | `ols_quarter` | positive | least squares, 250 columns on 1,000 rows: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `names_width` | `ols_tenth` | positive | least squares, 100 columns on 1,000 rows: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `names_width` | `rare_products` | positive | a logistic regression with treatment-by-covariate products and a twentieth of the rows treated, 39 columns within each treatment group, on 4,000 rows: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `names_width` | `whole_60` | positive | 11 columns on 60 clusters treated whole: the share of draws whose label names the width | every draw | share 0.9993 to 1 | pass |
| `narrow_past_limit` | `logistic_quarter` | control | a correct logistic regression, 250 columns on 1,000 rows: the interval of the ATE | the SE-ratio interval must end below 0.93 | coverage 0.8057 to 0.8281, SE ratio 0.6703 to 0.6980 | pass |
| `narrow_past_limit` | `logistic_tenth` | control | a correct logistic regression, 100 columns on 1,000 rows: the interval of the ATE | the SE-ratio interval must end below 0.95 | coverage 0.9166 to 0.9319, SE ratio 0.8852 to 0.9231 | pass |
| `narrow_past_limit` | `ols_quarter` | control | least squares, 250 columns on 1,000 rows: the interval of the ATE | the SE-ratio interval must end below 0.93 | coverage 0.8455 to 0.8658, SE ratio 0.7311 to 0.7621 | pass |
| `narrow_past_limit` | `ols_tenth` | control | least squares, 100 columns on 1,000 rows: the interval of the ATE | the SE-ratio interval must end below 0.95 | coverage 0.9132 to 0.9288, SE ratio 0.8848 to 0.9219 | pass |
| `narrow_past_limit` | `rare_products` | control | a logistic regression with treatment-by-covariate products and a twentieth of the rows treated, 39 columns within each treatment group, on 4,000 rows: the interval of the ATE | the SE-ratio interval must end below 0.93 | coverage 0.8863 to 0.9040, SE ratio 0.8034 to 0.8384 | pass |
| `narrow_past_limit` | `whole_60` | control | 11 columns on 60 clusters treated whole: the interval of the ATE | the SE-ratio interval must end below 0.95 | coverage 0.9046 to 0.9209, SE ratio 0.8300 to 0.8648 | pass |
| `penalty_contrast` | `ridge_quarter` | diagnostic | ridge regression, 250 columns on 1,000 rows: the interval of the ATE | none. The row is a reading and states no verdict | coverage 0.8638 to 0.8830, SE ratio 0.7630 to 0.7954 | reported |
| `penalty_contrast` | `ridge_strong_quarter` | diagnostic | ridge regression at 50 times the penalty, 250 columns on 1,000 rows: the interval of the ATE | none. The row is a reading and states no verdict | coverage 0.9221 to 0.9369, SE ratio 0.9168 to 0.9556 | reported |
<!-- /generated -->

## Result

Every gated cell passed, every control failed as designed, and no fit failed.

At one column per 50 rows the formula $1-d/m$ predicts an SE ratio of 0.98. The six randomized
designs on independent rows with exactly that width, `ols_1k` to `logistic_8k` and the ridge design,
read 0.9764 to 0.9863. The arm means at every limit read SE ratios from 0.9797 to 1.0248.

Past the limit the loss is visible. At a tenth of a column per row the least-squares and logistic
intervals read SE ratios of 0.9029 and 0.9039, near the predicted 0.90, and at a quarter 0.7461 and
0.6838. A logistic regression can therefore lose more than the formula. A rule that is learned and
scored on the same 2,000 rows from 39 columns has a value 1.8865 SD too high.

A ridge penalty does not remove the loss. At a quarter of a column per row the interval covers 0.8736,
and 50 times the penalty raises that to 0.9298, still short of 0.95. The label therefore counts the
columns that a penalized learner is offered.

The label kept `supported` on at least 99.67% of the draws of each of the 15 designs gated on it.
Five more, `ols_1k`, `ols_4k`, `ridge_1k`, `skedastic_4k` and `narrow_ols_1k`, have an unbounded
outcome with no declared range, so they read `experimental` for that reason on every draw. Their
gate is that no width reason appears. On `whole_40` it kept
92.88%: there the sparse-arm floor, and not the width, holds back the rest.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2800 | primary replications |
| `n` | 1000 | rows per primary replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 73 | gated property cells passing |
| `property_cells_total` | 73 | gated property cells reported |
| `max_standardized_bias` | 0.0316 | largest primary standardized bias |
| `min_coverage` | 0.9525 | lowest primary coverage |
| `properties[interval_calibration/logistic_8k__correctly_specified]:se_ratio` | 0.9764 | lowest SE ratio at a limit |
| `properties[interval_calibration/mechanism_4k__correctly_specified]:se_ratio` | 1.0102 | highest SE ratio at a limit |
| `properties[interval_calibration/logistic_8k__correctly_specified]:coverage` | 0.9449 | lowest coverage at a limit |
| `properties[interval_calibration/whole_40__correctly_specified]:coverage` | 0.9570 | highest coverage at a limit |
| `properties[interval_calibration/whole_40__correctly_specified]:se_ratio` | 1.0095 | 3 columns on 40 clusters |
| `properties[interval_calibration/whole_80__correctly_specified]:se_ratio` | 1.0022 | 3 columns on 80 clusters |
| `properties[narrow_past_limit/ols_tenth]:coverage` | 0.9213 | 100 columns on 1,000 rows, least squares |
| `properties[narrow_past_limit/logistic_tenth]:coverage` | 0.9245 | 100 columns on 1,000 rows, logistic |
| `properties[narrow_past_limit/ols_quarter]:coverage` | 0.8559 | 250 columns on 1,000 rows, least squares |
| `properties[narrow_past_limit/logistic_quarter]:coverage` | 0.8171 | 250 columns on 1,000 rows, logistic |
| `properties[narrow_past_limit/whole_60]:coverage` | 0.9130 | 11 columns on 60 clusters |
| `properties[learned_rule_bias/learned_rule]:coverage` | 0.5747 | the learned rule's value, 39 columns on 2,000 rows |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 28 | the same bound, in primary replications |

## Limitations

- **The ATE only.** The arm means are reported. ATT, ATC and ratio intervals take the same limits by
  the same argument, unmeasured.
- **Equal clusters of 20 rows.** Unequal clusters, cluster weights, replicate-weight units and a
  continuous dose with clusters are not measured, nor is the count of the smallest group's clusters.
- **Few effective clusters.** `whole_80` is one design on 80 clusters. The [study of few effective
  clusters](in-sample-design-width-clusters.md) measures 3 columns on five designs that row `T12`
  covers, for the arm means and ratios too.
- **The .20 cap at 100 clusters only.** The clustered designs at a limit fit their mechanism.
  `site_100` keeps only draws on which the test of the treatment shares is silent. Its shares are
  independent of the outcomes, so it says nothing about a hidden site effect that confounds.
- **Weights.** `weighted_2k` is inside the limit by its row count too, so it does not show that the
  Kish size is the right count. The unit tests check that count.
- **At most 8,000 rows.** The limit is a fixed ratio, and theory gives no guarantee at a fixed ratio
  as the sample grows.
- **Correct outcome regressions.** No cell pairs a wide outcome regression with a wrong one.
- **No comparator.**

## Reproduction

`tests/canonical/in_sample_design_width/regenerate.py` regenerates the study and states the run form.
It runs no reference process, because the study has no comparator. The manifest records the
seeds, the margins, the estimator configuration and the source and result hashes, and the run
log records the commit, the clean tree and the wall time.
