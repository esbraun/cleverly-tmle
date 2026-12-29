# The width of in-sample longitudinal regressions

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 1e-13 relative, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 300 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.001 standard
errors, one estimate by 0.01, and a cell's average standard error by less than 0.01 percent, and
changes the coverage of no interval; the committed rows, shifted by the probe's changes, keep every
verdict, so the result stands.

This study measures how many columns the regressions of an in-sample longitudinal fit (`n_folds=1`)
may hold before its 95% interval is too narrow. It checks the limits that the support label reads at
each visit: one column per 50 effective rows, people or clusters, .20 columns per cluster where the
shares that follow a plan do not differ between clusters, and one column per 12.5 effective events.
The limits come from the formula for the loss, not from this study.
[Width of a longitudinal regression](../inference.md#width-of-a-longitudinal-regression) states the
rules and their derivation. The [point-treatment study](in-sample-design-width.md) covers one
treatment.

**No canonical implementation is compared.** The interval is the package's own, and each cell is read
against an exact truth. A zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| fits | `LTMLE`, `SDR`, `IPSI`, `SequentialGComputation` and `ParametricGFormula` with `n_folds=1`, every other option at its default |
| laws | two to four visits; independent standard normal covariates that enter through their scaled sum, or states of fixed risk; outcomes after the last visit, survival and two competing causes |
| outcome regressions | unpenalized least squares or logistic regression. The model of the last visit is correct. The earlier visits of a design with later covariates, and of iterated-mean survival, are only close to correct |
| mechanisms | correct in every design: the observed share where treatment is randomized, a logistic regression where it is not, and the observed share of each dose bin |
| designs at a limit | 34, from 2,000 to 16,000 people and from 100 to 1,900 clusters. One of them, `narrow_2k`, has 3 columns. R = 20,000 each, and 40,000 for the ten with a twin |
| designs past a limit | 10 controls, R = 8,000 each, and 20,000 for the two controls of events |
| one fit past the limit at its last visit | `early_horizon_4k`, R = 8,000 |
| twins | ten designs at a limit fitted again at 1 to 4 columns, R = 40,000, and `persistent_8k` with its twin, R = 20,000 |
| truth | Gauss-Hermite quadrature or a finite sum |
| primary budget | 2,800 replications of `confounded_4k` for the effect and both means, on their own stream |
| calibration budget | the pooled rule of `tests/studies/repeated_sizing.py` on a pilot of 4,000 draws a design (`tests/studies/in_sample_design_width_longitudinal_pilot.csv`) |
| seeds | `seed=20267762` and `resampling_seed=20267763` |
| policy | gated: no red result was predicted |

The laws, designs, budgets, controls and seeds were fixed before the run.
`tests/unit/test_in_sample_design_width_longitudinal_design.py` recomputes the truths, the counted
columns, the units and the pass probabilities. The reading of a red cell was declared in
`tests/canonical/in_sample_design_width_longitudinal/regenerate.py`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people | `ate_regimen[treated vs untreated]` | difference in mean outcome between the plans "treat at every visit" against "treat at no visit" | `cleverly` | -0.0017 to 0.000521 | 0.9493 | 1.0026 | pass |
| `LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people | `ey_regimen[treated]` | mean outcome under the plan treat at every visit | `cleverly` | -0.000999 to 0.000540 | 0.9525 | 1.0134 | pass |
| `LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people | `ey_regimen[untreated]` | mean outcome under the plan treat at no visit | `cleverly` | -0.000441 to 0.0011 | 0.9514 | 1.0002 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | at each limit, are the SE-ratio interval inside 0.93 to 1.07, the coverage interval inside 0.92 to 0.98 and the standardized bias inside $\pm 0.25$ | `narrow_past_limit`: ten designs past a limit must read an SE ratio below 0.95, or 0.80 for the widest |
| `inside_limit`, `label_supported` | does the label find the width inside its limit, and read `supported`, on at least 99% of the draws | the designs of `names_width` |
| `names_width` | does the label name the width on every completed fit past a limit | the designs of `inside_limit` |
| `early_horizon` | does an estimate at the first visit keep its label when the model of the last visit is too wide | the estimate at the last visit, whose label must name the width in the same fit |
| `twin_ratio`, `levels` | readings with no verdict: the designs at a few columns, and the mean under the plan of interest at each limit | none |

`label_supported` is gated for the four designs that a registered row covers. The other designs read
`experimental` for another reason, so their gate is `inside_limit`.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `early_horizon` | `early_horizon_4k` | positive | survival by iterated means over four visits, one treatment held, 20 columns on 4,000 people: the share of draws whose label names no width at the first visit and names the width at the last | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `inside_limit` | `bounded_4k` | positive | `LTMLE` of an outcome between 0 and 1 under confounding, two visits, 19 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9980 to 0.9993 | pass |
| `inside_limit` | `by_row_100` | positive | `LTMLE` on 100 clusters of 40 people, treatment randomized by person, 18 columns: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9940 to 0.9965 | pass |
| `inside_limit` | `censored_4k` | positive | `LTMLE` under confounding and dropout, two visits, 15 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9991 to 0.9999 | pass |
| `inside_limit` | `closing_240` | positive | `LTMLE` on 240 clusters of 40 people, half of which close before the last visit, 2 columns: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `competing_4k` | positive | two competing causes by hazard models over three visits, one treatment held, 13 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9943 to 0.9968 | pass |
| `inside_limit` | `confounded_16k` | positive | `LTMLE` under confounding with later covariates, three visits, 39 columns on 16,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9982 to 0.9994 | pass |
| `inside_limit` | `confounded_4k` | positive | `LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9977 to 0.9988 | pass |
| `inside_limit` | `continuation_8k` | positive | survival by hazard models with later covariates, three visits, 13 columns on 8,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9985 to 0.9996 | pass |
| `inside_limit` | `early_node_9k` | positive | `LTMLE` with squares and products in the first visit's model, 14 columns there, on 9,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9988 to 0.9998 | pass |
| `inside_limit` | `gcomp_2k` | positive | `SequentialGComputation`, two visits, 8 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `gformula_2k` | positive | `ParametricGFormula`, two visits, 40 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `gformula_marker_8k` | positive | `ParametricGFormula` with a rare covariate that raises a rare risk, two visits, 10 columns on 8,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9971 to 0.9988 | pass |
| `inside_limit` | `hazard_each_4k` | positive | survival by hazard models over three visits, a treatment at each, 30 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9940 to 0.9965 | pass |
| `inside_limit` | `hazard_held_2k` | positive | survival by hazard models over four visits, one treatment held, iterative targeting, 9 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9976 to 0.9987 | pass |
| `inside_limit` | `ipsi_2k` | positive | `IPSI` at three times the odds of treatment, two visits, 40 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `ltmle_16k` | positive | `LTMLE`, two visits, 76 columns on 16,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9991 to 0.9999 | pass |
| `inside_limit` | `ltmle_4k` | positive | `LTMLE`, two visits, 18 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9996 to 1.0000 | pass |
| `inside_limit` | `means_each_8k` | positive | survival by iterated means over three visits, a treatment at each, 5 columns on 8,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `means_held_4k` | positive | survival by iterated means over four visits, one treatment held, 9 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9962 to 0.9982 | pass |
| `inside_limit` | `msm_4k` | positive | a working model of the number of treated visits, two visits, 18 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9994 to 1.0000 | pass |
| `inside_limit` | `narrow_2k` | positive | `LTMLE`, two visits, 3 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `one_step_held_2k` | positive | survival by hazard models over four visits, one treatment held, one-step targeting, 9 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9976 to 0.9991 | pass |
| `inside_limit` | `policies_2k` | positive | `LTMLE` of two stochastic plans, two visits, 40 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9999 to 1 | pass |
| `inside_limit` | `pooled_2k` | positive | survival by one hazard model pooled over four visits, 30 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9995 to 1.0000 | pass |
| `inside_limit` | `products_8k` | positive | `LTMLE` of two stochastic plans with every product of two columns, 36 columns within each combination of treatments, on 8,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `rare_hazard_10k` | positive | a rare event over four visits, one treatment held, hazard models, 5 columns on 10,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9980 to 0.9990 | pass |
| `inside_limit` | `sdr_16k` | positive | `SDR` under confounding, three visits, 39 columns on 16,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9989 to 0.9996 | pass |
| `inside_limit` | `sdr_4k` | positive | `SDR` under confounding, two visits, 19 columns on 4,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9976 to 0.9991 | pass |
| `inside_limit` | `shift_2k` | positive | `LTMLE` of a shifted dose, two visits, 40 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `inside_limit` | `steep_2k` | positive | `LTMLE` with risks spread over the whole range, two visits, 8 columns on 2,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9999 to 1 | pass |
| `inside_limit` | `stratum_16k` | positive | `LTMLE` with the risk and the largest weights in one small group, two visits, 8 columns on 16,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9986 to 0.9994 | pass |
| `inside_limit` | `uneven_8k` | positive | `LTMLE` with very uneven risks, two visits, 6 columns on 8,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9984 to 0.9993 | pass |
| `inside_limit` | `weighted_5k` | positive | `LTMLE` with sampling weights, two visits, 18 columns on 5,000 people: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 0.9998 | pass |
| `inside_limit` | `whole_1900` | positive | `LTMLE` on 1,900 clusters of 5 people treated whole, 8 columns: the share of draws whose label finds the width inside its limit | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1.0000 | pass |
| `interval_calibration` | `bounded_4k__correctly_specified` | positive | `LTMLE` of an outcome between 0 and 1 under confounding, two visits, 19 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9427 to 0.9509, SE ratio 0.9639 to 0.9889 | pass |
| `interval_calibration` | `by_row_100__correctly_specified` | positive | `LTMLE` on 100 clusters of 40 people, treatment randomized by person, 18 columns: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9418 to 0.9500, SE ratio 0.9712 to 0.9969 | pass |
| `interval_calibration` | `censored_4k__correctly_specified` | positive | `LTMLE` under confounding and dropout, two visits, 15 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9398 to 0.9483, SE ratio 0.9658 to 0.9906 | pass |
| `interval_calibration` | `closing_240__correctly_specified` | positive | `LTMLE` on 240 clusters of 40 people, half of which close before the last visit, 2 columns: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9405 to 0.9489, SE ratio 0.9737 to 0.9996 | pass |
| `interval_calibration` | `competing_4k__correctly_specified` | positive | two competing causes by hazard models over three visits, one treatment held, 13 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9463 to 0.9542, SE ratio 0.9881 to 1.0140 | pass |
| `interval_calibration` | `confounded_16k__correctly_specified` | positive | `LTMLE` under confounding with later covariates, three visits, 39 columns on 16,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9413 to 0.9496, SE ratio 0.9756 to 1.0012 | pass |
| `interval_calibration` | `confounded_4k__correctly_specified` | positive | `LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9455 to 0.9512, SE ratio 0.9800 to 0.9981 | pass |
| `interval_calibration` | `continuation_8k__correctly_specified` | positive | survival by hazard models with later covariates, three visits, 13 columns on 8,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9468 to 0.9547, SE ratio 0.9834 to 1.0090 | pass |
| `interval_calibration` | `early_node_9k__correctly_specified` | positive | `LTMLE` with squares and products in the first visit's model, 14 columns there, on 9,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9473 to 0.9552, SE ratio 0.9903 to 1.0168 | pass |
| `interval_calibration` | `gcomp_2k__correctly_specified` | positive | `SequentialGComputation`, two visits, 8 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9457 to 0.9537, SE ratio 0.9835 to 1.0094 | pass |
| `interval_calibration` | `gformula_2k__correctly_specified` | positive | `ParametricGFormula`, two visits, 40 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9443 to 0.9524, SE ratio 0.9812 to 1.0063 | pass |
| `interval_calibration` | `gformula_marker_8k__correctly_specified` | positive | `ParametricGFormula` with a rare covariate that raises a rare risk, two visits, 10 columns on 8,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9460 to 0.9540, SE ratio 0.9885 to 1.0138 | pass |
| `interval_calibration` | `hazard_each_4k__correctly_specified` | positive | survival by hazard models over three visits, a treatment at each, 30 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9414 to 0.9497, SE ratio 0.9732 to 0.9988 | pass |
| `interval_calibration` | `hazard_held_2k__correctly_specified` | positive | survival by hazard models over four visits, one treatment held, iterative targeting, 9 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9469 to 0.9526, SE ratio 0.9839 to 1.0015 | pass |
| `interval_calibration` | `ipsi_2k__correctly_specified` | positive | `IPSI` at three times the odds of treatment, two visits, 40 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9396 to 0.9480, SE ratio 0.9668 to 0.9917 | pass |
| `interval_calibration` | `ltmle_16k__correctly_specified` | positive | `LTMLE`, two visits, 76 columns on 16,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9436 to 0.9517, SE ratio 0.9741 to 0.9995 | pass |
| `interval_calibration` | `ltmle_4k__correctly_specified` | positive | `LTMLE`, two visits, 18 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9454 to 0.9535, SE ratio 0.9804 to 1.0051 | pass |
| `interval_calibration` | `means_each_8k__correctly_specified` | positive | survival by iterated means over three visits, a treatment at each, 5 columns on 8,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9423 to 0.9505, SE ratio 0.9793 to 1.0043 | pass |
| `interval_calibration` | `means_held_4k__correctly_specified` | positive | survival by iterated means over four visits, one treatment held, 9 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9441 to 0.9523, SE ratio 0.9799 to 1.0055 | pass |
| `interval_calibration` | `msm_4k__correctly_specified` | positive | a working model of the number of treated visits, two visits, 18 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9430 to 0.9512, SE ratio 0.9765 to 1.0019 | pass |
| `interval_calibration` | `narrow_2k__correctly_specified` | positive | `LTMLE`, two visits, 3 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9449 to 0.9530, SE ratio 0.9836 to 1.0094 | pass |
| `interval_calibration` | `one_step_held_2k__correctly_specified` | positive | survival by hazard models over four visits, one treatment held, one-step targeting, 9 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9446 to 0.9527, SE ratio 0.9795 to 1.0056 | pass |
| `interval_calibration` | `policies_2k__correctly_specified` | positive | `LTMLE` of two stochastic plans, two visits, 40 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9436 to 0.9494, SE ratio 0.9791 to 0.9971 | pass |
| `interval_calibration` | `pooled_2k__correctly_specified` | positive | survival by one hazard model pooled over four visits, 30 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9435 to 0.9516, SE ratio 0.9787 to 1.0042 | pass |
| `interval_calibration` | `products_8k__correctly_specified` | positive | `LTMLE` of two stochastic plans with every product of two columns, 36 columns within each combination of treatments, on 8,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9449 to 0.9529, SE ratio 0.9839 to 1.0096 | pass |
| `interval_calibration` | `rare_hazard_10k__correctly_specified` | positive | a rare event over four visits, one treatment held, hazard models, 5 columns on 10,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9485 to 0.9541, SE ratio 0.9927 to 1.0109 | pass |
| `interval_calibration` | `sdr_16k__correctly_specified` | positive | `SDR` under confounding, three visits, 39 columns on 16,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9442 to 0.9499, SE ratio 0.9837 to 1.0012 | pass |
| `interval_calibration` | `sdr_4k__correctly_specified` | positive | `SDR` under confounding, two visits, 19 columns on 4,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9393 to 0.9477, SE ratio 0.9631 to 0.9880 | pass |
| `interval_calibration` | `shift_2k__correctly_specified` | positive | `LTMLE` of a shifted dose, two visits, 40 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9414 to 0.9497, SE ratio 0.9684 to 0.9935 | pass |
| `interval_calibration` | `steep_2k__correctly_specified` | positive | `LTMLE` with risks spread over the whole range, two visits, 8 columns on 2,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9414 to 0.9473, SE ratio 0.9691 to 0.9873 | pass |
| `interval_calibration` | `stratum_16k__correctly_specified` | positive | `LTMLE` with the risk and the largest weights in one small group, two visits, 8 columns on 16,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9424 to 0.9483, SE ratio 0.9645 to 0.9821 | pass |
| `interval_calibration` | `uneven_8k__correctly_specified` | positive | `LTMLE` with very uneven risks, two visits, 6 columns on 8,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9464 to 0.9521, SE ratio 0.9855 to 1.0033 | pass |
| `interval_calibration` | `weighted_5k__correctly_specified` | positive | `LTMLE` with sampling weights, two visits, 18 columns on 5,000 people: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9436 to 0.9495, SE ratio 0.9768 to 0.9945 | pass |
| `interval_calibration` | `whole_1900__correctly_specified` | positive | `LTMLE` on 1,900 clusters of 5 people treated whole, 8 columns: the interval of the effect | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9432 to 0.9490, SE ratio 0.9707 to 0.9888 | pass |
| `label_supported` | `censored_4k` | positive | `LTMLE` under confounding and dropout, two visits, 15 columns on 4,000 people: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9991 to 0.9999 | pass |
| `label_supported` | `continuation_8k` | positive | survival by hazard models with later covariates, three visits, 13 columns on 8,000 people: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9985 to 0.9996 | pass |
| `label_supported` | `hazard_each_4k` | positive | survival by hazard models over three visits, a treatment at each, 30 columns on 4,000 people: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9940 to 0.9965 | pass |
| `label_supported` | `means_held_4k` | positive | survival by iterated means over four visits, one treatment held, 9 columns on 4,000 people: the share of draws whose interval reads `supported` | the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9962 to 0.9982 | pass |
| `levels` | `bounded_4k` | diagnostic | `LTMLE` of an outcome between 0 and 1 under confounding, two visits, 19 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9484 to 0.9562, SE ratio 0.9878 | reported |
| `levels` | `by_row_100` | diagnostic | `LTMLE` on 100 clusters of 40 people, treatment randomized by person, 18 columns: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9424 to 0.9506, SE ratio 0.9969 | reported |
| `levels` | `censored_4k` | diagnostic | `LTMLE` under confounding and dropout, two visits, 15 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9448 to 0.9528, SE ratio 0.9887 | reported |
| `levels` | `closing_240` | diagnostic | `LTMLE` on 240 clusters of 40 people, half of which close before the last visit, 2 columns: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9425 to 0.9507, SE ratio 0.9943 | reported |
| `levels` | `competing_4k` | diagnostic | two competing causes by hazard models over three visits, one treatment held, 13 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9456 to 0.9536, SE ratio 0.9999 | reported |
| `levels` | `confounded_16k` | diagnostic | `LTMLE` under confounding with later covariates, three visits, 39 columns on 16,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9418 to 0.9501, SE ratio 0.9813 | reported |
| `levels` | `confounded_4k` | diagnostic | `LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9430 to 0.9489, SE ratio 0.9836 | reported |
| `levels` | `continuation_8k` | diagnostic | survival by hazard models with later covariates, three visits, 13 columns on 8,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9448 to 0.9528, SE ratio 0.9993 | reported |
| `levels` | `early_node_9k` | diagnostic | `LTMLE` with squares and products in the first visit's model, 14 columns there, on 9,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9449 to 0.9529, SE ratio 0.9915 | reported |
| `levels` | `gcomp_2k` | diagnostic | `SequentialGComputation`, two visits, 8 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9455 to 0.9536, SE ratio 0.9971 | reported |
| `levels` | `gformula_2k` | diagnostic | `ParametricGFormula`, two visits, 40 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9444 to 0.9525, SE ratio 0.9972 | reported |
| `levels` | `gformula_marker_8k` | diagnostic | `ParametricGFormula` with a rare covariate that raises a rare risk, two visits, 10 columns on 8,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9470 to 0.9549, SE ratio 0.9982 | reported |
| `levels` | `hazard_each_4k` | diagnostic | survival by hazard models over three visits, a treatment at each, 30 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9461 to 0.9541, SE ratio 0.9980 | reported |
| `levels` | `hazard_held_2k` | diagnostic | survival by hazard models over four visits, one treatment held, iterative targeting, 9 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9477 to 0.9533, SE ratio 0.9954 | reported |
| `levels` | `ipsi_2k` | diagnostic | `IPSI` at three times the odds of treatment, two visits, 40 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9429 to 0.9511, SE ratio 0.9914 | reported |
| `levels` | `ltmle_16k` | diagnostic | `LTMLE`, two visits, 76 columns on 16,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9415 to 0.9498, SE ratio 0.9843 | reported |
| `levels` | `ltmle_4k` | diagnostic | `LTMLE`, two visits, 18 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9405 to 0.9489, SE ratio 0.9871 | reported |
| `levels` | `means_each_8k` | diagnostic | survival by iterated means over three visits, a treatment at each, 5 columns on 8,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9412 to 0.9496, SE ratio 0.9874 | reported |
| `levels` | `means_held_4k` | diagnostic | survival by iterated means over four visits, one treatment held, 9 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9428 to 0.9510, SE ratio 0.9912 | reported |
| `levels` | `msm_4k` | diagnostic | a working model of the number of treated visits, two visits, 18 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9438 to 0.9520, SE ratio 0.9886 | reported |
| `levels` | `narrow_2k` | diagnostic | `LTMLE`, two visits, 3 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9464 to 0.9544, SE ratio 1.0003 | reported |
| `levels` | `one_step_held_2k` | diagnostic | survival by hazard models over four visits, one treatment held, one-step targeting, 9 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9446 to 0.9527, SE ratio 0.9976 | reported |
| `levels` | `policies_2k` | diagnostic | `LTMLE` of two stochastic plans, two visits, 40 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9468 to 0.9524, SE ratio 0.9962 | reported |
| `levels` | `pooled_2k` | diagnostic | survival by one hazard model pooled over four visits, 30 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9426 to 0.9508, SE ratio 0.9911 | reported |
| `levels` | `products_8k` | diagnostic | `LTMLE` of two stochastic plans with every product of two columns, 36 columns within each combination of treatments, on 8,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9453 to 0.9533, SE ratio 0.9971 | reported |
| `levels` | `rare_hazard_10k` | diagnostic | a rare event over four visits, one treatment held, hazard models, 5 columns on 10,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9480 to 0.9536, SE ratio 1.0011 | reported |
| `levels` | `sdr_16k` | diagnostic | `SDR` under confounding, three visits, 39 columns on 16,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9445 to 0.9502, SE ratio 0.9910 | reported |
| `levels` | `sdr_4k` | diagnostic | `SDR` under confounding, two visits, 19 columns on 4,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9425 to 0.9508, SE ratio 0.9864 | reported |
| `levels` | `shift_2k` | diagnostic | `LTMLE` of a shifted dose, two visits, 40 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9462 to 0.9541, SE ratio 0.9972 | reported |
| `levels` | `steep_2k` | diagnostic | `LTMLE` with risks spread over the whole range, two visits, 8 columns on 2,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9435 to 0.9493, SE ratio 0.9804 | reported |
| `levels` | `stratum_16k` | diagnostic | `LTMLE` with the risk and the largest weights in one small group, two visits, 8 columns on 16,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9429 to 0.9487, SE ratio 0.9841 | reported |
| `levels` | `uneven_8k` | diagnostic | `LTMLE` with very uneven risks, two visits, 6 columns on 8,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9450 to 0.9508, SE ratio 0.9925 | reported |
| `levels` | `weighted_5k` | diagnostic | `LTMLE` with sampling weights, two visits, 18 columns on 5,000 people: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9422 to 0.9480, SE ratio 0.9853 | reported |
| `levels` | `whole_1900` | diagnostic | `LTMLE` on 1,900 clusters of 5 people treated whole, 8 columns: the interval of the mean under the plan of interest | none. The row is a reading and states no verdict | coverage 0.9432 to 0.9490, SE ratio 0.9858 | reported |
| `names_width` | `closing_200` | positive | `LTMLE` on 200 clusters of 40 people, half of which close before the last visit, 20 columns: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `hazard_each_quarter` | positive | survival by hazard models over three visits, a treatment at each, 103 columns on 1,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `hazard_held_quarter` | positive | survival by hazard models over four visits, one treatment held, 86 columns on 1,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `ltmle_audit` | positive | `LTMLE` of an outcome between 0 and 1, two visits, 200 columns on 2,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `ltmle_fifth` | positive | `LTMLE`, two visits, 100 columns on 2,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `ltmle_three_fifth` | positive | `LTMLE`, three visits, 100 columns on 4,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `rare_hazard_wide` | positive | a rare event over four visits, one treatment held, hazard models, 65 columns on 3,500 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `names_width` | `sdr_fifth` | positive | `SDR`, two visits, 100 columns on 2,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `names_width` | `uneven_wide` | positive | `LTMLE` with very uneven risks, two visits, 80 columns on 8,000 people: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9997 to 1 | pass |
| `names_width` | `whole_200` | positive | `LTMLE` on 200 clusters of 20 people treated whole, 8 columns: the share of draws whose label names the width | every completed fit, and the lower end of the exact 99% interval of the share at or above 0.99 | share 0.9993 to 1 | pass |
| `narrow_past_limit` | `closing_200` | control | `LTMLE` on 200 clusters of 40 people, half of which close before the last visit, 20 columns: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.9052 to 0.9215, SE ratio 0.8613 to 0.8973 | pass |
| `narrow_past_limit` | `hazard_each_quarter` | control | survival by hazard models over three visits, a treatment at each, 103 columns on 1,000 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.8785 to 0.8968, SE ratio 0.7945 to 0.8280 | pass |
| `narrow_past_limit` | `hazard_held_quarter` | control | survival by hazard models over four visits, one treatment held, 86 columns on 1,000 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.8895 to 0.9071, SE ratio 0.8263 to 0.8599 | pass |
| `narrow_past_limit` | `ltmle_audit` | control | `LTMLE` of an outcome between 0 and 1, two visits, 200 columns on 2,000 people: the interval of the effect | the SE-ratio interval must end below 0.80 | coverage 0.6461 to 0.6735, SE ratio 0.5640 to 0.5876 | pass |
| `narrow_past_limit` | `ltmle_fifth` | control | `LTMLE`, two visits, 100 columns on 2,000 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.8953 to 0.9124, SE ratio 0.8398 to 0.8746 | pass |
| `narrow_past_limit` | `ltmle_three_fifth` | control | `LTMLE`, three visits, 100 columns on 4,000 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.8689 to 0.8879, SE ratio 0.8011 to 0.8349 | pass |
| `narrow_past_limit` | `rare_hazard_wide` | control | a rare event over four visits, one treatment held, hazard models, 65 columns on 3,500 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.9146 to 0.9246, SE ratio 0.8769 to 0.8996 | pass |
| `narrow_past_limit` | `sdr_fifth` | control | `SDR`, two visits, 100 columns on 2,000 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.8930 to 0.9103, SE ratio 0.8316 to 0.8664 | pass |
| `narrow_past_limit` | `uneven_wide` | control | `LTMLE` with very uneven risks, two visits, 80 columns on 8,000 people: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.9188 to 0.9285, SE ratio 0.8893 to 0.9121 | pass |
| `narrow_past_limit` | `whole_200` | control | `LTMLE` on 200 clusters of 20 people treated whole, 8 columns: the interval of the effect | the SE-ratio interval must end below 0.95 | coverage 0.8942 to 0.9113, SE ratio 0.8415 to 0.8765 | pass |
| `twin_ratio` | `confounded_4k_twin` | diagnostic | the law and size of `confounded_4k` at 2 columns: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9459 to 0.9516, SE ratio 0.9867 to 1.0049 | reported |
| `twin_ratio` | `hazard_held_2k_twin` | diagnostic | the law and size of `hazard_held_2k` at 2 columns: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9460 to 0.9517, SE ratio 0.9896 to 1.0084 | reported |
| `twin_ratio` | `persistent_8k` | diagnostic | `LTMLE` with a small group that nearly always has the event, two visits, 14 columns on 8,000 people: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9407 to 0.9491, SE ratio 0.9577 to 0.9833 | reported |
| `twin_ratio` | `persistent_8k_twin` | diagnostic | the law and size of `persistent_8k` at 2 columns: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9428 to 0.9511, SE ratio 0.9659 to 0.9913 | reported |
| `twin_ratio` | `policies_2k_twin` | diagnostic | the law and size of `policies_2k` at 4 columns: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9472 to 0.9528, SE ratio 0.9902 to 1.0092 | reported |
| `twin_ratio` | `rare_hazard_10k_twin` | diagnostic | the law and size of `rare_hazard_10k` at 2 columns: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9460 to 0.9517, SE ratio 0.9846 to 1.0029 | reported |
| `twin_ratio` | `sdr_16k_twin` | diagnostic | the law and size of `sdr_16k` at 3 columns: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9464 to 0.9521, SE ratio 0.9881 to 1.0064 | reported |
| `twin_ratio` | `steep_2k_twin` | diagnostic | the law and size of `steep_2k` at 1 column: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9466 to 0.9523, SE ratio 0.9879 to 1.0058 | reported |
| `twin_ratio` | `stratum_16k_twin` | diagnostic | the law and size of `stratum_16k` at 1 column: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9462 to 0.9519, SE ratio 0.9847 to 1.0029 | reported |
| `twin_ratio` | `uneven_8k_twin` | diagnostic | the law and size of `uneven_8k` at 1 column: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9470 to 0.9526, SE ratio 0.9895 to 1.0080 | reported |
| `twin_ratio` | `weighted_5k_twin` | diagnostic | the law and size of `weighted_5k` at 1 column: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9453 to 0.9510, SE ratio 0.9869 to 1.0053 | reported |
| `twin_ratio` | `whole_1900_twin` | diagnostic | the law and size of `whole_1900` at 1 column: the interval of the effect | none. The row is a reading and states no verdict | coverage 0.9450 to 0.9508, SE ratio 0.9836 to 1.0018 | reported |
<!-- /generated -->

## Result

Every gated cell passes. Six of the 57 designs lost fits, at most 49 of 20,000, all to a logistic
regression that separated or did not converge. One of the six is a design at a limit, `steep_2k`, with
one lost fit of 40,000.

At the limits the SE over the sampling SD lies between 0.9729 and 1.0030, and the intervals of the
effects cover between 0.9436 and 0.9514. The means under the plan of interest read ratios of 0.9804 to
1.0011. The lowest two effects are `stratum_16k` at 0.9729 and `sdr_4k` at 0.9754. Two of the
designs whose limit is the count of events, `rare_hazard_10k` and `uneven_8k`, read 1.0016 and 0.9941.

`early_horizon_4k` shows that the width is read for each estimate alone. The model of its last visit
is too wide. On every draw the reason of the estimate at the last visit names that width, and the
reason of the estimate at the first visit names none. Both read `experimental` for another reason, so
the cell does not measure a `supported` label.

Past a limit the loss is visible. At .20 columns per follower, `ltmle_fifth` and `sdr_fifth` read
0.8565 and 0.8488, and `ltmle_three_fifth`, with three visits, reads 0.8176. `ltmle_audit`, at .40,
reads 0.5756 and covers 0.6599. The two controls of events,
`rare_hazard_wide` and `uneven_wide`, read 0.8881 and 0.9004. They are past the limit on rows too, by
1.2 and 2.0 times, which alone explains a loss of at most .024 and .040. The rest comes from the
events.

**The size of the loss.** The gate passes a design whose true ratio is .95, so it does not bound the
loss. Dividing each SE ratio by that of its twin does, with a joint 99% interval over the ten pairs:

| design | ratio | joint 99% interval | allowed | reading |
| --- | --- | --- | --- | --- |
| `confounded_4k` | 0.9931 | 0.9769 to 1.0097 | 0.98 | not past |
| `sdr_16k` | 0.9953 | 0.9792 to 1.0116 | 0.98 | not past |
| `policies_2k` | 0.9884 | 0.9719 to 1.0052 | 0.98 | not past |
| `hazard_held_2k` | 0.9939 | 0.9777 to 1.0105 | 0.98 | not past |
| `weighted_5k` | 0.9898 | 0.9736 to 1.0062 | 0.98 | not past |
| `whole_1900` | 0.9872 | 0.9709 to 1.0037 | 0.98 | not past |
| `rare_hazard_10k` | 1.0080 | 0.9915 to 1.0248 | 0.98 | not past |
| `uneven_8k` | 0.9956 | 0.9793 to 1.0121 | 0.98 | not past |
| `steep_2k` | 0.9813 | 0.9652 to 0.9976 | 0.96 | not past |
| `stratum_16k` | 0.9792 | 0.9632 to 0.9954 | 0.96 | not past |

No design reads past the loss that its claim allows: 4% for `steep_2k` and `stratum_16k`, and 2% for
the others.

Before the run, this reading had a chance of about .95 to find a loss of 4.5%, or of 6.5% for the two
designs that allow 4%. It could miss a loss of 2.5%. The intervals of this run exclude a loss above
3.0% for the eight designs and above 3.7% for the other two.

`persistent_8k`, whose outcome is nearly settled for most people, reads 0.9700, and its twin with few
columns reads 0.9787. Their ratio is 0.9911, with an interval of 0.9679 to 1.0149. The study publishes
it because no count of events bounds the loss there.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2800 | primary replications |
| `n` | 4000 | people per primary replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 93 | gated property cells passing |
| `property_cells_total` | 93 | gated property cells reported |
| `max_standardized_bias` | 0.0254 | largest primary standardized bias |
| `min_coverage` | 0.9493 | lowest primary coverage |
| `properties[interval_calibration/stratum_16k__correctly_specified]:se_ratio` | 0.9729 | lowest SE ratio at a limit |
| `properties[interval_calibration/early_node_9k__correctly_specified]:se_ratio` | 1.0030 | highest SE ratio at a limit |
| `properties[interval_calibration/sdr_4k__correctly_specified]:se_ratio` | 0.9754 | `SDR` at the limit on 4,000 people |
| `properties[interval_calibration/sdr_4k__correctly_specified]:coverage` | 0.9436 | lowest coverage at a limit |
| `properties[interval_calibration/early_node_9k__correctly_specified]:coverage` | 0.9514 | highest coverage at a limit |
| `properties[interval_calibration/rare_hazard_10k__correctly_specified]:se_ratio` | 1.0016 | a rare event, at the limit on events |
| `properties[interval_calibration/uneven_8k__correctly_specified]:se_ratio` | 0.9941 | very uneven risks, at the limit on events |
| `properties[narrow_past_limit/ltmle_fifth]:se_ratio` | 0.8565 | `LTMLE` at .20 columns per follower |
| `properties[narrow_past_limit/sdr_fifth]:se_ratio` | 0.8488 | `SDR` at .20 columns per follower |
| `properties[narrow_past_limit/ltmle_three_fifth]:se_ratio` | 0.8176 | `LTMLE` at .20 columns per follower, three visits |
| `properties[narrow_past_limit/ltmle_audit]:se_ratio` | 0.5756 | `LTMLE` at .40 columns per follower |
| `properties[narrow_past_limit/ltmle_audit]:coverage` | 0.6599 | the same design |
| `properties[narrow_past_limit/rare_hazard_wide]:se_ratio` | 0.8881 | a rare event, past the limit on events |
| `properties[narrow_past_limit/uneven_wide]:se_ratio` | 0.9004 | very uneven risks, past the limit on events |
| `properties[twin_ratio/persistent_8k]:se_ratio` | 0.9700 | a nearly settled outcome, reported |
| `properties[twin_ratio/persistent_8k_twin]:se_ratio` | 0.9787 | its narrow twin |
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

- **One effect for each design.** The gate reads the contrast of two plans, or one coefficient of the
  working model. The mean under the plan of interest is reported. Bands, percentile intervals and
  restricted means take the same limits by the same argument, unmeasured here.
- **A few people with uncertain outcomes.** When most people's outcome is almost settled and a small
  group holds the variance, no count of rows or events bounds the loss. `persistent_8k` measures one
  such law, and the row limits state it.
- **`SurvivalCTMLE` is not fitted here.** Its regressions are the hazards that `LTMLE` fits.
- **Dilution.** `early_node_9k` and `gformula_marker_8k` show that a design is safe there. They do not
  measure the loss, because the model at its limit holds a small part of the variance.
- **At most four visits and 16,000 people.** The limit is a fixed ratio, and theory gives no guarantee
  at a fixed ratio as the sample grows.
- **Correct mechanisms and a correct last regression.** No cell pairs a wide regression with a wrong
  one.
- **Equal clusters of 5 to 40 people.**
- **No comparator.**

## Reproduction

`tests/canonical/in_sample_design_width_longitudinal/regenerate.py` regenerates the study and states
the run form. It runs no reference process, because the study has no comparator. The manifest records
the seeds, the margins, the estimator configuration and the source and result hashes, and the run log
records the commit, the clean tree and the wall time.
