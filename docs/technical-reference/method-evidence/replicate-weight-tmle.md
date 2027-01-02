# Survey replicate-weight variances of the point TMLE

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by factors of 0.947 to 1.038, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired screen of the first five draws of each
cell at both versions moves an estimate by at most 0.0009 standard errors and a cell's average
standard error by less than 0.01 percent, and changes the coverage of no interval, so the result
stands.

This study measures the interval of the point `TMLE` on a survey design declared with
`replicates=` ([replicate weights](../replicate-weights.md)). It reads both variance routes. The
linearized route (L), the default, applies each replicate's weight multipliers to the influence
curve. The refitted route (R), `replicate_variance="refit"`, refits the in-sample `TMLE` once per
replicate. Each route's interval takes t on the design's degrees of freedom.

No other implementation computes a TMLE replicate variance, so the study has no comparator. The R
`survey` 4.5 comparison of the variance arithmetic is a later, non-blocking run. The publication
policy is `gated`. Every gated row passes, every control fails its paired positive as declared,
and no row moved `REPLICATE_DF_FLOOR`, which stays at 15. Both in-sample routes lack declared bounds, so their
intervals read experimental. Only stacked linearized rows can support intervals, subject to
[population bounds](../replicate-weights.md#validation).

| part | what it is | status |
| --- | --- | --- |
| primary | (L) BRR in sample on 31 strata of two PSUs, 1,000 replications: the two arm means and the ATE | the accuracy table below. Every row passes |
| property family `replicate_variance` | 56 rows on twelve cells of one law, sized by a pilot to 5,600 to 12,000 draws a gated cell: 41 positive arms, 13 controls and 2 diagnostics | the tables below give the verdicts. Every row passes |
| comparator runs | none | R `survey` 4.5 is to compare the variance arithmetic in a later run. No implementation computes the TMLE replicate interval |

## What was fitted

The law is a two-stage survey sample with a known truth (`tests/studies/replicate_weight_laws.py`).
Strata carry a score $Z$, and PSUs carry a latent in $W_1$. Each PSU samples 20 rows with
replacement, with probability rising in $W_1$, and weights them by the inverse of that
probability. The outcome is continuous and the treatment binary, and both nuisances read
$(W_1, W_2, W_3, Z)$. The ATE is 1, and the arm means are 0.25 and 1.25.

| configuration | fit | cells |
| --- | --- | --- |
| A | in sample: a linear outcome regression per arm and a logistic propensity, both correctly specified | A15, A31, A63 (15, 31 and 63 strata of two PSUs) |
| A_mis | as A, with an outcome regression that omits $W_1$ (declared parametric) | A31m |
| B | five-fold cross-fitted with `strata=`, a fixed two-learner ensemble (a linear regression and a shallow boosted tree) per arm, and `q_bounds` from the law | B15, B31, B63; S3 (10 strata of three PSUs); U (31 PSUs, no strata); P (post-stratified weights); R0 (replicates declared without strata) |
| UW | A with no weights and no replicates | UW, the bias control |

The (L) arms read BRR, Fay ($\rho = 0.5$), JKn and the Rao-Wu bootstrap (200 replicates) off one
fit per draw. JK1 is read on the unstratified layout. The (R) arms refit on BRR, Fay and JKn. No
row certifies a learner. The configuration B ensemble stands for a cross-fitted fit, and the rows
key the configuration alone (X129). The laws, cells, seeds and the declared reading are in
`tests/studies/replicate_weight_tmle.py`, and `tests/unit/test_replicate_weight_design.py`
recomputes them.

**Sizing.** Under this law a correct arm's SE ratio is not 1. The oracle Monte Carlo puts it at
about 0.972, 0.985 and 0.987 at df 15, 31 and 63, and fitted arms move from there. A pilot
measured each positive arm's centre, with the oracle as a control variate, and sized each gated cell
so that a correct arm passes G0 with probability at least 0.90. The family's predictive false-red
chance is 0.098. Every cell was sized, and none fell back.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a two-stage survey law, PSUs of 20 rows sampled with probability rising in W1, a continuous outcome and a binary treatment, 31 strata of two PSUs; in-sample TMLE with a linear outcome regression per arm and a logistic propensity, the linearized BRR variance on t with the design df | `ate` | average treatment effect | `cleverly` | -0.0017 to 0.0298 | 0.9530 | 0.9768 | pass |
| a two-stage survey law, PSUs of 20 rows sampled with probability rising in W1, a continuous outcome and a binary treatment, 31 strata of two PSUs; in-sample TMLE with a linear outcome regression per arm and a logistic propensity, the linearized BRR variance on t with the design df | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.0041 to 0.0260 | 0.9420 | 0.9700 | pass |
| a two-stage survey law, PSUs of 20 rows sampled with probability rising in W1, a continuous outcome and a binary treatment, 31 strata of two PSUs; in-sample TMLE with a linear outcome regression per arm and a logistic propensity, the linearized BRR variance on t with the design df | `ey1` | counterfactual mean under treatment | `cleverly` | -0.0039 to 0.0539 | 0.9580 | 0.9737 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation computes
the TMLE replicate-weight interval. The R `survey` comparison of the variance arithmetic is
pending. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `replicate_variance` | `A15__linearized_bootstrap` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9513 to 0.9836 | pass |
| `replicate_variance` | `A15__linearized_brr` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9513 to 0.9844 | pass |
| `replicate_variance` | `A15__linearized_fay` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (L) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9518 to 0.9848 | pass |
| `replicate_variance` | `A15__linearized_jkn` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9515 to 0.9845 | pass |
| `replicate_variance` | `A15__refit_brr` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (R) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9657 to 0.9988 | pass |
| `replicate_variance` | `A15__refit_fay` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (R) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9542 to 0.9875 | pass |
| `replicate_variance` | `A15__refit_jkn` | positive | in sample with correctly specified GLMs, 15 strata of two PSUs: (R) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9552 to 0.9889 | pass |
| `replicate_variance` | `A31__cluster_ic_witness` | control | in sample with correctly specified GLMs, 31 strata of two PSUs: the PSU-clustered influence variance with no strata, paired with (L) BRR | the 99% lower end of the paired SE ratio at least 1.05 | SE ratio 1.5047 to 1.5756 | pass |
| `replicate_variance` | `A31__fay_with_brr_constants` | control | in sample with correctly specified GLMs, 31 strata of two PSUs: the Fay replicates read with BRR's constants, paired with (L) Fay | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.4791 to 0.5017 | pass |
| `replicate_variance` | `A31__fay_with_one_minus_rho` | control | in sample with correctly specified GLMs, 31 strata of two PSUs: the Fay replicates scaled by 1/(r(1 - rho)), paired with (L) Fay | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.6771 to 0.7095 | pass |
| `replicate_variance` | `A31__iid_control` | control | in sample with correctly specified GLMs, 31 strata of two PSUs: the influence variance with no clustering, paired with (L) BRR | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.6528 to 0.6836 | pass |
| `replicate_variance` | `A31__jkn_with_jk1_constants` | control | in sample with correctly specified GLMs, 31 strata of two PSUs: the JKn replicates read with JK1's constants, paired with (L) JKn | the 99% lower end of the paired SE ratio above 1.20 | SE ratio 1.3447 to 1.4073 | pass |
| `replicate_variance` | `A31__linearized_bootstrap` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9581 to 1.0025 | pass |
| `replicate_variance` | `A31__linearized_brr` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9586 to 1.0037 | pass |
| `replicate_variance` | `A31__linearized_fay` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (L) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9569 to 1.0035 | pass |
| `replicate_variance` | `A31__linearized_jkn` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9580 to 1.0039 | pass |
| `replicate_variance` | `A31__refit_brr` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (R) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9653 to 1.0110 | pass |
| `replicate_variance` | `A31__refit_fay` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (R) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9576 to 1.0030 | pass |
| `replicate_variance` | `A31__refit_jkn` | positive | in sample with correctly specified GLMs, 31 strata of two PSUs: (R) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9588 to 1.0046 | pass |
| `replicate_variance` | `A31m__linearized_under_misspecification` | control | in sample with an outcome regression that omits W1, 31 strata of two PSUs: the linearized BRR variance under the misspecified outcome regression, paired with (R) BRR, the refit-path witness | the 99% lower end of the paired SE ratio above 1.20 | SE ratio 1.3282 to 1.3746 | pass |
| `replicate_variance` | `A31m__refit_brr` | positive | in sample with an outcome regression that omits W1, 31 strata of two PSUs: (R) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9633 to 0.9969 | pass |
| `replicate_variance` | `A31m__refit_fay` | positive | in sample with an outcome regression that omits W1, 31 strata of two PSUs: (R) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9393 to 0.9719 | pass |
| `replicate_variance` | `A31m__refit_jkn` | positive | in sample with an outcome regression that omits W1, 31 strata of two PSUs: (R) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9414 to 0.9744 | pass |
| `replicate_variance` | `A63__linearized_bootstrap` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9685 to 1.0172 | pass |
| `replicate_variance` | `A63__linearized_brr` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9698 to 1.0182 | pass |
| `replicate_variance` | `A63__linearized_fay` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (L) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9705 to 1.0182 | pass |
| `replicate_variance` | `A63__linearized_jkn` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9692 to 1.0189 | pass |
| `replicate_variance` | `A63__refit_brr` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (R) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9730 to 1.0204 | pass |
| `replicate_variance` | `A63__refit_fay` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (R) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9698 to 1.0179 | pass |
| `replicate_variance` | `A63__refit_jkn` | positive | in sample with correctly specified GLMs, 63 strata of two PSUs: (R) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9698 to 1.0182 | pass |
| `replicate_variance` | `B15__linearized_bootstrap` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 15 strata of two PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9479 to 0.9822 | pass |
| `replicate_variance` | `B15__linearized_brr` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 15 strata of two PSUs: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9493 to 0.9835 | pass |
| `replicate_variance` | `B15__linearized_fay` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 15 strata of two PSUs: (L) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9492 to 0.9836 | pass |
| `replicate_variance` | `B15__linearized_jkn` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 15 strata of two PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9488 to 0.9833 | pass |
| `replicate_variance` | `B31__cluster_ic_witness` | control | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: the PSU-clustered influence variance with no strata, paired with (L) BRR | the 99% lower end of the paired SE ratio at least 1.05 | SE ratio 1.4767 to 1.5506 | pass |
| `replicate_variance` | `B31__fay_with_brr_constants` | control | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: the Fay replicates read with BRR's constants, paired with (L) Fay | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.4764 to 0.5003 | pass |
| `replicate_variance` | `B31__fay_with_one_minus_rho` | control | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: the Fay replicates scaled by 1/(r(1 - rho)), paired with (L) Fay | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.6732 to 0.7070 | pass |
| `replicate_variance` | `B31__iid_control` | control | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: the influence variance with no clustering, paired with (L) BRR | the 99% upper end of the paired SE ratio below 0.80 | SE ratio 0.6645 to 0.6973 | pass |
| `replicate_variance` | `B31__jkn_with_jk1_constants` | control | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: the JKn replicates read with JK1's constants, paired with (L) JKn | the 99% lower end of the paired SE ratio above 1.20 | SE ratio 1.3360 to 1.4036 | pass |
| `replicate_variance` | `B31__linearized_bootstrap` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9507 to 0.9994 | pass |
| `replicate_variance` | `B31__linearized_brr` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9518 to 1.0001 | pass |
| `replicate_variance` | `B31__linearized_fay` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: (L) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9523 to 1.0007 | pass |
| `replicate_variance` | `B31__linearized_jkn` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9528 to 1.0005 | pass |
| `replicate_variance` | `B63__linearized_bootstrap` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 63 strata of two PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9591 to 1.0087 | pass |
| `replicate_variance` | `B63__linearized_brr` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 63 strata of two PSUs: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9590 to 1.0082 | pass |
| `replicate_variance` | `B63__linearized_fay` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 63 strata of two PSUs: (L) on Fay (rho 0.5) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9595 to 1.0080 | pass |
| `replicate_variance` | `B63__linearized_jkn` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 63 strata of two PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9598 to 1.0093 | pass |
| `replicate_variance` | `P__linearized_brr` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs, post-stratified weights with every replicate recalibrated: (L) on BRR | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9914 to 1.0423 | pass |
| `replicate_variance` | `P__p_not_recalibrated` | control | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs, post-stratified weights with every replicate recalibrated: the post-stratified BRR replicates without recalibration, paired with (L) BRR | the 99% lower end of the paired SE ratio above 1.20 | SE ratio 1.6000 to 1.6814 | pass |
| `replicate_variance` | `R0__linearized_brr` | diagnostic | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs, the replicates declared without strata: (L) on BRR | none. The row is a diagnostic and states no verdict | SE ratio 0.9427 to 1.0057 | reported |
| `replicate_variance` | `R0__linearized_jkn` | diagnostic | five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs, the replicates declared without strata: (L) on JKn | none. The row is a diagnostic and states no verdict | SE ratio 0.9419 to 1.0065 | reported |
| `replicate_variance` | `S3__linearized_bootstrap` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 10 strata of three PSUs: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9694 to 1.0101 | pass |
| `replicate_variance` | `S3__linearized_jkn` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 10 strata of three PSUs: (L) on JKn | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9715 to 1.0128 | pass |
| `replicate_variance` | `UW__unweighted_bias_control` | control | in sample with correctly specified GLMs, 31 strata of two PSUs, no weights: the unweighted fit of the weighted estimand | the 99% interval of the bias wholly beyond twice the bias margin, 0.5 empirical SD | SE ratio 0.5465 to 0.5916 | pass |
| `replicate_variance` | `U__linearized_bootstrap` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 PSUs without strata: (L) on the Rao-Wu bootstrap (200 replicates) | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9581 to 1.0081 | pass |
| `replicate_variance` | `U__linearized_jk1` | positive | five-fold cross-fitted with a fixed two-learner ensemble, 31 PSUs without strata: (L) on JK1 | G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: the bias inside 0.25 empirical SD | SE ratio 0.9587 to 1.0089 | pass |
<!-- /generated -->

| gate | rows | what it reads |
| --- | --- | --- |
| G0 | every positive | the 99% percentile-bootstrap interval of the SE ratio over the draws that show an interval, inside [0.93, 1.07] |
| G1 | every positive | the exact 99% lower end of coverage on t over every requested draw, a withheld refit or a lost draw a miss, at least 0.90 |
| G2 | every positive | the bias inside 0.25 empirical SD |
| paired control | the mutations and witnesses | the 99% interval of the paired SE ratio against its positive, on the side its rule names |

The mutation controls are arithmetic witnesses of the named swaps (Fay read with BRR's
constants, Fay scaled by $1/(r(1-\rho))$, JKn read with JK1's constants, post-stratified
replicates not recalibrated). They are not evidence on the constants. The package's
replicate-weight tests and the design test's closed forms check the constants. The refit-path
witness on A31m reads the linearized variance at 1.35 times the refitted one under the
misspecified outcome regression. A refit that froze the full-sample nuisances would read like (L)
and fail it.

## The declared red-cell reading

The reading was declared before the pilot, in `RED_READING` in
`tests/studies/replicate_weight_tmle.py` and in `tests/canonical/replicate_weight_tmle/regenerate.py`:

- **Finite-sample red.** A red G0 row is finite-sample only when its interval meets the arm's
  reference band (the oracle ratio within the class allowance), its coverage interval reaches 0.95,
  and no defect is found.
- **Defect suspect.** A red control, or any other red, is a defect suspect.
- **df floor.** A red df-15 calibration failure, with green df-31 and df-63 rows of the same arm,
  sets `REPLICATE_DF_FLOOR` to 31.
- **Withdrawn (R) row.** A red (R) arm with green (L) arms withdraws that type's (R) row.

No row is red, so none of these outcomes arises.

## Reported readings

These readings carry no verdict.

- **R0.** The two R0 rows declare the replicates without strata. Their SE ratio is 0.973, with
  coverage 0.938.
- **Bootstrap at 15 strata.** The bootstrap rows at 15 strata (A15 and B15) pass. Their design df,
  about 14, lies below `REPLICATE_DF_FLOOR`, so a fit there reads `replicate_below_floor` and stays
  experimental.

## Red-cell route

The study is registered under `gated`. The red-cell readings and every outcome's route were
declared before the run in `tests/canonical/replicate_weight_tmle/regenerate.py`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 1240 | observations per replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 54 | gated property cells passing |
| `property_cells_total` | 54 | gated property cells reported |
| `max_standardized_bias` | 0.0728 | largest primary standardized bias |
| `min_coverage` | 0.9420 | lowest primary coverage |
| `properties[replicate_variance/A15__linearized_brr]:se_ratio` | 0.9679 | SE ratio of (L) BRR at 15 strata, in sample |
| `properties[replicate_variance/A15__refit_brr]:se_ratio` | 0.9819 | SE ratio of (R) BRR at 15 strata |
| `properties[replicate_variance/A31m__refit_fay]:se_ratio` | 0.9556 | SE ratio of (R) Fay under the misspecified outcome regression |
| `properties[replicate_variance/B15__linearized_bootstrap]:se_ratio` | 0.9650 | SE ratio of the cross-fitted (L) bootstrap at 15 strata |
| `properties[replicate_variance/A31m__linearized_under_misspecification]:se_ratio` | 1.3506 | the refit-path witness |
| `properties[replicate_variance/R0__linearized_brr]:se_ratio` | 0.9728 | SE ratio of the R0 diagnostic |
| `properties[replicate_variance/R0__linearized_brr]:coverage` | 0.9378 | coverage of the R0 diagnostic |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin, G2's |
| `margin:coverage_floor` | 0.9000 | primary coverage floor and G1's floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | G0's lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | G0's upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound. No cell of this study reads it |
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
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Limitations

- **One law.** A continuous outcome, a binary treatment, PSUs of 20 rows, and selection on one
  adjustment covariate. Binary outcomes, missing data, other estimands and clusters inside PSUs
  rest on the exact-law tests alone.
- **Layouts.** The layouts are two PSUs per stratum at 15, 31 and 63 strata, three per stratum at
  10, and one unstratified layout of 31 PSUs. Design df below `REPLICATE_DF_FLOOR` reads
  experimental.
- **(R) in sample only.** The refit was measured with parametric nuisances in sample. A
  cross-fitted refit, and a refit with a flexible learner, read experimental.
- **Estimated weights.** These were measured as post-stratified BRR, every replicate
  recalibrated, on the cross-fitted fit only. No support row covers `weights_estimated=True`:
  the flag does not record which weighting made the weights, and the package cannot check that
  each replicate repeats it ([replicate weights](../replicate-weights.md#validation)). JKn in
  sample was measured at two PSUs per stratum only.
- **Outcome regression per arm.** Every fit uses `outcome_by_arm=True`. A pooled outcome
  regression reads experimental.
- **No comparator.** The R `survey` 4.5 comparison of the variance arithmetic is pending.

## Scope of the checks

The two-stage surveys used continuous outcomes, binary treatment, fixed weights, 20 rows per PSU
and separate outcome regressions by arm. The study checked the means and ATE with two PSUs per
stratum at 15, 31 and 63 strata, three at 10 strata and 31 unstratified PSUs. With at least 15
design degrees of freedom every gated t interval passed. Binary outcomes, missing data, other
targets and cross-fitted refits have exact-law checks only.

In sample, JKn was measured only at two PSUs per stratum (A15, A31, A63, A31m), where it rescales
the half-sample arithmetic. JKn with three or more PSUs per stratum was measured cross-fitted only
(S3).

The study used one split of at least 2 folds.
