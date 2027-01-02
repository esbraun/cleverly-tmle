# Learned-rule omitted-variable bound limits

**Recorded before** #1310 (X326), which changed the confidence limits of the bound of a binary mean. The
committed run read them on the logit scale at the moved end of the bound; the shipped rule moves the
estimate and the bias term each on its own scale
([small-sample scale](../inference.md#small-sample-scale)). A refit of 1,000 committed draws of each
cell with such a limit moves its two-sided coverage by -0.004 to +0.008, and the 99% interval of every
gated cell stays inside its band, so the result stands. The [paired
readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x326_moved_mean_limits/paired-learned-rule-families.csv)
give each cell with its gains, losses and gate.
The [check for a constant treatment
level](../inference.md#a-difference-with-a-constant-treatment-level) (X385) came later too: of the
calibration cells whose samples were all fitted, it withholds limits in 5 of 4,000 of S4, in 6 of
3,791 and 6 of 3,992 of S5, and in none of the others. Every gate holds with them counted as misses
or left out.
The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). 345 committed draws were fitted at both versions:
300 ordinary ones, 300 of each cell read, and 45 chosen because they may come near the floor. The
change moves 2 of them. It shifts an estimate by less than 0.0001 standard errors and a cell's
average standard error by less than 0.01 percent. No sampled interval changes whether it covers, so
the result stands.

It also predates X332, which adds the [covariance between the
folds](../point-treatment-tmle.md#the-covariance-between-the-folds) to the variance of the learned
rule's value. A refit of the first 40 committed draws of each primary and property cell (600 of S5)
moves no estimate and adds 0% to 6% to the variance of the primary cells. Judging every committed
row again with a standard error that much longer turns no passing verdict red except one pair. The
99% upper ends of the SE ratio of `S5_z1_lower` and `S5_z1_upper` reach 1.07 to 1.08, against a
ceiling of 1.07, which errs toward longer limits. [The default-level
study](ovb-limit-default-level.md) reads the same two ends at 0.992 on 19,943 draws, which the term
takes to about 1.02, so the result stands. The [refitted
readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x332_fold_covariance/forecast.csv)
give each cell.

It also predates the [allowance for the regret](../point-treatment-tmle.md#learned-rules),
which X331 added to the upper limit of the optimal value (S7). It averages about 0.10 standard
errors there ([paired
readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x331_regret_allowance/reading.csv)).
No run measured the limit with it. It never lowers a coverage, and that end has the lowest one of
the study, so an allowance of that size leaves it short of its ceiling and the result stands.

This page states the labels at the run. Every fit of the learned rule's own value
([its label](../point-treatment-tmle.md#the-label-of-a-learned-rules-value)) and of the value of the
optimal rule ([its label](../point-treatment-tmle.md#the-value-of-the-optimal-rule)) now reads
`experimental`, and a limit cannot read better than its estimate. So no learned-rule row licenses a
limit now. The rows keep what this study measured.

The study measures the one-sided confidence limits of the omitted-variable bound of a learned-rule
value, of its strata, levels and contrasts, and of the value of the optimal rule.
[The bound of a learned-rule value](../validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
gives the fold-norm scale $\hat{\bar\nu} = \sum_v \omega_v \hat\nu_v$ the limits read, and
[the bound of the value of the optimal rule](../validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
gives the exact known scale and the majorant $M$ of the optimal value's upper side.

Each row reads
one end of one bound as an estimate of its per-draw target, with the standard error of that end's
own curve, as [omitted-variable bound limit coverage](ovb-limit-coverage.md) does. Its interval is
the one the package reports: both one-sided limits about the end at that standard error under the
estimate's interval rule (in the recorded run, range logit at the end for a bounded mean, the
skew-widened $t$ for S4's continuous outcome, identity for the S6 contrasts). A limit read on a scale other than the
point scale is clamped at its point end $\psi \pm S\,\widehat{\max}$, which only moves a limit
outward. The harness reads which limits moved from `SensitivityBounds.limit_clamped`, and
each row publishes its clamp rate. The limit read this way must reproduce the reported one-sided
limit to $10^{-10}$, or the run stops.

At these laws the study cannot tell the fold-norm scale from the point scale. The gap
$\bar\nu_n/\nu_n - 1$ is at most about 3%, at most about 0.15 end SDs at the calibration
strength, so a limit on the point scale would pass every gated row. The scale choice is carried
by unit witnesses in `tests/unit/test_learned_rule_bound_limits.py`.

**No canonical implementation is compared.** No maintained package computes an omitted-variable
bound for a learned-rule value. DoubleML's sensitivity analysis covers the interactive regression
model's ATE and ATTE, not a regime value.

## What was tested

| setting | declaration |
| --- | --- |
| n | 2,000 in every cell |
| strengths | calibration: $c_Y = 0.3$, $c_D = 0.2$, $\rho = 1$, so $S = \lvert\rho\rvert\sqrt{c_Y c_D/(1 - c_D)} = 0.274$; necessity: $c_Y = c_D = 0.5$, $\rho = 1$, $S = 0.707$ |
| level | `omitted_variable_bounds(..., level=0.975)`: each one-sided limit is one end of the two-sided 95% interval a row writes. Every verdict was read at this level. [Another study](ovb-limit-default-level.md) measured the default `level=0.95` |
| outcome and treatment learners | each reused law module's declared learners: logistic regressions on the pairwise products of the covariates and the treatment, correct models of their laws |
| truth | per draw: refit every fold rule with the package's `fit_on_rows` on the fit's training rows, require the stored fold rule on every row, and integrate $\theta_n$, $\sigma_0$ and each fold rule's representer norm on the law module's own trapezoid grid |
| policy | `gated` for S1 to S7; S8 to S10 report |
| primary phase | 4,000 draws per gated cell but S5, so its bias leg, the same 99% Student interval inside $\pm 0.25$ SD, tolerates what the property rule does |
| refusals | read from `SensitivityBounds.limit_refusal`; a refused end is a withheld row, the bands read the reported limits, and each gated cell's refusal rate is gated against its bound |

| cell | role | law and fit | parameters | rows |
| --- | --- | --- | --- | --- |
| S1 | gated | the RM30 `non_exceptional` law, fold-evaluated, $V = 10$, estimated logistic $g$ | the value | 2 |
| S2 | gated | the same law, the stacked report (`cv_evaluation=False`) | the value | 2 |
| S3 | gated | the same law, the mean over five splits (`repeats=5`) | the value | 2 |
| S4 | gated | the bounded outcome of the strata law, `strata=["S"]`, $V = 5$ | three strata and the marginal value | 8 |
| S5 | gated | the intermediate law, `intermediate="Z"` | the value at both levels | 4 |
| S6 | gated | the S1 fit with `interventions=[Static(0), NaturalCourse()]` | the value, and its contrasts with `Static(0)` and with the natural course | 6 |
| S7 | gated | the S1 law, `ey_optimal_rule` with the known $g$ | the value of the optimal rule: lower end on the fold-norm scale, upper end on the exact known scale | 2 |
| S8 | reporting | the three-arm law | the value | 2 |
| S9 | reporting | the S1 law, `ey_optimal_rule` with the estimated $g$ | lower end on the fold-norm scale, upper end on the majorant | 2 |
| S10 | reporting | the S9 fit with `cross_fit=False` | lower end in sample ($\bar\nu = \nu$), upper end on the majorant | 2 |

S5's level $z = 0$ refuses its limits as `fold_norm_precision` on about 5% of fits (16 of 300
probe draws on the frozen limits code), and its level $z = 1$ on 2 of 300. At $z = 0$ the density
$g\,q$ falls to 0.045, and the smallest fold $t$-ratio lies between 2 and 4 on about two thirds
of fits, against the refusal cutoff of 2. Making refusals rare would take about three times the
fold size, so S5 keeps its law and declares the refusals instead. Its bands read the limits the
package reports, so its coverage is coverage among the fits that report limits, published beside
the refused share. The 99% upper bound of its refusal rate must lie below 0.12.

At S5's $z = 0$ the fold-norm scale $\hat{\bar\nu}$ runs low by about 0.6% at n = 2,000. That
was measured on 1,880 fresh fits that reported limits, before the declaration. Two effects cause
it, both $O(1/n)$: the curvature of each fold norm's square root, and each fold's doubly robust
remainder $-\lVert\hat\alpha_v - \alpha_v\rVert^2$. They move the necessity end about 0.05 SD
toward the estimate and the calibration end about 0.02 SD, against a bias margin of 0.25 SD, and
at n = 8,000 the necessity end's shift halves. The method keeps the uncorrected root, because a
plug-in correction leaves the remainder in place and overshoots on the low-$t$ folds that the
refusal screen keeps.

A cell gates only when the estimate it bounds reads `supported`, because a limit's label is never
better than its estimate's. S8 bounds a three-arm value and S9 and S10 an optimal value with an
estimated $g$, which read `experimental`, so those cells report and add no registry row. The run
stops if a cell's estimate reads another label than its role needs.

Every other gated cell refused none in the probe, and its bound is 0.015, which a 400-draw
pilot with no refusal clears with probability above 0.999. S5 has no primary phase, because a
primary row has no withheld form. Its gate is the property phase, which reads the same bias rule
at the same count, and its registry sentence names its refusal rate and its conditional
coverage. A refusal is not a failure: the failure accounting counts recorded
failures only, so a refused draw lowers its cell's requested count instead.

## The targets

Each end targets the conservative endpoint at the fit's realized fold rules,
$\theta_n \pm S\sigma_0\bar\nu_n$. Here $\theta_n$ is the parameter at the combined fold regime
$g^\star = \sum_v \omega_v 1\{a = d_v\}$, $\sigma_0^2$ the setting's masked residual variance, and
$\bar\nu_n = \sum_v \omega_v \lVert\alpha_v\rVert$ the fold-norm mean of the setting's
representer at each fold rule, read with the law's own $g$ (and $q$) and true stratum shares. The
upper end of the value of the optimal rule targets $\theta_s + S\sigma_0\nu_{\sup}$ in S7 and
$\theta_s + S\sigma_0\sqrt M$ in S9 and S10, where $\theta_s$ is the value of the true blip-sign
rule. Each target varies by draw, so the record declares `truth_varies_by_replicate` and every
statistic reads the error against its own row's target.

On every draw the truth harness asserts $\nu_n \le \bar\nu_n$ for every learned-rule parameter,
with $\nu_n = \lVert g^\star/g\rVert$ the exact norm at the combined regime, and
$\nu^2_{\sup} \le M$ on the majorant ends, both with the floor $10^{-12}$. Both hold for any
representers, by Minkowski's inequality and pointwise, so a violation is an inconsistent truth
computation and stops the run.

## Theory properties

| family | rows | rule |
| --- | --- | --- |
| `interval_calibration` | each gated end, and its `inflated_se_control` (the SE times 1.5, with the interval rule of the recorded run at that SE) | a positive passes when the 99% bootstrap interval of its SE ratio lies in [0.93, 1.07], the 99% Clopper-Pearson interval of its coverage in [0.92, 0.98], and the 99% Student interval of its standardized bias in $\pm 0.25$ empirical SDs; the control passes when its SE-ratio interval lies above the band. Each positive also publishes its clamp rate and the one-sided coverage of its reported limit against the same target |
| `rule_bound_necessity` | the 5 controls below, paired with their positive ends on 15 (end, parameter) pairs, at the necessity strengths | the positive's bias is equivalent, the control's is discriminated, and the least displacement over the 15 pairs is at least 0.25 positive-arm SDs |
| `reporting_necessity` | `upper_scale` at S9 | diagnostic, its displacement published |
| `exact_endpoint_coverage` | all 32 ends | diagnostic: the one-sided coverage of the exact endpoint $\theta_n \pm S\sigma_0\nu_n$ (and $\theta_s + S\sigma_0\nu_{\sup}$ on an optimal upper side) at level 0.975 |
| `fold_norm_gap` | the `weak_blip` and `exceptional` laws with S1's fit, 1,000 draws each | diagnostic: the gap $\bar\nu_n/\nu_n - 1$ and each end's one-sided coverage of the fold-norm target and of the exact endpoint |
| conditional coverage | every `interval_calibration` positive | diagnostic: for the draws whose smallest fold $t$-ratio lies in $(2, 3]$, $(3, 4]$ and above 4, their count, two-sided coverage with its 99% Clopper-Pearson interval, and the reported limit's one-sided coverage with its 99% upper bound; the $(2, 3]$ bin's coverage minus that of the draws above 3, with a 95% Newcombe interval. S5's $z = 0$ supplies the draws near the cutoff |

The S8 to S10 rows of `interval_calibration` carry the diagnostic role: their intervals are
published and no verdict is stated.

| control | cell | defect it plants | exact-law displacement at the limit rule, in estimate SDs |
| --- | --- | --- | --- |
| `stratum_share` | S4 | the marginal value's fold-norm scale in a stratum, without $1\{S = s\}/p_s$ | 6.8 to 7.3 stratum SDs |
| `level_mask` | S5 | the representer without $1\{Z = z\}/q_z$ | 8.0 and 6.3 level SDs |
| `difference_known` | S6 | the value's fold-norm scale for the contrast with `Static(0)` | 2.43 contrast SDs |
| `difference_natural_course` | S6 | the value's fold-norm scale for the natural-course contrast | 14.3 contrast SDs |
| `upper_scale` | S7 | the learned-rule fold-norm scale on the optimal value's upper side | 2.60 value SDs |

The positive arm's SD, the end's at the necessity strength, is 1.02 to 1.28 times the
estimate's, so the smallest displacement in the verdict's units is about 2.2.

No study control covers the stacked fold weights, the split mean or fold locality: equal folds
give the stacked weights no power, and the split-mean convexity gap is below the study's
resolution. Unit witnesses carry them.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `exact_endpoint_coverage` | `S10_optimal_lower__exact` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9554 to 0.9709 | reported |
| `exact_endpoint_coverage` | `S10_optimal_upper__exact` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9987 to 1 | reported |
| `exact_endpoint_coverage` | `S1_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9753 to 0.9865 | reported |
| `exact_endpoint_coverage` | `S1_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9750 to 0.9863 | reported |
| `exact_endpoint_coverage` | `S2_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9736 to 0.9853 | reported |
| `exact_endpoint_coverage` | `S2_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9750 to 0.9863 | reported |
| `exact_endpoint_coverage` | `S3_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9753 to 0.9865 | reported |
| `exact_endpoint_coverage` | `S3_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9802 to 0.9901 | reported |
| `exact_endpoint_coverage` | `S4_all_lower__exact` | diagnostic | lower omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9724 to 0.9844 | reported |
| `exact_endpoint_coverage` | `S4_all_upper__exact` | diagnostic | upper omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9713 to 0.9835 | reported |
| `exact_endpoint_coverage` | `S4_s0_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9730 to 0.9848 | reported |
| `exact_endpoint_coverage` | `S4_s0_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9710 to 0.9833 | reported |
| `exact_endpoint_coverage` | `S4_s1_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9741 to 0.9857 | reported |
| `exact_endpoint_coverage` | `S4_s1_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9724 to 0.9844 | reported |
| `exact_endpoint_coverage` | `S4_s2_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9657 to 0.9792 | reported |
| `exact_endpoint_coverage` | `S4_s2_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9674 to 0.9805 | reported |
| `exact_endpoint_coverage` | `S5_z0_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9703 to 0.9831 | reported |
| `exact_endpoint_coverage` | `S5_z0_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9668 to 0.9803 | reported |
| `exact_endpoint_coverage` | `S5_z1_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9749 to 0.9863 | reported |
| `exact_endpoint_coverage` | `S5_z1_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9781 to 0.9886 | reported |
| `exact_endpoint_coverage` | `S6_natural_lower__exact` | diagnostic | lower omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9787 to 0.9891 | reported |
| `exact_endpoint_coverage` | `S6_natural_upper__exact` | diagnostic | upper omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9846 to 0.9932 | reported |
| `exact_endpoint_coverage` | `S6_static0_lower__exact` | diagnostic | lower omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9759 to 0.9870 | reported |
| `exact_endpoint_coverage` | `S6_static0_upper__exact` | diagnostic | upper omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9790 to 0.9893 | reported |
| `exact_endpoint_coverage` | `S6_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9747 to 0.9861 | reported |
| `exact_endpoint_coverage` | `S6_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9773 to 0.9880 | reported |
| `exact_endpoint_coverage` | `S7_optimal_lower__exact` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9739 to 0.9855 | reported |
| `exact_endpoint_coverage` | `S7_optimal_upper__exact` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9527 to 0.9687 | reported |
| `exact_endpoint_coverage` | `S8_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9702 to 0.9827 | reported |
| `exact_endpoint_coverage` | `S8_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9710 to 0.9833 | reported |
| `exact_endpoint_coverage` | `S9_optimal_lower__exact` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9705 to 0.9829 | reported |
| `exact_endpoint_coverage` | `S9_optimal_upper__exact` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported one-sided limit against the exact endpoint | reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it is narrated | one-sided coverage 0.9981 to 1.0000 | reported |
| `fold_norm_gap` | `exceptional_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with a zero blip, an exceptional law, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against the exact endpoint | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9532 to 0.9821, gap 0.0775 | reported |
| `fold_norm_gap` | `exceptional_value_lower__fold_norm` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with a zero blip, an exceptional law, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against its fold-norm target | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9214 to 0.9602, gap 0.0775 | reported |
| `fold_norm_gap` | `exceptional_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with a zero blip, an exceptional law, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against the exact endpoint | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9926 to 1.0000, gap 0.0775 | reported |
| `fold_norm_gap` | `exceptional_value_upper__fold_norm` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with a zero blip, an exceptional law, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against its fold-norm target | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9134 to 0.9543, gap 0.0775 | reported |
| `fold_norm_gap` | `weak_blip_value_lower__exact` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with the weak blip 0.15 W1, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against the exact endpoint | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9569 to 0.9844, gap 0.0698 | reported |
| `fold_norm_gap` | `weak_blip_value_lower__fold_norm` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with the weak blip 0.15 W1, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against its fold-norm target | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9353 to 0.9702, gap 0.0698 | reported |
| `fold_norm_gap` | `weak_blip_value_upper__exact` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with the weak blip 0.15 W1, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against the exact endpoint | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9947 to 1, gap 0.0698 | reported |
| `fold_norm_gap` | `weak_blip_value_upper__fold_norm` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1, on the learned-rule law with the weak blip 0.15 W1, S1's fit, a diagnostic law outside the gated cells: the reported one-sided limit against its fold-norm target | reported with no verdict, with the gap nu_bar_n / nu_n - 1 | one-sided coverage 0.9330 to 0.9685, gap 0.0698 | reported |
| `interval_calibration` | `S10_optimal_lower__declared` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9413 to 0.9591, SE ratio 0.9833 to 1.0407 | reported |
| `interval_calibration` | `S10_optimal_lower__inflated_se_control` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9933 to 0.9984, SE ratio 1.4745 to 1.5607 | reported |
| `interval_calibration` | `S10_optimal_upper__declared` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9451 to 0.9623, SE ratio 0.9778 to 1.0350 | reported |
| `interval_calibration` | `S10_optimal_upper__inflated_se_control` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9954 to 0.9994, SE ratio 1.4672 to 1.5527 | reported |
| `interval_calibration` | `S1_value_lower__declared` | positive | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9399 to 0.9580, SE ratio 0.9648 to 1.0227 | pass |
| `interval_calibration` | `S1_value_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9930 to 0.9983, SE ratio 1.4476 to 1.5335 | pass |
| `interval_calibration` | `S1_value_upper__declared` | positive | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9426 to 0.9603, SE ratio 0.9774 to 1.0355 | pass |
| `interval_calibration` | `S1_value_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9923 to 0.9979, SE ratio 1.4669 to 1.5534 | pass |
| `interval_calibration` | `S2_value_lower__declared` | positive | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9369 to 0.9555, SE ratio 0.9635 to 1.0193 | pass |
| `interval_calibration` | `S2_value_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9930 to 0.9983, SE ratio 1.4423 to 1.5301 | pass |
| `interval_calibration` | `S2_value_upper__declared` | positive | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9342 to 0.9532, SE ratio 0.9577 to 1.0143 | pass |
| `interval_calibration` | `S2_value_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9940 to 0.9988, SE ratio 1.4370 to 1.5226 | pass |
| `interval_calibration` | `S3_value_lower__declared` | positive | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9410 to 0.9589, SE ratio 0.9748 to 1.0330 | pass |
| `interval_calibration` | `S3_value_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9936 to 0.9986, SE ratio 1.4618 to 1.5499 | pass |
| `interval_calibration` | `S3_value_upper__declared` | positive | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9432 to 0.9607, SE ratio 0.9746 to 1.0321 | pass |
| `interval_calibration` | `S3_value_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9936 to 0.9986, SE ratio 1.4619 to 1.5484 | pass |
| `interval_calibration` | `S4_all_lower__declared` | positive | lower omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9429 to 0.9605, SE ratio 0.9806 to 1.0374 | pass |
| `interval_calibration` | `S4_all_lower__inflated_se_control` | control | lower omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9947 to 0.9991, SE ratio 1.4714 to 1.5572 | pass |
| `interval_calibration` | `S4_all_upper__declared` | positive | upper omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9423 to 0.9601, SE ratio 0.9680 to 1.0261 | pass |
| `interval_calibration` | `S4_all_upper__inflated_se_control` | control | upper omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9936 to 0.9986, SE ratio 1.4532 to 1.5377 | pass |
| `interval_calibration` | `S4_s0_lower__declared` | positive | lower omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9440 to 0.9614, SE ratio 0.9945 to 1.0533 | pass |
| `interval_calibration` | `S4_s0_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9933 to 0.9984, SE ratio 1.4914 to 1.5818 | pass |
| `interval_calibration` | `S4_s0_upper__declared` | positive | upper omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9489 to 0.9655, SE ratio 0.9915 to 1.0492 | pass |
| `interval_calibration` | `S4_s0_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9943 to 0.9989, SE ratio 1.4856 to 1.5749 | pass |
| `interval_calibration` | `S4_s1_lower__declared` | positive | lower omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9413 to 0.9591, SE ratio 0.9664 to 1.0231 | pass |
| `interval_calibration` | `S4_s1_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9943 to 0.9989, SE ratio 1.4492 to 1.5355 | pass |
| `interval_calibration` | `S4_s1_upper__declared` | positive | upper omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9391 to 0.9573, SE ratio 0.9662 to 1.0221 | pass |
| `interval_calibration` | `S4_s1_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9957 to 0.9995, SE ratio 1.4490 to 1.5322 | pass |
| `interval_calibration` | `S4_s2_lower__declared` | positive | lower omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9380 to 0.9564, SE ratio 0.9500 to 1.0064 | pass |
| `interval_calibration` | `S4_s2_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9926 to 0.9981, SE ratio 1.4249 to 1.5116 | pass |
| `interval_calibration` | `S4_s2_upper__declared` | positive | upper omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9415 to 0.9594, SE ratio 0.9593 to 1.0176 | pass |
| `interval_calibration` | `S4_s2_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9917 to 0.9976, SE ratio 1.4384 to 1.5272 | pass |
| `interval_calibration` | `S5_z0_lower__declared` | positive | lower omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9338 to 0.9533, SE ratio 0.9666 to 1.0252 | pass |
| `interval_calibration` | `S5_z0_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9947 to 0.9992, SE ratio 1.4511 to 1.5379 | pass |
| `interval_calibration` | `S5_z0_upper__declared` | positive | upper omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9346 to 0.9540, SE ratio 0.9623 to 1.0208 | pass |
| `interval_calibration` | `S5_z0_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9929 to 0.9984, SE ratio 1.4446 to 1.5315 | pass |
| `interval_calibration` | `S5_z1_lower__declared` | positive | lower omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9420 to 0.9598, SE ratio 0.9862 to 1.0455 | pass |
| `interval_calibration` | `S5_z1_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9943 to 0.9989, SE ratio 1.4798 to 1.5677 | pass |
| `interval_calibration` | `S5_z1_upper__declared` | positive | upper omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9455 to 0.9627, SE ratio 0.9887 to 1.0492 | pass |
| `interval_calibration` | `S5_z1_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9950 to 0.9992, SE ratio 1.4830 to 1.5756 | pass |
| `interval_calibration` | `S6_natural_lower__declared` | positive | lower omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9345 to 0.9534, SE ratio 0.9626 to 1.0198 | pass |
| `interval_calibration` | `S6_natural_lower__inflated_se_control` | control | lower omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9933 to 0.9984, SE ratio 1.4450 to 1.5295 | pass |
| `interval_calibration` | `S6_natural_upper__declared` | positive | upper omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9402 to 0.9582, SE ratio 0.9648 to 1.0242 | pass |
| `interval_calibration` | `S6_natural_upper__inflated_se_control` | control | upper omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9917 to 0.9976, SE ratio 1.4463 to 1.5347 | pass |
| `interval_calibration` | `S6_static0_lower__declared` | positive | lower omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9415 to 0.9594, SE ratio 0.9895 to 1.0470 | pass |
| `interval_calibration` | `S6_static0_lower__inflated_se_control` | control | lower omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9947 to 0.9991, SE ratio 1.4848 to 1.5725 | pass |
| `interval_calibration` | `S6_static0_upper__declared` | positive | upper omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9448 to 0.9621, SE ratio 0.9883 to 1.0477 | pass |
| `interval_calibration` | `S6_static0_upper__inflated_se_control` | control | upper omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9940 to 0.9988, SE ratio 1.4810 to 1.5719 | pass |
| `interval_calibration` | `S6_value_lower__declared` | positive | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9434 to 0.9610, SE ratio 0.9747 to 1.0348 | pass |
| `interval_calibration` | `S6_value_lower__inflated_se_control` | control | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9913 to 0.9974, SE ratio 1.4627 to 1.5521 | pass |
| `interval_calibration` | `S6_value_upper__declared` | positive | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9453 to 0.9626, SE ratio 0.9754 to 1.0349 | pass |
| `interval_calibration` | `S6_value_upper__inflated_se_control` | control | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9940 to 0.9988, SE ratio 1.4640 to 1.5553 | pass |
| `interval_calibration` | `S7_optimal_lower__declared` | positive | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9402 to 0.9582, SE ratio 0.9582 to 1.0139 | pass |
| `interval_calibration` | `S7_optimal_lower__inflated_se_control` | control | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9933 to 0.9984, SE ratio 1.4374 to 1.5208 | pass |
| `interval_calibration` | `S7_optimal_upper__declared` | positive | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +/- 0.25 SDs | coverage 0.9305 to 0.9500, SE ratio 0.9513 to 1.0072 | pass |
| `interval_calibration` | `S7_optimal_upper__inflated_se_control` | control | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | the SE-ratio interval must fall above the calibration band | coverage 0.9904 to 0.9969, SE ratio 1.4252 to 1.5118 | pass |
| `interval_calibration` | `S8_value_lower__declared` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9399 to 0.9580, SE ratio 0.9717 to 1.0296 | reported |
| `interval_calibration` | `S8_value_lower__inflated_se_control` | diagnostic | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9923 to 0.9979, SE ratio 1.4582 to 1.5452 | reported |
| `interval_calibration` | `S8_value_upper__declared` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9481 to 0.9648, SE ratio 0.9752 to 1.0330 | reported |
| `interval_calibration` | `S8_value_upper__inflated_se_control` | diagnostic | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9943 to 0.9989, SE ratio 1.4635 to 1.5485 | reported |
| `interval_calibration` | `S9_optimal_lower__declared` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9367 to 0.9553, SE ratio 0.9542 to 1.0112 | reported |
| `interval_calibration` | `S9_optimal_lower__inflated_se_control` | diagnostic | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9923 to 0.9979, SE ratio 1.4310 to 1.5173 | reported |
| `interval_calibration` | `S9_optimal_upper__declared` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the declared fit, and the row reads its reported limit | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9337 to 0.9527, SE ratio 0.9469 to 1.0052 | reported |
| `interval_calibration` | `S9_optimal_upper__inflated_se_control` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1: the reported standard error is multiplied by 1.5 | reported with no verdict: the estimate it bounds reads experimental | coverage 0.9930 to 0.9983, SE ratio 1.4225 to 1.5085 | reported |
| `reporting_necessity` | `S9_optimal_upper_upper_scale__control` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.5, cf_d 0.5, rho 1: the learned-rule fold-norm scale used on the optimal value's upper side | reported with no verdict: the estimate it bounds reads experimental | bias -0.1270 to -0.1258, margin 0.0039 | reported |
| `reporting_necessity` | `S9_optimal_upper_upper_scale__declared` | diagnostic | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | reported with no verdict: the estimate it bounds reads experimental | bias -0.0012 to -0.000010, margin 0.0037 | reported |
| `rule_bound_necessity` | `S4_s0_lower_stratum_share__control` | control | lower omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.5, cf_d 0.5, rho 1: the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.0612 to 0.0619, margin 0.0023 | pass |
| `rule_bound_necessity` | `S4_s0_lower_stratum_share__declared` | positive | lower omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000607 to 0.000170, margin 0.0024 | pass |
| `rule_bound_necessity` | `S4_s0_upper_stratum_share__control` | control | upper omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.5, cf_d 0.5, rho 1: the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.0624 to -0.0616, margin 0.0024 | pass |
| `rule_bound_necessity` | `S4_s0_upper_stratum_share__declared` | positive | upper omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000606 to 0.000251, margin 0.0026 | pass |
| `rule_bound_necessity` | `S4_s1_lower_stratum_share__control` | control | lower omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.5, cf_d 0.5, rho 1: the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.0542 to 0.0548, margin 0.0020 | pass |
| `rule_bound_necessity` | `S4_s1_lower_stratum_share__declared` | positive | lower omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000145 to 0.000544, margin 0.0021 | pass |
| `rule_bound_necessity` | `S4_s1_upper_stratum_share__control` | control | upper omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.5, cf_d 0.5, rho 1: the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.0543 to -0.0537, margin 0.0020 | pass |
| `rule_bound_necessity` | `S4_s1_upper_stratum_share__declared` | positive | upper omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000079 to 0.000625, margin 0.0022 | pass |
| `rule_bound_necessity` | `S4_s2_lower_stratum_share__control` | control | lower omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.5, cf_d 0.5, rho 1: the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.0416 to 0.0422, margin 0.0018 | pass |
| `rule_bound_necessity` | `S4_s2_lower_stratum_share__declared` | positive | lower omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000492 to 0.000173, margin 0.0020 | pass |
| `rule_bound_necessity` | `S4_s2_upper_stratum_share__control` | control | upper omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.5, cf_d 0.5, rho 1: the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.0422 to -0.0417, margin 0.0016 | pass |
| `rule_bound_necessity` | `S4_s2_upper_stratum_share__declared` | positive | upper omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000181 to 0.000354, margin 0.0016 | pass |
| `rule_bound_necessity` | `S5_z0_lower_level_mask__control` | control | lower omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.5, cf_d 0.5, rho 1: the representer without 1{Z = z}/q_z | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.2002 to 0.2028, margin 0.0076 | pass |
| `rule_bound_necessity` | `S5_z0_lower_level_mask__declared` | positive | lower omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias 0.000790 to 0.0033, margin 0.0074 | pass |
| `rule_bound_necessity` | `S5_z0_upper_level_mask__control` | control | upper omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.5, cf_d 0.5, rho 1: the representer without 1{Z = z}/q_z | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.2027 to -0.2004, margin 0.0067 | pass |
| `rule_bound_necessity` | `S5_z0_upper_level_mask__declared` | positive | upper omitted-variable bound on the learned-rule value with Z held at 0, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.0033 to -0.000963, margin 0.0069 | pass |
| `rule_bound_necessity` | `S5_z1_lower_level_mask__control` | control | lower omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.5, cf_d 0.5, rho 1: the representer without 1{Z = z}/q_z | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.1248 to 0.1269, margin 0.0064 | pass |
| `rule_bound_necessity` | `S5_z1_lower_level_mask__declared` | positive | lower omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000229 to 0.0017, margin 0.0059 | pass |
| `rule_bound_necessity` | `S5_z1_upper_level_mask__control` | control | upper omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.5, cf_d 0.5, rho 1: the representer without 1{Z = z}/q_z | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.1270 to -0.1254, margin 0.0050 | pass |
| `rule_bound_necessity` | `S5_z1_upper_level_mask__declared` | positive | upper omitted-variable bound on the learned-rule value with Z held at 1, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.0019 to -0.000235, margin 0.0051 | pass |
| `rule_bound_necessity` | `S6_natural_lower_difference_natural_course__control` | control | lower omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.5, cf_d 0.5, rho 1: the value's fold-norm scale used for the contrast with the natural course | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.1464 to -0.1454, margin 0.0031 | pass |
| `rule_bound_necessity` | `S6_natural_lower_difference_natural_course__declared` | positive | lower omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias 0.000160 to 0.0012, margin 0.0032 | pass |
| `rule_bound_necessity` | `S6_natural_upper_difference_natural_course__control` | control | upper omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.5, cf_d 0.5, rho 1: the value's fold-norm scale used for the contrast with the natural course | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.1452 to 0.1461, margin 0.0029 | pass |
| `rule_bound_necessity` | `S6_natural_upper_difference_natural_course__declared` | positive | upper omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.0014 to -0.000357, margin 0.0033 | pass |
| `rule_bound_necessity` | `S6_static0_lower_difference_known__control` | control | lower omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.5, cf_d 0.5, rho 1: the value's fold-norm scale used for the contrast with always 0 | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias 0.0371 to 0.0398, margin 0.0084 | pass |
| `rule_bound_necessity` | `S6_static0_lower_difference_known__declared` | positive | lower omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000943 to 0.000448, margin 0.0043 | pass |
| `rule_bound_necessity` | `S6_static0_upper_difference_known__control` | control | upper omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.5, cf_d 0.5, rho 1: the value's fold-norm scale used for the contrast with always 0 | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.0390 to -0.0376, margin 0.0043 | pass |
| `rule_bound_necessity` | `S6_static0_upper_difference_known__declared` | positive | upper omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.000253 to 0.0011, margin 0.0041 | pass |
| `rule_bound_necessity` | `S7_optimal_upper_upper_scale__control` | control | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.5, cf_d 0.5, rho 1: the learned-rule fold-norm scale used on the optimal value's upper side | bias interval must fall entirely outside the margin, and the least displacement over the pairs must reach 0.25 positive-arm SDs | bias -0.0399 to -0.0386, margin 0.0039 | pass |
| `rule_bound_necessity` | `S7_optimal_upper_upper_scale__declared` | positive | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.5, cf_d 0.5, rho 1: the package's scale | bias interval inside the equivalence margin | bias -0.0015 to -0.000280, margin 0.0036 | pass |
<!-- /generated -->

## Accuracy against known truth

The primary phase reads each gated end but S5's on 4,000 draws, against its per-draw target,
with the shared performance tests.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, the fold-evaluated report over ten folds | `value_lower` | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000684 to 0.000581 | 0.9505 | 0.9942 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, the fold-evaluated report over ten folds | `value_upper` | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000472 to 0.000732 | 0.9520 | 0.9992 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, the stacked report over ten folds | `value_lower` | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000783 to 0.000481 | 0.9490 | 0.9957 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, the stacked report over ten folds | `value_upper` | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000500 to 0.000708 | 0.9470 | 0.9953 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, the mean over five splits of ten folds | `value_lower` | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000291 to 0.000947 | 0.9483 | 1.0041 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, the mean over five splits of ten folds | `value_upper` | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | 0.000071 to 0.0013 | 0.9523 | 1.0041 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `all_lower` | lower omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000323 to 0.000133 | 0.9530 | 1.0006 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `all_upper` | upper omitted-variable bound on the marginal learned-rule value of the stratified fit, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000162 to 0.000286 | 0.9523 | 0.9998 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `s0_lower` | lower omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000534 to 0.000206 | 0.9555 | 1.0126 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `s0_upper` | upper omitted-variable bound on the learned-rule value in stratum S = 0, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000524 to 0.000249 | 0.9595 | 1.0110 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `s1_lower` | lower omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000413 to 0.000214 | 0.9473 | 0.9882 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `s1_upper` | upper omitted-variable bound on the learned-rule value in stratum S = 1, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000391 to 0.000237 | 0.9500 | 0.9965 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `s2_lower` | lower omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000324 to 0.000216 | 0.9595 | 1.0144 | pass |
| the learned-rule strata law with a bounded outcome and three strata of S, a quasi-binomial interaction outcome learner and an estimated logistic treatment mechanism, five folds, n = 2,000 | `s2_upper` | upper omitted-variable bound on the learned-rule value in stratum S = 2, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000263 to 0.000225 | 0.9597 | 1.0183 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, beside Static(0) and the natural course, ten folds | `natural_lower` | lower omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000059 to 0.000809 | 0.9493 | 0.9962 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, beside Static(0) and the natural course, ten folds | `natural_upper` | upper omitted-variable bound on the contrast of the learned rule with the natural course, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000703 to 0.000188 | 0.9477 | 0.9859 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, beside Static(0) and the natural course, ten folds | `static0_lower` | lower omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000759 to 0.000558 | 0.9490 | 1.0026 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, beside Static(0) and the natural course, ten folds | `static0_upper` | upper omitted-variable bound on the contrast of the learned rule with always 0, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000517 to 0.000788 | 0.9473 | 0.9975 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, beside Static(0) and the natural course, ten folds | `value_lower` | lower omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000720 to 0.000539 | 0.9525 | 0.9991 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and an estimated logistic treatment mechanism, n = 2,000, beside Static(0) and the natural course, ten folds | `value_upper` | upper omitted-variable bound on the learned-rule value, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000523 to 0.000679 | 0.9517 | 1.0007 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and the known treatment mechanism, the value of the optimal rule, ten folds, n = 2,000 | `optimal_lower` | lower omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.000621 to 0.000655 | 0.9455 | 0.9836 | pass |
| the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and the known treatment mechanism, the value of the optimal rule, ten folds, n = 2,000 | `optimal_upper` | upper omitted-variable bound on the value of the optimal rule, at cf_y 0.3, cf_d 0.2, rho 1 | `cleverly` learned-rule omitted-variable bound limits (X11 (n2)) | -0.0014 to -0.000197 | 0.9457 | 0.9751 | pass |
<!-- /generated -->

## Result

Every primary test and every gated property cell passed, no fit failed and no limit was clamped.
The 22 primary ends read standardized biases of -0.054 to +0.046, coverage of 0.946 to 0.960 and
SE ratios of 0.975 to 1.018. The 26 calibration positives read SE ratios of 0.978 to 1.024 and
coverage of 0.941 to 0.958, every interval inside its band, and every `inflated_se_control`
leaves the band above it. Each of the 15 necessity controls is discriminated, its positive is
equivalent, and the least displacement is 2.27 positive-arm SDs against a threshold of 0.25.

| reading | value | source |
| --- | --- | --- |
| primary tests passed | 22 of 22 | `performance-tests.csv` |
| gated calibration positives passed | 26 of 26 | `properties.csv` |
| necessity pairs passed | 15 of 15 | `properties.csv` |
| failed fits | 0 | `properties.csv` and the run log |
| S5 refusal rate, $z = 0$ | 0.0523, 99% upper bound 0.0620, against 0.12 | `properties.csv`, `S5_z0_lower__declared` |
| S5 refusal rate, $z = 1$ | 0.0020, 99% upper bound 0.0046, against 0.12 | `properties.csv`, `S5_z1_lower__declared` |
| refusals in every other cell | 0 | `properties.csv` |
| clamped limits | 0 | `properties.csv` |

The registry gains one `ovb_limit` row for each feature rule a gated cell reads:
`learned_rule` (S1 and S6's value), `learned_rule+stacked_report` (S2),
`learned_rule+split_mean` (S3), `learned_rule+stratum+fold_evaluated_strata` and
`learned_rule+fold_evaluated_strata` (S4), `intermediate+learned_rule` (S5),
`learned_rule+rule_contrast` (S6's two contrasts) and `learned_rule+optimal_rule` (S7, with the
treatment mechanism known). S7's estimate read `supported` when the study ran. Every fit of the
value of the optimal rule now reads `experimental`, so the last row licenses no limit.

Each row keys what its cells ran: TMLE at $n \ge 2000$ on two arms,
the cell's estimand names and fold count, the plug-in rule, an intermediate at S5 and none
elsewhere, unweighted rows, pooled targeting and influence-curve inference.

It also caps the
covariates $p$ and the columns $d$ of a nuisance model at the cells' values: $p^2/n$ at 0.002 (0.0045
at S4), and $d^2/n$ at 0.0125 (0.0405 at S4 and S5). A binary outcome also needs at
least 390 outcomes of each kind in each arm, or 420 at S5. The bias multiplier
$|\rho|\sqrt{c_y c_d/(1 - c_d)}$ may not exceed the cells' 0.274 (cf_y 0.3, cf_d 0.2, rho 1).
Each cell read its limits at one-sided 97.5%, and its gate judged the two limits of an end together.
The package default is a one-sided 95% limit, which no gated cell measured. [Omitted-variable bound
limits at the default level](ovb-limit-default-level.md) measured both levels one side at a time, and
the rows cover both.

A weaker confounder is licensed too, but only some strengths carry evidence. The cells measured
0.274, and the study at the default level also measured 0.030. At zero strength the limits equal the
estimate's own interval at the matching level
(checked exactly in `tests/unit/test_learned_rule_bound_limits.py`), which the estimate cap
licenses only when it reads `supported`. Other strengths up to 0.274 rest on the pointwise theory,
whose Theorem 4 holds at every fixed strength, and were not measured. Coverage need not be
monotone in the strength. The confidence-limit robustness value is read at its own strength,
$|\rho|\,\mathrm{RV}_a/\sqrt{1 - \mathrm{RV}_a}$, so it can print descriptive beside licensed
limits.

Two axes stay
unkeyed, as in [omitted-variable bound limit coverage](ovb-limit-coverage.md): the law of the
data, and $n$ above 2,000. Above 2,000 rows a row admits more covariates and columns, but only as
the square root of $n$, so that the bias of a limit does not grow with $n$ for a correct parametric
model. Its size can still differ from that in the cells ([what the caps leave
open](../validation-methods.md#covariates-and-columns-against-the-rows)). `tests/unit/test_learned_rule_ovb_limits_registry.py` checks each row against a
declared fit of its cells, and a control for each keyed axis, fresh fits included, shows that a
fit outside it prints descriptive.

### S5 and the refusal cutoff

S5's bands read the fits that report limits, 3,791 of 4,000 at $z = 0$ and 3,992 at $z = 1$. On
the 870 $z = 0$ draws whose smallest fold $t$-ratio lies in $(2, 3]$, two-sided coverage reads
0.933 to 0.935 and one-sided 0.954 to 0.956, and no `near_cutoff_suspect` fires. The S5 registry row
therefore licenses limits where the package reports them, at that refusal rate.

### Draws whose rule sends few rows to one arm

These readings were made after the run, by refitting its 4,000 S5 draws. They state no verdict.

At $z = 1$ the learned rule sometimes treats few rows. In the tenth of draws with the fewest treated
followers at that level (at most 59), the 95% interval of the value itself covers 0.90, and in the 80
draws whose smaller arm count is below 20 it covers 0.86 (99% interval 0.74 to 0.94). Over all 4,000
draws it covers 0.953. The standard error is not short there: its ratio to the empirical SD is 1.02 on
the 80 draws. The value is overstated, by 0.85 SD on average.

The cause is selection. The sample that makes the rule treat few rows also makes the untreated mean
look high. On the same 80 draws the value of treating nobody, which reads no treated row, covers 0.83.
When the same rules are fixed and refitted on fresh samples, the fits with 1 to 20 treated followers
cover 0.959 (896 fits). A 95% interval holds on average over samples, not within the samples that led
to one kind of rule. These draws read `supported`, because the study validates that average, and the
summary prints a warning beside the value.

The larger draws of [the study of the default level](ovb-limit-default-level.md) agree. At $z = 1$ its
476 draws with a small arm count cover 0.882 (99% interval 0.839 to 0.917), against 0.947 on 1,500
other draws. Of the 476, 461 report a limit: the one-sided 95% lower limit covers 0.79 and the upper
one 0.996.

The summary reads the share of rows that the rule gives another treatment than its most common one. Where
that share is above 0 and at most 5%, it prints the warning `one_sided_rule`: the value covers 0.867
(99% interval 0.829 to 0.899) on 654 such S5 draws of the two studies at $z = 1$, and all but one of
the 87 misses are too high. The
5% is provisional. Between 5% and 10% this study's value covers 0.930 on 171 draws, without a warning.
In stratum 2 of S4, 38 draws with a small arm count cover 0.895, and their values are too low by 0.8
standard errors on average, so the direction is a finding of S5 alone.

A rule can also treat no one. The value then covers 0.70 (99% interval 0.51 to 0.86) on 47
such S5 draws of the two studies, and the summary prints a note. Such a rule is not a sign of trouble in itself: in strata 0
and 2 of S4, where one treatment is best for nearly everyone, the learned rule gives all rows that
treatment in 7,987 of 8,000 cases, and the value covers 0.950.

### Exact endpoints and the fold-norm gap

The exact endpoint of a learned-rule end lies inward of its target, since $\nu_n \le \bar\nu_n$,
so most `exact_endpoint_coverage` rows read about 0.97 to 0.99. Two rows read below 0.96 at their
99% lower bound: S7's upper end (0.961) and S10's lower end (0.964).

On both the exact endpoint is the declared target, and the shortfall below 0.975 has two parts. The recorded run read the logit
scale at the moved end, which narrowed the limit on that side: a defect that X326 repaired. The
rest is an inward second-order bias. At S7 the committed draws split it, and it is mostly the
regret $\theta_s - \theta_n$. At S10 it is 0.17 SD,
which matches the in-sample fit's published optimism, and the committed columns do not split it
into point and scale.

On the `weak_blip` and `exceptional` laws the
fold-norm gap $\bar\nu_n/\nu_n - 1$ reads 0.070 and 0.077, and the fold-norm limits' one-sided
coverage 0.953 to 0.955 and 0.936 to 0.943. At the exceptional law C3 fails, and the weak blip
is a finite-sample limit at n = 2,000 inside C3;
[F27](../../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) holds both.
These rows carry no verdict.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications per gated cell but S5 |
| `n` | 2000 | observations per replication |
| `independent_tests_total` | 22 | bound-end tests against truth |
| `independent_tests_passed` | 22 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 82 | repeated-sampling property cells |
| `property_cells_passed` | 82 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0540 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9455 | lowest measured primary-study coverage |
| `min_coverage_ci_lower` | 0.9356 | lowest exact 99% primary coverage endpoint |
| `min_se_ratio_ci_lower` | 0.9489 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0478 | highest bootstrap primary SE-ratio endpoint |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. A control must rise above it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 40 | the same bound, in primary replications |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No maintained package computes this bound for a learned-rule value |
| One law, size, strength and learner per cell | Each row needs models within its cap on columns, and the cell's plug-in rule, fold count, unweighted rows and pooled targeting at $n \ge 2000$, and a bias multiplier at most the cells' 0.274. A declared `g_bounds=`, one-step targeting or targeting looser than the default is outside the rows too. A fit outside any of these prints the descriptive sentence and names the covered configuration |
| The law, and $n$ above 2,000, are not keyed | As for the shipped `ovb_limit` rows, a fit on another law with the cell's settings reads licensed. Above $n = 2{,}000$ the caps admit more covariates and columns than the cells had, as the square root of $n$: 4 covariates at 8,000 rows and 10 at 50,000, or 6 and 15 on S4's law |
| Logistic nuisances only | A treatment model with [no column count](../validation-methods.md#learners-with-no-column-count), such as a tree or the default library, reads descriptive, and so does such a model of a held intermediate. For the value of the optimal rule it is the outcome model that needs a count. Another outcome learner is covered elsewhere under the rate condition, which no cell measured |
| The scope names the measured parameters | Another comparator than `Static(0)` or the natural course, another stratum coding, or the optimal value with an estimated $g$ is outside the rows |
| The split-mean row covers five splits only | S3 measured `repeats=5`, so a `learned_rule+split_mean` limit at another `repeats` prints the descriptive sentence |
| The fold-norm scale is not told from the point scale | At these laws the gap $\bar\nu_n/\nu_n - 1$ is at most about 3%, so a limit on the point scale would also pass; the unit witnesses in `tests/unit/test_learned_rule_bound_limits.py` carry the scale choice |
| Three arms, the optimal value with an estimated $g$ and the in-sample optimal value report only | S8 to S10 add no row: their estimates read experimental, and a limit cannot read better than its estimate. S7's row licenses no limit for the same reason, since its estimate now reads experimental too |
| S5 refuses about 5% of its limits at $z = 0$ | The refused fits keep their point bound; the licensed coverage is that of the fits that report limits |

## Sizing

Every cell draws 4,000 samples, and the primary phase 4,000 per gated cell but S5. At 1,200 primary
draws a row whose true standardized bias is 0.15 would pass the primary bias leg with
probability 0.81, while the property rule passes it with 0.9999.

A normal model of the
99% bootstrap interval, with relative SD $c/\sqrt R$ of the SE ratio, gives a perfectly
calibrated row a pass probability of $2\Phi(0.07\sqrt R/c - 2.576) - 1$. At $R = 4{,}000$ the
26-row gated family passes with probability 0.989 at $c = 0.726$ and 0.973 at $c = 0.756$, and
3,600 draws give 0.928 under the second. So 4,000 is the smallest multiple of 400 that reaches
0.95 under both.

A 400-draw pilot per cell reads each row's SE ratio, its $c$ with a bootstrap upper 90% bound,
its bias (on the optimal value's upper side, at least its mean regret $\theta_s - \theta_n$),
its clamp rate and each row's refusal rate before the declaration. The family product, both
phases included, must reach 0.95 at each row's upper $c$ and pilot bias. A gated row whose
plug-in pass probability at its pilot SE ratio is below 0.90 has its pilot extended on fresh
seeds. `tests/unit/test_learned_rule_ovb_limits_design.py` recomputes the table, the coverage and
bias legs, the inflated control's power and each necessity displacement and positive's power.

## Red-cell readings

These readings were declared before the run.

| red row | reading |
| --- | --- |
| SE-ratio or coverage band | a finite-sample red only when the SE ratio's 99% interval contains 1, the coverage's 99% interval contains 0.95, and a diagnosis finds no defect; it then reports with an owner row and its cell's registry row is withheld. Otherwise a defect suspect |
| bias equivalence | a defect suspect (a scale, share, fold-weight or centring error); a finite-sample red only when a paired diagnosis at n = 8,000 shows the bias falling at a second-order rate and finds no defect |
| `inflated_se_control`, a `rule_bound_necessity` control | a harness or component defect, with no finite-sample reading |
| a `rule_bound_necessity` positive | a defect suspect, since a relative scale error moves the end 2.6 times as far as at the calibration strength; a finite-sample red only when a paired diagnosis at n = 8,000 shows its bias falling at a second-order rate, the same end's calibration bias leg passes, and the diagnosis finds no defect |
| a refusal rate over its cell's bound (0.12 at S5, 0.015 elsewhere) | the cell is red, with no finite-sample reading, and its registry row is withheld until a redesign under a fresh declaration. A registered row licenses the limits where the package reports them, and S5's names its refusal rate |
| coverage just past the refusal cutoff | a gated positive whose $(2, 3]$ bin holds at least 300 draws is a suspect when the upper end of the bin's 95% Clopper-Pearson interval is below 0.935 for two-sided coverage, or below 0.95 for one-sided coverage (`near_cutoff_suspect`, with both bounds published). Through its bias margin the main gate accepts an end with two-sided coverage about 0.943 and one-sided about 0.956; at those edges a bin of 300 or 800 draws fires with probability at most 0.004 on either criterion. At about 800 bin draws, S5 $z = 0$'s expected count, a two-sided coverage of 0.90 fires with probability 0.95, and a one-sided coverage of 0.92 with 0.94. A suspect whose bin falls short of the cell's draws above 3, with the 95% Newcombe interval of the difference below 0, is a cutoff defect suspect (`near_cutoff_specific`): its registry row is withheld, and a diagnosis on fresh seeds that reproduces the shortfall keeps it withheld pending a redesign, with or without a code defect. A suspect not shown specific to the bin is diagnosed by paired arms on fresh seeds: its row is restored when the diagnosis passes the coverage band and bias equivalence at the same margins, and withheld otherwise |
| reporting and diagnostic rows | no verdict; a reporting row that misses calibration, or an exact-endpoint row whose lower 99% bound is below 0.96, is diagnosed before it is narrated |

## Reproduction

The study is declared in `tests/studies/learned_rule_ovb_limits.py`,
`tests/studies/learned_rule_ovb_limits_properties.py` and
`tests/studies/_learned_rule_ovb_limits_law.py`, with seeds `20891284` and `20891285`. The
pilot is `tests/studies/learned_rule_ovb_limits_pilot.py`. A declared run is
`python -m tests.canonical.learned_rule_ovb_limits.regenerate --output <scratch dir> --jobs <cores>`
with one thread per numerical library.
