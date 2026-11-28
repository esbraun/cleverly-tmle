---
orphan: true
---

# Learned-rule omitted-variable bound limits

**Status: declared, not run.** This page states the design of the study before its run. It holds
no measured value and no verdict, and no `ovb_limit` registry row cites it yet, so every
learned-rule limit still prints the registry's unlicensed label. The registering change places
the page in the method-evidence index and adds the measured tables.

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
estimate's interval rule (range logit for a bounded mean, the skew-widened $t$ for S4's
continuous outcome, identity for the S6 contrasts). A limit read on a scale other than the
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
| level | `omitted_variable_bounds(..., level=0.975)`: each one-sided limit is one end of the two-sided 95% interval a row writes. Every verdict was read at this level; a licence at the default `level=0.95` rests on the same center, standard error and interval rule |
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
at the same count, and its registry sentence will name the property phase, its refusal rate and
its conditional coverage. A refusal is not a failure: the failure accounting counts recorded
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

## Properties

| family | rows | rule |
| --- | --- | --- |
| `interval_calibration` | each gated end, and its `inflated_se_control` (the SE times 1.5, with the reported interval rule at that SE) | a positive passes when the 99% bootstrap interval of its SE ratio lies in [0.93, 1.07], the 99% Clopper-Pearson interval of its coverage in [0.92, 0.98], and the 99% Student interval of its standardized bias in $\pm 0.25$ empirical SDs; the control passes when its SE-ratio interval lies above the band. Each positive also publishes its clamp rate and the one-sided coverage of its reported limit against the same target |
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
