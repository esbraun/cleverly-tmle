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
[The bound of a learned-rule value](../validation-methods.md#the-bound-of-a-learned-rule-value)
gives the fold-norm scale $\hat{\bar\nu} = \sum_v \omega_v \hat\nu_v$ the limits read, and
[the bound of the value of the optimal rule](../validation-methods.md#the-bound-of-the-value-of-the-optimal-rule)
gives the exact known scale and the majorant $M$ of the optimal value's upper side. Each row reads
one end of one bound as an estimate of its per-draw target, with the standard error of that end's
own curve, as [omitted-variable bound limit coverage](ovb-limit-coverage.md) does. The limit read
at that standard error must reproduce the reported one-sided limit to $10^{-10}$, or the run stops.

**No canonical implementation is compared.** No maintained package computes an omitted-variable
bound for a learned-rule value. DoubleML's sensitivity analysis covers the interactive regression
model's ATE and ATTE, not a regime value.

## What was tested

| setting | declaration |
| --- | --- |
| n | 2,000 in every cell |
| strengths | calibration: $c_Y = 0.3$, $c_D = 0.2$, $\rho = 1$, so $S = \lvert\rho\rvert\sqrt{c_Y c_D/(1 - c_D)} = 0.274$; necessity: $c_Y = c_D = 0.5$, $\rho = 1$, $S = 0.707$ |
| level | `omitted_variable_bounds(..., level=0.975)`: each one-sided limit is one end of the two-sided 95% interval a row writes |
| outcome and treatment learners | each reused law module's declared learners: logistic regressions on the pairwise products of the covariates and the treatment, correct models of their laws |
| truth | per draw: refit every fold rule with the package's `fit_on_rows` on the fit's training rows, require the stored fold rule on every row, and integrate $\theta_n$, $\sigma_0$ and each fold rule's representer norm on the law module's own trapezoid grid |
| policy | `gated` for S1 to S7; S8 to S10 report |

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

A cell gates only when the estimate it bounds reads `supported`, because a limit's label is never
better than its estimate's. S8 bounds a three-arm value and S9 and S10 an optimal value with an
estimated $g$, which read `experimental`, so those cells report and add no registry row. The run
stops if a cell's estimate reads another label than its role needs.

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
| `interval_calibration` | each gated end, and its `inflated_se_control` (the SE times 1.5) | a positive passes when the 99% bootstrap interval of its SE ratio lies in [0.93, 1.07], the 99% Clopper-Pearson interval of its coverage in [0.92, 0.98], and the 99% Student interval of its standardized bias in $\pm 0.25$ empirical SDs; the control passes when its SE-ratio interval lies above the band |
| `rule_bound_necessity` | each control below against its positive end on the same draw, at the necessity strengths | the positive's bias is equivalent, the control's is discriminated, and the least displacement over the 15 pairs is at least 0.25 positive-arm SDs |
| `reporting_necessity` | `upper_scale` at S9 | diagnostic, its displacement published |
| `exact_endpoint_coverage` | all 32 ends | diagnostic: the one-sided coverage of the exact endpoint $\theta_n \pm S\sigma_0\nu_n$ (and $\theta_s + S\sigma_0\nu_{\sup}$ on an optimal upper side) at level 0.975 |
| `fold_norm_gap` | the `weak_blip` and `exceptional` laws with S1's fit, 1,000 draws each | diagnostic: the gap $\bar\nu_n/\nu_n - 1$ and each end's one-sided coverage of the fold-norm target and of the exact endpoint |

The S8 to S10 rows of `interval_calibration` carry the diagnostic role: their intervals are
published and no verdict is stated.

| control | cell | defect it plants | exact-law displacement at the limit rule |
| --- | --- | --- | --- |
| `stratum_share` | S4 | the marginal value's fold-norm scale in a stratum, without $1\{S = s\}/p_s$ | 6.8 to 7.3 stratum SDs |
| `level_mask` | S5 | the representer without $1\{Z = z\}/q_z$ | 8.0 and 6.3 level SDs |
| `difference_known` | S6 | the value's fold-norm scale for the contrast with `Static(0)` | 2.43 contrast SDs |
| `difference_natural_course` | S6 | the value's fold-norm scale for the natural-course contrast | 14.3 contrast SDs |
| `upper_scale` | S7 | the learned-rule fold-norm scale on the optimal value's upper side | 2.60 value SDs |

No study control covers the stacked fold weights, the split mean or fold locality: equal folds
give the stacked weights no power, and the split-mean convexity gap is below the study's
resolution. Unit witnesses carry them.

## Sizing

Every cell draws 4,000 samples, and the primary phase 1,200 per gated cell. A normal model of the
99% bootstrap interval, with relative SD $c/\sqrt R$ of the SE ratio, gives a perfectly
calibrated row a pass probability of $2\Phi(0.07\sqrt R/c - 2.576) - 1$. At $R = 4{,}000$ the
26-row gated family passes with probability 0.989 at $c = 0.726$ and 0.973 at $c = 0.756$, and
3,600 draws give 0.928 under the second. So 4,000 is the smallest multiple of 400 that reaches
0.95 under both. A 400-draw pilot per cell reads each row's SE ratio and its own $c$ before the
declaration. A gated row whose plug-in pass probability at its pilot SE ratio is below 0.90 has
its pilot extended on fresh seeds. `tests/unit/test_learned_rule_ovb_limits_design.py`
recomputes the table, the coverage and bias legs, the inflated control's power and each
necessity displacement.

## Red-cell readings

These readings were declared before the run.

| red row | reading |
| --- | --- |
| SE-ratio or coverage band | a finite-sample red only when the SE ratio's 99% interval contains 1, the coverage's 99% interval contains 0.95, and a diagnosis finds no defect; it then reports with an owner row and its cell's registry row is withheld. Otherwise a defect suspect |
| bias equivalence | a defect suspect (a scale, share, fold-weight or centring error); a finite-sample red only when a paired diagnosis at n = 8,000 shows the bias falling at a second-order rate and finds no defect |
| `inflated_se_control`, `rule_bound_necessity` | a harness or component defect, with no finite-sample reading |
| reporting and diagnostic rows | no verdict; a reporting row that misses calibration, or an exact-endpoint row whose lower 99% bound is below 0.96, is diagnosed before it is narrated |

## Reproduction

The study is declared in `tests/studies/learned_rule_ovb_limits.py`,
`tests/studies/learned_rule_ovb_limits_properties.py` and
`tests/studies/_learned_rule_ovb_limits_law.py`, with seeds `20307960` and `20307961`. The
pilot is `tests/studies/learned_rule_ovb_limits_pilot.py`. A declared run is
`python -m tests.canonical.learned_rule_ovb_limits.regenerate --output <scratch dir> --jobs <cores>`
with one thread per numerical library.
