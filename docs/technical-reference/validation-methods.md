# Sensitivity and validation methods

This page describes the instruments `cleverly` gives you to review a method, with point-treatment
and longitudinal fits as the main case.
[Which operations each result family runs](#which-operations-each-result-family-runs) gives the
diagnostic operations each result family declares. Each entry answers
three questions in the same order. Why do you use it? What does it tell you? How does it tell you
that?

The instruments fall into four layers, and the layers see different mistakes. Read them in order.
A layer does not replace the layer above it.

| layer | the question it answers | what it cannot answer |
| --- | --- | --- |
| [Diagnostics on the fit you have](#diagnostics-on-the-fit-you-have) | did this fit, on this sample, do what the estimator asked of it? | whether the estimator asked for the right thing |
| [Sensitivity to untestable assumptions](#sensitivity-to-untestable-assumptions) | how wrong would an assumption have to be to change the conclusion? | whether the assumption is in fact wrong |
| [Refutation and simulation you run](#refutation-and-simulation-you-run) | does the fitted workflow behave as it must under a known answer? | anything the law you simulated does not contain |
| [How the library certifies itself](#how-the-library-certifies-itself) | is the derivation this library implements the correct one? | how your own data behaves |

## What can make an interval miss?

A narrow interval can hide a group that hardly ever receives treatment. If nobody in that
group receives it, the sample can show little variation just where the outcome model
matters most. Read the [cautions](../user-guide/reading-output.md#cautions) before
interpreting the limits. The checks describe this sample. They do not adjust its interval.

### How much of the target can a few followers decide?

For one mean, count each row at each treatment level the policy can assign. Let $h$ be its
contribution to the target before dividing by $n$. With unit weights this is 1 for a
static mean, $g_1/P(A=1)$ for the control mean among the treated, or the policy probability
for that level.

Include observation weights once. Let $g$ be the chance of following and
being observed at the requested level, before limits. Use the probabilities that targeting
read, before any calibration for the variance. With limited probability $g_b$, a follower
receives weight $c=h/g_b$. For treatment assigned by cluster, combine contributions by
cluster and level, sum the weights and average the chances with weights $h$.

Either of two readings triggers `poor_overlap`.

1. A follower contributes $c^2$ to the sum of squared weights with probability $g$.
   Sort by $c^2g$ from largest to smallest. Among the rows holding half the sum of
   $c^2g$, count the expected followers $\sum g$. Fewer than 12 triggers the caution.
2. Sort by $c$ from largest to smallest. Take rows until $\sum g=1$, or all rows if
   the sum never reaches one. Their target share is $s=\sum h/n$. If the outcome model
   misses by $E$ in this group, the mean can move by $sE$.

   Flag $sE/\mathrm{SE}>1$.
   Use $E=1$ for a binary outcome. Otherwise use twice the outcome standard deviation,
   capped at the declared range if smaller. This is a sensitivity calculation.

For either ordering, adjacent keys within one part in $10^9$ enter together. Use only the
fraction of the final block needed to reach the cutoff, applying that fraction to every sum.
This keeps a permutation of tied rows from changing the reading.

At each visit, use the rows still following and the weight through that visit. Keep the
smallest first count and largest second reading. For the second count replace $g$ by
$g\rho_t$, since a follower who leaves later cannot supply the final outcome.
Start at $\rho_T=1$ and work backwards with
$\rho_t=\rho_{t+1}\sum c'/\sum(c'/g')$. Here $c'$ is the weight entering the next
visit and $g'$ sums the chances of its eligible levels. Count each person once per visit.

Use the standard error of each mean before the variance addition for unseen outcomes.
That addition can mask the problem the count looks for. A contrast inherits the findings
of both means. A missing reading, for example when there is no discrete follower count,
is a check the fit could not perform. It gives no reassurance.

### Where the overlap checks can miss

In a simulation with a group that neither model recognized, coverage was 0.01 and the
checks never fired. They also cannot detect clusters too rare to enter a sample
(coverage 0.87 to 0.89 with 26 unequal clusters) or rule out an error above two standard
deviations in an unseen group's continuous mean.

A lower limit can raise the chance of a few followers whose predicted outcomes are wrong
without reaching 0.65 standard errors of bias. Across 3,000 draws, intervals without a
caution covered 0.93 overall and 0.88 when at most 12 followers were affected. That split
was chosen after the run. Try a smaller bound. The original comparison found 0.887 in
that subgroup and 0.957 without a bound.

### Which rows carry the interval?

| Reading | Where to count | When to investigate |
| --- | --- | --- |
| `few_rows` | effective rows in an arm or level | below 20 with cross-fitting, 24 for ATT or ATC, 160 in sample |
| `few_rows` | rows deciding a coefficient or policy difference | below 24 |
| `few_rows` | dose window or continuous-time followers | below 60 in a window or 49 followers |
| `few_events` | events and non-events in the deciding rows | fewer than 10 of the rarer outcome, or the [hidden variance flag](inference.md#the-flag-for-several-treatment-decisions). A restored constant level contributes zero |
| `few_events` | [exact times with baseline treatment](continuous-time-survival.md#inference) | share of observed events by the target time below 40% for risks or 67% for restricted means, or above 85% |
| `few_events` | [exact times with treatment visits](continuous-time-longitudinal.md#event-counts-and-study-conditions) | fewer than 10 observed events of this cause by this time |
| `few_clusters` | independent groups or design degrees of freedom | below 20 effective clusters for point fits. Longitudinal estimates use their [own floors](inference.md#few-clusters) from 5 to 40, or 40 without a measured floor. Check below 15 design degrees of freedom on point fits and longitudinal replicate designs |
| `heavy_tail` | independent units carrying the variance of a nonbinary outcome | below 10 effective units. For centered influence values $u_i$, use $(\sum u_i^2)^2/\sum u_i^4$ after summing within clusters |

Check both tails of a binary outcome. With 100 treated people and a risk of 0.92,
the expected number without the event is only eight. For a continuous outcome an extreme
value absent from the sample contributes nothing to the measured variance. Without
declared bounds, unseen extreme values can make the interval miss.

### What changes inside a fold?

Centering $m$ equally weighted observations retains $1-1/m$ of their variance.
A separate update costs one residual degree of freedom per arm. At ten rows the loss
is about a tenth. Check `few_rows` below 10 effective observations in any arm or
centering group in a fold. Exclude zero weights and sum weights within clusters before
computing $(\sum w)^2/\sum w^2$.

For unequal weights the bias bound in standard errors is $\sqrt{cA}$, where $c$ is the
squared coefficient of variation of positive weights and $A=\sum_v 1/m_v$ over fold
sizes in the group. A value of at least 0.65 triggers the same caution.

For separate fold
updates let $k_v$ of $n_v$ positive-weight units be in the arm and let $g$ be the mean
of $k_v/n_v$. The split also triggers it when
$\sum_v(k_v-1)/n_v^2 < 0.8649 g^2\sum_v 1/k_v$.
In ten folds of 100 rows, alternating 10 and 90 treated gave coverage 0.76. Alternating
20 and 80 gave 0.88. Both triggered the check. Counts of 40 and 60 gave 0.94 without it.

### How much bias can limits leave?

For `limits_bind`, write $w=h(1-g/g_b)$ and let $w^+$ and $w^-$ be its positive and
negative parts, both nonnegative. With binary prediction $q$, compare the two extreme
assignments of the true risk. Take the larger of the averages of
$w^+(1-q)+w^-q$ and $w^+q+w^-(1-q)$. Summing signed weights could cancel errors in
opposite directions. For other outcomes use $E\sum |w|/n$.

Divide by the displayed standard error. At 0.65 standard errors a nominal 95% normal
interval covers about 90% under a fixed bias. The check starts at 0.65. Use the reported
scale for score slopes.

For cumulative limits add the clipped mass across visits times
$E$ and compare the result with the [omission reach](longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm) for the limits over follow-up. Keep the larger.
Working-model and blip coefficients use their own reach. If the reach is unavailable,
read the [withholding rule](inference.md#inference-status) separately.

### Which assumptions depend on the fit?

For `same_rows`, check in-sample learners outside the Donsker classes, more than one
column per 50 rows or 12.5 events, mediation without cross-fitting and DR-TMLE reduced
regressions with more than four coefficients. Try cross-fitting. With `fixed_weights`,
the interval omits the uncertainty of estimating weights. A coverage study can repeat
that estimation step. For `not_solved`, check the affected equation, numerical integration
or failed refits before using the interval.

## Diagnostics on the fit you have

These read the artifacts a completed fit already holds. They are cheap, and they run without
refitting a nuisance model.

### Positivity and overlap

**Why.** Most treatment-intervention clever covariates divide by an estimated density. A small
fitted denominator can create a large covariate. Targeting cannot create support that the data does
not contain.

**What it tells you.** The report describes fitted overlap, truncation, and concentration in
inverse-probability weights. It also describes concentration in each fitted score equation's
absolute clever-covariate load. These sample diagnostics do not prove population positivity.

**How.** `result.diagnostics.support()` returns a `PositivityReport` from
[`sensitivity/positivity.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/positivity.py).
It reports six separate quantities, because they fail in different places.

| quantity | how it is computed | what it describes |
| --- | --- | --- |
| per-arm weight concentration | Kish-equivalent rows and top-load shares from inverse arm weights | how unevenly the fitted arm weights are distributed |
| truncation | the units whose fitted mechanism values the bound changes | where the fit uses bounded rather than raw mechanism values |
| per-arm overlap | fitted treatment probabilities, reported by arm | empirical regions with limited fitted overlap |
| maximum clever covariate | the largest reconstructed absolute covariate value | the scale of the largest reported covariate |
| per-equation load concentration | Kish-equivalent rows and top-load shares from $|w_i H_{ij}|$ | how concentrated one fitted score equation's absolute load is |
| other mechanisms | fitted observation and intermediate probabilities when applicable | concentration outside the treatment mechanism |

The report is per arm. A multi-arm fit reads its arms from the parameter's structured index rather
than assuming two.

Missing-outcome and controlled-direct-effect reports add a derived denominator row. Its raw
quantiles describe the complete factor product. Its Kish summaries use the factorwise bounded
product on residual-contributing rows. They also include observation weights. This order matches
the targeting construction. The diagnostic never applies a separate bound to the product.

A fit with a declared missing treatment adds the factor row `P(Delta_A=1|W)` and the composite
row `P(A=a,Delta_A=1,Delta=1|W)`, or `P(A=a,Delta_A=1|W)` without `delta=`. The treatment and
response factors are read on the rows whose treatment is recorded. The composite row also reports
two numbers: its minimum, and the share of unit-arm cells below the propensity floor `g_lo`. That
floor is the scale at which R `drtmle`'s `tolg` floors the same product. The fit itself tilts the
composite inside the product of the factor floors. That product is `1e-6` at
`g_bounds=(0.01, 0.99)` and `nuisance_bound=0.01`, as
[the composite contract](dr-tmle/theorem.md#observational-missing-data-the-composite-indicator)
states.

Every mechanism row reads each unit at the arm the unit received. `Propensity` names that column.
A fit with more than two arms therefore weights each unit by its own denominator.

A derived row counts a clipped cell when any factor moves. Either bound can produce that count.
The verdict therefore names both truncation curves. It reads truncation from the factor rows and
the propensity. It reports product-weight concentration separately.

The derived row covers the marginal-mean groups. These are `mean`, `regime`, and `msm`, whose
covariate divides by the product. A fit that targets only `att`, `atc`, or an incremental
intervention gets no derived row. Those covariates divide by another quantity.

The report states that exclusion rather than leaving the row out in silence. `composed_excluded`
lists every targeted group the derived row does not describe. The summary names the alternative
denominator for each group. The list is empty when every targeted group forms the product. It is
also empty when no fitted factor stands beside `g`.

The fit retains exact absolute score weights for every reported group and equation.
`group_score_load` reads that fitted artifact.

For score equation $j$, $w_i H_{ij}$ is row $i$'s multiplier on the targeted residual. The report
summarizes its magnitude, $|w_i H_{ij}|$, for each equation separately. It does not include the
residual itself. The group row reports the equation with the smallest `targeted_ratio`.

The calculation does not collapse several equations through an L1 norm. Kish ratios and top-load
shares stay unchanged when a caller rescales one equation. The raw `max_load` retains that
equation's units.

The report does not rebuild a clever covariate from nuisance predictions. Each row pairs the
retained residual-multiplier load with the bound used by that fitted group. The `att` and `atc`
groups record `g_bounds_conditional`. The `mean` and `msm` groups record `g_bounds`. An ordinary
fit also records the bound's clipping count. If targeting changed the treatment mechanism and its
exact clipping mask was not retained, the count is unavailable and `group_score_load_omissions`
records why.

The public `diagnostics.support()` route provides group rows as follows.

| fitted group | support report | group row available |
| --- | --- | --- |
| `mean`, `att`, `atc`, or `msm` | `PositivityReport` | yes |
| regime | intervention-specific regime report | one row per regime equation |
| shift | intervention-specific shift report | one row per shift equation |
| incremental | intervention-specific incremental report | one row per outcome equation |
| longitudinal | `LongitudinalDiagnostics` from `support()` | no. A longitudinal fluctuation retains no absolute score weights |

A longitudinal result returns per-node leverage through `diagnostics.support()` instead.

The intervention-specific reports keep their ratio and support fields. Their `score_load` field
adds the fitted equation load without replacing those quantities. The report matches columns to
policies in declaration order and retains the fitted equation name. It does not parse generated
equation labels.

An incremental fit solves a second equation for the treatment mechanism. `score_load` describes
only the retained outcome residual-multiplier equation. The mechanism fluctuation does not retain
an equivalent row-level absolute load, so the report does not claim to summarize it.

The combined support row reports the most concentrated intervention equation separately. It does
not add that ratio to the mechanism effective-sample-size minimum or use it to assign status.

A fluctuation built by hand might not retain exact absolute score weights. The report does not
reconstruct an approximation. `group_score_load_omissions` names each omitted generic group and its
reason. Each intervention row uses `score_load_omission` for the same purpose.

The reason strings are machine-readable, so they are part of the API. Both paths accept an artifact
through `cleverly.data.weighting.validate_score_loads` and record the constants that module
declares. A given condition therefore produces the same text whichever report holds it.

| constant | what the report means by it |
| --- | --- |
| `SCORE_LOAD_MISSING` | no artifact arrived, so there are no exact absolute score weights |
| `SCORE_LOAD_NO_EQUATION` | an artifact arrived and the fit recorded no score equation for it |
| `SCORE_LOAD_SHAPE_MISMATCH` | the artifact is not one column per recorded score equation |
| `SCORE_LOAD_NOT_FINITE` | a load is negative, infinite, or `nan` |
| `SCORE_LOAD_EMPTY_MASK` | the fitted score mask selected no rows |
| `SCORE_LOAD_MASK_TOO_LARGE` | the mask holds more rows than the fitted data |

The table order is the guard order. A caller can be in the first two states at once, because
`check_support`, `check_policy_support`, and `check_incremental_support` all default to no artifact
and no equation names. That caller reads `SCORE_LOAD_MISSING`.

The empty-mask and oversized-mask conditions say opposite things: a fit that targeted nothing, and
a malformed block. A direct-call table in `tests/unit/test_intervention_load_diagnostics.py`
reaches each condition, under
`test_every_refused_score_artifact_names_the_one_condition_it_failed`.

Every generic group row and intervention `score_load` row carries these concentration keys.

| key | what it holds |
| --- | --- |
| `equation` | the score equation with the smallest Kish ratio over its rows with a nonzero load (`weighted_load_ratio`) |
| `n_total` | all rows in the fitted data |
| `n_targeted` | rows in the fitted score mask, including structural zeros in the selected equation |
| `effective` | Kish-equivalent rows for the selected equation's absolute load |
| `targeted_ratio` | `effective` divided by `n_targeted` |
| `total_ratio` | `effective` divided by `n_total` |
| `top_1pct` | the share of the load the largest 1% of rows hold |
| `top_5pct` | the share of the load the largest 5% of rows hold |
| `max_load` | the selected equation's largest absolute residual multiplier |
| `zero_load` | score-mask rows with a zero residual multiplier in the selected equation |
| `reported_repeat`, `n_repeats` | draw 01 and the total draw count, on intervention rows only |
| `lower_bound`, `upper_bound` | the exact treatment-mechanism bound for the group |
| `clipped_count`, `clipped_fraction` | units that bound changes, or unavailable when the exact targeted-mechanism mask was not retained |

Generic group rows select their equation, and the overlap summary's equation table and
concentration note print their share, by `effective` over the rows with a nonzero load,
`n_targeted - zero_load` (`cleverly.data.weighting.weighted_load_ratio`). The other arm's
structural zeros in an arm-indexed equation would otherwise rank a column by its arm's size. An
equation where no row carries a load ranks first, and the note says so. `targeted_ratio` keeps the
score-mask denominator, which the assessment's load line and intervention rows print as mask
rows.

`top_1pct` and `top_5pct` count at least one row each. Each key takes the largest
`max(1, ceil(fraction * n_targeted))` loads. At 20 score-mask rows or fewer the two keys therefore
report the same number, which is the largest single row's share. Read them as separate quantities
only above that size. The rounding rule lives in `cleverly.data.weighting.top_weight_share`.

The bound and clipping fields apply only to generic group rows. The repeat fields apply only to
intervention rows. A repeated fit's intervention load describes draw 01 and not its
coordinatewise median-combined estimate.

A generic group row carries no repeat fields. Its draw count comes from
`PositivityReport.n_repeats`, which the report records once for the whole fit. Every reader renders
the draw from the row or from the report, and no reader writes the count as a fixed string. The test
`test_the_group_load_row_counts_the_same_draws_the_report_does` in
`tests/unit/test_repeated_crossfit.py` holds the combined `support` row and
`PositivityReport.summary()` to one total.

The per-equation tests recompute these fields from the fitted score artifacts. They also use
multi-column controls with different equation scales and signs.

`max_load` and the maximum clever covariate answer different questions. The first includes score
weights and uses targeted rows. The second is unweighted and uses every row. The two need not agree.

Arm, mechanism, and group concentration are different descriptive quantities. The combined
`support` row reports them separately. It does not pool them into one minimum.

The truncation load counts units and not cells. A unit counts once when the bound moves any arm of
its mechanism. `Propensity` owns the rule the count follows. It clips a two-arm mechanism through
`g1` and takes arm 0 as the complement. It clips a mechanism with more arms column by column.

**What it grades, and what it only reports.** The report grades the truncated fraction and fitted
zero support. These findings describe the fitted procedure. They do not establish a population
positivity violation. The report does not grade any Kish ratio or top-load share. No published
result supplies a universal cutoff for these descriptive quantities.

The combined `support` row is `completed` when no graded finding applies. Do not read that status
as positivity clearance. Inspect the fitted probabilities, truncation, and concentration tables.

### Covariate balance and its null bands

**Why.** The weighted standardized mean difference (SMD) of a covariate shows whether the fit's
weights made the groups alike on it, but its size alone does not say whether a correct score
could have left it. A null band gives the SMD that scale.

**What it tells you.** On a point TMLE fit whose treatment mechanism is out of fold or declared,
`covariate_balance(result)` tests each weighted SMD against $H_0$: the score $s(W)$ is the
treatment's law given the covariates, so each row's treatment is an independent draw from its
score. $H_0$ is stronger than calibration: a correct score balances every covariate, while a
calibrated one need not balance a covariate it is not a function of. A row is a finding or
nothing; `passed` is `False` or `None`.

**How.** For contrast $(G, R)$, covariate $X$ and the fit's weights $\omega_i$ (base weight over
the clipped score of the row's own arm for the ATE, the tilted weights for the ATT or ATC), the
table prints $\mathrm{SMD} = (\mu_G - \mu_R)/s_X$ with Hajek means and $s_X$ the root mean of
the spread arms' base-weighted variances
([`sensitivity/balance.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/balance.py),
[`sensitivity/_balance_bands.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/_balance_bands.py)).
The test is of that printed, clipped number.

| term | definition |
| --- | --- |
| redraw reference (`reference="randomization"`) | $B$ draws of every row's treatment from the unclipped score (categorical over the arms for $K$ arms), each recomputing the clipped weights, the tilted weights, the Hajek means and the spread. With $k_{hi}$, $k_{lo}$ the draws at or above and at or below the observed SMD, $p = \min(1, 2\min(1 + k_{hi}, 1 + k_{lo})/(B + 1))$ (`smd_weighted_p`); a draw that leaves an arm empty counts in both tails |
| finding and band | a row is a finding when $p < 0.05/m$, evaluated in integers as $40 m (1 + k) < B + 1$ for the smaller tail count. With $k_{\max} = \lceil (B+1)/(40m) \rceil - 2$, `smd_null_low` and `smd_null_high` are the $(k_{\max}+1)$-th smallest and largest draws, so a row is a finding exactly when its SMD lies strictly outside the band. The band is not centred on 0 and is not a confidence interval for the SMD |
| family | the $m$ rows of the call with a finite SMD, spread and null scale, declared functions included; `band_level` is $1 - 0.05/m$. The family is the call's own, separate from the [calibration family](#calibration-slope-rule) |
| null-form scale | `smd_weighted_se` $= \sqrt{\sum_i \sum_a s_a(W_i)(\mathrm{IF}_i(a) - c_i)^2}/n$, with $\mathrm{IF}_i(a)$ the delta-method influence value of the SMD that row $i$ would have at arm $a$ and $c_i = \sum_a s_a \mathrm{IF}_i(a)$. The influence curve stacks the two Hajek means and the spread's arm variances, with the spread term $-\mathrm{SMD}\, \mathrm{IF}_s/s_X$ |
| clustered reference (`"normal_clustered"`) | with clusters the null does not say how treatments depend within a cluster, so redraws would understate the variance. The band is the plug-in centre $\pm z_{1-0.05/(2m)}\,\mathrm{se}$, with $\mathrm{se}^2$ the null-form sum plus the within-cluster cross-products $\sum_c \sum_{i \ne j \in c} (\mathrm{IF}_i - c_i)(\mathrm{IF}_j - c_j)$ over $n^2$, and $p = 2\Phi(-\lvert \mathrm{SMD} - \text{centre}\rvert/\mathrm{se})$. Below 40 [effective clusters](inference.md#the-effective-number-of-clusters) the bands are empty |
| plug-in centre | each Hajek mean with its indicators replaced by the unclipped score: $\sum_i \sum_a s_a(W_i)\, \omega_i(a) G_i(a) X_i / \sum_i \sum_a s_a(W_i)\, \omega_i(a) G_i(a)$, with $\omega_i(a)$ the clipped weight at arm $a$ and $s_X$ held at its observed value. Without a clip it is exactly 0, because the score cancels the inverse weight; with a binding clip it carries the clip's shift to first order |
| cost, work cap and large-call reference (`"normal_large"`) | each draw sums every arm's units through one product of the arm's indicator with a block of per-unit columns, $W$ in all: $K(3m' + 3)$ for the ATE, $(K - 1)(3m' + 3)$ for the ATT and $(2m' + 2) + (K - 1)(m' + 1)$ for the ATC, with $m'$ the contrast's columns (covariates and declared functions) and $K$ the arms. A draw is priced at $n(c_u + c_a K + c_w W) + c_b n W / b$ picoseconds, with $b$ the draws per batch, since the columns are rebuilt once per batch; the integer constants are an upper envelope of one-thread timings (`draw_price` in `_balance_bands.py`), so the price is a deterministic count that replays on any machine. $B$ defaults to $\max(2000, 800m)$, reduced so the call's price stays within 30 seconds but to no fewer than $200 m$. A call that would need fewer uses the normal reference with the plug-in centre and the null-form scale; a binary call with one covariate reaches it between $n = 5 \cdot 10^6$ and $10^7$. `draws=` forces redraws past the cap; `draws=0` gives the SMDs alone. Draws run in batches within a 256 MB budget, the per-unit columns and weights built one row chunk at a time |
| design references | on a point fit with a sampling design, the plug-in centre $\pm$ a critical value times a design standard error of the influence residuals $\mathrm{IF}_i(A_i) - c_i$, $p$ from the same law. `"replicate_t"`: the replicate variance of their totals, with $t_\nu$ at the design's degrees of freedom. `"normal_case_control"`: the stratified sandwich over the case and control strata or the matched sets. `"normal_two_phase"`: the centre moved by the augmentation with the phase-one regression, and the population null term plus the phase-two sampling term. `DESIGN_BAND_FORMS` sets which give findings; P0-C made the replicate and case-control bands tested and left the two-phase bands descriptive ([sampling designs](#inverse-weight-calibration)), where a row outside its band is printed and is not a finding |
| seed | `random_state=`, else the fit's seed, else fresh entropy; the draws use `SeedSequence([seed, 0x42414C31])`, a tag apart from every named seed tag of the package. `seed` records it, and passing it back replays the bands. The normal references run no draws and resolve no seed |
| declared functions | `functions={"name": callable}` adds a row per function in every contrast, standardized by its own spread. The callable receives the covariate frame in the data's backend, numeric covariates by name and each categorical covariate as one column of levels, over every row; the recorded-treatment mask is applied after |

The clip changes the target. Where the bound binds on a set of positive mass, the clipped SMD of a
correct score is not 0. The redraws recompute the clipped weights in every draw, and the normal
references centre at the plug-in, so a finding cannot come from the bound. Whenever the bound
moves a row, `band_note` prints the share it moved and says the band already accounts for the
clip.

On a declared mechanism the observed treatments are exchangeable with the redraws, so the
redraw p-value is exact at every $B$. An out-of-fold learned score is not fixed: under
cross-fitting every row's treatment trains the other folds' scores, and the reference holds the
fitted scores fixed. Its size there is measured, not guaranteed. An unpenalized out-of-fold
logistic nearly solves the balance equations of its own terms, so the test is conservative on
those rows and informative mainly on other functions, which is what `functions=` is for. A
flexible learner's out-of-fold weights can fail the bands on most fits of a law it could
represent; that describes those weights, not the law or the learner.

The registered
[inverse-weight calibration study](method-evidence/inverse-weight-calibration.md) measured the
family's any-finding rate at 0.0436 on oracle scores, 0.0477 and 0.0504 under the clustered
reference and 0.0466 to 0.0516 under the large-call reference, all gated at 0.075. On a correct
main-terms logistic with $W_1 W_2$ and $W_1^2$ declared, the redraw reference rejected on 0.0260 of
fits; the large-call normal reference serves learned scores above the cap with no measured
learned-score rate. The declared $W_1 W_2$ row of an omitted interaction was a finding on 0.9110
of fits. The package default library, as information only, gave a finding on 0.0067 of its fits
on a law it could represent.

A normal reference with the empirical influence-curve variance was rejected: it under-covers where
the weights are heavy, because the variance estimate is small when few heavy-weight rows land in a
group. The null-form variance removes that bias, but the statistic stays skewed, and at the
Bonferroni tail the family over-rejects; the redraw reference has no such error on a fixed score.

**Where the bands are empty.** `band_note` gives the reason, and the SMDs are still printed: a
non-TMLE fit (the [inverse-weight refusals](#inverse-weight-calibration)), an in-sample fitted
mechanism (`IW_IN_SAMPLE`), a collaborative C-TMLE working mechanism (`IW_SELECTED`; the working
mechanism is not meant to balance the covariates it left out), a direct `riesz_tmle` fit (the
redirect to its representer report), a mechanism whose rows do not sum to one, fewer than 40
effective clusters ([the effective number of clusters](inference.md#the-effective-number-of-clusters)),
and `draws=0`. Pass the `CovariateBalance` itself to `plotting.balance` so the figure
draws that table's bands, with its seed.

**Over time.** On a discrete-time fit, `covariate_balance` returns a `BalanceOverTime` whose
per-stratum `confounding`, `censoring` and eliminated-cause rows carry bands
(`sensitivity/_balance_time_bands.py`). A row at node $t$ compares two groups of $A_t$ within the
units that share the earlier treatments. Under the null that $A_t$ given the history $H_t$ follows
its fitted law, and conditional on $H_t$ (which fixes the stratum, the earlier factors and the
covariates up to $t$), the rows' labels are independent draws from $\hat g_t(\cdot \mid H_t)$. So
the construction above applies within each stratum: each draw redraws the labels at the node,
recomputes the bounded weight $1/\operatorname{bound}(\prod_{s<t} \hat g_s \prod_{s<t} \hat c_s
\cdot \hat g_t(a))$ at the drawn label, the groups, the Hajek means and the spread, and the band
and the p-value come from the draws. A censoring row redraws retention from the censoring factor,
with its own factor floored at `OWN_FLOOR`, and an eliminated-cause row the competing factor.

| term | over time |
| --- | --- |
| family | the per-stratum rows with a null law whose stratum expects at least $e_{\min}$ rows in each group under the fitted law, and whose covariate varies in the stratum. $e_{\min}$ is the smallest $e$ with $e^{-e}(1 + e) < 0.05/(4m)$, $m$ the candidate rows, so every row of the family can reach a finding; it reads scores, never labels. A row in the family whose observed group is too small for an SMD keeps no finding |
| draws and cost | $B = \max(2000, 800 m)$. One draw costs $6 K_e n_e p_e$ multiply-adds per stratum, the stratum's contrasts, rows and covariates; above the longitudinal work cap of $6 \cdot 10^{10}$ multiply-adds (`_WORK_CAP` in `_balance_time_bands.py`) $B$ is reduced to no fewer than $200 m$. Below that, and on a clustered fit (where independent redraws would understate the variance), each row prints the null-form error of its stratum's per-arm weight table, with the within-cluster cross-products when clustered, and no band, p-value or finding: over time the weights are cumulative products, and in strata of a few hundred to a few thousand rows that linearized error missed the redraw spread of the SMD by up to half, in both directions, so the normal reference's tail at the family level is not the nominal one (`NORMAL_UNCALIBRATED`; in the registered [longitudinal study](method-evidence/inverse-weight-calibration-longitudinal.md), 122 of 400 null data sets of 2,000 units in 200 clusters gave a finding, 0.305). `draws=` forces redraws above the cap |
| streams | an exposure draws from `SeedSequence([seed, BALANCE_TAG, crc32("<diagnostic>:<exposure>")])`, so a row's p-value does not depend on which other exposures the call bands, and the point table's stream does not move |
| feedback rows | no band: a later covariate may depend on the earlier treatment, so its weighted SMD is not zero under a correct mechanism, and no null law follows from the mechanism alone |
| averages | `average()` and the summary's tables average over strata by stabilized person-time, whose numerator depends on the node's labels, so the averages carry no band; `to_frame()` holds each stratum's band, p-value and `finding` |
| empty bands | in-sample learned factors (`IW_LONGITUDINAL_IN_SAMPLE`; a declared node keeps its band), a collaborative fit's selected mechanism, fewer than 40 effective clusters, a law whose rows do not sum to one, and `draws=0`; a clustered fit and a call above the work cap print the null-form error alone (above) |

The registered [longitudinal study](method-evidence/inverse-weight-calibration-longitudinal.md)
measured the bands' any-finding rate at 0.0355 on the true factors, 0.051 with heavy weights and
0.017 on a correct cross-fitted logistic, all gated at 0.075, and they found an omitted
interaction on every fit.

`functions=` stays refused over time, because the rows are the history's own columns.

**Continuous-time survival.** A `ContinuousSurvivalTMLE` fit's balance has three kinds of row
(`sensitivity/_balance_time_ipcw.py`). A `confounding` row weights each unit by
$1/\max(\hat\pi, f)$, and its labels are independent draws under the null, so it takes the exact
redraw with one stratum (reference `"randomization_ipcw"`). A `joint` row at target time $h$ compares the arms among the units whose
status at $h$ is known, $K = 1\{C \ge \min(T, h)\}$, weighted by $1/\max(\hat\pi \hat S_c(\tau^-), f)$
with $\tau = \min(T, h)$, and a `censoring` row compares one arm's known units with the whole arm.
A unit censored before $\tau$ does not show $T$, so these rows are not redrawn: their band is
normal.

Its centre is the plug-in null mean, the floored part of each weight summed over the
known rows reweighted by $K/\hat S_c(\tau^-)$. Its variance is that of the SMD less this estimated
centre, linearized in each row's weighted known indicator: given $(L, T)$, a joint row's variance
is $\sum_a \pi_a S_a h_a^2 - (\sum_a m^0_a c_a)^2$, with $c_a$ the Hajek coefficients,
$m^0_a = \pi_a/\max(\pi_a, f)$ and $h_a = w_a c_a - g/S_a$, where $g$ restores the unfloored weight
the centre carries; off the floor it is Part A's null-form term plus
$\sum_a (1 - S_a) c_a^2/(\pi_a S_a)$, and a censoring row's is $(1 - S) c^2/S$. Both assume censoring
independent of the event given the arm and the covariates (`IPCW_INDEPENDENT_CENSORING`). A row
with more than 5% of its known units on the floor (`FLOORED_SHARE_LIMIT`) has no band and stays out
of the family. The rows join Part B's family under its $e_{\min}$ rule, counted on the reweighted
known rows.

Unlike a confounding row's, their eligibility and floored share read the arm and
who was censored: a label-free rule would need $S_c(\tau^-)$ on rows censored before $\tau$.
**Shipped form: standard errors alone.** Pilot P0-C read these bands at the oracle censoring
retention on 10,000 data sets of two laws (`tests/studies/inverse_weight_calibration_families_p0c.json`).
Each row kind's family-wise rate exceeded 1.5 times its Bonferroni share: the joint rows 0.024 and
0.057 against shares near 0.015, the censoring rows 0.20 and 0.74 against 0.03, worst at the last
target time and on the covariate the censoring hazard reads, where $1/\hat S_c$ is largest and the
normal approximation fails. So both kinds print the SE with no band and no finding
(`_IPCW_FORM`), and the family holds the confounding rows alone; that family's rate was 0.045 to
0.049, and in the registered
[families study](method-evidence/inverse-weight-calibration-families.md) 0.047 at the truth and
0.001 on a correct fit, with a propensity that omits a covariate found on every fit.
`tests/unit/test_balance_over_time_continuous_bands.py` checks the centre and the variance
against a Monte Carlo over censoring draws on a small law with floored rows, with mutation
controls, and the gated form behind the switch.

| witness | what it checks |
| --- | --- |
| `tests/unit/test_balance_time_bands.py` | on a two-node fixed-score panel, the stratum layout against the table's SMDs; the stratum's redraw law, bounded denominators and covariates against the panel's declared scores; the Monte Carlo p-values and band ends against the exact law over all $2^{18}$ label assignments of one stratum, computed from those declared scores, at $B = 20{,}000$; three mutations against that law, each of which moves the band: holding the observed own factor, holding the observed spread, and redrawing the earlier node; feedback and small-strata rows without a band; the seed replay and the exposure streams; $e_{\min}$ at two family sizes; the draw floor; the clustered and the large-call calls printing errors with no band or finding, and the normal bands the study's form reads; on a fit, the point columns unchanged by the bands and the in-sample omission |
| `tests/unit/test_balance_time_scale.py` | the balance-over-time table, its band layers, layouts and null forms, and whole calls on every reference (randomization, clustered, large normal, and a fitted LTMLE table), bit for bit against a frozen copy of the code before its scaling rewrite, on witness panels with partial and whole-group missing values, infinities, constant groups, a singleton group, a stratum with no reference row, a three-level node, data weights, zero scores and four column layouts; the point report's null form on multi-arm, focal and zero-score contrasts; controls that a reordered sum, a re-associated product and an F-ordered layout are caught; an arm with no weighted row in a layer reads NaN rather than raising |

**What it does not tell you.** A table with bands prints the shared sentences of `iw_cannot_show`
(only the first on declared probabilities) and its own reference sentence, none of the
inverse-weight ones: balance on finitely many functions is a necessary condition only. It leaves
out the sentence on the calibration test's groups of the score, a test the table does not run.

| witness | what it checks |
| --- | --- |
| `tests/unit/test_covariate_balance_bands.py` | the influence curve against a numerical derivative for the ATE, ATT and ATC with two and three arms; the spread term in the scale and in the draws; the clustered cross-products; the null-form scale by hand; the clipped SMD of a correct score on an exact law; the redraw p-value against the enumerated null of six rows; the integer rule's agreement with the band; the unclipped draws and the per-draw tilted weights; the memory budget; the work cap, the large-call reference and its plug-in centre against forced redraws; the seed rule and the stream tag; each with a deliberate-mutation control |
| `tests/unit/test_balance_point_scale.py` | the point balance table, with and without bands, bit for bit against a frozen copy of the code before its one-copy rewrite, on fitted results that reach every path: two and three arms, the ATE, ATT and ATC, data weights, a categorical covariate, declared functions, cluster, replicate and case-control designs, missing treatments and the direct representer path; the grouped moments against the per-column moments with missing values, infinities, a constant column, one row and a zero weight total, which warns and then raises as before; the table's centring restored after each spread pass and after an error inside it; the score's clip check before any moment pass; four controls that a row-ordered block, permuted group rows, moments read after the centring and a refill without the centre are caught; one table refill per spread arm |
| `tests/unit/test_balance_redraw_pass.py` | the redraw pass against `math.fsum` sums on two, three and five arms, the ATE, ATT and ATC, with and without data weights and a binding bound, a longitudinal layer and declared functions (and the pass it replaced, at a looser bound); identical tail counts and bands over five seeds; the empty arm's `nan`, including the ATT rest arm on 1,000 rows; the GEMM width of each estimand, the price and the default draws it gives; the memory budget at five arms, one full batch at 3,000,000 rows included, and a longitudinal stratum's batch set by each layer's chunk; categorical level columns; a zero bound refused; five deliberate mutations (the tilt ratio swapped, the squared weight dropped, the rest widened, the ATE weight unclipped, and arm 0 as total minus arm 1), each caught |

### Truncation stability

**Why.** A truncation bound is a finite-sample choice. A conclusion that survives only at one bound
is a conclusion about the bound.

**What it tells you.** How far the estimate moves as the bound moves.

The bound regularises the fitted procedure. It does not change the requested estimand or define an
overlap-population estimand. A moving curve shows extrapolation sensitivity through the
second-order remainder.

**How.** Point-treatment `result.diagnostics.truncation_curve()` sweeps the `g_bounds` level and
**retargets** the cached nuisances of every split and combines them as the fit does. Ordinary, collaborative, and unguarded
doubly-robust fits refit no nuisance model, so their curves are retarget operations.

A guarded DR-TMLE fit retargets its cached primary nuisances and refits its reduced regressions at
each bound. Its row reports the `refit` cost and requires the `retarget_cached_nuisances` replay
slot, because the curve does not call `refit()`. The function `truncation_refusal` first runs the
checks of the reduction settings that the retarget reads. It also compares `guard`, `reduction`
and `reduced_crossfit` with the fitted construction. When a fit refuses those settings or they
differ from the fitted construction, the row reads `unavailable`. The facade call and the module
call then each raise `CapabilityError`.

| test | configuration | outcome |
| --- | --- | --- |
| `TestGuardedTruncationUsesCachedNuisanceReplay` in `tests/unit/test_capability_row_predicates.py` | a stratified fold policy | the curve runs, and the three surfaces agree |
| `TestTheGuardedCurveReadsItsReductionSettings` in `tests/unit/test_summary_and_message_accuracy.py` | `targeting="one_step"` on a foldwise fit | the three surfaces refuse |
| `TestTheGuardedCurveReadsItsReductionSettings` | a changed `guard`, `reduction` or `reduced_crossfit` | the three surfaces refuse |

An `AdaptiveIPTW` fit has no outcome regression to retarget. At each bound its curve clips every
key's cached initial mechanism, refits the reduced regression on the clipped index, and reruns
the targeting loop, on the fold slabs of a cross-fitted fit and in every draw of a repeated one.
Each point is therefore the fit at that bound, and the row reports the `refit` cost. A
Horvitz-Thompson mean divides by the truncated mechanism, so a bound that clips the true
mechanism moves the point toward a truncated functional, not only through the remainder. The
curve is descriptive: it names no preferred bound and makes no joint claim across bounds.
[Truncation curve](adaptive-iptw.md#truncation-curve) on the contract page states what WP302
covers at each bound, and `tests/unit/test_adaptive_iptw_truncation.py` checks each point
against a fresh fit at its pair.

`mechanism=None` sweeps the observation mechanism on a fit that estimates no treatment law, and
`g(W)` on every other fit. `truncation_refusal` in `sensitivity/positivity.py` then applies three
rules in order. The module call raises its sentence, and the capability row quotes it for the same
request.

| order | rule | refuses |
| --- | --- | --- |
| 1 | `observation_axis` | `mechanism=True` on a fit with no missingness and no intermediate mechanism |
| 2 | `incremental` | the treatment axis of an incremental fit, because $g$ is inside its estimand |
| 3 | `natural_course` | the treatment axis of a fit that estimates no treatment mechanism |

An incremental fit with missing outcomes reads `deferred` on `mechanism`, because
`mechanism=True` runs. `TestTheTruncationRowResolvesEachRequest` in
`tests/unit/test_capability_row_predicates.py` checks each request on five kinds of fit.

A declared known treatment mechanism adds a refusal per grid pair, after the axis rules. A `g(W)`
pair that moves a declared probability is a pair the fit itself refuses, so an explicit one raises
`CapabilityError` with the `invalid_declaration` code, and the point-treatment default grid omits
it. Longitudinal TMLE, whose grid is always explicit, applies the same refusal to the cumulative
product of declared node factors. `tests/unit/test_known_treatment_mechanism.py` and
`tests/unit/test_known_node_mechanisms.py` pin both refusals.
[Known treatment mechanism](point-treatment-tmle.md#known-treatment-mechanism) and
[known node mechanisms](longitudinal-tmle.md#known-node-mechanisms) state each fit's check.

The facade returns a `TruncationCurve`. It holds the frame, which `to_frame()` returns, and it
forwards attribute access, indexing, `len` and iteration to that frame. `summary()` prints one row
per parameter and pair: the estimate, its change from the fitted estimate, and the capped share or
score-cell count, with `*` on each parameter's fitted pair. Its reading is the largest absolute
change, divided by the fitted pair's `std_err` when the frame carries one. A frame that carries
`plugin_std_err` or no spread prints the change alone. The combined report keeps the frame, and
`report("truncation_curve")` returns the curve.

The returned frame records both ends of every evaluated pair. Scalar treatment-mechanism values
remain symmetric shorthand for `[bound, 1 - bound]`; observation- and intermediate-mechanism
values use `[bound, 1]`. A treatment-mechanism entry may also be an explicit `(lower, upper)`
pair with `0 < lower < upper < 1`, such as an asymmetric fitted pair, and is kept exactly; an
observation-axis entry is a number only. The frame also records each parameter's own fitted pair
and estimate, plus the signed difference from that estimate.

A repeated entry is evaluated once, and an empty grid is refused with `ValueError`, because it
names no row. The default grid includes every exact fitted pair, without
rounding, so every parameter has one fitted marker. An explicit grid is not expanded: when it omits
the fitted configuration, the fitted columns retain that configuration and every marker is false.

Longitudinal TMLE uses a different normalization and execution path. Its grid is always explicit.
A scalar `b` means the cumulative lower-only pair `(b, 1)`. An explicit `(lower, upper)` pair keeps
both limits. Point-treatment scalar treatment bounds instead mean `(b, 1 - b)`.

For each longitudinal pair, the diagnostic keeps the realized data, resolved plans, folds,
unbounded treatment and censoring predictions, weights, clusters, and estimand structure fixed. It
recomputes each bounded cumulative mechanism prefix. It then reruns the complete backward TMLE
recursion. It refits every bound-dependent outcome or pseudo-outcome regression and every targeting
update. It reuses no earlier-node outcome fit or prediction.

The diagnostic first replays the fitted pair. Every retained estimate, regimen fit, and MSM fit
must match exactly. This preflight runs even when the requested grid omits the fitted pair. A
mismatch makes the operation unavailable.

Each row is a descriptive ordinary LTMLE point estimate under one fixed bound. It is not a
cached-nuisance retarget and does not change the causal estimand. The curve reports no standard
error, confidence interval, preferred bound, selected-bound correction, or pass threshold.

The longitudinal frame carries one row per evaluated pair and reported parameter. The curve
resolves every grid entry first and drops a repeat after that, so a repeated pair is replayed once
and reported once. A scalar `b` and the pair `(b, 1)` resolve to the same entry, so a grid carrying
both collapses to one row.

| column | what it holds |
| --- | --- |
| `lower_bound`, `upper_bound` | the cumulative pair this row was evaluated at |
| `estimand` | the reported parameter this row describes |
| `psi` | the replayed point estimate under that pair |
| `fitted_lower_bound`, `fitted_upper_bound` | the pair the fit itself used |
| `fitted_psi` | the retained estimate under that fitted pair |
| `is_fitted_bound` | whether this row's pair is the fitted pair |
| `delta_from_fitted` | `psi` minus `fitted_psi` |
| `evaluated_score_cells` | the mechanism cells the contributing fits consumed |
| `truncated_score_cells` | how many of those cells the bound moved |

The longitudinal frame names its lower endpoint `lower_bound`. The point-treatment frame above
names the same endpoint `bound`. Read the endpoint under the name its own frame uses, because
indexing a longitudinal frame at `bound` raises `KeyError`.

Each count reads only the fits that contribute to that row's parameter.

| the parameter | the fits it counts |
| --- | --- |
| a level | its own regimen fit |
| a contrast | its two regimen fits |
| an MSM coefficient | every regimen and horizon cell for its cause |

`evaluated_score_cells` counts one cell for each row in each contributing node's reporting score
mask. That mask is the node's `trained_on` set, which is the rows whose clever covariate is nonzero.
Of those cells, `truncated_score_cells` counts the ones whose bounded cumulative product differs
from the raw product.

Neither count is a count of regression rows. On a single-fold fit, the node regression is fitted on
`fitted_on`, which is that score mask. On a cross-fitted fit, each fold's untargeted regression is
fitted on the score mask inside its training rows, and the pooled fluctuation solves over the whole
score mask.

A cross-fitted replay counts one out-of-fold mechanism pair, so every scored row counts once. The
pooled fluctuation at each node divides by that pair and by nothing else. The untargeted fold
regressions read no mechanism. The count therefore has one denominator for a single-fold fit and a
cross-fitted one.

`tests/unit/test_longitudinal_truncation_refit.py` pins the counts on a two-fold fixture, measured
under the package's drawn unstratified folds. At the bound 0.12 it reports 3 truncated cells of 112
for `ey_regimen[always]`, and 22 of 112 at the bound 0.3. The same module pins the movement of that
estimate at the bound 0.3. The replayed value is 0.74038, against a fitted value of 0.56304. A
longhand recomputation with its own fold recursions and Newton solves reproduces both values.

An MSM coefficient reads every regimen and horizon cell for its cause, and each cell is its own
backward pass. Its count adds one pass per cell to the same total. On a survival MSM that total can
exceed the sample size times the node count, which bounds one complete pass. A longitudinal MSM runs
at one fold, so no fold factor enters that comparison.

The combined diagnostic row reports the signed movement range for each parameter or working-model
coefficient. The retained frame keeps the fitted pair and the per-bound values.

A continuous-time survival fit bounds one product, $\hat\pi(a \mid L) \hat S_c(u^- \mid a, L)$,
from below at a floor $b$, in every cell of both arms. The walk masks the score to the received arm,
but its tilt multiplies the bounded weight into each unit's hazards in both arms, so a floor that
binds only counterfactual cells still moves the estimate. The curve refits the initial hazards once
from the stored estimator, at its stored seed, and first replays the fitted floor. Every reported
estimate and standard error, and the record's `initial_psi`, `bounded_share`,
`last_time_floor_share`, `frozen_share` and `off_grid_share`, must equal the fit exactly; a mismatch
raises `CapabilityError`, and the sentence names library versions, BLAS threads and
`VersionMismatchWarning`. The walk then reruns at each other floor.

The default grid is the fitted floor $f$ times 1/4, 1/2, 1, 2 and 4, inside $(0, 1)$, and its
`1` point is $f$ exactly. An explicit grid takes floors in $(0, 1)$; `mechanism=True` is refused.
The frame carries the point-treatment columns, so `plotting.sensitivity` draws it.
`truncated_fraction` is the point definition: the share of units with any cell of
$\hat\pi \hat S_c(u^-)$ on the time grid, in either arm, below $b$. `bounded_share` (the
received-arm cells while followed) and `last_time_floor_share` are their own columns, with
`frozen_share`, `converged` and `steps`. Check each floor against the fit at that `g_bounds`.

`tests/unit/test_continuous_survival_refute.py` checks the exact facts the construction gives. Two
floors below the smallest cell give bit-identical estimates and `truncated_fraction = 0`. Both
shares rise with $b$. Each row equals a refit of the stored estimator with `g_bounds=b`, on the
sweep's law and on a law whose censoring depends on the arm. Its witnesses are a floor between the
smallest cell and the smallest received-arm cell, which moves some estimate while `bounded_share`
stays 0, and a corrupted stored time, which the replay refuses. Its mutation controls are a curve
that floors received-arm cells only, which stays flat, and a floor on $\hat\pi$ alone, which fails
the exact refit check on the arm-dependent law.

`estimands=` restricts the emitted rows to the parameters you name. It accepts two forms.

| you name | the curve emits |
| --- | --- |
| a reported parameter, such as `ey[high]` | the row for that parameter |
| a registered target, such as `ey` | one row for each reported alias of that target, in report order |

The two forms coincide on a two-armed fit. There the target and its one reported alias share a
spelling. The curve refuses any other name, and it names the parameters the fit carries. It also
refuses an empty selection, which would emit no row. Each refusal comes before the first retarget.

The `truncated_fraction` column counts the units the bound moves. It follows the same rule
`Propensity` applies.

The count belongs to the bound pair the curve evaluated that row at. The `support()` report reads
`config.g_bounds`, or `config.g_bounds_conditional` when every reported estimate is an ATT or ATC
(ignoring `ipsi` and `natural_course`, which read no bounded propensity), so the two agree on a
row that carries the report's pair. On a fit that also reports a mean-group estimate, an `att` or
`atc` row carries `config.g_bounds_conditional` instead, and its count then differs. The fit's
`PositivityWarning` counts each group against the pair it applied and names the ATT or ATC pair
when that one moves more than 5% of units. A default binary fit reports `att` and `atc`, so it
warns at that pair too. A shift fit clips no arm
probability, so the column reports no value there.

Guarded DR-TMLE and longitudinal TMLE are refit exceptions. Guarded DR-TMLE refits its reduced
regressions because the swept bounds define two regression targets. Its primary outcome regression
and propensity stay cached. Longitudinal TMLE refits the complete recursion because each later
targeted prediction becomes the preceding regression's response. Their capability rows declare
`refit` and ask for `include_refits=True`. The longitudinal row also requires explicit `bounds`.

Longitudinal replay needs a stored recipe, a cloneable outcome learner, and a cloneable
pseudo-outcome learner. The recipe stores no fitted outcome model. Cross-fitted replay rebuilds
the out-of-fold mechanism pair at each bound, because the pooled fluctuation divides by that pair.
[Replay-only unavailability](scope-and-refusals.md#replay-only-unavailability) states the
`random_state` rule each learner must satisfy, and lists every omission code that makes the
diagnostic unavailable.

### Nuisance model quality

**Why.** A nuisance model can order the rows well and still predict probabilities that are too
extreme or too moderate. The clever covariate divides by the predicted probability itself, so the
spread of the predictions matters as well as their order.

**What it tells you.** The report gives prediction loss and calibration for each retained nuisance
fit. It also gives the candidate weights and risks when a Super Learner supplies them. For C-TMLE,
it retains the selector or outcome-adaptive fit. For repeated cross-fitting, it reports parameter
movement across split draws.

**How.** `result.diagnostics.nuisance_models()` returns a report for the fitted result family.
Point-treatment results return `NuisanceDiagnostics` from
[`validation/nuisance.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/nuisance.py).
That report contains propensity AUC, the calibration slope and its standard error, outcome fit
metrics, and Super Learner candidate details. The metrics are out-of-fold when the fit cross-fitted
its nuisances. They are in-sample when it used one fold, and `evaluation` records which. The
[calibration-slope rule](#calibration-slope-rule) below reads the slope, and the
[inverse-weight calibration](#inverse-weight-calibration) after it tests each treatment, response
and intermediate score on the scale of the weights the estimator divided by.

Longitudinal results return `LongitudinalNuisanceDiagnostics`. The report includes only models the
estimator fitted. Treatment and censoring models appear once per node because each model serves all
regimens. Outcome and pseudo-outcome models appear for each fitted regimen, cause, horizon, and
node.

| role | evaluation target | reported loss |
| --- | --- | --- |
| treatment | observed arm under the observed history | weighted negative log likelihood |
| censoring | observed retention under the observed treatment history | weighted negative log likelihood |
| outcome | final target in each fitted recursion | weighted Brier loss for a binary target, or mean squared error otherwise |
| pseudo-outcome | each earlier target in the fitted recursion | weighted mean squared error |

The treatment and censoring predictions come from the fitted observed-law pass. The report does not
refit those learners or reconstruct observed histories from regimen predictions. Each row uses
`evaluation` to label its loss as `out_of_fold` or `in_sample`.

Continuous-time survival results return `ContinuousSurvivalNuisances`: the library selections, the
censored PIT of the fitted survival and censoring curves with its Wald test, and the time-t table
of predicted against IPCW observed risk.
[Calibration of the fitted curves](continuous-time-survival.md#calibration-of-the-fitted-curves)
states the construction, the null and what the test cannot show. The local test of the same
curves given the covariates, `survival.diagnostics.local_calibration(result)`, is a separate call
([local calibration](continuous-time-survival.md#local-calibration-of-the-fitted-curves)). On a
longitudinal or continuous-time longitudinal fit both calls read each clock's fitted hazards along
each unit's observed path
([calibration of the fitted hazards](longitudinal-tmle.md#calibration-of-the-fitted-hazards)),
and their registered [study](method-evidence/longitudinal-calibration.md) licenses a verdict inside
the scope it measured.

`loss_name` is `log_loss`, `brier`, or `mse`. `loss` holds that role-specific value. The nested
`model` is a `NuisanceModelReport`. It retains calibration and learner-library details.

The `mse` field answers about node regressions alone. An outcome row or a pseudo-outcome row
reports its square loss there. A treatment row or a censoring row reports `nan`, because a
mechanism fit has no square loss. On a weighted fit, the `mse` value averages under the
observation weights.

The frame admits an empty value in `regimen`, `cause`, and `horizon`, because a mechanism row
carries no regimen identity. That row stores `None`, which a dataframe renders as `None` or as
`NaN` by column type.

For a categorical treatment, `log_loss` is the observed-class multinomial negative log likelihood.
The nested report uses `kind="multinomial probability"` and retains no binary calibration table.
Armwise calibration requires a separate report design because no treatment arm is privileged.

On a fit with `eliminate=`, each node has two retention rows. The `censoring` row scores the
censoring factor alone, $P(C_t = 1 \mid H_t)$, against the censoring indicator. The `competing`
row scores the prevented-cause factor, $P(D_t = 0 \mid H_t, C_t = 1)$, on the units that passed
the censoring node, against the composite retention.

`LongitudinalNuisanceDiagnostics.omissions` holds typed `LongitudinalNuisanceOmission` records. Each
record names `role`, `time`, and `reason`. An outcome or pseudo-outcome record also names
`regimen`, `cause`, and `horizon`, and a fold-level record names its `folds`. The reasons are in
the table.

| reason | role and time | why the row is absent |
| --- | --- | --- |
| `LONGITUDINAL_CENSORING_NOT_FITTED` | `censoring`, no time | the design has no censoring columns, so the fit made no censoring fit |
| `LONGITUDINAL_NO_CENSORING` | `censoring` at one node | no eligible unit was censored at the node, so its factor is exactly one and no learner ran |
| `LONGITUDINAL_NO_CENSORING_IN_FOLD` | `censoring` at one node | one training fold had no censored unit and predicts one. Its held-out fold holds every censored unit at the node. The node's model row stays |
| `LONGITUDINAL_NO_PREVENTED` | `competing` at one node | on a fit with `eliminate=`, no unit that passed the censoring node had a prevented event there, so the prevented-cause factor is exactly one and no learner ran |
| `LONGITUDINAL_NO_PREVENTED_IN_FOLD` | `competing` at one node | one training fold had no prevented event and predicts one. The node's model row stays |
| `LONGITUDINAL_HELD_DECISION` | `treatment` at a later node | the node holds the baseline decision, so its factor is exactly one and no model ran |
| `LONGITUDINAL_CLASSIFIER_RATIO` | `treatment` at a continuous node | the classifier ratio route fits no density |
| `LONGITUDINAL_KNOWN_MECHANISM` | `treatment` or `censoring` at one node | the data declares the node's factor known, so the fit read the declaration and no learner ran |
| `LONGITUDINAL_CONSTANT_TARGET` | `outcome` or `pseudo_outcome` at one node | every follower held 0, such as no event at the node, or every follower held 1. The regression is that value and no learner ran |
| `LONGITUDINAL_CONTINUATION_NOT_SCORED` | `continuation` at each node before the last horizon, by regimen and cause | on a hazard fit with covariates after baseline, the regression of the future is a hazard curve fitted on soft events from the targeted later nodes, with no observed label to score it against |
| `LONGITUDINAL_CONSTANT_TARGET_IN_FOLD` | `outcome` or `pseudo_outcome` at one node | one or more training folds held 0, or held 1, while the sample did not. Those folds fitted no learner, and `folds` names them. The node's model row stays |

`to_frame()` starts with the row identity, evaluation, loss, model name, and model kind. It then
adds the union of metrics that the nested model reports. A binary row reports
`calibration_slope` and `calibration_slope_se`, from the fit's folds and cluster codes. An outcome
or pseudo-outcome row with a continuous target reports its linear slope as `regression_slope`. The
longitudinal report applies no calibration rule.

Read the propensity AUC as a positivity signal and not as a score. A higher AUC means the treatment
is more predictable, which means the arms overlap less. Higher is not better here.

One exception changes the interpretation. A C-TMLE propensity is a selected working mechanism, not
the estimated treatment law given the complete adjustment set. The report records this role in
`treatment_role` and retains the exact method artifact in `selection`. `TMLEResult.ctmle_selection`
returns that same artifact, typed. The report keeps every AUC and calibration value.

The role drops exactly two claims. Both claims read a treatment law that a collaborative fit never
estimates.

| claim the report can make about the propensity | on a collaborative fit | why |
| --- | --- | --- |
| an AUC below 0.55 means overlap is excellent and confounding by these covariates is limited | dropped | an intercept-only candidate gives an AUC near chance by construction, so the claim describes a model nobody fitted |
| a calibration-slope finding says the predictions are more extreme or more moderate than the observed rates | dropped | the same reason. A selected working mechanism has no calibration target. An intercept-only candidate has no slope at all |
| an AUC above 0.9 signals a positivity problem | kept | `CTMLE._nuisances` puts the selected mechanism on `nuisance.propensity`, so it is the denominator the clever covariate divides by. An AUC near one there means the fitted weights are near-degenerate |
| a super learner weight above 0.8 on the marginal mean means the model contributes little | kept | the note states a fact about a learner library, not an interpretation of the treatment law |

`tests/e2e/test_ctmle.py` holds both halves of this rule. Its
`test_the_role_suppresses_two_claims_and_no_others` mutates the retained report and asserts that
each dropped claim returns under `estimated_treatment_law`. Its
`test_a_mean_only_learner_library_is_reported_for_a_working_model_too` raises the mean weight on a
working model and requires the note. Use `support()` to inspect the denominator the selected
mechanism creates.

The selector artifact retains every candidate, risk, fitted fold, and the selected index. The
outcome-adaptive artifact retains its design, its outcome-prediction features and its treatment
risk, and under the per-arm design the risk of each arm. Each artifact
renders one sentence through `describe()`. The nuisance summary and the combined assessment row
both print that one sentence.

| artifact | what `describe()` renders |
| --- | --- |
| `CTMLESelection` | `C-TMLE greedy selected candidate 2 of 4 for ate` |
| `CTMLEOutcomeAdaptiveFit`, `oat_design="per_arm"` | `C-TMLE outcome-adaptive fit used one Qbar feature per arm in 2 binary mechanisms` |
| `CTMLEOutcomeAdaptiveFit`, `oat_design="shared"` | `C-TMLE outcome-adaptive fit used 2 Qbar features in one categorical mechanism` |

On a repeated fit these objects describe draw 1, because the result retains method-specific state
for that draw. The nuisance summary and the combined assessment row render the scope through
`cleverly.utils.text.format_draw`, as `draw 1 of 3`. The score-load rows above print the
zero-padded `draw 01 of 03` instead. Those rows pad every style, so a table cell and the
sentence that describes it agree on one width.

A repeated longitudinal fit follows the same rule. `support()` and `nuisance_models()` describe
draw 1 and carry `n_repeats` and `reported_repeat`. `score_equations()` reports every draw and adds
a one-based `draw` column. `tests/unit/test_longitudinal_repeats.py` checks both reports.

`repeat_spread` contains one `RepeatSpreadRow` per reported parameter when the fit uses two or more
draws. The row pairs the split standard deviation across every retained draw with the
median-combined result's standard error. `LongitudinalNuisanceDiagnostics.repeat_spread` holds the
same rows for a longitudinal fit, and `LongitudinalResult.repeat_spread()` returns the standard
deviations.

Both quantities are on the inference scale of the estimand. That scale is the log scale for a ratio,
and the outcome scale otherwise, so `ratio_to_standard_error` divides two like quantities.
`test_a_ratio_takes_its_spread_on_the_scale_its_standard_error_lives_on` in
`tests/unit/test_repeated_crossfit.py` reads `ate`, `rr`, and `or` off one fit. The ratio is
descriptive and has no pass threshold.

A selector-path collaborative fit supplies no standard error, so its row pairs the spread with the
plug-in diagnostic. `repeat_spread_frame()` then names the last two columns
`plugin_standard_error` and `ratio_to_plugin_standard_error`. The printed table heads them
`plugin se` and `sd/plugin se`. The `RepeatSpreadRow` fields keep their names.
`cleverly.inference.influence.spread_name` holds each renamed column.

A one-draw fit retains an empty tuple instead of reporting zero. A table cell with no finite value
prints `-`. `repeat_spread_frame()` follows the input dataframe backend.

`repeat_spread_omission` names the cause of every missing spread, and `selection_omission` does the
same for an absent artifact. Both read a constant that `cleverly.validation.nuisance` declares, so
one condition always produces one text.

| constant | what the report means by it |
| --- | --- |
| `SPREAD_SINGLE_DRAW` | the fit drew the split once, so there is no between-draw spread |
| `SPREAD_UNAVAILABLE_DRAWS` | some draw reported no estimate for the named parameters |
| `SPREAD_NOT_FINITE` | the spread exists and is not finite for the named parameters |
| `SPREAD_NO_PARAMETERS` | the result reports no parameter to take a spread of. No fitted result reaches this state, because every fit reports at least one estimand |
| `NUISANCE_SELECTION_MISSING` | the fit declares itself collaborative and retains no `ctmle` artifact |

The summary and the combined row print a spread reason only above one draw. `SPREAD_SINGLE_DRAW` is
the ordinary state of an ordinary fit, and printing it would put an "unavailable" line under every
report this package produces.

### Calibration-slope rule

**Why.** A learner can predict probabilities that are too extreme or too moderate for the observed
rates. The calibration slope measures that spread. A finding asks the analyst to review the
learner. It is not evidence that the estimate is biased.

**What it tells you.** The table defines the statistic and the rule.
`cleverly.validation.nuisance` implements both.

| term | definition |
| --- | --- |
| calibration slope | the last coefficient of a weighted logistic regression of the label on one indicator for each validation fold and on $\operatorname{logit} \hat p$, with no other intercept. A slope below 1 means the predictions are more extreme than the observed rates. A slope above 1 means they are more moderate. An in-sample fit has one fold, which gives the pooled recalibration of Cox (1958). For the conditional-mean report of a continuous or bounded outcome the regression is weighted least squares of the outcome on the fold indicators and the out-of-fold prediction, and the slope reads the same way (`_linear_recalibration`) |
| standard error | the sandwich. With $B = X^\top \operatorname{diag}(w \mu (1 - \mu)) X$ ($B = X^\top \operatorname{diag}(w) X$ for the least-squares slope) and the score $s_i = w_i (y_i - \mu_i) x_i$, the curve of the slope is $n (B^{-1} s_i)_{\mathrm{slope}}$. `influence_variance` reads the curve with the fit's cluster codes |
| omission | `NuisanceModelReport.calibration_omission` names why a report has no slope, and `summary()` prints it under the table. `to_frame()` has no column for it. `CALIBRATION_CONSTANT_WITHIN_FOLDS` is the state of a mean-only learner or an intercept-only mechanism. `CALIBRATION_SEPARATED` means that in every fold one threshold on $\operatorname{logit} \hat p$ splits the labels, the same way in each fold. The likelihood then rises without bound in the slope. A Newton fit that does not converge, a singular information matrix, or a standard error that is not finite also removes the slope |
| tested models | every probability report and every conditional-mean report of the outcome with a finite slope and standard error, except a C-TMLE working mechanism, on an out-of-fold fit, so the outcome regression counts. An in-sample fit tests no slope. $K$ adds to these slopes the tested members of the [inverse-weight calibration](#inverse-weight-calibration), so a binary-treatment fit with an outcome model has $K = 4$ |
| level | with $K$ tested models, the interval is the slope plus or minus $z_{1 - 0.05 / (2K)}$ standard errors. That is a Bonferroni split of `CALIBRATION_FAMILY_ALPHA` over the slopes and the inverse-weight members together (`NuisanceDiagnostics._family_size`) |
| finding | the interval lies above 0 and excludes 1 |
| no finding | the interval contains 1, reaches 0, or lies below 0 |
| message | the model, the direction, the slope, the interval, the AUC, and for `propensity`, `propensity[<arm>]` and `missingness` the largest untruncated inverse weight. That weight is the largest $1 / \hat p$ of the observed label over the rows whose weight uses it, before any truncation bound applies |

The fold intercepts matter. Cross-fitting moves the level of each fold's predictions against that
fold's labels. With one pooled intercept that movement drives the slope, and a prediction that is
constant in each fold reads close to $-(V - 1)$. At three folds,
`test_w4_a_fold_constant_prediction_has_no_slope` pins that pooled slope within 0.05 of $-2$.

Four facts shape the rule. Each has its source or its witness.

| fact | source or witness |
| --- | --- |
| the slope measures spread, not specification. The limit $\eta^*$ of a logistic model with an intercept and main effects solves $E[(A - \operatorname{expit} \eta^*)(1, \eta^*)] = 0$, so its population slope is 1 whether the model is correct or not | the score equations of the model. [Riley et al. (2021)](../references.md#calibration-of-prediction-models), Section 2.1.2, state the in-sample case |
| estimation noise can put the out-of-fold slope of a correct model below 1 when the signal is weak or the covariates are many | Riley et al. (2021), Section 2.1.2. The [calibration-slope study](method-evidence/calibration-slope-warning.md) measures the mean slope of a correct model on four covariates |
| an unpenalized logistic model with an intercept has an in-sample slope of exactly 1; a penalized or class-weighted fit, a one-vs-rest arm of a multinomial fit, and a declared or collaborative treatment mechanism need not, so the in-sample note names only unpenalized two-class `LogisticRegression` models of an ordinary TMLE fit (`slope_one_in_sample`); the slope is 1 up to the solver's tolerance | Riley et al. (2021), Section 2.1.2. `test_w10_an_in_sample_fit_carries_no_test`, `test_w10b_only_an_unpenalized_two_class_fit_is_called_slope_one` |
| the slope measures the spread of the predictions, and it is read with the calibration intercept, not alone | [Stevens and Poppe (2020)](../references.md#calibration-of-prediction-models), Sections 3 and 4, and [Van Calster et al. (2019)](../references.md#calibration-of-prediction-models), section "How to assess calibration?" |

No read source gives a fixed band or a rule for cross-fitted nuisance predictions. The interval, the
Bonferroni split and the gate at 0 are therefore design decisions of this package. The gate at 0
refuses to read a spread where the slope shows no association between the predictions and the
label.

**Limits.** A prediction at 0 or 1 has a logit near $\pm 27.6$ after the clip, and a few such rows
can move the slope toward 0. When the interval reaches 0, the rule gives no finding. Read the
calibration table and the AUC beside the slope.

| witness | what it checks |
| --- | --- |
| `tests/unit/test_calibration_slope_rule.py` | the slope and its standard error on weighted data with three folds equal an independent fit to 1e-10. The weights, the clusters and the fold intercepts each move the result. The file also checks the truth table of the rule, the Bonferroni divisor, the gate at 0 and the in-sample gate. A correct weak-signal fit at a seed where the old band fired gives no finding, and a doubled or halved logit gives one |
| [calibration-slope warning](method-evidence/calibration-slope-warning.md) | the standard error of the slope for a known propensity, the rule's false-warning rate on five laws with a binary outcome (a continuous-outcome fit adds its outcome regression to $K$, which no measured law had), the old band's rate on the same fits, and detection on two tempered learners, over 10,000 samples each |

### Inverse-weight calibration

**Why.** The clever covariate divides by the fitted score, so the estimate depends on the score's
calibration where the score is small. The calibration slope cannot see one common failure there.
For a logistic maximum-likelihood limit $\bar\pi$ with an intercept, the score equations give
$E[(\pi_0 - \bar\pi)(1, \operatorname{logit} \bar\pi)] = 0$, so the population slope is exactly 1
however wrong the model is. A binned moment on the inverse-weight scale is not blind to it.

**What it tells you.** For each mechanism level it tests whether the fitted score is calibrated
within groups of that score, on the scale of the inverse weight. The null is calibration, not
correctness: a score that coarsens the propensity is calibrated and passes. A finding asks the
analyst to review the learner. A pass is never reported (`passed` is `False` or `None`), because
calibration within groups is a necessary condition only.

**Work per assessment.** On a point `TMLEResult`, [preview the work](../user-guide/assessment.md#budget-for-the-model-checks)
with `result.assessment_work()`. The preview groups scores to determine the reference and
family size $K$, including eligible slopes. The cap applies to $B$ times `work_rows` for one
reading. Count grouped members even when they contribute no test to $K$ if the reading
still simulates them.

For independent redraws, `per_reading` counts indicator draws.
For a case-control bootstrap it counts $B$ replicates per grouped member. Each replicate
resamples the full strata or whole matched sets, including units with zero moment vectors.

`per_assessment_upper_bound` allows one reading with unlimited retention and two with any
finite byte budget. Validation and diagnostics each request the model report once at most,
and the cache can evict it between requests. The bound ignores current cache contents.
Analytic references cost zero draws, though two-phase augmentation may fit models.
`result.assess(include_redraws=False)` skips the entire report on both paths, leaving the
joint testing family intact for a later full call.

**How.** `cleverly.validation.inverse_weight_calibration(result, random_state=None, draws=None)`
returns the same reading that `result.diagnostics.nuisance_models()` carries as
`weight_calibration` on a seeded fit, or when the reading's recorded `seed` is passed
([`validation/_weight_calibration.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_weight_calibration.py)).
On a refused fit the report's `weight_calibration` is `None` and `weight_calibration_omission`
holds the refusal. `to_frame()` gives one row per member with its `contradictions`, `boundary`
and omission, `groups_frame(name)` gives a member's groups, and `family_size` records $K$.
Fix a level with indicator $D_i$ and score $s_i$: arm $a$ of the treatment with
$s_i = \hat\pi(a \mid W_i)$, the observed level of the response mechanism read at the row's own
arm, or a targeted level $z$ of an intermediate. For a group $g$ of score values the moment is

$$M_g = \sum_i w_i (D_i / s_i - 1)\, 1\{s_i \in g\},$$

whose mean is zero for every group when the score is calibrated
([van der Laan, Lin, Carone and Luedtke 2025](../references.md#calibration-of-prediction-models), Section 2.2,
with $h = 1\{\cdot \in g\}$).

| term | definition |
| --- | --- |
| members | one per level: `propensity[<arm>]` for each arm of an arm-coded treatment (the two arms of a binary treatment weigh the same residuals by $1/s$ and $1/(1 - s)$, so both enter), `treatment_observation`, `missingness`, and `intermediate[<level>]` for each targeted level |
| groups | ten equal-count bins at the distinct deciles of the score, right-closed, so ties never split. Walking up from the lowest score, bins merge until both effective expected counts $(\sum_g w s)^2 / \sum_g w^2 s$ and $(\sum_g w (1 - s))^2 / \sum_g w^2 (1 - s)$ reach the floor `IW_FLOOR` $= 10$; a final short run joins the group below. The rule reads scores and weights, never labels. On a cross-fitted fit the deciles are cut within each fold, on the score's mid-rank in its fold (`fold_key`), and bin $b$ of every fold forms one group; the cumulative members cut each fold's own $\log \Omega$ edges the same way. Each fold's scores come from models fitted on the other folds, whose labels move against the fold's own, so with discrete covariates edges cut across folds split a covariate cell's near-tied scores by fold: in simulation, correct logistic fits were flagged at 0.05 about 30 percent of the time on pooled deciles and 4.5 percent within folds |
| rows at 0 or 1 | removed from the statistic and counted. One row at $s = 0$ that received the level, or at $s = 1$ that did not, contradicts the null, and the member is a finding with $p = 0$, under every reference, under `draws=0` and under the descriptive large-call form, because one such row falsifies the null with certainty. A member whose other rows form no group is untested for too few rows: it keeps $p = 0$ and gets no finding |
| null variance | $V = \sum_i w_i^2 (1 - s_i)/s_i\, e_i e_i^\top$ plus, with clusters, the within-cluster cross-products $\sum_c \sum_{i \neq k \in c} w_i w_k x_i x_k e_i e_k^\top$, with $x_i = D_i/s_i - 1$. The diagonal is the exact variance under $D_i \mid s_i \sim \operatorname{Bernoulli}(s_i)$. The empirical sandwich was rejected because it estimates a low-score group's variance by its few observed rows and over-rejects in the strata the test is for |
| statistic | the Wald statistic $W = M^\top V^{+} M$ on $r$ groups. Unclustered, $V$ is diagonal and $r$ is the number of groups. Clustered, eigenvalues below $10^{-10}$ times the largest leave the rank, and one below $-10^{-10}$ times the largest gives `IW_NOT_PSD` |
| reference (`reference = "redraw"`) | on independent rows, the law of $W$ under $D^*_i \sim \operatorname{Bernoulli}(s_i)$ drawn afresh, with the groups and $V$ held, since they read scores and weights only: $p = (1 + k)/(B + 1)$, with $k$ the draws whose $W^*$ is at least $W$ (ties counted), recorded as `exceedances`. Exact at every $B$ on a fixed score (a declared mechanism); on an out-of-fold learned score the redraw holds the score fixed. A member is a finding when $20 K (1 + k) < B + 1$, the integer form of $p < 0.05/K$. $B = \max(2000, 400 K)$ |
| cost and cap | each draw costs one uniform per row redrawn, about 5.5 ns. Without `draws=`, a reading runs while $B$ times the rows redrawn by all its members stays within `_IW_DRAW_CAP` $= 2 \cdot 10^9$ drawn indicators (about 11 s on one thread). Above it $B$ is reduced to the largest count within the cap, down to $200 K$, and the resolution $1/(B + 1)$ is printed. For a binary fit at $K = 4$ the reduction starts at $n = 5 \cdot 10^5$ |
| large-call fallback (`"chi_square_large"`) | below $200 K$ redraws the reading uses the chi-square reference on $r$ degrees of freedom and prints a note with the time forced redraws would take. At $n = 2000$ the chi-square tail over-rejects at the member level on a heavy-tailed law (an earlier pilot: 0.0160 at 0.0125 on L1 oracle scores), which is why the redraw reference serves independent rows. At $n = 10^5$ the pilot P0 measured the fallback's member-level rate at 0.0128 at 0.0125 on L1 oracle scores (128 of 10,000 draws, 99% upper bound 0.0157), within the 0.01875 ceiling, so its members give findings at $p < 0.05/K$. Cell S1N of the registered [`inverse-weight-calibration` study](method-evidence/inverse-weight-calibration.md) gated that rate at 40,000 draws and measured 0.0138, within the ceiling. `draws=` forces redraws past the cap |
| clustered (`"chi_square_clustered"`) | the chi-square reference with the within-cluster term, because independent redraws would ignore the within-cluster dependence the cross-products estimate. Its member-level rate is disclosed, not gated: P0 measured 0.0090, 0.0140 and 0.0125 at $0.0125$ for $\sigma_b = 2$, 2.5 and 3 on law LC. `draws > 0` on a clustered fit raises `ValueError` |
| seed | the explicit `random_state`, then the fit's seed, then fresh entropy, which is noted and recorded in `seed`. Each member draws from `SeedSequence([seed, IW_TAG, crc32(name)])`, so its p-value depends neither on the member order nor on another member's draws. `nuisance_models()` takes no argument: it resolves the fit's seed the same way, so passing the recorded seed reproduces its p-values. Neither chi-square reference resolves a seed. `draws=0` gives the statistics with no p-value; any other value below $20 K$ raises `ValueError` |
| descriptive size | `chi_square_error` is $\sum_g p_g \bar r_g^2$ with $\bar r_g$ the weighted mean of $D/s - 1$ in group $g$, a coarsening of the source's eq. (1). `chi_square_error_null` is its expectation under the null. Neither is tested |
| family | the slopes and the tested members share one Bonferroni family of size $K$ (the [calibration-slope rule](#calibration-slope-rule)). A member is a finding when $p < 0.05 / K$. The count reads no labels, so a member that turns out `IW_NOT_PSD` stays counted, with no finding. The overfit-gap check of `diagnostics.learners()` reads only this count and the slopes, so it builds the members' eligibility and groups with no statistic, draw or seed |
| omissions | `IW_IN_SAMPLE` (a fitted score read on its own training rows), `IW_SELECTED` (a C-TMLE working mechanism, a tilted response mechanism, or the per-arm design factor of an outcome-adaptive treatment fit), `IW_FEW_CLUSTERS` (fewer than 40 effective clusters), `IW_TOO_FEW` (no group reaches the floor) and `IW_NOT_PSD`. An in-sample or selected member keeps its numbers as description; a declared mechanism is tested on an in-sample fit |

Under cross-fitting the rows of fold $k$ are independent of that fold's score given its training
rows, so the moment is a sum of independent terms. If each fold's score converges in $L^2$ to a
limit bounded away from 0 and 1, $n^{-1/2} M$ is asymptotically normal around
$n^{1/2} \bar m_n$, with $V/n$ consistent for its variance. The test therefore reads the
calibration of the scores the fit divided by. An estimated score is never exactly calibrated, so
the false-alarm rate on a correct learner is not the nominal level. For an efficient fit in a
correctly specified parametric model the deviation has variance at most the null variance, and the
test is conservative. A correct learner with many covariates relative to $n$ moves the other way:
its out-of-fold predictions are more extreme than the law, which the test correctly reports about
the fitted weights.

Three rules fix what is read. The member reads the unclipped stored score, because under
calibration of $s$ a clipped denominator $l$ gives $E[D/l - 1 \mid s] = s/l - 1 \neq 0$ and the
test would flag the clip. Each member prints the bound the estimator applied (`bound`) and the share
of rows it moved (`clipped_share`), also per group. A repeated cross-fit is read on its first draw,
which is fixed before the data are seen; `n_repeats` records the number of draws. On `DRTMLE` the
reading is of the initial out-of-fold mechanism, which the default `"Q"` guard then fluctuates.

**Fits over time.** On a longitudinal TMLE, SDR or IPSI fit (and `SurvivalCTMLE`,
`SurvivalDRTMLE` and an analytic `RieszLTMLE`), the members are each node's treatment factor on
each regimen's followers, the rows its weight divides on, split by arm for a dynamic regimen and
read once where two regimens read the same rows and scores; a stochastic policy's node weighted
by the policy's probability of the arm; an incremental node's tilt as a general ratio member,
$Y = \delta_A$ over $\tilde s = \sum_k \delta_k g_k$, with null variance
$(\delta - 1)^2 g(1 - g)/\tilde s^2$; each node's censoring and competing factors; and per regimen
a cumulative member. The cumulative member pairs each unit with each step it reaches, weight
$w M_{k-1}$ and stratifier $M_{k-1} \max_y \rho(y)$, with $M_{k-1}$ the product of the unit's
earlier ratios. Its moment is a sum of martingale differences, so each step's label is redrawn
from its fitted law with the earlier weight held, which is conservative where the node scores
approach 0 or 1. The slopes of [the longitudinal calibration check](#calibration-slope-rule) and
the tested members share one family, counted label-free. On SDR and IPSI the members read each
fold mechanism's held-out predictions.

A continuous node has no member (its weight is a density
ratio, read by `ratio_balance`), and a categorical modified treatment policy gives descriptive
moments only. The cumulative calculation requires distinct final regimen labels and
a level matrix for each factor that reads one. An exactly constant tilt and a held
treatment each contribute one without reading a matrix. A dose factor precludes the
descriptive product because the observed ratio cannot supply the law across labels.

At a mixed visit with a fitted treatment model, the density route checks categorical
cells separately, one for each cell that a row at risk with positive weight holds. With one
such cell there is no factor and no check. The classifier route fits no such factor.

A blip projection tests each node fit's members, named by the node, and the pre-node retention
$1/\hat{\bar\pi}_{t-1}$ the projection divides by: its censoring and competing factors before the
node, once where a node fit reads the same model, and their running product over two or more
steps. `tests/unit/test_weight_calibration_longitudinal.py` checks the per-node, cumulative and
tilt moments on an enumerated two-node law with mutation controls whose exact moments differ, and
on real policy, IPSI, eliminating and collaborative fits checks that each member reads the node's
own labels, scores and policy weight (a deliberate mutation of each fails it).
`tests/unit/test_learner_assessment_families.py` checks the blip family.

The registered
[longitudinal study](method-evidence/inverse-weight-calibration-longitudinal.md) gates the members
of three-node `LTMLE` and IPSI fits. On the true factors every member rejected at 0.05 in 0.039 to
0.056 of fits and each family gave a finding on 0.025 to 0.046, with heavy weights, a stochastic
policy, an eliminated competing cause, clusters and an incremental tilt. On correct learned fits
the shipped rule gave a finding on 0.004 to 0.011. The per-node members found an omitted
interaction on every fit; the cumulative member found a lagged term they missed (0.885 against
0.005) and a censoring learner that omits treatment (0.947). On an incremental fit the family's
detection (0.880 at $n = 4000$) exceeds the tilt member's alone (0.399). SDR, the blip projection
and the survival and Riesz fits are unit-tested only.

**The remaining families.** Each family's members join its own calibration slopes in one
Bonferroni family, read once and cached on the fit (`validation/_weight_families.py`). They are
read by `inverse_weight_calibration(result)` and by the calibration check of
`diagnostics.learners()`; unlike a point or longitudinal fit's, these families'
`nuisance_models()` reports do not carry the reading.

| family | members | reference |
| --- | --- | --- |
| mediation, static | `treatment[<arm>]` for the two compared arms; `mediated_treatment[<treated>]`, the mediated treatment model $h(a' \mid M, W)$ on the treated rows, each weighted by $h(a^* \mid M, W)/g(a^* \mid W)$, the rest of the clever covariate's cross-arm term; with a binary intermediate confounder $Z$, `mediated_intermediate[<arm>, <level>]`, the ratio $1\{Z = z\}/r(z)$ weighted by $q(z)$; and `compatibility[<control>]`, $h$ at the control arm on the control rows' indicator, weighted by $1/g(a^*)$, in groups of $g(a^*)$ | Part A's redraw for `treatment`, Part B's ratio redraw for the weighted members and the compatibility member. Summed over the control-arm rows both members read, the gap $\sum w (h - g)/g$ equals `treatment`'s residual moment less the compatibility member's (the two members merge their groups by their own rules, so the identity holds for the totals, not group by group), so the two together test that $h$ averaged over the mediators is $g$; the gap itself reads only the fits' errors, so it has no reference that holds on fitted models (`IW_COMPATIBILITY`) |
| mediation, incremental | per shift $\delta$, `treatment tilt[delta=...]`, Part B's tilt member $g_\delta(A \mid W)/g(A \mid W)$; `mediated_treatment[<arm>, delta=...]` per arm, weighted by $g_\delta(a \mid W)$; and the $r$ members of the static fit | Part B's ratio redraw. The estimator divides by the treatment model after its targeting tilt, which the members do not read (`IW_MEDIATION_TILT`) |
| augmented trial (`AdaptiveTMLE`) | `propensity[<control>]` on $1 - g$ and `propensity[<treated>]` on $g$, over every pooled row, and `missingness` at the row's own trial membership and arm, all before the estimator's bounds. Nothing divides by a trial-membership probability, so that mechanism keeps its slope only. With external controls only nothing divides by $g$, and the treated member is omitted (`ATMLE_CONTROLS_ONLY`) | Part A's redraw. Under `form="cv"` the members read the out-of-fold probabilities the evaluation rows divide by; a fold's training units divide by refitted probabilities that are not stored (`ATMLE_PAIR_UNITS`) |
| continuous-time survival | `propensity[<arm>]` on the stored $\hat\pi(a \mid L)$, and per arm `cumulative[<arm>]` over the treatment step and each censoring step the unit reaches strictly before the last target time (a weight at $t$ divides by $S_c(t^-)$, so a later step, such as an administrative end of follow-up at the last target time, enters no weight), in groups of the weight $\Omega$ the step reaches | exact skip redraw along each run's cumulative $-\log(1 - \lambda)$ while the fit stores at most `PAIR_CAP` $= 10^7$ step weights; above it, each run's censorings redrawn as a unit-rate Poisson process in $\log \Omega$ between the run's ends (the endpoint redraw, reference `"endpoint_redraw"`, `IW_ENDPOINT`), which prints the largest step hazard |
| continuous-time longitudinal | per regime and decision visit, `treatment[<regime>, visit <k>]` on the units at risk that followed the regime so far, label "follows the regime at the visit", score $\hat\pi_k(d_r)$, omitted below 20 units (`IW_CL_FEW_ROWS`); per regime `cumulative[<regime>]` over the decision and censoring steps in time order, the censoring steps strictly before the last target time | decision steps redrawn exactly from their scores, censoring runs as for survival |
| effect-modification curve | the members of the fit the curve came from: a projection curve's projection TMLE, an EP curve's `nuisance_fit` | that fit's |
| exposure ranking | none: `API_REDIRECTION` to `ranking.fits[name].diagnostics.nuisance_models()`, or, with `keep_fits=False`, the ranking's keep-fits refusal. Each kept fit's family does not correct the ranking's comparison across candidates | none |

On the two continuous-time families each step's increment of the cumulative member is a
martingale difference for the observed history under a correct propensity and a correct crude
censoring hazard, so every group moment has mean zero without assuming independent censoring
(`IW_CENSORING_NULL`). A finding reads the censoring model or the propensity; independent
censoring, which identifies the estimand, cannot be read from the data. The storage is streamed
over the engine's blocks: memory grows with the units times the groups, plus one `float64` per
step only below `PAIR_CAP` (`survival/_censoring_steps.py`, `survival/_step_runs.py`). The weighted
mediation members also need the weight to carry no information about the score's error within a
group (`IW_MEDIATION_WEIGHTED`). `tests/unit/test_weight_calibration.py` (mediation and the
augmented trial, with the division pins), `tests/unit/test_weight_calibration_survival.py` and
`tests/unit/test_weight_calibration_cl.py` check the members on enumerated laws with mutation
controls.

Pilot P0-C (`tests/studies/inverse_weight_calibration_families_p0c.json`) chose the
references at the oracle nuisances: at 0.0125 the survival skip redraw 0.0118 and 0.0117 per arm (10,000 data sets each);
above the cap, on 12,500 heavy-weight survival data sets, the endpoint redraw's members rejected
0.0055 and 0.0092 at their level 0.01, with p-values correlated 0.999 with the exact redraw's;
and on 600 regimes of 200 learned continuous-time longitudinal fits the endpoint redraw's critical
value had size 0.00323 under the exact redraw's null at level 0.00318. The family-wise rates were
0.020 (mediation) and 0.033 (survival). P0-C also chose a chi-square sandwich for a compatibility member on the gap $h/g - 1$, which held its size at the oracle nuisances (0.0151 at 0.0125); on correct cross-fitted GLMs it rejected 12 of 60 fits at 0.05, because with fitted $h$ and $g$ the gap's sum is the difference of two residual moments whose label noise the sandwich does not see, so the shipped member tests $h$'s residuals on $g$'s groups with the redraw (2 of 60 on the same fits).

The registered [families study](method-evidence/inverse-weight-calibration-families.md) gates the
members of each family. At the true mechanisms every mediation and survival member rejected at
0.05 in 0.043 to 0.058 of fits and each family gave a finding on 0.019 to 0.036. On fits whose
learners are correct on the law's own terms the shipped rule gave a finding on 0.007 to 0.035,
the continuous-time longitudinal family, which has no oracle, at 0.035 against a ceiling of 0.075.
Overconfident treatment, mediator, censoring and missingness learners were found on 0.985 to all
of the fits, and an $h$ that omits a confounder of $M$ and $A$ through the compatibility member on
0.989. A learner that omits a covariate stays calibrated on its own score and can go unseen (no
finding on 400 fits of a $g$ without $W_1$). The default and spline learners' rates, readings,
were 0.045 to 0.085.

**Sampling designs.** On a point fit with a replicate-weight, two-phase or case-control design,
each member reads the design and prints its statistic and p-value with no finding. A row's
treatment is no longer a draw from its score alone: the replicate design states its variance
through the replicate columns, and outcome-dependent sampling breaks the null variance. Design
pilot P0-C
([`inverse_weight_calibration_designs_pilot.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/inverse_weight_calibration_designs_pilot.py),
summary `tests/studies/inverse_weight_calibration_designs_p0c.json`) measured every reference
at the true score, 10,000 data sets per design, against the gates of the families pilot: rate at
0.0125 within 0.4 and 1.5 times the level, 99% Clopper-Pearson, and a family-wise 99% upper bound
of at most 0.075. No member form passed every reference gate, so `_REPLICATE_FORM`,
`_TWO_PHASE_FORM` and `_CASE_CONTROL_FORM` stay `"descriptive"`. The balance bands of the same
fit (the [design references](#covariate-balance-and-its-null-bands)) passed on the replicate
and case-control designs.

| design | member reference | member rate at 0.0125 | band reference and form |
| --- | --- | --- | --- |
| replicate weights | `replicate_f`: the Wald statistic with the replicate variance in place of the null variance, referred to $F(G, \nu - G + 1)$, with groups merged until $G \le \nu - 10$ | 0.015 to 0.016 on JKn ($\nu = 30$) and BRR ($\nu = 16$); 0.024 on a Rao-Wu bootstrap ($\nu = 60$), and 0.020 to 0.022 with groups also merged to $G \le \max(2, \lfloor \nu/10 \rfloor)$ | `replicate_t`, tested: family-wise 0.053 to 0.058 |
| case-control | `case_control_bootstrap`: the Wald statistic with the stratified sandwich, referred to its bootstrap-t law, rows resampled within the case and control strata or whole matched sets, a declared prevalence's standard error drawn into each replicate. Above the cap, `case_control_sandwich`: the chi-square reference, groups of at least 80 expected rows | bootstrap-t 0.0125 to 0.0131 at a known prevalence, 0.015 to 0.016 with it estimated, 0.014 matched; sandwich 0.013 to 0.016 | `normal_case_control`, tested: family-wise 0.050 to 0.055 |
| two-phase | `chi_square_two_phase`: the augmented population moment (the phase-two moment at the design weight plus its regression on the phase-one columns over the cohort), its Wald statistic with the population null term plus the sampling term, referred to the chi-square | 0.0055 and 0.0060, below the gate's lower edge | `normal_two_phase`, descriptive: witness rows $W_1^2$ and $W_2^2$ 0.025 and 0.019 |

The replicate failure follows from the replicate variance carrying fewer effective degrees of
freedom than $\nu$ when the PSU effect is large (standard deviation 1 in the pilot), so its tails
are heavier than the $F$ reference assumes; merging groups leaves $\nu$ as it is and does not
correct that. On a two-phase design the propensity's fit balances its own terms, so only rows
outside them can show the band reference at its level. The case-control law carries a treatment
log odds ratio of 2.5, so that a zero standard error for the estimated prevalence (rate 0.084 and
0.109) and unit weights on the matched design fail as mutation controls; the replicate control
(the null form in place of the replicate variance) and the two-phase control (no sampling term)
failed too. A non-point fit with a design still refuses.

**Refusals.** The test covers TMLE estimators only. A non-TMLE fit is redirected to its TMLE
counterpart, a dose-response or g-computation fit refuses as an invalid declaration, an exposure
ranking is redirected to its kept fits, and a fit other than a point fit refuses a two-phase,
case-control or replicate-weight design as an implementation gap.
[Scope and refusals](scope-and-refusals.md#not-written-yet) lists the records.

**Cost.** `diagnostics.nuisance_models()` is cached per result, and `validate_result`, `run_all`
and the `calibration` check of `diagnostics.learners()` read that cached answer, so they share one
reading and print the same p-values. On a binary fit the redraws add about 0.1 s at $n = 2000$,
2.2 s at $n = 10^5$ and 11 s at $n = 10^6$, where $B$ is reduced to 1,000. That is the cost of an
exact reference where the chi-square one is not good enough at the member level.

**What it does not tell you.** Every reading prints the sentences of `iw_cannot_show`, with the
sentence of the reference it used. Calibration on finitely many
groups is a necessary condition only, and a calibrated weight can still be the wrong function of
$W$. Groups pool the folds, so opposite miscalibrations in two folds can cancel. A flexible
learner's out-of-fold weights can fail the test and the
[balance bands](#covariate-balance-and-its-null-bands) on most fits of a law it could represent;
that describes those weights, not the law. A learned score nearly balances the functions it fits as
terms, so on learned scores the balance test is conservative there. The redraw p-value is exact
only for a fixed score; on a learned one its size is what the registered study measures.

With weights, the null variance is exact when the score is
the propensity and approximate when the weights carry information about its error.

The registered [inverse-weight calibration study](method-evidence/inverse-weight-calibration.md)
gates the level and the detection rate. On oracle scores `propensity[1]` rejected at 0.05 in
0.0518 of fits with independent rows, 0.0462 with clusters and 0.0497 with weights, and the shipped
four-member rule gave a finding on 0.0178. On a correct main-terms logistic it gave a finding on
0.0015 of fits, and with 18 covariates on 0.0140. On a misspecified logistic whose calibration
slope stays near 1, it detected the miscalibrated low-score weights on 0.9970 of fits, where the
slope rule gave no finding. The default library gave no finding on its 300 fits, information only. No
comparator exists, so the study rests on oracle laws and controls.

| witness | what it checks |
| --- | --- |
| `tests/unit/test_weight_calibration.py` | the moments, the null variance with and without clusters, the statistic and the redraw p-value against a hand computation; the redraw p-value against the enumerated null law of six rows; the integer finding rule; the seed order, the recorded seed and its replay, the name-keyed streams, and one reading shared by the facade, `learners()` and the cache; the clustered and large-call references, the cap's reduction of $B$ and `draws=`; contradictions under every reference; the M1 mismatch through `_observed_moment` and its valid counterpart; the stream tag; the reference sentences; the draw routine against the observed statistic; the label-free skip form and its family size; a calibrated but wrong score with zero moments; the inverse scale against an absolute residual, which misses the witness; the coarsened eq. (1); each arm's own column and the response member at the realised arm, each with a mutation that fails; the recorded-treatment mask; the cluster cross term on duplicated pairs; the grouping rule; contradicting rows; the unclipped score; the first draw; the family counts and the printed level; a selected or in-sample member on a miscalibrated score that is never a finding; every omission and refusal, the effect-modification axis of a point fit included |

### Score equations

**Why.** TMLE is defined by the equation its fluctuation solves. A fit that stopped early solves it
approximately, and the reported influence curve is then not mean zero.

**What it tells you.** Whether the fluctuation reached the root of the equation the library posed.

**How.** `result.diagnostics.score_equations()` recomputes $P_n \hat{D}^*(O)$ from the fitted
influence curves and compares it against a tolerance scaled to the score's own units
([`validation/score.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/score.py)).
A point-treatment fit compares the score in the outcome's units against
`tolerance * se / sqrt(n)`. The fluctuation solves its equation on the outcome rescaled to [0, 1],
so each fluctuation, mechanism and reduced row multiplies that score by the outcome's span first. A longitudinal fit bounds each node's relative score.

**What it does not tell you.** `score_check` is necessary and not sufficient. A clever covariate
that is wrong in the same way in both the targeting step and the reported curve solves its own
equation exactly. That the equation is the right one is a claim about the library, and
[how the library certifies itself](#how-the-library-certifies-itself) is where that claim is
tested.

### Correction identities

**Why.** `DRTMLE` reports a curve assembled from three separate score equations. The curve is only
mean zero if each correction the curve subtracts is the correction whose equation the fit solved.

**What it tells you.** Two different failures, told apart. An **identity residual** means the
software solved one expression and reported another. A **correction score** means the fit did not
converge.

**How.** `result.diagnostics.corrections()` recomputes each correction's empirical mean from the
exact returned state and compares it with the score the solver recorded
([`validation/drtmle.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/drtmle.py)).
It reports the two residuals and a clipping bias term separately.

This instrument found a defect: on a draw where the bound clipped 5 rows of 600, the reported
curve was uncentred at `2.3e-04` while the fluctuation rows reported `1e-11`.
`TestTheReportedCurveIsCentredWhereTheBoundBinds` in `tests/unit/test_drtmle_fit.py` keeps a
draw where the bound binds and checks that the centring identity now holds on it.

### Intervention support

**Why.** Arm positivity, regime support, shift support, and incremental support are four different
questions. One propensity histogram answers none of them.

**What it tells you.** Whether the declared intervention puts mass where the data has none.

**How.** Each intervention class exposes its own report through
[`interventions/support.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/interventions/support.py).
A shift fit asks whether the density *ratio* stays bounded. A per-arm propensity table has no rows
on a continuous dose, so `diagnostics.support()` dispatches to the question that applies rather
than returning an empty table.

### Design weights

**Why.** Observation weights tilt the population. Their cost to precision is separate from the
clever covariate's cost, and adding the two together hides both.

**What it tells you.** The effective sample size the declared weights leave, before any positivity
cost.

**How.** `WeightReport` in
[`data/weighting.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/data/weighting.py)
reports the weighted effective sample size and warns when the weights concentrate.

### Which operations each result family runs

Each result class declares one capability row per diagnostic operation in
`ASSESSMENT_CAPABILITIES` (`src/cleverly/assessment.py`), and `result.assess()` and each facade
call read that row after the fit-wide rules below. The table gives the declarations before those
rules. "runs" means the row declares the operation available, and any other word is the status the
call reports instead. "runs for" names the `method=` values the row declares; a fit by another
method reports `not_applicable`. A declared operation can still report `deferred`, `unavailable`
or `not_applicable` for one request at run time, such as a refused parameter. "not declared" means
the family has no row: its facade has no such call, so the call raises rather than reporting a
status.

| operation | `point` | `longitudinal` | `structural` | `blip` | `augmented_trial` | `continuous_survival` | `continuous_longitudinal` | `effect_modification` | `dose_response` | `mediation` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| methods | `tmle`, `collaborative_tmle`, `drtmle`, `adaptive_iptw`, `riesz_tmle` | `tmle`, `sdr`, `ipsi`, `gcomp`, `ipw`, `parametric_gformula`, `riesz_tmle` | `snmm` | `tmle` | `atmle` | `tmle` | `tmle` | `tmle`, `drtmle`, `collaborative_tmle`, `ep` | `tmle` | `tmle` |
| `support` | runs | runs | unavailable | runs | runs | runs | runs | runs | runs | runs |
| `nuisance_models` | runs | runs | unavailable | runs | runs | runs | runs | runs | runs | runs |
| `score_equations` | runs | runs | not applicable | runs | runs | runs | runs | runs | runs | runs |
| `corrections` | runs for `drtmle` | not applicable | not applicable | not applicable | runs | not applicable | not applicable | not applicable | not applicable | not applicable |
| `truncation_curve` | runs | runs with `bounds=` | not applicable | runs with `bounds=` | unavailable | runs | unavailable | unavailable | not applicable | unavailable |
| `refute` | runs | runs | runs | unavailable | unavailable | runs | unavailable | unavailable | unavailable | unavailable |
| `calibration` | not declared | not declared | not declared | not declared | not declared | not declared | not declared | runs | not declared | not declared |
| `risk_comparison` | not declared | not declared | not declared | not declared | not declared | not declared | not declared | runs | not declared | not declared |
| `stability` | not declared | not declared | not declared | not declared | not declared | not declared | not declared | runs | not declared | not declared |
| `modifier_stability` | not declared | not declared | not declared | not declared | not declared | not declared | not declared | runs | not declared | not declared |
| `targeting_curve` | not declared | not declared | not declared | not declared | not declared | not declared | not declared | runs | not declared | not declared |
| `learners` | runs with `checks=` | runs with `checks=` | unavailable | runs with `checks=` | runs with `checks=` | runs with `checks=` | runs with `checks=` | runs with `checks=` | unavailable | runs with `checks=` |

The methods row lists the `method=` values of each family; in the `longitudinal` column `tmle` is
`LTMLE`. A `riesz_tmle` fit declares its family's operations, and its own rules then refuse some
of them, `truncation_curve` among them: [Riesz TMLE fits](#riesz-tmle-fits) states which. A curve (`effect_modification`) rewrites three of its rows by the method that produced it
before any call. `truncation_curve` runs on every projection curve, reading the producing fit's
truncation curve, and stays unavailable on an `ep` curve. `corrections` runs on a `drtmle` curve
whose fit solved the correction equations. The five held-out curve operations, `calibration`
through `targeting_curve`, are unavailable on a `drtmle` or `collaborative_tmle` curve, because
their held-out rows rebuild a TMLE pseudo-outcome that those estimates do not solve
(`_curve_fit_wide_rules` in `assessment.py`).

The sensitivity operations route separately (`SENSITIVITY_ROUTES`), and `rank_exposures()`
declares no rows of its own ([below](#the-status-contract)), so neither is in the table.
`tests/unit/test_assessment_coverage_table.py` rebuilds the table from the declarations. The
families' pages state their operations: `point` on
[point-treatment TMLE](point-treatment-tmle.md), `longitudinal` on
[longitudinal TMLE](longitudinal-tmle.md), `structural` under
[assessment and refutation](structural-dynamic-effects.md#assessment-and-refutation), `blip` under
[assessment](blip-projections.md#assessment),
`augmented_trial` on [adaptive TMLE](adaptive-tmle.md), `continuous_survival` under
[assessment](continuous-time-survival.md#assessment), `effect_modification` under
[assessing a curve](conditional-effects.md#assessing-a-curve), and `dose_response` under
[assessing the curve](dose-response.md#assessing-the-curve).

### Riesz TMLE fits

A `riesz_tmle` fit is in the `point` or `longitudinal` family, and the fit-wide rules then read its
representer strategy (`src/cleverly/riesz/assessment.py`). An operation that reads stored arrays
or calls `refit()` runs as on a TMLE fit. One that reads a fitted mechanism runs on an analytic
fit and refuses on a direct fit, which fits none and never reconstructs one.

| operation | analytic representer | direct representer |
| --- | --- | --- |
| `support`, overlap, `node_weights` | runs | refused, `api_redirection`: the representer report |
| `nuisance_models` | the regressions and mechanisms, with `representer_frame()` | the regressions, with `representer_frame()`; no mechanism row |
| `score_equations`, `refute` | runs | runs |
| `truncation_curve` | refused, `implementation_gap`, R2: the bound sweep through the Riesz contract is not built | refused, `invalid_declaration`: no mechanism bound to vary |
| omitted-variable bound, contour, robustness value, benchmark | runs on a point fit | runs on a point fit, reading the stored representer; `nu2_estimator="plugin"` is refused |
| missingness tilt, tipping gamma | refused, R2 | refused, `invalid_declaration`: no missingness model |
| marginal sensitivity bounds | refused, R2 | refused, `invalid_declaration`: no propensity |
| simulated confounding | refused, R2 | refused, R2 |
| `covariate_balance` | the propensity weights, with null bands | point: each unit's own arm's learned representer, with no null band (the note redirects to the representer report); regimen: refused, R2 |

On a direct point fit the bound reads the representer the fit was targeted with: column $a$ of the
arm-mean covariate holds $\alpha_a$ at the observed state, and arm $a$'s block holds $\alpha^*_a$.
The doubly robust second moment is then $\hat\nu^2 = E_n[w(2m(O, \hat\alpha) - \hat\alpha^2)]$ with
$\hat\alpha = \hat\alpha_1 - \hat\alpha_0$ and $m(O, \hat\alpha) = \hat\alpha(1, W) -
\hat\alpha(0, W)$, each arm's representer read at both intervention states from its stored block.
This is the orthogonal estimator of Chernozhukov et al., arXiv:2112.13398v5, Lemma 2, and
`tests/unit/test_riesz_assessment.py` recomputes it longhand from the
stored stages. The plug-in $E_n[\hat\alpha^2]$ is refused on a learned representer, because the
admitted set of the [learner rule](#plug-in-limits-and-the-learner-rule) names mechanism learners
and a direct fit has none. A benchmark that drops a covariate a declared dictionary reads by name
is refused; the default dictionary is rebuilt from the covariates the refit keeps.

### The status contract

Every assessment row returns one of seven states, and the states are part of the contract rather than a
presentation choice.

| status | what it means |
| --- | --- |
| `passed` | the check ran and its condition holds |
| `failed` | the check ran and its condition does not hold |
| `warning` | the check ran and an explicit diagnostic rule requires qualification |
| `completed` | a descriptive analysis ran and defines no pass or fail rule |
| `deferred` | the operation can run after the caller supplies a required choice or cost opt-in |
| `not_applicable` | no such analysis exists for this scientific question |
| `unavailable` | the analysis is meaningful, but its method, derivation, fitted artifact, or requested variant cannot run it |

`AssessmentReport.summary()` prints a header of counts (`Checks run`, `Need attention`, `Not
run`) and a `Result`, then up to three tables under these titles, in this order.

| table | the rows it holds | its columns |
| --- | --- | --- |
| `Results` | every `completed` row | `analysis` and `finding` |
| `Checks` | `failed`, then `warning`, then `passed` | `check`, `result` and `finding` |
| `Not run` | `deferred`, then `unavailable`, then `not_applicable` | `check` and `why` |

A table with no row is left out; the header counts say how many rows each group holds. A row
prints the operation's plain name (`overlap` for `support`, `equations solved` for
`score_equations`), with its surface in parentheses only when two surfaces share the name.

The `finding` of a row that ran is the first sentence of the `reading` of the report it retained, read
when the summary prints. A row that retained no report, and a row that did not run, print the
first clause of their `detail`, without roadmap ids. `summary("full")` adds a `Rows in full`
section with each row's whole reading or reason. The notes give the distinct next steps and name
`to_frame()`, `next_steps()` and `report(name)`. A retained nuisance report that carries a
caution explains the concern in a note. `ValidationReport.summary()`
and `DiagnosticReport.summary()` print one `check`, `result`, `finding` table in row order.

`_SUMMARY_CHECK_ORDER` and `_SUMMARY_OMISSION_ORDER` in `src/cleverly/assessment.py` pin the two
status orders above. The test
`test_the_battery_summary_puts_results_before_checks_and_omissions` in
`tests/unit/test_post_fit_assessment_battery.py` builds one report that carries all seven
statuses. It reads the table titles, the status order, the surface qualification of a duplicated
name, and the first sentence of a long detail. `tests/unit/summary_fixtures/_battery_reader.py`
reads every printed count and row of the combined-report fixtures back against the rows.

**The summary leads with returned results, and that order is a recorded decision.** A completed
analysis carries the numbers a reader interprets, so it prints first. A `failed` check therefore
prints below the result rows, and the header's `Need attention` count and the reading name it.
[Pull request 198](https://github.com/esbraun/cleverly-tmle/pull/198) records the decision.

`AssessmentReport.to_frame()` remains the complete row ledger, including warning and refusal
details. The three report surfaces retain the original rows. `next_steps()` retains follow-up
actions. `report(...)` returns a retained payload from an operation that ran.

The summary's notes join the distinct next steps, and `next_steps()` returns them. Deferred rows retain
the required argument or flag in their next step. They also retain the request the caller made, and
the combined run's seed when the operation accepts one.

Known unsupported omissions carry the capability's reason and remain `unavailable` or
`not_applicable`. Such a row retains no arguments, because this fit refuses it before any request
is considered. An expected refusal after invocation becomes `unavailable` and retains the bound
invocation arguments. The report continues with other accepted operations. Structural errors still
propagate.

#### The ambiguous default estimand

Each operation below answers for one parameter, and takes that parameter from a default. A fit that
reports a bare `ate` settles the `"ate"` default. A multi-arm fit reports `ate[high vs low]` and
`ate[medium vs low]`, so it settles nothing. The caller then owns the choice. The row reports
`deferred`, and its next step names `estimand`.

| operation | facade | default estimand |
| --- | --- | --- |
| `omitted_confounding` | sensitivity | `"ate"` |
| `robustness_value` | sensitivity | `"ate"` |
| `elements` | sensitivity | `"ate"` |
| `benchmark` | sensitivity | `"ate"` |
| `contour` | sensitivity | `"ate"` |
| `refute` | diagnostics | `"ate"` |
| `tipping_gamma` | sensitivity | `None`, resolved by the same `"ate"` rule |
| `evalue` | sensitivity | `None` |
| `marginal_bounds` | sensitivity | `None`, the fit's reported parameter |

The library reads that default from the routed signature. `benchmark` takes `covariates` first and
`estimand` by keyword, and the keyword default is as ambiguous as a positional one. `evalue`
selects its own contrast from a `None` default, and defers when two contrasts qualify.
`tipping_gamma` defaults to `None` and resolves it inside the call by the rule above: a reported
`ate`, else the one parameter the tilt re-mixes. It raises on several, and its row defers on them.
`marginal_bounds` reads the [default parameter](#marginal-sensitivity-model-bounds) rule of its
own section. It can bound an arm parameter the fit did not report, so a fit that reports none it
can take defers rather than reads `unavailable`.

The count of eligible reported parameters selects the answer.

| eligible parameters | the combined report |
| --- | --- |
| the fit reports a bare `ate` | runs the operation |
| exactly one, on a sensitivity route | supplies that name, then runs the operation |
| exactly one, on `refute` | reports `deferred` and names `estimand` |
| two or more | reports `deferred` and names `estimand` |
| none | keeps the fit's own refusal, which is `not_applicable` or `unavailable` |

The sensitivity facade fills in a sole eligible name. `refute` fills in nothing, because it refits
under the name it is given. Its row therefore defers for one eligible alias, and the caller names
that alias to run it.

`simulated_confounding` shares the same default and is not in the table. It declares `estimand` in
`requires_arguments` beside `grid`, so the required-argument gate defers its row and names both.

An estimand the caller names is never a deferral. A name the fit never reported, an unsupported
contrast, a missing derivation, and a missing replay artifact all report `unavailable`. The facade
resolves the deferral for each request, so a supplied `estimand` makes the row available again.

`ASSESSMENT_CAPABILITIES` in
[`assessment.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/assessment.py)
declares, for each operation and each result family, the answer, the required artifacts, the cost,
and the execution class. The two costly classes are disjoint and are named separately. An
exposure-ranking run declares no rows of its own: its facades compose each candidate's rows,
as [exposure ranking](#exposure-ranking) states.

A **refit**
operation fits new nuisance models. A **retarget** operation re-solves the fluctuation against
cached ones. `run_all` includes cheap retargets, such as an E-value derivation, by default.
It excludes refits and moderate retargets. Each deferred row names the flag that runs it.
The `arguments` mapping supplies required analyst choices for named operations.

An operation can decline caller-supplied arguments after its capability precheck. The combined
report records that refusal as an omission and continues with later operations. A direct call still
raises `CapabilityError` with the full refusal. Structural exceptions still stop the report.

The top-level `random_state` reaches `refute`, `benchmark`, and `simulated_confounding` only.
A seeded fit supplies its fit seed when this value is absent. An unseeded fit draws and records a
seed. Supplying the seed both places is an error.

## Sensitivity to untestable assumptions

Identification rests on assumptions that no diagnostic can test. These instruments do not test
them either. Some derive a formal scale. The simulated surface reports estimate movement
under a declared perturbation instead. Its `movement_scale` field names the scale of that
movement, which is additive for a difference and logarithmic for a ratio.

| instrument | the assumption it stresses | the number it reports | what it assumes to report it |
| --- | --- | --- | --- |
| omitted-variable bounds | no unmeasured confounding | the largest bias an unmeasured confounder of declared strength can produce | the confounder acts through the outcome regression and the Riesz representer. `cf_y` is its share of the residual outcome variation, and `cf_d` is its share of the representer's second moment |
| robustness value | no unmeasured confounding | the single strength at which the conclusion flips | that the two strengths are equal |
| benchmark | no unmeasured confounding | the strength of a confounder "as strong as" a named observed covariate | that dropping the covariate and refitting calibrates the scale |
| simulated common cause | no unmeasured confounding | estimate displacement across a declared strength grid, on the additive scale or the log scale | an available latent perturbation family and plausible declared strengths |
| E-value | no unmeasured confounding | the equal-strength threshold for treatment and outcome confounder associations that explains away the effect | a risk-ratio scale |
| marginal sensitivity model bounds | no unmeasured confounding | bounds on the arm means, their differences and ratios, ATT and ATC when `U` moves the odds of treatment by at most $\Gamma$ | Tan's model on the treatment odds |
| missingness tilt | outcomes missing at random | how the estimate moves as the unobserved outcomes are tilted away from the observed ones | the tilt is a constant on the logit scale |
| tipping gamma | outcomes missing at random | the tilt at which the conclusion changes | as above |

### Omitted-variable bounds, robustness value, benchmark, and contours

**How.** [`sensitivity/omitted_variable.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/omitted_variable.py)
implements the bounds of Equation (14) in Section 4 of Chernozhukov, Cinelli, Newey, Sharma and
Syrgkanis (2026). Their Theorem 2 gives the bias of a linear functional. The bound is

$$
|\text{bias}| \le |\rho| \sqrt{\frac{c_D^2}{1-c_D^2}}\; c_Y \sqrt{\sigma^2 \nu^2},
$$

with $\sigma^2 = E[R (Y - \bar{Q})^2]$ and $\nu^2$ the second moment of the Riesz representer.
$R$ is the indicator of the rows the representer reads. On complete data $R$ is one on every row.
[Second mechanisms and strata of the bound](#omitted-variable-bounds-robustness-value-benchmark-and-contours) defines $R$ for the other
fits. The two primitives are exposed as `elements()`.

The point bounds add and subtract the bias on the outcome scale. Each available
one-sided limit uses the estimate's [interval rule](inference.md#small-sample-scale)
and the [standard error of that end](#standard-error-of-the-omitted-variable-bound).
For a fold-evaluated estimate, zero strength and `level=0.975` recover the endpoints
of its two-sided 95% interval to rounding. The default `level=0.95` puts 5% in each
tail. The stopping rule in *The bound after repeated cross-fitting*
can leave only the point bounds and point robustness value.

The estimate of $\nu^2$ reads the fitted treatment mechanism, so it needs a consistent assignment
model. On a wrong model, the doubly robust estimate of $\nu^2$ falls below $\nu_0^2$ by
$\lVert \hat\alpha - \alpha_0 \rVert^2$. The bounds then read too narrow, and the robustness value
reads too large. The plug-in estimate can fall on either side of $\nu_0^2$. Witness 5 in
`tests/unit/test_omitted_variable_refusals.py` gives the plug-in 5.32 against $\nu_0^2 = 4.4$.

A plain `TMLE` fit with `treatment_adjustment=` is admitted. The fitted representer uses the
mechanism $g_n(W_g)$, which is the fit of the restricted model. So the bound is claimed only under
the declared [statistical-model restriction](point-treatment-tmle.md#treatment-mechanism-covariates).
The fit's summary prints that restriction. `tests/unit/test_treatment_covariates_collaborative.py` fits the
bound on such a fit and asserts the restriction in its summary. A collaborative fit stays refused,
including a fit that selects nothing.

`cleverly` refuses every operation in this group on the fits below. The
refusal runs in `sensitivity_elements()` before any computation. Every entry point and the
matching capability row therefore carry one reason.

| refused fit | the result the package does not have |
| --- | --- |
| a `drtmle` fit | an estimate of $\nu^2$ for an estimator that does not assume a consistent treatment mechanism. $E[2 m(\hat\alpha) - \hat\alpha^2]$ equals $\nu_0^2 - \lVert \hat\alpha - \alpha_0 \rVert^2$, so it falls where that mechanism is wrong. `assume_consistent_mechanism=True` gives a point bound under that assumption |
| a `collaborative_tmle` fit | the same estimate. The working mechanism conditions on a function $V$ of the covariates. $V$ is the selected set $W_S$ on the greedy, ordered, and discrete paths, and the fitted outcome regression under `strategy="oat"`. Where the working mechanism is $P(A \mid V)$ in the limit, the representer is $E[\alpha_W \mid A, V]$. Its second moment cannot exceed that of $\alpha_W$, while $\sigma^2$ reads every declared covariate. `CTMLE(strategy="derivative")` is not refused. Its mechanism reads every declared covariate, as a `TMLE` mechanism does. `assume_consistent_mechanism=True` gives a point bound on a selecting fit |
| a longitudinal fit | any registered longitudinal derivation. See [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) |
| an `rr_tilt` parameter axis | an implementation. A risk-ratio tilt mean is a linear functional of the outcome regression and has a Riesz representer, so the bound is well posed here |
| an `msm` axis with a continuous dose or a link other than `"identity"` | a representer. A continuous dose reads the treatment density at quadrature doses, and under another link the coefficient is not linear in the outcome regression |
| a `policy` axis with a randomized, fold-tuned, fitted (`FittedPolicy`), or joint policy set | a combination of the component representers |
| a `policy` axis on a continuous dose, where an observed or a shifted dose is not a declared dose atom | a derived representer for a fitted dose density, and a guarantee for $\hat\nu^2$. On the binned density, read as a corrected log polygon, nothing keeps the doubly robust $\hat\nu^2$ positive |
| a `FrozenLearnedRule` | a frozen rule holds one realized rule per row. The combined regime requires every fold's rule at every row. A learned-rule fit retains those rules even across several splits |
| an `ipsi` parameter axis | a bound that covers it. An incremental intervention tilts the treatment mechanism, so the mechanism is part of the estimand rather than a nuisance |
| an arm-indexed fit that reports no counterfactual mean and no linear contrast, such as a ratio-only, PAR, PAF, or `ey_obs` fit | a parameter to bound. One bound is the second moment of one contrast's own Riesz representer. On a fit that reports `rr` or `or`, the sentence names `sensitivity.evalue()` |

#### Second mechanisms and strata of the bound

The bound also covers the fits in the table below. Each representer is the fit's own clever
covariate times the indicator $R$ of the rows that it reads. The submodel applies $\Delta$ through
the mask of the fluctuation, so the bound multiplies it into the representer. $\sigma^2$ is the
mean over every row of the residual that $R$ masks.

| fit | representer $\alpha$ | $m(O, \alpha)$ | $R$ | feature |
| --- | --- | --- | --- | --- |
| a response mechanism | $\Delta 1\{A = a\} / (g_a \pi_a)$ | $1 / (g_a \pi_a)$ at each arm | $\Delta$ | `response` |
| a declared missing treatment | $C_a / g_{c,a}$, with $C_a = \Delta_A \Delta 1\{A = a\}$ | $1 / g_{c,a}$ at each arm | $\Delta_A \Delta$ | `missing_treatment` |
| an intermediate variable at the level $z$ | $\Delta 1\{A = a\} 1\{Z = z\} / (g_a q_z \pi_a)$ | $1 / (g_a q_z \pi_a)$ at each arm | $\Delta 1\{Z = z\}$ | `intermediate` |
| a stratum-conditional parameter | the marginal $\alpha$ times $1\{S = s\} / p$ | the marginal $m$ times $1\{S = s\} / p^2$ | the marginal $R$ times $1\{S = s\}$ | `stratum` |

For a mean or a difference of means in a stratum, $p = P_w(S = s)$. For an ATT or an ATC in a
stratum, $p = P_w(A = c, S = s)$, and it replaces the marginal share $P_w(A = c)$. The composite
mechanism $g_{c,a}$ is the one that the
[composite construction](point-treatment-tmle.md#missing-outcomes-and-controlled-direct-effects) targets.

Each functional is linear in the regression on the rows that $R$ marks, so Theorem 2 of the cited
paper covers it. Only $R$ and the representer differ from the shipped bound. On complete data
$R = 1$, and each quantity equals the shipped one. The bias reads $Y$ only where $R = 1$, so $c_Y$
is the share of the residual variation of $Y$ on those rows.

On the first three rows, $c_D$ measures a joint strength over the treatment mechanism and a second
mechanism. The summaries of the bound and of the `benchmark()` record name that second mechanism. `benchmark()` refits every mechanism without the named covariates, so it measures the
same joint strength. The curve of $\nu^2$ in a stratum carries the influence of the share $p$, as
the [standard error](#standard-error-of-the-omitted-variable-bound) states. Under
`nu2_estimator="plugin"` these fits report the point bounds. Their limits refuse with the key
`configuration`, because the mechanism stack carries the score of the treatment mechanism alone.

| witness in `tests/unit/test_omitted_variable_part_g.py` | what it checks |
| --- | --- |
| `TestTheRieszIdentityOnAnExactLaw` | $\hat\nu^2 = \nu_0^2 - E[(\hat\alpha - \alpha_0)^2]$ to a relative tolerance of $10^{-12}$ on each configuration. The mechanisms are wrong, so the error term is not zero |
| `TestTheOracleRepresenter` | at the law's own mechanisms, the representer equals $\alpha_0$ on every row. One mutation drops each weight: $\Delta$, $1\{Z = z\}$, $\Delta_A$, and $1\{S = s\}$ |
| `TestTheResidualVariance` | $\sigma^2$ masks $R$ and averages every row. A mutation removes $1\{Z = z\}$ from $R$ |
| `TestTheStratumShareCurve` | the curve of $\hat\nu^2$ equals a finite-difference Gateaux derivative on every row. A mutation removes the share term |
| `TestOneStratumIsTheMarginalBound` | a stratum that holds every row gives the marginal bound |

#### Regime, shift, and MSM parameters

The bound covers the regime, shift, and MSM parameters in the table below. Each parameter is a
linear functional of the outcome regression. The representer is the fit's own clever covariate
times $R$, as in the table above. In each row, $m(O, \alpha)$ reads the counterfactual blocks of
the clever covariate.

| axis | parameter | representer $\alpha$ | $m(O, \alpha)$ | feature |
| --- | --- | --- | --- | --- |
| `regime` | `ey_regime`, `ate_regime` | $g^\star_r(A \mid W) / g(A \mid W)$, over $\pi$ and $q_z$ where the fit has them | $\sum_a g^\star_r(a \mid W) \alpha(a, W)$ | `regime` |
| `policy` | `ey_policy`, `ate_policy` | the shift's ratio of dose probabilities $h_s(A, W)$, on declared dose atoms | $\alpha(d_s(A, W), W)$, at the dose the policy assigns | `shift` |
| `msm` | `msm[term]` | $e_j^\top M^{-1} h(A, V) \varphi(A, V) / g(A \mid W)$ | $\sum_a e_j^\top M^{-1} h(a, V) \varphi(a, V) \alpha(a, W)$ | `msm` |
| `effect_modification` | `cate_projection[term]` | $e_j^\top M^{-1} \varphi(V) s(A) / g(A \mid W)$, with $s(1) = 1$ and $s(0) = -1$ | $\sum_a e_j^\top M^{-1} s(a) \varphi(V) \alpha(a, W)$ | `projection` |

$M = P_n \sum_a h \varphi \varphi^\top$ is the observation-weighted Gram matrix that the
coefficient inverts. A contrast takes the difference of two representers and of two $m$ terms.

The MSM estimate of $\nu^2$ reads $\hat M$. Its curve therefore adds the influence of $\hat M$,
$-2 w [\sum_a h_a (z^\top \varphi_a)(\varphi_a^\top b) - \nu^2]$, with $b = M^{-1} e_j$ and
$z = M^{-1} K b$. Here $K$ is the matrix with $\nu^2 = b^\top K b$. The term is zero on every row
of a marginal MSM, because each row's Gram contribution is $M$. The package derives this term,
and no cited source gives it.

A difference-scale projection coefficient has the same form with $M = P_n[w \varphi \varphi^\top]$,
the target-weighted Gram matrix of the basis. Its $\hat M$ term is
$-2 w [(z^\top \varphi)(\varphi^\top b) - \nu^2]$. The residual reads only the rows where
$\varphi^\top b$ is nonzero. On a basis of disjoint stratum indicators, the term equals the share
term of the stratum bound, so the coefficient of one indicator gives that stratum's bound. A
log-ratio coefficient refuses with `implementation_gap`, because it is not linear in the outcome
regression and the linearized bound it would need is not derived. A projection fitted with
`strata=` refuses under [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator), because its stratum and marginal
coefficients read different representers. `sensitivity.evalue()` refuses on every projection
coefficient, which is not a risk ratio.

A shift representer is a ratio of dose probabilities. The bound covers a shift only when
`dose_atoms` holds every observed dose and every shifted dose. A shift on a continuous dose refuses
with `implementation_gap` under both estimators of $\nu^2$.
`test_a_continuous_dose_shift_is_refused` in `tests/unit/test_omitted_variable_refusals.py` checks
the refusal.

`benchmark()` refits without the named covariates. The refit evaluates the declared regime,
policy, or working model again. When a dropped covariate changes or breaks that declaration, the
call refuses, because the short model would estimate another target. On a projection, `benchmark()` refuses a
covariate that the declared basis reads, because the refit could not evaluate the same basis.

`tests/unit/test_omitted_variable_axes.py` checks these claims:

- The Riesz identity holds on exact laws for each axis to `rtol=1e-12`, with wrong mechanisms as
  the nonzero witness. A stochastic regime's density has a mutation control.
- A static regime and a saturated MSM give the arm bound's $\nu^2$.
- The MSM curve equals the Gateaux derivative on a design that reads $V$. A mutation that drops
  the $\hat M$ term departs from it.
- The projection representer satisfies the Riesz identity on the outcome, intermediate, and
  composite responses. Mutants that drop $M^{-1}$, double it, or read another term fail. The
  projection curve equals the Gateaux derivative, and dropping the $\hat M$ term or the residual
  mask departs from it. A basis of disjoint indicators reproduces the stratum bound.

#### The bound after repeated cross-fitting

On a fit that reports the median of repeated estimates, draw $r$ has its own estimate
$\psi_r$, bias scale $B_r$, influence curve and validation folds. A learned-rule fit
reports a mean over splits and uses one bound for that mean.

| quantity | the combination over draws |
| --- | --- |
| each bound | the median of $\psi_r \mp S B_r$, with $S$ the confounding strength |
| `max_bias` | the median of $B_r$ |
| each available one-sided limit | the median edge $\tilde t$ of the draws, extended by the estimate's interval rule at the standard error $\sqrt{\operatorname{median}_r\{\hat\sigma_r^2 + (t_r - \tilde t)^2\}}$. The rule of an unclustered binary mean also reads the standard errors of the estimate and of the bias term, each combined the same way |
| `rv` | the strength at which the median bound reaches the null |
| the confidence-limit robustness value, where available | the strength at which the combined limit reaches the null |
| each `contour` cell | the median bound at that cell |
| `benchmark()` | the medians of $\sigma^2$ and $\nu^2$ over draws, before and after the refit |
| `sensitivity_elements()` | one draw, named by `repeat=`. A bare request refuses, and its capability row requires `repeat` |

On several draws, `max_bias` is the median of $B_r$, and a bound is not $\psi \mp S$ times that
median. Read each bound from the result, and do not recompute it from `max_bias`.

The standard error rule is the one that
[`repeats`](cv-tmle.md#variations) applies to the estimate. Chernozhukov et al.
(2018, equation 3.14) give it. The rule assumes that $\hat\sigma^2$ and $\hat\nu^2$ are
asymptotically linear on each draw, with limits common to the draws.
[X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (b) gives that
argument for the estimate.

To recover each curve the bound retargets that draw from its own nuisances. A mismatch
with the stored point raises `RuntimeError`. Each $\hat\sigma_r^2$ uses that draw's
signed curve and variance rule. Any arm leverage multiplier applies once to the combined
variance, including displacement. For curve-dependent degrees of freedom and skew, the
reference keeps the original median estimate's central curve, averaging the middle pair
for an even count. It retains the reported design degrees of freedom as strength changes,
since the splits reuse the same sampling units.

Under a declared stopping rule, a fold-evaluated median widens its interval by the absolute
central score after score offsets. This can be smaller than the largest residual across
draws, particularly when the two middle scores cancel. Changing strength can change which
draw is central. A margin that protects against every such change can exceed the estimate's
margin even at zero strength. The bound therefore withholds both limits and their robustness
value at every strength, including zero (`fold_median_stopping`, `inference_gap`).
The point bounds, point robustness value and contour remain available.

A single fold-evaluated draw uses the estimate's residual margin throughout. The bias scale
has no targeting residual. Other median fits under declared stopping retain the largest
absolute curve mean among widened draws. The `repeats` feature marks available limits
descriptive. `tests/unit/test_omitted_variable_repeats.py` checks the combination and
`tests/unit/test_omitted_variable_fold_limits.py` checks a change of central draw.

#### The point bound under an assumed consistent mechanism

`assume_consistent_mechanism=True` lifts the refusal of a `drtmle` fit and of a selecting
`collaborative_tmle` fit. `omitted_variable_bounds()`, `robustness_value()`, and `contour_data()`
accept it. The keyword states an assumption that the estimator itself does not make. The bound then
reads the treatment mechanism as consistent, which is the assumption of the published $\nu^2$.

| quantity | `drtmle` fit | selecting `collaborative_tmle` fit |
| --- | --- | --- |
| centre | the fit's estimate | the fit's estimate |
| $\sigma^2$ | the fit's targeted outcome regression | the fit's targeted outcome regression |
| the mechanism of $\nu^2$ | the primary mechanism, which the ordinary TMLE also fits | one refit of the fit's treatment learner on every mechanism covariate, on the fit's folds. A `strategy="lasso"` fit refits the unpenalized member of its path, `L1Logistic(0.0)` |
| limits and the confidence-limit robustness value | refused. The remainder is linear in the error of the mechanism that the estimator does not assume consistent | refused. The selected mechanism has no derived curve for $\nu^2$ |
| a declared missing treatment | admitted | refused, because no refit of the composite mechanism is implemented |
| a per-arm outcome-adaptive fit (`strategy="oat"`, `oat_design="per_arm"`) | not applicable | runs with a declared `mechanism_learner=`, which is refitted on the full adjustment set. Without it, the bound refuses with the reason `invalid_declaration`, because the fit's treatment learner reads one outcome prediction. Tests: `TestThePerArmParametricPointBound` |
| `mechanism_learner=` | raises `ValueError` | replaces the default refit learner. The fit's own treatment learner reproduces the default bound. Test: `test_the_fit_s_own_learner_reproduces_the_default` |

The limits refuse with the key `consistent_mechanism` and the reason `inference_gap`. The bound
keeps the point bounds and the point robustness value. `SensitivityBounds.assumption` holds the
assumption, the summary prints it, and `to_dict()` adds it.

The result facade accepts both keywords on `omitted_confounding()`, `robustness_value()`, and
`contour()`. The bare capability row stays unavailable. A request that names
`assume_consistent_mechanism=True` reads the refusal that the free function raises. Test:
`TestTheFacadeLiftsItsRow`.

With a declared learner, the
assumption says the bound holds only if that learner is consistent for the mechanism. The package
does not check that condition. `SensitivityBounds.mechanism_learner` records the learner
fingerprint. On another fit the keyword raises `ValueError`, and `mechanism_learner=` without
`assume_consistent_mechanism=True` raises `ValueError` too. A collaborative fit that selects nothing keeps its redirection to `TMLE`. Every other rule of the refusal table still applies. A fit with `repeats` above 1
takes the median of the draws' point bounds.

`tests/unit/test_omitted_variable_consistent_mechanism.py` checks that the DR-TMLE $\nu^2$ equals the
ordinary TMLE $\nu^2$ with one learner and seed. It checks the same equality for the C-TMLE refit.
A mutation control that reads the selected mechanism instead of the refit gives another $\nu^2$.

#### The bound of a learned-rule value

A cross-fitted [learned-rule fit](point-treatment-tmle.md#learned-rules) gets a point bound in
every setting the fit admits. With the fold rules $d_1, \dots, d_V$ held fixed, the reported value
is the linear functional

$$
\theta(\bar Q) = E\Big[\sum_{v=1}^V \omega_v \bar Q(d_v(W), W)\Big],
$$

with $\omega_v = 1/V$ under the fold-evaluated report and $\omega_v = W_v/W$, the fold's share of
the weight mass, under the stacked report. It is the regime functional of the stochastic regime
$g^\star(a \mid w) = \sum_v \omega_v 1\{a = d_v(w)\}$, over every arm. Its Riesz representer is $\alpha = g^\star / g$,
and $m(O, \alpha) = \sum_a g^\star(a \mid W)\, \alpha(a, W)$, as for a declared regime. Under an
omitted confounder the fold-evaluated estimate of fold $v$ misses $\Psi_{d_v}$ by
$-E[\Delta\bar Q\, \Delta\alpha_v]$, with $\alpha_v = 1\{A = d_v(W)\} / g$. By linearity the
reported value misses $\theta$ by $-\sum_v \omega_v E[\Delta\bar Q\, \Delta\alpha_v] =
-E[\Delta\bar Q\, \Delta\alpha]$, so Theorem 2 of the cited paper applies with the combined
representer.

Here $\Delta$ is the long-minus-short difference, and $c_D$ is the share of the
second moment of this combined representer that only the confounder adds. The derivation is this
package's step.

The fit evaluates each fold's rule at every row while that fold's model is in memory, the outcome
regression for the plug-in rule and the fitted learner for a rule learner. It stores the rules as
an $n \times V$ boolean matrix in its regime set, one byte per row and fold. The pooled outcome
regression reduces its two predictions to booleans inside each fold worker. The per-arm regression
holds the lower arm's $V \times n$ float predictions, $8Vn$ bytes, until the higher arm's fold
workers have compared against them.

The bound reads the matrix and refits nothing. The entry of each row at its own fold must equal the
row's realized rule. The fit checks this when it builds the matrix and the bound checks it again,
and either raises `RuntimeError` if it fails. The representer is not the realized clever covariate
$1\{A = d_{v(i)}(W_i)\} / g$, which belongs to no functional of $\bar Q$ alone.

| quantity | learned-rule fit |
| --- | --- |
| centre | the fit's estimate |
| $\sigma^2$ | the fit's targeted outcome regression |
| $\nu^2$ | the mean of $2 m(O, \alpha) - \alpha^2$, or of $\alpha^2$ under `nu2_estimator="plugin"`, with $\alpha = g^\star / g$ |
| feature | `learned_rule`, with `stacked_report` under the stacked report and `split_mean` in place of `repeats` at `repeats` above 1 |
| limits, the confidence-limit robustness value | $\hat\psi \mp S\hat\sigma\hat{\bar\nu} \mp z\,\widehat{\rm se}$, with the fold-norm scale below in place of $\hat\nu$. `SensitivityElements.nu_limit` and `max_bias_limit` hold $\hat{\bar\nu}$ and $\hat\sigma\hat{\bar\nu}$, `psi_nu_limit` and `psi_max_bias_limit` their curves, and `limit_scale` reads `fold_norm_mean`. The in-sample fit reads the point scale, and its `limit_scale` is `None` |
| `limit_reading` | the registry's reading for the fit's features, withdrawn when the estimate falls outside the validated range, as below |
| `benchmark()` | refits without the named covariates with every fold rule held fixed, and refuses with `invalid_declaration` when a rule reads one of them ([benchmarks of learned-rule values](#omitted-variable-bounds-robustness-value-benchmark-and-contours)) |
| `weights=`, `id=`, `targeting_scheme="fold"` | admitted. The regime bound admits each of them, and none changes the functional or its representer. $\sigma^2$ and $\nu^2$ take the observation-weighted mean over every row, so the bound is of the fixed rules' value in the weighted population |
| `repeats` above 1 | the mean over $R$ splits is linear in $\bar Q$, with representer $\bar g^\star / g$, $\bar g^\star = R^{-1}\sum_r g^\star_r$. The bound reads it as one draw: $\hat\sigma^2$, $\hat\nu^2$ and the representer are the means over splits of each split's, each split read at its own nuisances, and the bound is centred at the reported mean, not at a median of split bounds |
| the stacked report, `cv_evaluation=False` | the representer is $\sum_v (W_v/W) 1\{a = d_v\} / g$, with the fold weights the report stores |
| `strata=` | a stratum value reads $1\{S = s\}\alpha / p_s$, with $p_s$ the stratum's pooled weight share, and the marginal value reads the unrestricted $\alpha$ |
| more than two arms | $g^\star$ averages the fold rules' one-hot densities over every arm |
| `intermediate=` | at level $z$, $\alpha = 1\{Z = z\} g^\star_z(A \mid W) / (g(A \mid W)\, q(z \mid A, W))$, with $g^\star_z$ the level's fold rules |
| a contrast with a known regime $K$, `ate_learned_rule` | $\alpha = (g^\star - K) / g$, and the reversed contrast its negative |
| a contrast with the natural course | $\alpha = g^\star / g - 1$, with $m(O, f) = \sum_a g^\star(a \mid W) f(a, W) - f(A, W)$. The bound parameter names the natural course with the code $-1$ |

Two conditions are this bound's own. For each row, $V - 1$ of the $V$ rules were learned on rows
that include it. $\hat\nu^2$ is consistent for the fixed rules' $\nu^2$ when the rule class is
Glivenko-Cantelli and $g$ is consistent and truncated, because the empirical mean then converges
uniformly over the rules, including on the rows each rule was learned on. That is one sufficient
route, not a requirement.

A standard error for the point bound's $\hat\nu^2$ would need a Donsker-type condition on the
rule learners, which condition C5 of the learned-rule contract does not make. The limits therefore
read a different scale, scored only on held-out rows. Fold $v$'s score is the Lemma 3 score
$\varphi_v = 2m(O, \alpha_v) - \alpha_v^2$ of its rule alone, with $\alpha_v$ the setting's
representer at $d_v$ and the fold's cross-fitted mechanism. With $\mathcal V_v$ fold $v$'s
validation rows, the rows its rule and mechanism were not fitted on,

$$
\hat\nu_v^2 = \frac{\sum_{i \in \mathcal V_v} w_i\varphi_v(O_i)}{\sum_{i \in \mathcal V_v} w_i},\qquad
\hat{\bar\nu} = \sum_v \omega_v\hat\nu_v,\qquad \bar B = \lvert\rho\rvert C_Y C_D\,\hat\sigma\hat{\bar\nu}.
$$

Since $\nu$ is a norm of the representer, $\lVert\sum_v\omega_v\alpha_v\rVert \le \sum_v\omega_v\lVert\alpha_v\rVert$,
so $\bar\nu \ge \nu$ in the population. Each limit adds to its end of the range the sampling
uncertainty of the estimate and of the bias, $z\,\widehat{\rm se}$. On moderate samples and
strengths that term is most of the limit's distance from the range. When $\bar\nu > \nu$ strictly,
the scale term $S\sigma(\bar\nu - \nu)$ stays fixed while $z\,\widehat{\rm se}$ shrinks, so the
scale term dominates at large $n$ or large strengths.

An estimate $\hat{\bar\nu}$ can still fall below $\hat\nu$ in a sample, which could put a limit
inside its point bound. Each limit is therefore clamped at its point end: the lower limit is at most,
and the upper limit at least, the end of the point bound on its side. The clamp only moves a limit
outward, so each limit stays at least as conservative for its target. It binds only when the point
scale's lead over the limit scale exceeds the limit's sampling margin ($z\,\widehat{\rm se}$ on the
identity scale, its transformed counterpart for a bounded mean or difference). So it is
conservative rather than exact only where the two population scales are equal. `max_bias_limit` and
its curve stay the pair the unclamped limit reads, and `limit_clamped` records which limit was moved.

The limits cover the target
$\theta \pm S\sigma\bar\nu_n$, and so the exact endpoints $\theta \pm S\sigma\nu_n$ at least as
often. Each fold mean is a mean over rows independent of $(d_v, \hat g_v)$, so no Donsker
condition and no margin rate enter (the fold-term step of Theorem 6 of
[van der Laan and Luedtke 2015](../references.md), proof in its Appendix A). The curve of
$\hat{\bar\nu}$ is $\omega_v n w_i(\varphi_v - \hat\nu_v^2)/(W_v\, 2\hat\nu_v)$ on fold $v$'s rows.
The stacked report adds $n w_i(\hat\nu_{v(i)} - \hat{\bar\nu})/W$ for its estimated fold weights,
and a stratum adds the term of its pooled share $p_s$.

The limits need three conditions beyond those of the estimate, which
[point-treatment-tmle.md](point-treatment-tmle.md#learned-rules) states as C3ν, C4ν and C6ν:

- C3ν: $\max_v P_0\{\varphi(d_{nv}, \hat g_v) - \varphi(d_1, g)\}^2 \to 0$ for some limit rule
  $d_1$ and mechanism $g$, the form of Theorem 6's condition. It holds when $P(d_{nv} \ne d_1) \to 0$
  and $\hat g_v \to g$ under positivity.
- C4ν: $\lVert\hat g_v - g_0\rVert^2 = o_P(n^{-1/2})$, which C4's product rate already implies with
  a consistent $\bar Q$. It makes the Lemma 3 remainder vanish.
- C6ν: each fold norm $\nu_v^2$ stays away from 0, because the curve divides by $2\hat\nu_v$. A
  contrast with a known regime $K$ needs the limit rule to differ from $K$ on a set of positive
  probability. As that set shrinks the curve's standard error stays bounded, and what fails is the
  normal approximation of a fold mean carried by few units. The limits read C6ν in two steps.
- The first is a floor on the Kish effective count $(\sum W)^2/\sum W^2$ of the units of fold
  $v$'s validation rows where $m(O, \alpha_v) \ne 0$. For a known comparator these are the rows
  where $d_v \ne K$; for the natural course, the rows whose received arm differs from the rule (the
  score is not zero on the others, but these drive its mean); for a value, the fold's rows in the
  parameter's population. $W$ is a row's weight, or on a clustered fit a cluster's total over those
  rows, the unit of the cluster-robust variance. Below `FOLD_DISAGREEMENT_MIN` (10) the limits
  refuse with the key `fold_norm`.
- The second is the t-ratio $\hat\nu_v^2/\widehat{\rm se}_v$ of each fold. Its standard error
  carries the $G_v/(G_v - 1)$ factor of `influence_variance`, over rows or, on a clustered fit,
  cluster sums. At $g = 1/2$ the t-ratio is about the square root of the count, but heterogeneous
  propensities make the score heavy-tailed, so a fold that passes the count can still sit within
  sampling error of 0 under the true mechanism. At or below `FOLD_T_MIN` (2) the limits refuse
  with `fold_norm_precision`.
- The cutoff does not guard the square root. Both limits need an upper limit for $\nu_v$, and the
  delta-method upper limit $\hat\nu_v + z\,\widehat{\rm se}_v/(2\hat\nu_v)$ is the tangent line of a
  concave function, so it is at least $\sqrt{\hat\nu_v^2 + z\,\widehat{\rm se}_v}$ and covers whenever
  the normal limit for $\nu_v^2$ covers. It guards the normal approximation of a heavy-tailed fold
  mean and keeps the $1/(2\hat\nu_v)$ width finite; at 2 the normal approximation puts about 2% of
  its mass below 0. A threshold of 3 would refuse the value limits of most of the package's test
  fits of 203 rows over five folds, whose smallest fold t-ratios lie between 2.3 and 2.8.
- A fold estimate more than `FOLD_T_MIN` standard errors below 0 refuses with
  `fold_norm_mechanism`. The Lemma 3 score's mean is $\nu_v^2$ minus the squared error of the
  fitted representer, and noise rarely reaches that far, so such a fold points to a mechanism fit
  the derivation does not cover. All three refusals carry the reason `inference_gap` and withhold
  both limits, because the bound publishes them as a pair; the point bound stays.

At strength $k$ the learned-rule limits use $D_\psi \pm k D_{\bar B}$, with the
fold-norm bias scale $\bar B$. A fold-evaluated mean over splits uses the sum of
squares of the mean curve divided by $n^2$. A known regime on the same fit uses its
own bias scale and the variance rule of its reported estimate, as on a standalone
regime fit. Each limit's variance adds the covariance between the folds that the estimate's interval holds
([learned rules](point-treatment-tmle.md#learned-rules)), so at strength 0 the limits start at the interval. The
standard error of the bias itself does not hold it. The [variance calculation](#standard-error-of-the-omitted-variable-bound)
distinguishes stacked and fold-evaluated reports.

The summaries print a note that the bound keeps the rules the fit learned fixed, that each limit
adds the sampling uncertainty of the estimate and of the bias, and, under cross-fitting, that the
bias the limits read scores each fold's rule on its held-out rows. A limit's printed reading never exceeds the
estimate it adjusts: when the estimate falls outside the validated range, the reading is
unlicensed, and its sentence says that a limit cannot read better than the estimate it adjusts. The
registry licenses these limits only on the fits that
[learned-rule omitted-variable bound limits](method-evidence/learned-rule-ovb-limits.md) measured,
which the subsection "Omitted-variable limits and their coverage evidence" below lists. Any other fit reads them as descriptive.

An in-sample fit ([one rule fitted on all rows](point-treatment-tmle.md#learned-rules))
has one rule $d_n$, so $g^\star(a \mid w) = 1\{a = d_n(w)\}$ and the combined representer is the
known-regime representer at $d_n$. It has no held-out rows, so its limits read the point scale.
Rules applied to rows they were learned on need a Donsker-type condition that C5 excludes. The
in-sample fit assumes that condition for its interval's curve (C5a). The limits need it for the
bound's curves too, which the learner families that meet C5a also give, so the limits run under it. No `ovb_limit`
row covers them, so they read as descriptive. `tests/unit/test_learned_rule_in_sample.py` checks that the bound and its
limits equal those of the known rule fitted in sample.

`tests/unit/test_learned_rule_bound.py` checks these claims:

- The stored matrix has the realized rule on its diagonal, and each column is the plug-in rule
  of a by-hand refit of that fold's outcome regression, pooled or one per arm. For a rule learner,
  with `loss="blip"` and `loss="weighted_classification"`, each column equals the recorded fold
  rule at every row. Off the diagonal each matrix holds both values. A blip or a rule-learner score
  exactly at its threshold gives `False` in every column. A corrupted diagonal raises, at fit time
  and at the bound.
- When every fold learns the rule $1\{W_1 > 0\}$, the representer, $\sigma^2$, $\nu^2$, the
  bounds and the robustness value equal those of the known rule's regime fit, with pooled and fold
  targeting, known weights and clusters.
- On an exact law with an omitted binary $U$ and two fold rules that differ at one level of $W$,
  the representer is $g^\star / g$ on every row, and both estimators of $\nu^2$ equal
  $E[\sum_a g^{\star 2} / g]$ to a relative tolerance of $10^{-12}$. That value lies 0.4 below
  $V^{-1}\sum_v E[1 / g(d_v(W) \mid W)]$, declared from the law. The long-minus-short difference of
  the value, $-0.0284$, equals $E[\Delta\bar Q\, \Delta\alpha]$. At the law's own strengths, the
  bound with the fit's $\hat\nu^2$ and the law's short residual variance in place of
  $\hat\sigma^2$ reaches it exactly. The representer of one fold's rule alone misses the bias, and
  the realized-rule representer gives a $\nu^2$ of 2.078 against 1.823, so its bound overshoots.
  The test asserts the three quoted numbers.

`tests/unit/test_learned_rule_bound_settings.py` checks each setting in two steps. On an exact law
with an omitted binary $U$ and fold rules that differ at some levels of $W$, Theorem 2 holds with
the setting's weight, and a mutated weight misses the long-minus-short difference: one split's
density for the mean over splits, equal fold weights for the stacked report, the unrestricted
weight for a stratum, two arms collapsed into one for three arms, the level's mechanism dropped for
an intermediate, and the sum in place of the difference for a contrast. On a fit, the bound's
representer and both estimators of $\nu^2$ equal the representer rebuilt row by row from the stored
fold rules and nuisances, on rows where $g^\star$ is not one-hot. Over splits the bound is one draw
centred at the mean, which the median of split bounds misses, and replacing one split's rules moves
$\nu^2$. The natural-course contrast's $\nu^2$ lies one below the value's under the plug-in
estimator.

`tests/unit/test_learned_rule_bound_limits.py` checks the limits:

- $\hat\nu_v^2$ equals the Lemma 3 score of fold $v$'s rule, rebuilt by hand and averaged over
  that fold's validation rows only, and averaging over every row moves it.
- On synthetic scores the curve of $\hat{\bar\nu}$ equals a finite-difference Gateaux derivative
  in the row weights, and mutations that drop the factor $\omega_v n w_i / W_v$, the stacked
  fold-weight term or the stratum share term each miss it.
- On fitted frames, stacked under weights, over splits, with strata, three arms and an
  intermediate, and on the optimal value with a known and an estimated mechanism, the curves of
  $\hat\sigma\hat{\bar\nu}$ and of the wide side's scale equal their Gateaux derivatives in one
  row's weight, the fitted nuisances held fixed. Dropping the $\sigma^2$ term of the delta method
  or the stratum share term of the upper curve misses them.
- At zero strength and matched levels the limits recover the interval, with its allowance for the
  regret on the optimal value, on fold-evaluated fits with
  equal and unequal folds, and on stacked, repeated and clustered fits; the row rule in place of
  the cluster rule misses the clustered interval. The in-sample fit reads the point scale.
- A fold rule that treats every row, beside the comparator that treats everyone, refuses the
  limits with `fold_norm` on every limit accessor and over two splits, and the summary claims no
  robustness value. The count is Kish's by hand, and on a clustered fit it reads cluster totals.
  The minimum at a passing fit's smallest count passes and one above it refuses; the same holds
  for the t-ratio, whose check is inclusive. A stratum value refused by the count reads its
  population's rows, with no comparator in the text.
- A synthetic fold of fifteen informative rows under the true mechanism, whose scores sum below
  0 by noise, reads `fold_norm_precision`. A fold representer scaled by $\sqrt 2$ with its `m`
  kept puts $\hat\nu_v^2$ near 0 at unchanged counts and reads the same; scaled by 3 it lies far
  below 0 and reads `fold_norm_mechanism`.
- Each limit reads its stored scale with that scale's curve; on the strata fixture the fold-norm
  estimate falls below the point scale, and on `known_regimes` the majorant does. No shipped
  fixture binds the clamp, so a limit scale shrunk tenfold binds it on each side. The clamped limit
  is then the point end, `limit_clamped` names its side, and the limit robustness value equals
  the point one; unclamped, the limit lies inside the point bound and its robustness value
  exceeds the point one.
- The majorant is at least the vertex moment on a grid of mechanisms with two and three arms,
  for the value and for static, stochastic and natural-course comparators, equals the
  declared values 3 and 5.25 at $g = (0.5, 0.5)$ and $(0.2, 0.8)$, and its score's mean misses the
  target by exactly its remainder. Without the positive part a comparator above one half breaks
  it. On a fit, $\hat M$ equals the score rebuilt by hand from the bounded mechanism.
- Each limit lies outside its point bound on a grid of strengths.
- A limit outside the validated range prints unlicensed. Otherwise it keeps the
  registry's reading, and readings of other features pass through unchanged.

#### The bound of the value of the optimal rule

A fit of the [value of the optimal rule](point-treatment-tmle.md#learned-rules)
(`estimands=["ey_optimal_rule"]`) gets an asymmetric point bound wherever the learned-rule bound
above runs, which is every setting the fit admits, and beside known regimes. Its target $\theta = \max_\pi \Psi_\pi$ moves with the rule, so the bound reads
$(\rho, c_Y, c_D)$ as upper bounds that hold uniformly over every regime $\pi$ measurable in $W$,
deterministic or stochastic. A bound for every deterministic rule does not bound a stochastic
regime, because $\nu^2_\pi = E\sum_a \pi(a \mid W)^2 / g(a \mid W)$ is quadratic in $\pi$, and the
lower side reads the stochastic regime $\bar d = V^{-1}\sum_v 1\{a = d_v(w)\}$. With $\tilde\Psi$
the short value and $\theta_s = \max_\pi \tilde\Psi_\pi$:

- lower: $\theta \ge \Psi_{\bar d} \ge \tilde\Psi_{\bar d} - B(\bar d)$. $\tilde\Psi_{\bar d}$ is
  the learned-rule target, which the fit estimates, and $B(\bar d)$ is the learned-rule bound, so
  the lower side is the learned-rule lower point bound, and it needs no regret condition.
- upper: $\theta = \Psi_{d_L} \le \tilde\Psi_{d_L} + B(d_L) \le \theta_s + \sup_\pi B(\pi)$, with
  $d_L$ the long-optimal rule, unknown. $\nu^2_\pi$ is convex in $\pi$ and largest at a vertex, so
  for the plain value $\sup_\pi \nu^2_\pi = \nu^2_{\sup} = E[\max_a 1/g(a \mid W)]$, and
  $B_{\sup} = \lvert\rho\rvert C_Y C_D\,\sigma\,\nu_{\sup}$. The fit estimates $\theta_s$ up to the
  regret, which the fit's own conditions already make negligible for its point estimate.

The point bound is $[\hat\psi - B(\bar d), \hat\psi + B_{\sup}]$. The steps are the shipped bound of
each regime, the two one-sided inequalities and the convexity of $\nu^2_\pi$. The composition is this
package's step, with no new limit theorem. The upper side is conservative up to the regret of
$\hat\psi$ for $\theta_s$, which the fit's own conditions make negligible.

| quantity | value of the optimal rule |
| --- | --- |
| lower side, `max_bias`, `nu2` | the learned-rule fit's, bit for bit: $\hat\psi - S\sqrt{\hat\sigma^2\hat\nu^2}$ with the combined representer $g^\star / g$ |
| upper side, `max_bias_upper`, `nu2_upper` | $\hat\psi + S\sqrt{\hat\sigma^2\hat\nu^2_{\sup}}$, with $\hat\nu^2_{\sup} = \sum_i w_i \max_a 1/g_n(a \mid W_i) / \sum_i w_i$ under the bounded mechanism the representer reads: the known $g$ when it is supplied, and under weights the weighted-population mechanism the fit uses |
| the upper scale in each setting | the row's largest second moment over regimes, read at a vertex. With $c_a = 1/g(a \mid W)$, or $1/(g(a \mid W)\, q(z \mid a, W))$ at level $z$ of an intermediate: $\max_a c_a$ for a value; $\sum_a K(a)^2 c_a + \max_b (1 - 2K(b)) c_b$ for a contrast with a known regime $K$; $\max_a c_a - 1$ for the contrast with the natural course, read over deterministic rules, where the long-optimal rule lies; and the mean of $1\{S = s\}$ times the row's value over $p_s^2$ in a stratum. Over splits and under the stacked report the vertex does not depend on the fold rules, so the scale is the same |
| `nu2_estimator` | `"auto"` reads the plug-in $\hat\nu^2_{\sup}$ on the upper side and the doubly robust learned-rule $\hat\nu^2$ on the lower side, and `"plugin"` reads the plug-in on both. `"doubly_robust"` with a known treatment mechanism and no intermediate reads, with `nu2_upper_estimator` set to `"doubly_robust"`, the doubly robust $\nu^2$ of the vertex regime $d_0^\star$ that attains the supremum at each row, which is exact because $d_0^\star$ is a function of the known $g$ alone. With an estimated mechanism, an intermediate included, it refuses with `inference_gap` ([F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions)): at a tie of the arms at which the second moment is largest, the estimated vertex rule has no limit |
| robustness value | the equal strength at which the side facing the null reaches it: the lower side's scale when the null lies below $\hat\psi$, the upper side's when it lies above. Its `side`, `max_bias` and `nu2_estimator` keys name that side, so it draws on the contour of the same `bound` |
| contour | `bound="lower"` reads the lower scale and `bound="upper"` the upper one, and the contour's `max_bias` and `nu2` name that side |
| limits, the confidence-limit robustness value | the learned-rule side reads the learned-rule limits of the setting, with the fold-norm scale. The side `sup_side` reads a scale with a curve in place of $\hat\nu^2_{\sup}$, whose maximum is not differentiable at ties of $g$. With every mechanism the representer reads known, that is the exact $\nu^2_{\sup} = P_n h$, $h(W)$ the row's vertex moment, with curve $h - P_n h$ and no nuisance remainder (`limit_scale` ends in `exact_known`). With an estimated mechanism, an intermediate included, it is the doubly robust majorant $M_K = E[\sum_a \kappa_a c_a] - E[k_0] \ge \nu^2_{\sup}$, with $\kappa_a = K(a)^2 + (1 - 2K(a))^+$ and $k_0 = \sum_b x_b^+ - \max_b x_b^+$, $x_b = 1 - 2K(b)$, plus 1 for the natural course (`majorant`). Each $E[\kappa_a c_a]$ is the $\nu^2$ of a known regime, so $\hat M_K$ is a sum of Lemma 3 scores with curve the centred score and remainder $-\sum_a E[\kappa_a g_0(1/\hat g(a) - 1/g_0(a))^2] \le 0$. At a balanced binary design $M = 3$ against $\nu^2_{\sup} = 2$. A stratum adds its share's term. `nu2_upper_limit` and `max_bias_upper_limit` hold the scale, `psi_nu2_upper_limit` and `psi_max_bias_upper_limit` its curves. $M_K \ge \nu^2_{\sup}$ holds in the population, and an estimate of $M_K$ can fall below the plug-in, so the limit on that side is clamped at the end of the point bound, which reads $\hat\sigma\hat\nu_{\sup}$. The point bound keeps the plug-in $\hat\nu^2_{\sup}$ |
| `limit_reading` | withdrawn when the estimate falls outside the validated range, as for the learned-rule value |
| `benchmark()` | uniform gains over every regime of the remaining covariates, with `rho = 1`, under an estimated mechanism; a known mechanism keeps the known-treatment refusal ([benchmarks of learned-rule values](#omitted-variable-bounds-robustness-value-benchmark-and-contours)) |
| strata, the stacked report, more than two arms, `repeats` above 1, an intermediate | one side is the learned-rule bound of that setting, and the side the rule's value pushes (`sup_side`) reads the setting's vertex scale above |
| known regimes beside the rule | each known value reads its regime bound. The contrast `ate_optimal_rule[rule vs K]` reads the learned-rule contrast's bound on its lower side and the known-regime vertex scale on its upper side. The reversed contrast `ate_optimal_rule[K vs rule]`, which a fit with `reference=` set to the rule reports, is $\Psi_K - \theta$, so the vertex scale bounds its lower side and the learned-rule scale its upper side. `sup_side` records which side reads the vertex scale |

The summaries print a note that the strengths hold for every rule, random rules included, and that
the interval is not symmetric. The contrast with the natural course is the exception: its note
names deterministic rules and the fold rules' average regime. `tests/unit/test_optimal_rule_sensitivity.py` checks these claims:

- On two exact laws with an omitted binary $U$, the fold rules agree with the short-optimal rule at
  two levels of $W$ and differ from it at the third. The uniform strengths are the maxima over the
  eight deterministic rules and $\bar d$, and $\theta$ lies in the asymmetric bound built from the
  law's $\sigma$ and the fit's two $\hat\nu$. On the first law the long-optimal rule differs from
  the short one, and a symmetric bound with the learned-rule $\nu$ misses $\theta$ by more than
  0.04. On the second, a lower side centred at $\theta_s$ misses it by more than 0.025. One law
  cannot carry both mutations, because the first needs $\theta > \theta_s$ and the second
  $\theta < \theta_s$.
- $\hat\nu^2_{\sup}$ equals $E[\max_a 1/g(a \mid W)]$ by enumeration to a relative tolerance of
  $10^{-12}$, and the value at the fitted rules lies more than 0.5 below it.
- The lower side, its scale, its representer and its robustness value equal the learned-rule
  fit's bit for bit on rows, with known $g$, under weights and in sample.
- Each side's robustness value moves that side to the null, and the two differ on a nonconstant
  $g$.
- In each setting, with strata, three arms, an intermediate, beside a known regime and beside the
  natural course, $\hat\nu^2_{\sup}$ equals the per-row vertex scale computed by hand from the
  bounded mechanism, a contrast's vertex differs from the value's on some rows, and the natural-course
  scale lies one below the value's.
- On the fit with `reference=` set to the rule, the reversed contrast reads the vertex scale on
  its lower side and the learned-rule scale on its upper side, and a mutation that keeps the
  vertex scale on the upper side misses the lower side by more than 0.01.
- With a known treatment mechanism, `nu2_estimator="doubly_robust"` equals the doubly robust
  $\nu^2$ of the vertex regime rebuilt by hand, and with an estimated one it refuses.

#### Benchmarks of learned-rule values

On a learned-rule fit `benchmark()` refits the short model without the named covariates and holds
every fold rule of every split fixed at every row. `frozen_rules_in_place(result, fold_rules=True)`
carries the fit's $n \times V$ rule matrices and folds, and the refit reuses those folds. Its
matrices must equal the stored ones, or the call raises `RuntimeError`, a defect. When no rule
reads a dropped covariate $W_j$, $g^\star$ is a function of $W_{-j}$, so the value of the fixed rules
is also a regime functional of the short model. That is what Assumption 2 of Chernozhukov et al.
(arXiv:2112.13398v6, Sec 3.1, p. 14) asks of a short parameter. Theorem 2 then covers the pair,
and the shipped gains of Appendix E.1 (p. 25) and Remark 8 (p. 28) are read at the combined
representer of [the bound of a learned-rule value](#omitted-variable-bounds-robustness-value-benchmark-and-contours).

A rule reads its inputs: the EP loss reads its modifiers, and every other loss and the plug-in
rule read every covariate. When a rule reads a dropped covariate, the short model would estimate
the value of the rules averaged over that covariate given the rest, which is another target. The
call and the capability row then refuse with `invalid_declaration` and name the covariates. The
in-sample fit has one rule and the same condition.

The value of the optimal rule is benchmarked uniformly. Its upper side holds for every regime, so
its treatment gain is taken over every regime $\pi$ measurable in $W_{-j}$, the regimes for which
the short model is defined. With $r_a(W_{-j}) = E[1/g(a \mid W) \mid W_{-j}]$,

$$
\lambda^\star = \sup_\pi \frac{\nu^2_{L,\pi}}{\nu^2_{s,\pi}},\qquad
\nu^2_{L,\pi} = E\sum_a \pi(a)^2 r_a,\qquad
\nu^2_{s,\pi} = E\sum_a \frac{\pi(a)^2}{g_s(a \mid W_{-j})},
$$

and `gain_d` $= \lambda^\star - 1$. This is Remark 8's $G_{D,j}$ taken at the worst regime of the
class. The paper defines it for one functional, and the supremum over regimes is this package's
step. Dinkelbach's method gives $\lambda^\star$ as the root of
$F(\lambda) = E[\max_\pi \sum_a \pi(a)^2 c_a(\lambda)]$, with $c_a = r_a - \lambda / g_s(a)$. $F$ is
continuous and nonincreasing, so the code bisects on the predicate $F(\lambda) > \epsilon$, with
$\epsilon = 10^{-12} P_n\sum_a \hat r_a$ (`UNIFORM_FLOOR`), over $[0, \max_{i,a}\hat r_a\hat g_s(a)]$, at
whose top every $c_a \le 0$.

| target | inner maximum per row | class and bracket |
| --- | --- | --- |
| the value | $\max_a c_a$ at that arm's vertex when $\max_a c_a \ge 0$; otherwise the interior point $\pi_a \propto 1/c_a$, with value $1/\sum_a (1/c_a)$ | every regime of $W_{-j}$ |
| a contrast with a known regime $K$ | $\max_\pi \sum_a c_a(\pi(a) - K(a))^2$, by the closed-form stationary point on each of the $2^{K_{\rm arms}} - 1$ faces of the simplex, plus the vertices. $F \ge 0$ everywhere, because $\pi = K$ gives 0, so a root finder that needs a sign change fails and the predicate form is required | every regime of $W_{-j}$ other than $K$ |
| the contrast with the natural course | $\max_a c_a$, plus the constant $\lambda - 1$ in $F$ | the deterministic rules of $W_{-j}$: over stochastic regimes $\lambda^\star = \infty$, because $\pi = g_s$ has a short representer of 0. The bracket is $(\bar\lambda m - 1)/(m - 1)$, with $\bar\lambda = \max(\hat\lambda_{\rm hi}, 1)$ and $m = P_n[1/\max_a \hat g_s(a \mid W_{-j})]$ |

The natural-course ratio is $(\nu^2_{L,d} - T)/(\nu^2_{s,d} - T)$, with $T = P_n t$ the natural
course's term ($T = 1$ off strata, and $t = 1\{S = s\}/p_s^2$ in a stratum). Its bracket
$(\bar\lambda m - T)/(m - T)$ holds for every deterministic $d$ because $(\bar\lambda x - T)/(x - T)$
is nonincreasing in $x \ge m$ when $\bar\lambda \ge 1$. When the short mechanism gives some arm
probability 0 at some rows, which needs `g_bounds` with lower bound 0, the short second moment of a
regime that offers that arm there is infinite, so the call refuses with `invalid_declaration` on
every target (`ZERO_SHORT_PROBABILITY_REFUSAL`). A contrast's inner maximum on a face that holds an
arm with $c_a = 0$ puts the other arms of the face at $K$ and the slack mass on that arm. In each setting $1/g(a)$ becomes the setting's per-arm second moment, in the
long and the short model alike: $1/(g(a)\, q(z \mid a, W))$ at a level of an intermediate, and
$1\{S = s\}/(g(a)\, p_s^2)$ in a stratum.

$\hat r_a$ is a regression of the long fit's per-arm second moment on $W_{-j}$, with the learner
`nu_regressor=` (the default learner library when it is `None`). It is cross-fitted on the folds of
the fit's first split, and fitted on every row of the in-sample fit, whose one fold holds them all.
Reading $1/g(a \mid W)$ with $W$-measurable $\pi$ would overstate the gain, because those regimes
are not defined in the short model. The short model refits the value of the optimal rule without
$W_j$, which relearns the rule. That is well posed here, because the target is defined on any
covariate set.

An EP rule keeps its other modifiers. A declared sieve is a basis of the declared
modifiers, so the short rule takes the default sieve of the remaining ones; the rule enters only
`psi_short` and, through the targeting step, $\sigma^2_s$, and never the treatment gain.

The uniform gains read the plug-in moments $\hat r_a$ and $\hat h^s_a$, so `nu2_estimator` does not
reach them, and `"doubly_robust"`, which the bound itself refuses with an estimated mechanism, is
read as `"plugin"` here: every value gives the same record. The supremum over regimes turns
estimation error in $\hat r_a$ and $\hat h^s_a$, which two different fits produce, into a positive
gain. So in a finite sample even a covariate unrelated to treatment gets one. On one draw of the
support law at n = 400, an independent normal covariate reads a gain on the value between 0.01
and 0.1 and above half the gain of `W2`, which moves $g$
(`test_an_unrelated_covariate_reads_a_positive_uniform_gain`). Read a small uniform gain against
that floor.

A stratum value refuses a covariate of its strata, on every fit: an arm contrast such as `ate[S=1]`,
the learned-rule value and the value of the optimal rule alike. Within the stratum that covariate is constant, so it cannot confound the
stratum's value, and the short model would pool its regressions across the strata. The call and
the row read the request's `estimand`, and the marginal value benchmarks the covariate.

| `BenchmarkResult` field | uniform benchmark |
| --- | --- |
| `nu2_long`, `nu2_short` | $\nu^2_{L,\pi^\star}$ and $\nu^2_{s,\pi^\star}$ at the maximizing regime, so that `gain_d` $= \lambda^\star - 1$ by the shipped formula |
| `sigma2_long`, `sigma2_short`, `gain_y` | as shipped; `gain_y` does not depend on the regime |
| `psi_long`, `psi_short` | the fit's estimate, and the short refit's estimate of the optimal value over rules of $W_{-j}$ |
| `delta_psi` | reported and not read |
| `rho` | 1, the worst case, because no single regime defines Remark 8's $\rho_j$. Sec 5.2.3 (v6 pp. 32-33) also sets $\lvert\rho\rvert = 1$ for its main contours |

The summary states the uniform reading in a note, and `plotting.confounding` marks the record on
either side's contour without comparing its $\nu^2$ with that side's scale. The gains are proxies,
as for every shipped benchmark (Remark 8). A known mechanism keeps the known-treatment refusal.

`tests/unit/test_learned_rule_bound.py` checks the learned-rule benchmark. On an EP rule of `W1`,
with one split, with two and in sample, the refit's fold rules and folds equal the fit's, and the gains equal
the shipped formulas computed by hand from the long and short elements. A refit that relearns the
rules raises the `RuntimeError`. Dropping `W1` refuses with the pinned sentence on the cross-fitted
EP rule, the in-sample EP rule and the plug-in rule, and through the facade with a positional
argument. `tests/unit/test_optimal_rule_sensitivity.py` checks the uniform gains against a
brute-force search over the simplex:

- On a two-cell law the maximum is the mixed regime $(1/2, 1/2)$ in one cell, with gain $2/3$; the
  inner maximum over the vertices alone gives $1/2$. Three arms, a tied law with an interior
  maximizer in one row and two positive coefficients in the other, and contrasts with a static and
  a stochastic regime match the search, and the ratio of the returned moments is $\lambda^\star$.
  Brent's method in place of the predicate stops at the bracket on a three-arm contrast.
- The natural-course gain matches enumeration over the deterministic rules and the known roots
  1.2 and 0.88, and its bracket holds on every law. The value's bracket in place of it, the bracket
  at $\hat\lambda_{\rm hi} = 0.9$ in place of $\max(\hat\lambda_{\rm hi}, 1)$ (which stops at 0.72), and
  stochastic regimes each miss. Over stochastic regimes the ratio passes 100 as $\pi$
  approaches $g_s$. A zero short
  probability refuses at $m = 1$ and $m > 1$.
- A stratum law with $T = 2$ matches enumeration and holds its bracket, and $T$ read as 1 misses
  it. A zero short probability refuses the value and a static contrast too. A face with a zero
  coefficient holds the maximum 0.64 that skipping it misses.
- On fits, the record's second moments equal `uniform_gains` on inputs rebuilt by hand from the
  stored nuisances, to a relative $10^{-12}$, for the value, the contrast with `Static(0)`, the
  natural course and a stratum value. The long moment read unregressed, the comparator dropped,
  the natural-course flag dropped and the stratum share omitted each move the moments, and the same
  four mutations of the source fail the check.
- The benchmark prints the note, the facade passes `nu_regressor`, a `nu_regressor` off the
  optimal value raises `ValueError`, and a known mechanism refuses. A declared EP sieve benchmarks
  with the default sieve of `W1`, and its row reads available. A strata covariate refuses on a
  stratum value, row and call, and runs on the marginal value. Every `nu2_estimator` gives the same
  record.

### Omitted-variable limits and their coverage evidence

The evidence registry assesses available one-sided limits with the instrument `ovb_limit`.
The rule is the features of the fit, joined with `+`, for example `response+stratum`. A bound with
no feature, such as that of a complete-data ATE, reads the rule `plain` or `plugin`, by its estimator
of $\nu^2$.
[Omitted-variable bound limit coverage](method-evidence/ovb-limit-coverage.md) registers one L2 row
for each single-feature rule in the table below. Each row covers only the configuration that the
study measured. A second study, [omitted-variable bound limits at the default
level](method-evidence/ovb-limit-default-level.md), read every limit of these rows and of the
learned-rule rows below on its own side.

| rule | covered configuration |
| --- | --- |
| `response` | in-sample `TMLE`, `ate` or `ey1`, binary outcome missing at random, at least 250 events |
| `intermediate` | in-sample `TMLE`, the CDE at a level of a binary intermediate, measured at $z = 0$, at least 250 events |
| `regime` | in-sample `TMLE`, the study's regime `coin` (arm 1 with probability 0.7) or its difference from `always`, at least 325 events |
| `msm` | in-sample `TMLE`, `msm[W2]` or `msm[a:W2]` of the study's linear working model, at least 325 events |
| `shift` | in-sample `TMLE`, the study's shift `+1`, capped at 3, or its difference from the natural course, on a dose with declared atoms and the density route |

Every row also requires a binary outcome, unweighted rows, the default settings (or
`g_bounds=(0.01, 0.99)`, which the cells ran), $n \geq 2{,}000$, influence-curve inference, and the
saturated logistic nuisances of the study. The bias multiplier $|\rho|\sqrt{c_y c_d/(1 - c_d)}$ may
not exceed 0.274, the cells' value at $c_y = 0.3$, $c_d = 0.2$ and $\rho = 1$. The study also passed
the CDE at $z = 1$. The `intermediate` row does not cite those cells, because the arm-count floor
introduced after the run finds few rows on nearly every draw of the
study's law. The row does not key the level of `Z`, so it also licenses the limits at $z = 1$ of a
fit whose arms clear the floor. [On the study's law such draws are rare, and under the
stronger confounder their limits cover too little](method-evidence/ovb-limit-default-level.md#held-level-one-of-the-cde).

Each row also caps $p^2/n$ at 0.002, the value of its cells, with $p$ the adjustment columns. That
allows 2 covariates at 2,000 rows, 4 at 8,000 and 10 at 50,000. It caps $d^2/n$ too, with $d$ the
most covariate columns that a nuisance model of the fit builds: at 0.0405 for `intermediate` and at
0.0125 for the others. `shift` has no cap on $d$, because `cleverly` counts the columns of a fit with
treatment arms only. [Covariates and columns against the rows](#covariates-and-columns-against-the-rows)
gives the reason.

Each event floor lies between the minimum and the 5th percentile of the smallest arm event count over
the cell's 1,600 primary draws.
`tests/unit/test_sensitivity_limit_coverage_registry.py` recomputes that range from the declared
seeds. A fit outside a row prints its limits as descriptive.

A fold-evaluated stratified fit adds the feature `fold_evaluated_strata`
([X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata)), and none of the rows
above covers it.

[Learned-rule omitted-variable bound limits](method-evidence/learned-rule-ovb-limits.md) registers
eight more L2 rows, one for each feature rule its gated cells read: `learned_rule`,
`learned_rule+stacked_report`, `learned_rule+split_mean`,
`learned_rule+stratum+fold_evaluated_strata`, `learned_rule+fold_evaluated_strata`,
`intermediate+learned_rule`, `learned_rule+rule_contrast` and `learned_rule+optimal_rule`. Each
covers cross-fitted `TMLE` at $n \geq 2{,}000$ with the cell's fold count (ten, or five for the
two strata rows), a binary treatment on two arms, the cell's estimand names, the plug-in rule,
unweighted rows, `targeting_scheme="pooled"` and influence-curve inference. Only
`intermediate+learned_rule` covers an intermediate.

The square of the covariates over $n$ may not
exceed the cell's 0.002, or 0.0045 on the strata law, which also bounds the covariates per row at
0.001 and 0.0015. The square of a model's columns over $n$ may not exceed 0.0125, or 0.0405 for the
strata and intermediate rows. A binary outcome needs at least 390 outcomes of each kind in
each arm, or 420 for `intermediate+learned_rule`. The bias multiplier may not exceed
0.274 here either. That multiplier and 0.030, that of the default strengths, were measured; other
strengths up to 0.274 rest on the pointwise theory. The confidence-limit robustness value is read
at its own multiplier
$|\rho|\,\mathrm{RV}_a/\sqrt{1 - \mathrm{RV}_a}$, on the bound and in `robustness_value()` alike:
`SensitivityBounds.rva_reading` holds that resolution, `rva_descriptive` is true when it is
unlicensed, and `to_dict()` adds `rva_limit_licensed` and `rva_limit_sentence`.

A limit whose estimate falls outside the validated range stays unlicensed under every row. The learned rule's own
value ([theory gap](point-treatment-tmle.md#the-label-of-a-learned-rules-value)) and the value of the
optimal rule ([theory gap](point-treatment-tmle.md#the-value-of-the-optimal-rule)) have experimental intervals
at every fit, so today none of the eight rows licenses a limit. They keep what the study measured,
and the descriptive reading names the estimate as the cause. The `learned_rule+optimal_rule` row
covers a known treatment mechanism only, and the `learned_rule+split_mean` row
covers `repeats=5` only. The law of the data and $n$ above 2,000 are not keyed;
[the study's page](method-evidence/learned-rule-ovb-limits.md#limitations) states why.
`tests/unit/test_learned_rule_ovb_limits_registry.py` checks each row against a declared fit of
its cells, with a control for each keyed axis.
A joined rule, such as `response+stratum`, has no row.

**A bound with no feature.** [Omitted-variable bound limits of a plain
fit](method-evidence/ovb-limit-plain.md) registers three L2 rows for `plain`, the doubly robust
estimator of $\nu^2$. [The plug-in bound's own
study](method-evidence/omitted-variable-bound-plugin-standard-error.md) gives one for `plugin`.

| rule | outcome | fit | estimands | $n$ at least | $p^2/n$ and $d^2/n$ at most | largest multiplier |
| --- | --- | --- | --- | --- | --- | --- |
| `plain` | continuous | 5 or 10 folds | `ate`, `att`, `atc`, `ey1`, `ey0` | 2,000 | 0.05 | 0.274 |
| `plain` | binary, at least 275 events | 5 or 10 folds | the same | 2,000 | 0.05 | 0.274 |
| `plain` | binary, at least 275 events | in sample | the same | 2,000 | 0.05 | 0.707 |
| `plugin` | continuous | 5 folds | `ate`, `att`, `atc` | 1,000 | 0.016, and $p/n$ at most 0.004 | 0.707 |

Every row covers `TMLE` with an estimated mechanism, two arms, unweighted and unclustered rows, no
missing outcome, `targeting_scheme="pooled"` and the default settings.

Here $p$ counts the adjustment columns. The bias of a cross-fitted end toward the estimate is of
order $p/\sqrt{n}$ standard errors, so a cap on $p/n$ alone would let it grow with $n$. At
$n \ge 2{,}000$ the cap of 0.05 implies $p/n \le 0.005$.

The same cap holds the columns that a model builds, because the bias follows them. With $d$ the most
covariate columns of a linear or logistic nuisance model, products and spline columns included,
$d^2/n$ may not exceed the cap either. So a model with all products of 10 covariates is outside
these rows below about 112,000 rows.

Every learner whose columns `cleverly` cannot count is outside them too: a linear model behind a
`ColumnTransformer` or a kernel approximation, a search over a pipeline that ends in one, and a
class that `cleverly` does not know. So is a product step that leaves out the first degree, such as
`PolynomialFeatures((2, 2))`, on a model that reads the treatment, and a `QuantileTransformer`, a
`PowerTransformer` or a spline behind products or a spline. Use `PolynomialFeatures(2)`, which is
counted. A class of your own that declares its family can state its
columns with `cleverly_design_columns`.

A tree, a forest, boosting, nearest neighbors, a neural network and the default library have no such
count. Nor has a model calibrated by isotonic regression, whose steps the data choose. A fit whose
treatment model holds one of them is outside every row of a bound in this section, because the limits
can then cover too little.

The bound of a fit with `intermediate=` asks the same of the model of the intermediate. The bound of
the value of the optimal rule asks it of the outcome model instead. For any other model such a learner
is covered under the rate condition of the bound.
[Learners with no column count](#learners-with-no-column-count) gives the reason and what was measured.

The event floor is the smallest count of events, or of non-events, in either arm.
At zero strength the limits are the estimate's own interval. The same eligibility check
applies here. An in-sample fit of a continuous outcome has no row for that reason.
`tests/unit/test_ovb_limit_plain_registry.py` and `tests/unit/test_ovb_limit_plugin_registry.py`
check each row against fits of its cells, with a control for each keyed axis.

**The level.** Every `ovb_limit` row but `plugin` covers one-sided 95% limits, the default, and
one-sided 97.5% limits. The plug-in study read each end plus and minus 1.96 standard errors, so its
row covers 97.5% alone. The limit that the package reports there uses the interval rule of the
estimate, which is no narrower, so the row rests on the measured standard error and that comparison.
Limits at another level read descriptive, and the summary names the measured levels.
Coverage at one level does not settle it at another, because a skewed or biased estimate can cover
at 97.5% and miss at 95%.

**Strengths from a benchmark.** Every row takes the strengths as fixed numbers. `benchmark()`
estimates them from the same data, and the limits leave out that sampling error. They cover the bound
at the two numbers it returned. They can cover far less than their level for the bound at the strength
that the covariate has in the population.

**What a licensed limit covers.** The study's band for a 95% limit is 0.92 to 0.98, so a licensed
limit can cover a little less than its level. Each row's sentence gives the lowest coverage its cells
measured. That is 93.9% for the ATC of a plain cross-fitted fit with a binary outcome, and 94.1% with
a continuous one. It is about 94.2% or more for every other rule.
The pages of [the default-level study](method-evidence/ovb-limit-default-level.md#result) and of [the
study of plain fits](method-evidence/ovb-limit-plain.md#result) name each end that falls short and say why.

**The width.** An in-sample outcome model past its
[width limit](inference.md#width-of-an-in-sample-outcome-model), or one in the Donsker classes whose
columns could not be counted, withdraws the license of the limits at every level and strength. Its
training residuals are too small, and the limits of the bound read them as the estimate's own
interval does. A cross-fitted fit has no such limit, but most rows [cap its columns against the
rows](#covariates-and-columns-against-the-rows) for another reason.

Where a row covers the rest of the fit, a descriptive reading names each cause that holds: the
level, the strength, the width, too many covariates or columns for the rows, a model with no column
count, or an experimental estimate under a learned rule or a bound with no feature. Where none does,
it describes the nearest studied fit of the same rule, if there is one, and names the width if that
holds too. `Resolution.causes` holds them, and the summary, the combined report and
`limit_sentence` print them. `tests/unit/test_sensitivity_limit_causes.py`
checks each cause alone and beside the others, with a control for each.

`SensitivityBounds.limit_reading` holds the
resolution, and `SensitivityBounds.limit_descriptive` is true for a descriptive limit. `to_dict()`
adds `features`, `limit_rung`, `limit_licensed`, and `limit_sentence`. `robustness_value()` adds
`limit_licensed` and `limit_sentence`. `limit_reading` is `None` only where the bound withholds its
limits.

`nu2_estimator=` accepts `"auto"`, `"doubly_robust"`, and `"plugin"`. `"auto"` resolves to
`"doubly_robust"`. A value outside those three raises `ValueError` before the table above refuses a
fit. `benchmark()` checks two things before it, as the order below states. A
`"doubly_robust"` estimate that is not positive raises `CapabilityError` and names the estimator.
The package returns no plug-in value in its place, because the plug-in squares the same fitted
representer. The plug-in estimator reports confidence limits only where the mechanism meets
[its learner rule](#plug-in-limits-and-the-learner-rule). The
[standard error of the omitted-variable bound](#standard-error-of-the-omitted-variable-bound) gives the reason.

For the ATT and the ATC, the doubly robust score weights the contrast by $1\{A = c\} / P(A = c)$.
Here $c$ is the arm the estimand conditions on. This weight is the observed arm indicator of the
ATT and the ATU in Example 2 of Online Appendix A of the cited paper, not the fitted $\hat g_c$.
Item (2) of Theorem 5 there writes $m$ and the representer. Only the observed
indicator keeps the Riesz identity above. `TestTheConditionalEffectScoreReadsTheObservedArm` in
`tests/unit/test_omitted_variable_refusals.py` checks both conditional effects on an exact law.

`robustness_value()` inverts the bound for the single strength that flips the conclusion.
`benchmark()` drops each named observed covariate, refits, and calibrates the strength scale
against what that covariate was worth. `contour()` returns the grid a contour plot needs, as a
`SensitivityContour` whose `to_frame()` is the long frame of `cf_d`, `cf_y` and `value`.
`robustness_value()` returns a `RobustnessValue`, a `dict` with the keys below and a printed
`summary()`.

`benchmark()` reports two gain statistics. The table defines them and the share that each
stands for. Here "short" is the refit without the named covariates.

| strength | `BenchmarkResult` field | bound parameter it stands for |
| --- | --- | --- |
| `cf_y` | `gain_y` $= \sigma^2_{\text{short}} / \sigma^2 - 1$, clipped to $[0, 1]$ | $\eta^2_{Y \sim U \mid D, X}$, in $[0, 1]$ |
| `cf_d` | `gain_d` $= \nu^2 / \nu^2_{\text{short}} - 1$, clipped to $[0, 1]$ | $1 - R^2_{\alpha \sim \alpha_s}$, in $[0, 1)$ |

Pass the gains to the bound unchanged. Remark 8 of Appendix E.5 of the cited paper states that the
gains serve as proxies for the two shares when $k_Y = k_D = 1$. DoubleML uses the same
convention. Do not convert a gain to the form $G / (1 + G)$. That form is a narrower calibration
that the cited paper does not give.

`omitted_variable_bounds(result, benchmark=record)` reads `cf_y` and `cf_d` from the record. It
refuses a record of another estimand or another fit, and it refuses explicit `cf_y=` or `cf_d=`
beside the record. The benchmark does not set `rho`. Pass `rho=record.rho` to use its alignment.

| benchmark | what the bound does |
| --- | --- |
| `gain_y` above 1 | uses `cf_y = 1`. The bound is finite at $\eta^2 = 1$, which is the largest share. The summary of the record prints the unclipped gain |
| `gain_d` of 1 or more | raises `ValueError`. The bound is unbounded at `cf_d = 1`, so this record calibrates no finite bound |

`tests/unit/test_omitted_variable_benchmark_handoff.py` checks the hand-off against explicit
strengths and against the share form.

`benchmark()` is the only member of this group that refits. It reads the refusals above before it
refits, so a refused fit pays for no second fit.

`benchmark()` checks a request in this order, before the refit. The function and
`result.sensitivity.benchmark()` both call `_benchmark_names` first, so a malformed name comes
before every refusal.

| order | request | what happens |
| --- | --- | --- |
| 1 | an empty `covariates`, an indicator column of an encoded covariate, or a name that the fit does not adjust for | `DataError`. The message for an unknown name lists the covariates of the fit, with an encoded covariate once by its column name |
| 2 | a result that holds no estimator | `CapabilityError` |
| 3 | a `nu2_estimator` outside the three accepted values | `ValueError` |
| 4 | a fit that the table above refuses | `CapabilityError` with that table's sentence |
| 5 | an estimand that the bound does not cover, or that the fit did not report | `CapabilityError` from `resolve_parameter` |
| 6 | every covariate of the fit, on a learned-rule fit a covariate that a rule reads, or on a stratum value a covariate of the strata | `CapabilityError` from `benchmark_refusal`. The short model would adjust for nothing, and no estimator here fits without a covariate. A rule that reads a dropped covariate would leave the short model another target ([benchmarks of learned-rule values](#omitted-variable-bounds-robustness-value-benchmark-and-contours)) |
| 7 | `nu_regressor=` on an estimand other than the value of the optimal rule or its contrast | `ValueError` |

Name an encoded categorical covariate by its column. The refit then drops the whole block of
indicator columns, because one indicator alone does not define a covariate. The class
`TestBenchmarkNamesAreLogicalCovariates` in `tests/unit/test_summary_and_message_accuracy.py`
checks the dropped block. A boolean covariate is one column under its own name, and a benchmark
names it directly. The facade and a combined report read a one-shot iterator argument once, into
a tuple, and the assessment cache keys the answer by that tuple. A generator of names therefore
gives the same result as a list.

The `benchmark` capability row reads the same predicate for each request. On a fit with one
covariate, the bare row reads `unavailable`, because no value runs. On a wider fit, the bare row
keeps its `covariates` argument. `TestTheBenchmarkRowResolvesEachRequest` in
`tests/unit/test_capability_row_predicates.py` checks both fits.

### Covariates and columns against the rows

An end of a bound, the value of the optimal rule, a tilted interval and a global calibration test
each carry a bias of second order in the nuisance errors, which their standard error leaves out. For
a correct parametric model with $d$ columns and good overlap, the squared error is of order $d/n$, so
the bias is of order $d/\sqrt{n}$ standard errors. A cap on $p/n$ alone lets that factor grow with
$n$. The caps on $p^2/n$ and $d^2/n$ hold it at the largest value of the cells whose coverage was
measured.

The caps bound this factor and not the bias itself, which also depends on the overlap and on which
model holds the columns. One simulated fit inside both caps had 2 covariates at $n = 3{,}000$, weak
overlap, and all terms of degree 2 in the treatment model alone. An end of its learned rule's bound
was off by 0.15 standard errors, against about 0.05 in the cell. Its 95% limits still covered 0.946
to 0.967.

- An end of a bound moves by
  $\tfrac{s}{2}\{(\nu/\sigma)\lVert\hat{Q} - Q\rVert^2 - (\sigma/\nu)\lVert\hat{\alpha} - \alpha\rVert^2\}$
  on a cross-fitted fit, with $s$ the bias multiplier. The two parts have opposite signs and offset
  each other in part. The offset is small where one model holds most of the columns.
- The value of a learned rule falls short of the value of the optimal rule by the rule's regret,
  which nothing offsets. For a correct linear or logistic outcome model with $d$ columns the regret is
  of order $d/n$ when the difference between the arms' risks has a bounded density at zero, where the
  rule switches. For another model that density is not enough, because an error that sits near the
  switch can give a regret much larger than the mean squared error. The upper limit of
  `ey_optimal_rule` covers too little as it grows. In simulations with 50 covariates at $n = 50{,}000$, a fit inside the old cap
  on $p/n$, the one-sided 95% upper limit covered 0.88.

A model whose columns cannot be counted is outside these rows. The columns are counted
when the fit runs, so a learner that you change later does not move them. The caps of the bounds, the
tilted intervals and the optimal rule were checked by simulation up to 100,000 rows, with main terms and with all pairwise products in the outcome model.
There the bias was about that of the cells or smaller.

The count $d$ is of the widest model behind the reading, without the treatment's own columns:

| row | models counted | $p^2/n$ at most | $d^2/n$ at most |
| --- | --- | --- | --- |
| a bound, a tilted interval or the optimal rule, on treatment arms | the outcome model and the mechanisms | the row's own table | the row's own table |
| `ovb_limit`, the bound of a dose shift | the outcome model and the dose density. The dose's declared atoms count as arms. A dose with a continuous part, or a classifier ratio, has no count | 0.002 | 0.0405 (9 at 2,000 rows) |
| `censored_pit`, survival and censoring | the Cox models of that curve, over every member of the library | 0.032 (8 at 2,000 rows) | 0.128 (16 at 2,000 rows, 32 at 8,000) |
| `path_pit` in continuous time, survival | the Cox models of the deaths, which also read four columns of the visits | 0.00225 (3 at 4,000 rows) | 0.049 (14 at 4,000 rows) |
| `path_pit` in continuous time, censoring | the Cox model of the censoring, likewise | 0.001125 (3 at 8,000 rows) | 0.0245 (14 at 8,000 rows) |
| `path_pit` of an `LTMLE` hazard fit | the models of that clock, over every node | 0.0245 (7 at 2,000 rows) | 0.0245 (7 at 2,000 rows) |

The point fits of the Cox rows were measured up to 8,000 rows. The size of wide longitudinal models was
gated at 2,000 rows only. Above those sizes these caps rest on the $d^2/n$ scaling.

Each curve of a global calibration test reads its own library, so a wide censoring model withdraws the
censoring verdict alone. The [local tests](continuous-time-survival.md#local-calibration-of-the-fitted-curves)
cap $p/n$ alone: estimation noise on held-out rows gives them nothing to predict.

A global calibration test reads the fitted curve as known, so the error of a correct model with $d$
columns moves its statistic by a noncentrality of order $d^2/n$. The
[study of models with many columns](method-evidence/calibration-columns.md) measured the consequence.
At $n = 2{,}000$, correct Cox models with 45 columns failed the test in 14% (survival) and 19%
(censoring) of point fits, and in 27% and 35% of longitudinal ones, against a nominal 5%. So a failed
global test past the cap does not show that the model is wrong, and it prints no verdict.

The panel keeps the 7 columns at 2,000 rows that its own study fitted. Each of its six nodes fits its
own $d$ coefficients on a risk set that shrinks, and the errors add over the nodes, so false alarms can
grow faster with $d$ than in one Cox fit. In
[pilot fits](method-evidence/longitudinal-calibration.md#limitations) with 16 columns at
$n = 2{,}000$ its censoring test rejected 5.8% of correct models, with a Monte Carlo error of 1.0
point. That is too close to the 7.5% ceiling to widen the cap. A model of a panel with
no count, such as a tree or the default library, answers to the cap on covariates alone.

### Learners with no column count

For a tree, a forest, boosting, a neural network, isotonic calibration or the default library there is
no $d$ to cap, and the data show neither the error of the model nor its rate. So each row that caps
$d^2/n$ names the models whose squared error its interval carries in a direction that can lose coverage, and it covers
a fit only when those models have a count.

| interval | models that need a count | reason |
| --- | --- | --- |
| an end of a bound | the treatment model, with the model of the intermediate where one is held and the model of which outcomes are recorded where some are missing | $\lVert\hat{\alpha} - \alpha\rVert^2$ pulls both ends toward the estimate. $\lVert\hat{Q} - Q\rVert^2$ pushes them out |
| an end of the bound of `ey_optimal_rule` | the outcome model, because the row needs a declared treatment mechanism | the regret of the learned rule lowers the estimate, so the upper limit can cover too little. The regret comes from the error of the outcome model where the rule switches, and it can be larger than the mean squared error |
| an end of a plug-in bound | the treatment model | the curve of the end corrects its first-order error only for a model with a score |
| a [tilted interval](#targeted-missingness-tilt) | the outcome model | the remainder squares the error of $\hat{Q}$. The other two models enter it through products |

This condition does not judge how well a learner predicts. You choose and check the learners, with
the [assessment of the fitted models](../user-guide/assessment.md). A fit outside a row for this reason keeps its
estimate, bound and limits. The summary prints a note that names the model.

A simulation measured the 95% one-sided limits at $c_y = 0.3$ and $c_d = 0.2$, on the laws of [the
study of plain fits](method-evidence/ovb-limit-plain.md). Each draw was fitted twice in the same folds, once with
the learner and once with the true nuisance functions, so the sampling noise cancels in the
difference. *Shift* is the bias of the ATC estimate in its standard errors. In the last four columns the
first number is the bias of the end in standard errors of the end, less that of its own estimate in
standard errors of the estimate, and the second is the coverage. Dividing both by the standard error
of the end instead moves no entry by more than 0.03.
A positive added bias at a lower limit, or a negative one at an upper limit, loses coverage.

| outcome | learner | $n$ | draws | shift | ATC lower | ATC upper | ATE lower | ATE upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| continuous | linear and logistic | 2,000 | 2,000 | +0.00 | +0.10, 0.948 | -0.10, 0.936 | +0.02, 0.959 | -0.02, 0.946 |
| continuous | boosting, both models | 2,000 | 4,000 | +0.03 | +0.39, 0.885 | -0.39, 0.905 | +0.03, 0.933 | -0.04, 0.946 |
| continuous | boosting, treatment model only | 2,000 | 400 | -0.01 | +0.63, 0.853 | -0.63, 0.853 | +0.29, 0.927 | -0.29, 0.897 |
| continuous | forest, treatment model only | 2,000 | 400 | -0.01 | +0.34, 0.900 | -0.34, 0.887 | +0.14, 0.940 | -0.14, 0.927 |
| continuous | boosting, outcome model only | 2,000 | 400 | -0.05 | -0.15, 0.963 | +0.15, 0.975 | -0.24, 0.968 | +0.24, 0.983 |
| continuous | forest, both models | 2,000 | 500 | +0.48 | -0.09, 0.890 | +0.04, 0.996 | -0.29, 0.934 | +0.26, 0.998 |
| continuous | default library | 2,000 | 75 | -0.01 | +0.09, 0.947 | -0.09, 0.960 | +0.02, 0.947 | -0.02, 0.960 |
| continuous | boosting, both models | 8,000 | 400 | +0.23 | +0.08, 0.925 | -0.10, 0.958 | -0.11, 0.940 | +0.09, 0.975 |
| continuous | forest, both models | 8,000 | 100 | +0.44 | +0.02, 0.920 | -0.06, 0.980 | -0.26, 0.940 | +0.24, 0.980 |
| continuous | boosting, both models | 32,000 | 60 | +0.54 | -0.04, 0.883 | -0.01, 1.000 | -0.21, 0.950 | +0.18, 1.000 |
| binary | boosting, both models | 2,000 | 1,000 | -0.04 | +0.50, 0.886 | -0.53, 0.874 | +0.15, 0.931 | -0.16, 0.926 |
| nonlinear | boosting, both models | 2,000 | 600 | -0.09 | +0.47, 0.921 | -0.46, 0.878 | +0.13, 0.952 | -0.12, 0.940 |
| nonlinear | forest, both models | 2,000 | 100 | -0.03 | +0.13, 0.970 | -0.13, 0.900 | -0.09, 0.980 | +0.09, 0.980 |

"Boosting" is scikit-learn's histogram gradient boosting with 100 trees of at most 7 leaves and a
learning rate of 0.05. A forest has 100 trees with at least 20 rows in each leaf. Other settings can do
much worse, as the default booster below shows.

The nonlinear law has 3 covariates and the other two have 10. The standard error of a coverage is
0.005 at 4,000 draws, 0.010 at 1,000, 0.018 at 400 and 0.03 to 0.04 at 100 or fewer. Boosting for both
models got no ATC bound in 2 of the 4,000 continuous draws and 1 of the 600 nonlinear ones, and these
are left out.

- With boosting at $n = 2{,}000$ the ATC limits cover 0.85 to 0.92 and the ATE limits 0.90 to 0.95,
  against about 0.95 with the true nuisance functions. The treatment model causes this, and a
  flexible outcome model alone adds coverage.
- For this booster the added bias of the ATC limits fades as $n$ grows.
- With forests for both models, and with boosting at 32,000 rows, the lower limits fall short because
  the estimate itself is off by about half a standard error. That is the product of the two
  models' errors, the rate condition of every TMLE, and not a fault of the bound.
- The default library added no more than a linear model did. Its lasso fits a linear law well, so
  this is its easy case.
- At the default strengths, $c_y = c_d = 0.03$, the ends stand close to the estimate, and the
  limits with the booster of the table at 2,000 rows cover 0.925 or more.
- With scikit-learn's default settings for the booster, on the continuous law at 2,000 rows, the
  treatment model overfits. In all 150 fits the ATE, the ATT, the ATC and the mean under treatment
  got no bound, because $\hat\nu^2$ was negative. The mean without treatment got none in 63. In the
  other 87 its lower limit covered 0.483 and its upper limit 0.586, and both covered 0.851 at the
  default strengths.
- For the value of a learned rule, a limit starts from the mean of the fold norms and not from the
  printed end. The figures here are the inward move of that start beyond the move of the estimate. On
  the study's own law boosting added 0.02 standard errors to the move of the study's learners, and the
  limits covered 0.945 in 1,499 draws. On a second law the move was 0.20 to 0.21, and the limits
  covered 0.923 and 0.930 in the 874 of 1,160 draws that report them. In 284 draws the package
  withheld the limits, and in 2 it refused the bound.
- Tilted intervals at $\gamma = 2$ drifted by 0.09 to 0.38 standard errors with boosting or forests, and
  covered 0.93 to 0.97 at a two-sided 95%. That is no clear shortfall. The rows leave these fits out
  because their condition cannot be checked.

The [summary and the scripts](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x341_uncounted_learners)
are committed, and `tests/unit/test_x341_uncounted_learners_reading.py` holds this section to them.
`tests/unit/test_uncounted_learner_limits_registry.py` checks the rule on each row.

### Standard error of the omitted-variable bound

Theorem 4 in Section 4 of Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2026)
gives a one-sided limit for each end. For confounding strength $k$ and bias scale $S$,
form $D = D_\psi \pm k D_S$ before taking the variance. This retains the covariance
between the estimate and the bias with its sign for that end. The table gives each
curve per row, with weights $w$ of mean one.

For a fold-evaluated estimate with independent rows the variance is $\sum_i D_i^2/n^2$.
With clusters, multiply the combined curve in validation fold $v$ by $V n_v/n$ to undo
the full-sample scaling. Apply `cross_validated_variance` with that draw's partition.
The within-fold centring and leverage correction use the estimate's denominator shares
at every strength. For the ATT and ATC these use the weight in the conditioning arm.
The [known-score form](point-treatment-tmle.md#known-treatment-mechanism) has no
omitted-variable bound for those two targets.

Stacked and in-sample fits retain their centred variance or replicate variance.
One draw, including a learned split mean, supplies $D$ to `cleverly.inference.interval_reference`
for the curve-dependent degrees of freedom and skew, except for an unclustered binary mean,
which reads the reference of the estimate's own curve. The reference applies the estimate's
interval rule to the bound and its standard error, including the cluster $t$, skew-widened
$t$ for correlated differences or the arm-specific MOVER multiples where applicable. For a skew-widened difference, the bound uses
its own curve and keeps the fitted difference's [flag and added variance](inference.md#the-flag-for-several-treatment-decisions)
at either end, even if its own standard error would give a different decision. At zero strength
on one draw the two available limits at level $1-\alpha/2$ recover the estimate's `ci`. The median rule in
*The bound after repeated cross-fitting* combines repeated draws separately.

The end of the bound of a binary mean is no longer a mean. So the limit of an unclustered one
moves the mean on the logit scale and the bias term on the log scale
([small-sample scale](inference.md#small-sample-scale)). The standard errors of the estimate, of
the bias term and of the end all come from the variance above.
`tests/unit/test_moved_mean_limits.py` checks the limit against the rule written apart, with a
control for each part.

The interval shape is a finite-sample choice. Under Theorem 4's conditions, when the
critical values converge to the normal quantile, it leaves asymptotic one-sided coverage
unchanged. The registered studies that used the normal quantile measured that version.

Theorem 4 inherits Lemma 3's DML conditions. They include cross-fitting, the cited DML
assumptions, and $o_P(n^{-1/4})$ $L^2$ rates for the outcome regression and representer. The
bias scale $S = \sqrt{\sigma^2\nu^2}$ must be positive. $S$ is a scale and not the largest bias,
because the strength that multiplies it can exceed 1. An in-sample TMLE also needs
conditions that control the empirical-process remainder. The registered study checks correct GLMs
on its declared law; it does not establish coverage for arbitrary learners.

The theorem's DML result uses independent rows. The cluster sum and fixed-weight calculations use
the same row curve, but the registered study does not measure their coverage.

When $\sigma^2=0$, the point bias bound is zero. The ordinary curve in the table divides by
$S=0$, so the package keeps the point bounds and refuses their limits. A robustness threshold is
`None` if no equal strength below one reaches the null. If the baseline confidence limit already
includes the null, its robustness threshold is zero.

| quantity | curve per row | source |
| --- | --- | --- |
| estimate | the estimate's own influence curve. For the ATT and the ATC it includes the share term of $\theta_s$ | Online Appendix A, "Statistical Inference", Equation (15) |
| $\sigma^2$ | $w (R (Y - \bar Q^*)^2 - \sigma^2)$ | Lemma 3 |
| $\nu^2$, doubly robust | $w (2 m(O, \alpha) - \alpha^2 - \nu^2) - 2 \nu^2 w (I - p) / p$ | Lemma 3 for the first term. The second term is this package's derivation |
| $\nu^2$, plug-in | $w (\alpha^2 - \nu^2) + \psi^\gamma - 2 \nu^2 w (I - p) / p$. The mechanism term $\psi^\gamma$ is zero for a declared known mechanism. The last term applies to the ATT and the ATC only | Saul and Hudgens (2020), Section 2, Equation (1), for $\psi^\gamma$. The share term is this package's derivation, as for the doubly robust curve. [Plug-in limits](#plug-in-limits-and-the-learner-rule) defines $\psi^\gamma$ |
| bias scale $S$ | $(\sigma^2 \psi_{\nu^2} + \nu^2 \psi_{\sigma^2}) / (2 \sqrt{\sigma^2 \nu^2})$ | Theorem 4 |

The second term of the $\nu^2$ curve applies to the ATT, the ATC, and a stratum-conditional
parameter. $I$ is the indicator of the rows the parameter conditions on, and $p = P_w(I = 1)$.

| parameter | $I$ |
| --- | --- |
| an ATT or an ATC | $1\{A = c\}$ |
| a mean or a difference of means in the stratum $s$ | $1\{S = s\}$ |
| an ATT or an ATC in the stratum $s$ | $1\{A = c, S = s\}$ |

Here $c$ is the arm the parameter conditions on: the contrast arm for an ATT and the reference for
an ATC. With more than two arms each contrast has its own $c$.

The representer and $m(O, \alpha)$ both divide by $p$, so the estimate is $\hat F / \hat p^2$. The
Riesz identity makes $\hat F$ insensitive to the fitted mechanism at first order, so its curve is
the Lemma 3 score. The curve of $\hat p$ is $w (I - p)$, and the derivative of $F / p^2$ in $p$ is
$-2 \nu^2 / p$. The delta method gives the second term.

The paper gives no such term for $\nu^2$. Equation (15) of Online Appendix A gives the term for the
estimate $\theta_s$ only. The R package `dml.sensemakr` carries the same $\nu^2$ term since commit
`d5293ecb`, and DoubleML omits it. The term sums to zero over the weighted rows, so a check of a
mean or of a point estimate cannot see it.

| witness | what it checks |
| --- | --- |
| `tests/unit/test_omitted_variable_standard_error.py` | on the two exact laws, weighted and unweighted, each curve of $\hat\nu^2$ equals the Gateaux derivative of $\nu^2$ row by row. The whole lower bound and its clustered standard error match the exact curve. Seven committed mutations fail it, and an unchanged control (M0) passes |
| [omitted-variable bound standard error](method-evidence/omitted-variable-bound-standard-error.md) | the ratio of the reported standard error to the sampling spread of each bound, over 10,000 samples, and two controls that read the curve without the share term |

Omitting the term does not always widen the limits. The table gives the lower-bound standard
error on the two-arm exact law, with the curve before RM22 and with the exact curve.

| parameter and sample | without the term | exact | effect of the omission |
| --- | ---: | ---: | --- |
| ATT, iid | 0.03882 | 0.03544 | wider |
| ATT, 50 clusters of 20 rows | 0.02129 | 0.02303 | narrower |
| ATC, 50 clusters of 20 rows | 0.02572 | 0.02413 | wider |

The direction depends on the parameter and on the sampling design. This is one exact law, so the
table shows that either direction occurs and not how often.

`nu2_estimator=` accepts `"auto"`, `"doubly_robust"` and `"plugin"`. The value `"auto"` resolves
to `"doubly_robust"` for every functional the bound covers. Any other value raises `ValueError`
before a refusal or a computation. The doubly robust estimator gives the limits for any mechanism
learner. The plug-in estimator gives them only for the fits that the
[plug-in learner rule](#plug-in-limits-and-the-learner-rule) admits.

The table gives each source this section and the plug-in section cite, and the version read.

| source, and the version read | what it gives |
| --- | --- |
| Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2026), arXiv 2112.13398v6 of 21 September 2026 | Theorem 2 in Section 3.2 gives the bias of a linear functional. Equation (14) in Section 4 gives the bounds. Lemma 3 gives the $\nu^2$ score, and Theorem 4 the curve of each bound and its one-sided limits |
| the same paper, the published Online Appendix A, read through the Internet Archive | Example 2 gives the ATT and the ATU weights $\ell(W_s)$. Item (2) of Theorem 5 writes $m$ and the representer. "Statistical Inference", Equation (15), gives the share term of $\theta_s$ |
| `dml.sensemakr`, `R/short-parameters.R`, commit `d5293ecb` | the same $\nu^2$ share term, in code, with no derivation cited |
| DoubleML, `doubleml/irm/irm.py`, commit `b69f86ef` | `_sensitivity_element_est` builds the $\nu^2$ curve without the share term |
| Saul and Hudgens (2020), *Journal of Statistical Software* 92(2), doi:10.18637/jss.v092.i02 | Section 2, Equation (1), states the estimating equation, and Equation (2) the empirical sandwich variance. Section 2 also covers independent rows that are not identically distributed. Section 3.4 takes the independent clusters as the units. Section 3.5, Equation (4), stacks a propensity-model nuisance with the target. The paper refers to Boos and Stefanski (2013), Section 7.2, for the regularity conditions |

The publisher's site refused access to the published main text, so this package did not read it.
The main-text locators follow v6. The published appendix cites "C.7. Proof of Theorem 2" and
"C.10. Proof of Lemma 3 and Theorem 4", which match the numbering of v6.

### Plug-in limits and the learner rule

**Why.** The plug-in $E_n[\hat\alpha^2]$ squares the fitted Riesz representer. It moves at first
order with the fitted treatment mechanism, because
$E[\hat\alpha^2] - \nu_0^2 = 2E[\alpha_0(\hat\alpha - \alpha_0)] + E[(\hat\alpha - \alpha_0)^2]$.
The curve $w(\hat\alpha^2 - \nu^2)$ alone has no term for that fit. The doubly robust
$\nu^2$ is insensitive to the fitted mechanism at first order, so it needs no such term.

**What it tells you.** The limits open when the fit's own treatment mechanism is declared known,
or is a qualifying scikit-learn `LogisticRegression`, fitted in sample or cross-fitted. Every
other fit keeps the point bounds and refuses the limits. A qualifying fit on which the
second-order correction does not hold refuses them too. The table gives both outcomes.

| quantity | qualifying mechanism, correction holds | any other fit, or correction fails |
| --- | --- | --- |
| `lower`, `upper`, `max_bias`, `bias`, `robustness_value` | reported | reported |
| `benchmark()`, `contour()`, and `nu2` and `sigma2` of `elements()` | reported | reported |
| `ci_lower`, `ci_upper`, `robustness_value_ci`, and the three `plugin_interval_*` names | reported | `CapabilityError`, reason `inference_gap`. The inference status is checked first |
| `to_dict()` | carries `nu2_estimator` and the three limit keys | carries `nu2_estimator` and `limit_refusal`, and omits the three limit keys |
| `robustness_value()` | carries `nu2_estimator` and `rva` | carries `nu2_estimator`, `rv`, `max_bias` and `limit_refusal`, and no `rva` under any name |
| `psi_nu2` and `psi_max_bias` of `elements()` | the curves below | `None` |
| `summary()` | names the mechanism whose score the curve carries | prints the clause that refused |

**How.** The curve of the plug-in $\nu^2$ adds the score of the mechanism to the sample mean.
The reported $\nu^2$ subtracts a second-order bias, as the paragraph on the second-order correction states.
The curve comes from a stacked estimating equation. It holds the mechanism score and the
second-moment equation $w\{\alpha(O; \gamma)^2 - \nu^2\} = 0$ (Saul and Hudgens 2020, Section 2,
Equations (1) and (2)). The mechanism score does not involve $\nu^2$ or $p$, so the stacked Jacobian is
block-triangular. The delta method of Theorem 4 then carries the curve into the bound.

$$
\psi_{\nu^2, i} = w_i(\alpha_i^2 - \nu^2) + \psi^{\gamma}_i - 2\nu^2 w_i (1\{A_i = c\} - p)/p,
\qquad
\psi^{\gamma}_i = n \sum_k D_k J_k^{+} u_{k,i}.
$$

The last term of $\psi_{\nu^2, i}$ applies to the ATT and the ATC only, as in the table above. The
table defines the symbols of $\psi^\gamma$ for fold $k$.

| symbol | meaning |
| --- | --- |
| $\theta_k$ | the coefficients of the fold's model in reference form. The lowest arm is the reference, and $\theta_m = \beta_m - \beta_r$ for scikit-learn's symmetric `coef_` and `intercept_` |
| $x_i$ | the design row after the pipeline's scaler steps, with the intercept first when the model fits one |
| $u_{k,i}$ | the estimating function of row $i$: $w_i\, x_i \otimes (e_{A_i} - g_k(x_i))_{-r}\, 1\{i \in \mathrm{train}_k\} - (w_i/n)\, P\theta_k/C$. The second term allocates the fixed L2 penalty under the mean-one weight convention |
| $J_k$ | the information $H_k + P/C$. Here $H_k = \sum_{j \in \mathrm{train}_k} w_j [\mathrm{diag}(g_{-r}) - g_{-r} g_{-r}^\top] \otimes x_j x_j^\top$. With no penalty, $P/C = 0$ |
| $J_k^{+}$ | the pseudo-inverse on the range of the design, so an exactly collinear design passes |
| $D_k$ | $n^{-1} \sum_{j \in \mathrm{test}_k} w_j\, \partial_\theta \alpha_j^2 |_{\theta_k}$, the derivative of the fold's contribution to $\nu^2$ |

An in-sample fit is one fold with train and test equal to all rows. A cross-fitted fit stacks $K$
fold scores for a fixed $K$. Saul and Hudgens
(2020), Section 2, cover independent rows that are not identically distributed, which a fixed
partition produces. A cluster is the unit of the
variance, as in Section 3.4 of the same paper. Section 3.5, Equation (4), stacks a
propensity-model nuisance with the target.

A declared known mechanism (`treatment_probabilities=`) is the degenerate case. The fit reads
$\hat\alpha = \alpha(g_0)$, so $E_n[\alpha(g_0)^2]$ is a sample mean of a known function and
$\psi^\gamma = 0$. The fit refuses `g_bounds` that move a known probability. The bound repeats
the check and refuses with the key `known_truncated` and reason `invalid_declaration`.

**The clip.** The derivative of $\alpha$ in $g$ is zero on every cell that the truncation bounds
moved. With fixed bounds, the curve is the exact curve of the truncated plug-in functional
$\gamma \mapsto E[\alpha_b(g_\gamma)^2]$. The limits cover $E[\alpha_b^2]$. That value equals
$\nu_0^2$ only when the truncation is asymptotically inactive.

With `g_bounds="auto"` the bound of the mean family,
$5/(\sqrt{n_{\mathrm{eff}}} \log n_{\mathrm{eff}})$, moves with $n$. The bound of the ATT and the
ATC is fixed at 0.025. The second-order correction is a smooth expansion, and a clip puts a kink
in $\alpha(g)^2$. The limits therefore refuse on an active clip, with the key `truncation_active`.
The doubly robust path does not refuse so.
[Truncation stability](#truncation-stability) reports the units that the bounds move.

**The learner rule.** The bound reads the fit's own $\hat g$. Only the fit's own fitted models
supply the score. The rule reads the fitted fold models that the fit recorded. A record survives
a pickle round trip and `save`. The table compares the two classes of fit.

| attribute | qualifying mechanism | refused as another learner |
| --- | --- | --- |
| model | a declared known mechanism, or `LogisticRegression` | `SuperLearner`, even with `LogisticRegression` in its library; `LogisticRegressionCV`; any other learner |
| treatment classes | two arms, or more than two | none |
| penalty | none (`C=numpy.inf`, `alpha=0`, or `penalty=None` before scikit-learn 1.10), or L2 with a fixed C or `alpha` | L1 or elastic net |
| solver and weights | any solver except `liblinear`; `class_weight=None` | `solver="liblinear"`; any `class_weight` |
| pipeline | none, or `StandardScaler` and `"passthrough"` steps before the model | any other step; `screen_treatment=True` |

The bound checks the fit in this order. The fit-wide rules come first, then a declared known
mechanism, then the keys in the table below. The reason of a learner key is `inference_gap`, and
its roadmap item is [F26](../roadmap.md#f26-confidence-limits-of-the-plug-in-omitted-variable-bound).
Each key gives the clause that the refusal quotes after the sentence "This fit does not
qualify". The remedy of a key without its own remedy is `nu2_estimator="doubly_robust"`.

| key | the refusal fires when | remedy |
| --- | --- | --- |
| `unrecorded` | the nuisance holds no per-fold record of the fitted treatment learner. No roadmap item | `nu2_estimator="doubly_robust"` |
| `treatment_design` | the treatment model read a covariate set that differs from the design the stack rebuilds. No roadmap item | `nu2_estimator="doubly_robust"` |
| `screened` | `screen_treatment=True` and the screen kept every covariate. A screen that drops a covariate gives `treatment_design` | `nu2_estimator="doubly_robust"` |
| `cv_penalty` | the final model is `LogisticRegressionCV`, which selects C (or `alpha`) by cross-validation | pass `LogisticRegression` with a fixed C or `alpha` |
| `super_learner` | the learner is a `SuperLearner` | `nu2_estimator="doubly_robust"` |
| `other_learner` | the final model is any other learner | `nu2_estimator="doubly_robust"` |
| `pipeline` | a step before the final model is not exactly `StandardScaler` or `"passthrough"` | transform the covariates before the fit, or pass the bare model |
| `pipeline_intercept` | a `StandardScaler` centers the covariates and the model sets `fit_intercept=False` | set `fit_intercept=True` |
| `l1_penalty` | the penalty resolves to neither none nor L2. A finite C with `penalty="l1"`, or an elastic net, resolves so | use `l1_ratio=0` for L2, or `C=numpy.inf` |
| `liblinear` | `solver="liblinear"`, which penalizes the intercept | use another solver |
| `class_weight` | `class_weight` is not `None`, which changes the score | declare observation weights with `weights=` |

The fit-level keys read the record of the first fold. A numerical check then runs on each fold in
fold order. The numerical keys carry the reason `inference_gap` and no roadmap item, because F26
does not track a declared model that failed a check. The three correction keys follow them.

| key | the refusal fires when | remedy |
| --- | --- | --- |
| `missing_arm` | the model of a fold has classes that differ from the fit's arms, for example because the training rows of the fold hold no unit of an arm | `nu2_estimator="doubly_robust"` |
| `score_not_zero` | the Newton step from the captured coefficients to the root of the penalized score exceeds `ROOT_TOLERANCE`, 0.05 standard errors of a coefficient. The clause adds a note when the solver stopped at `max_iter` | lower `tol`, raise `max_iter`, or use `solver="newton-cholesky"` |
| `singular` | the information $H_k + P/C$ loses rank against the design, or its condition number on the design's range exceeds `CONDITION_LIMIT`, $10^{10}$ | remove the covariates that separate the arms, or use a fixed C |
| `mismatch` | the softmax of the recomputed linear predictor differs from the stored mechanism by more than `MISMATCH_TOLERANCE`, $10^{-8}$, or the fit holds a different number of records than folds | `nu2_estimator="doubly_robust"` |
| `truncation_active` | a bound clips a cell that the representer reads, or a fitted logit lies within `TRUNCATION_MARGIN`, 3, standard errors of a bound | pass `g_bounds` that the fitted mechanism does not approach, or use `nu2_estimator="doubly_robust"` |
| `correction_unstable` | the predicted remainder $\hat B^2/\hat\nu^2$ exceeds `CORRECTION_STABILITY`, 0.25, of the standard error of $\nu^2$ | collect more rows, or use `nu2_estimator="doubly_robust"` |
| `corrected_nonpositive` | the corrected $\nu^2$ is not positive | `nu2_estimator="doubly_robust"` |

**The second-order correction.** The plug-in $E_n[\hat\alpha^2]$ has a bias of order $1/n$. Its
constant is large, because $\alpha^2$ grows like $g^{-2}$. Out of fold the bias reached 1.44
standard deviations at $n = 1000$
([`tests/diagnostics/x26_crossfit_bias/`](https://github.com/esbraun/cleverly-tmle/tree/main/tests/diagnostics/x26_crossfit_bias)).
A fixed L2 penalty adds to it.

The root of the stacked estimating equation has the bias
$\beta = Q\{\sum_c \nabla Z_c\, Q Z_c + \tfrac12 \sum_c \nabla^2 Z_c[V] + \mathrm{pen}(\eta)\}$,
with $Q = -(\sum_c \nabla Z_c)^{-1}$ and $V = Q S Q^\top$ (Rilstone, Srivastava and Ullah 1996,
Proposition 3.2; Newey and Smith 2004, Theorem 4.1). The $\nu$ coordinate of $\beta$ is $\hat B$.

The bound reports $\hat\nu^2 - \hat B$. The curve is unchanged, and the variance is the influence
variance of that curve. The package makes no correction of the variance. In a design pilot at
$n = 1000$, a second-order correction of the variance estimate took a large share of the
cross-fitted variance, so its expansion was not trusted.

The correction of the point assumes a smooth mechanism, a small remainder and a positive result.
The three correction keys refuse the limits when one assumption fails. The point bounds remain.

The property study of the corrected limits has run. The reported standard error is calibrated in 44
of 48 positive cells, and the other four read too wide. The
[study page](method-evidence/omitted-variable-bound-plugin-standard-error.md) states the result.

**Conditions.** The limits inherit the conditions of Theorem 4, and add the conditions in the
table. The first two conditions have no check.

| condition | how the package treats it |
| --- | --- |
| a correctly specified mechanism model | no check. Otherwise the plug-in estimates $\nu^2(\gamma^*) \neq \nu_0^2$, and the curve stays the curve of that functional |
| truncation asymptotically inactive | checked at the fit, key `truncation_active`. The check reads the fitted logits, not the limit |
| $E[\alpha^4] < \infty$ | no check. The curve of $\nu^2$ then has a finite variance |
| a score root at the captured coefficients | checked on each fold, key `score_not_zero` |
| a well-conditioned information matrix | checked on each fold, key `singular` |
| the TMLE conditions of the bounded estimate | unchanged |
| a smooth mechanism and a small remainder | checked, keys `truncation_active` and `correction_unstable` |
| a positive corrected $\nu^2$ | checked, key `corrected_nonpositive` |

**The ATE and `ey` identity.** For $\alpha = \sum_a c_a 1\{A = a\}/g_a$, the derivative of the
square is $\partial_\theta \alpha^2 = -2\alpha^2 \partial_\theta \log g_A$. Here
$\partial_\theta \log g_A$ is the score $s$ of the model, so $D = -2E[\alpha^2 s]$. At a correct
model $J = E[s s^\top]$, and $\psi^\gamma = -2\Pi(\alpha^2 \mid \mathrm{span}\, s)$. Here $\Pi$ is
the $L^2$ projection. The map $h \mapsto h - 2\Pi h$ is a reflection, so it keeps the variance of
$h$.

The standard error of a limit of an ATE or of an `ey` then equals the standard error without
the mechanism term. This is projection geometry and not Neyman orthogonality, because
$D \neq 0$.

The identity concerns the curve. The bound reports the influence variance of that curve.

The identity holds under four conditions: a correct model, constant weights, independent and
identically distributed rows, and no active clip. The ATT and the ATC lack the form. The identity
has one consequence for the evidence. A control that drops the mechanism term cannot detect the
omission for an ATE or an `ey`. The exact-law witnesses carry that term.

| witness | what it checks |
| --- | --- |
| `TestTheExactLawCurve` in `tests/unit/test_omitted_variable_plugin_limits.py` | on finite laws, two-arm and three-arm, with and without a ridge and a clipped cell, each row of $\psi_{\nu^2}$ equals the complex-step Gateaux derivative of the plug-in functional, for `ey`, `ate`, `att` and `atc`. A saturated model gives the doubly robust curve |
| `TestTheKnownMechanism` and `TestTheClusteredLimit` | the known mechanism term is zero, and a clustered standard error sums the exact curve |
| `TestTheInfinitesimalJackknife` | on a simulated fit with fixed folds and weights, the curve of each row equals $n\, d\hat\nu^2/d\epsilon_i$ from an independent refit of every fold, binary, multinomial, ridge, clipped and cross-fitted |
| `TestTheFiniteDifferenceJacobians` and `TestTheNonzeroWitness` | the analytic information, $D_k$ and $\partial g/\partial\theta$ equal finite differences, and the mechanism term is not zero on the witness laws |
| `TestTheDesignInvariances` and `TestTheReflectionIdentity` | a duplicated column and a scaler before an unpenalized model leave the curve unchanged. The reflection identity holds on a saturated model and fails on a misspecified one |
| `TestTheNumericalSandwich` | the standard error equals the numerical stacked sandwich of Saul and Hudgens (2020), Equation (2), on a binary, a multinomial and a ridge fit |
| `TestTheWitnessHasTeeth` | thirteen mutations, M0 to M12, each fail the witnesses that name them. M0 changes nothing and passes. A coefficient edited after the stacks are formed reaches the engine: the corrected value equals the dense one, and a stale information matrix misses it by more than 0.03 |
| `tests/unit/test_omitted_variable_plugin_second_order.py` | the closed forms against central differences, the Cox and Snell bias of a saturated model, and $n\hat B$ against an exact binomial enumeration, in sample and cross-fitted. `TestTheCorrectionRefuses` checks the three correction keys. Eight mutations, M13 to M20, each fail the witnesses that name them |
| `tests/unit/test_plugin_stack_engine.py` | the row-block engine against a frozen copy of the dense engine (`tests/unit/_plugin_stack_frozen`), whose closed forms the previous row checks. The point, the curve, every root coordinate and each fold's variance agree within 1e-11 relative at block sizes 1, 7 and $n$, on the closed-form grid with and without clusters, the exact laws and the same laws off the truth, the known mechanisms and both null families. Seventeen block mutations, from a dropped cross term to a lost last block, each fail a named witness by a measured margin while the unmutated witness passes. On the engine alone, a covariate scaled by $10^7$ leaves the value unchanged within 1e-9, where the dense engine moves by more than 0.1. A fit at that scale refuses `singular` before any engine runs |
| `tests/unit/test_plugin_stack_scale.py` | on fitted results, the streamed path equals the frozen path's refusal keys, texts, $\nu^2$, correction and curves within 1e-10: in sample and cross-fitted, three arms, clusters, a deficient design, a known mechanism and a separated fit. Each case runs in one row block and again in blocks of 7 and 64 rows, and a score summed over the first block only, as a control, refuses where the frozen path corrects. The known mechanism's ATE correction is analytically zero, so both paths must read it below $16\epsilon\,\hat\nu^2$. With a covariate scaled so that the largest fold condition number lies between 1e4 and 1e10, the corrected value stays within 1e-10 of the unscaled fit while the frozen path moves by more than 1e-8. The row-blocked QR rank equals `matrix_rank`, and each fold above a condition number of 1e8 or below full rank takes the pseudo-inverse route |
| `tests/unit/test_omitted_variable_plugin_refusals.py` | each key has a full-string test with its reason, roadmap item and remedy, a qualifying twin of each learner key, and a test of the capture |
| [omitted-variable bound plug-in standard error](method-evidence/omitted-variable-bound-plugin-standard-error.md) | the registered study `omitted-variable-bound-plugin-se`. It compares the reported standard error of each bound with its sampling spread in eight scenarios, in sample and cross-fitted. The corrected $\nu^2$ is measured and not judged. The page states the declaration, the result and the two conservative cells |

### Simulated common-cause stress surface

**Why.** An analyst can inspect whether a fitted parameter moves under a plausible latent
common cause. Sharma and Kiciman (2020) name this procedure. Sharma et al. (2021) state its
qualitative limits.

**What it tells you.** `simulated_confounding()` reports the point estimate and its displacement
at every declared strength pair. `movement_scale` states how to read that displacement.
The frame from `to_frame()` carries it as a column on every surface, additive and ratio alike.
Additive parameters and attributable fractions use `estimate_difference`. Risk and odds ratios
use `log_ratio` and the signed displacement

$$
\log(\widehat\psi_{\mathrm{refit}})-\log(\widehat\psi_{\mathrm{original}}).
$$

Its exponential is the refitted ratio divided by the original ratio. Each ratio cell keeps its
point estimate on the ratio scale. Gruber and van der Laan (2012), Section 2.1 and Section 2.7,
define the ratios and their log-scale intervals. Appendix A gives their log-scale influence
curves. The pinned `tmle3` `R/delta_functions.R` source uses the same contrasts.

Neither source defines a simulated-confounding displacement. The log difference is this package's
descriptive movement convention, not a paper-derived sensitivity measure.

Each cell also reports `induced_treatment_association`. This value is the realised correlation
between the latent vector and the treatment of that cell. The operation gives no corrected
estimate, bound, p-value, confidence interval, robustness value, threshold, or pass/fail result.

`target_measure` records how the operation reads the analysis rows. It is `unweighted` when the
fit declares no weights. It is `fixed_empirical_tilt` when the fit declares fixed weights.
`weight_report` carries the weight kind, column, scale, effective size, and concentration measures.
The label follows the declared weight column, so read `weight_report.is_weighted` to learn whether
the realized tilt is nonconstant.

**How.** The operation draws one row-level standard-normal latent vector. It reuses that vector
and one refit seed across the complete grid. Each cell starts from the original data.

For binary treatment strength $k_A$, the operation flips treatment when
$U \geq \Phi^{-1}(1-k_A)$. A continuous treatment uses $A' = A+k_AU$. Gaussian outcomes use
$Y' = Y-k_YU$. Binomial outcomes use the same tail-flip construction as binary treatment.
Flip strengths range from zero through 0.5. Continuous treatment strengths are signed finite
coefficients.

**Point laws of X82 part F.** Eight fit shapes take a declared law. The table gives each law
and the test module that checks it.

| fit | law | witness |
| --- | --- | --- |
| a multi-arm treatment | the binary tail flip applied to the two arms of a declared pair $(a, b)$: rows of arm $a$ in the tail move to $b$, and rows of $b$ move to $a$. Other arms keep their rows. A contrast alias such as `ate[a vs b]` declares the pair. Any other parameter takes `arm_pair=(a, b)`. A known mechanism becomes $(1-s)g_a + s g_b$ for arm $a$, the mirror for arm $b$, and $g$ elsewhere. The association reads the indicator of arm $a$ on the rows in arm $a$ or $b$ | `test_simulated_confounding_point_laws.py`: the pair order gives identical cells, the third arm keeps its rows, and a one-way swap and a cycle through every arm fail those checks |
| a vector treatment with a categorical component of more than two levels | the same swap on that component, declared as `arm_pair={component: (a, b)}` | `test_vector_simulated_confounding.py::test_a_three_level_component_swaps_its_declared_pair_and_keeps_its_third_level` |
| a clustered fit | the caller declares `latent_level`. `"row"` draws one latent per row. `"cluster"` draws one per cluster. `"mixed"` draws $\sqrt{\rho}\,U_c + \sqrt{1-\rho}\,e$ with a declared `latent_rho`, so each latent stays standard normal. A treatment column that is constant within every cluster refuses `"row"` and `"mixed"` when a cell moves that column. A vector reads each component alone. An outcome-only grid runs at every level | `test_simulated_confounding_point_laws.py`: a cluster latent is constant within each cluster, the mixed latent equals its declared composition, and an outcome-only row latent leaves the treatment unchanged. `test_vector_simulated_confounding.py`: a moved cluster-level flag refuses, and a moved dose runs |
| a categorical benchmark covariate | one block over every encoded indicator. A binary target uses the class-prediction change of an unpenalized logistic fit when the whole block is set to its mean. A Gaussian target uses $R \cdot \mathrm{sd}$, with $R$ the multiple correlation of the block. An indicator name is refused with its logical covariate | `test_simulated_confounding_point_laws.py`: a different reference level gives the same strength to $10^{-8}$, and the default L2 fit does not |
| estimated observation weights | every cell holds the supplied weights on their rows, so it targets the fit's weighted population $E[w\,h(W, A', Y')]$. `weights_estimated` records the declaration | `test_simulated_confounding_point_laws.py`: on a saturated binary law each cell equals the weighted plug-in, and the unweighted plug-in differs by more than $10^{-3}$ |
| a missing outcome or a declared missing treatment | each cell perturbs the recorded values only and keeps every observation indicator. Outcome-axis cells need no declaration, because the latent is independent of the data. A cell that moves the treatment needs `observation_reads=`, the adjustment covariates that every observation mechanism reads, so that $\Delta \perp (A', Y') \mid W$. The report states that assumption, and calibration reads the recorded rows of each target | `test_simulated_confounding_missing_laws.py`: recorded outcomes follow the law and placeholders stay, the indicators never change, and a declaration that names the treatment is refused |
| a controlled direct effect | each cell holds the treatment, flips the binary intermediate in the latent tail with strength `ConfounderStrengthGrid(intermediate=...)`, and moves the outcome. The refit targets the same intermediate level. A nonzero treatment strength is refused | `test_simulated_confounding_intermediate_laws.py`: the treatment is identical in every refit, the intermediate equals the published flip, and the cell reports `induced_intermediate_association` |
| a Gaussian fit whose estimator declares `q_bounds` | `bounded_outcome_law="logit"`, the default there, shifts $\mathrm{logit}((Y - l)/(h - l))$ by $-k_Y U$, and a recorded row at or beyond a bound never moves. `"normal_score"` shifts $\Phi^{-1}(\mathrm{rank}/(m + 1))$, maps it back through the empirical quantile at the Weibull plotting positions, and clips the result to $[l, h]$. It depends on the sample. Every cell reports `induced_outcome_association`, because $k_Y$ is no longer in outcome SD units | `test_simulated_confounding_intermediate_laws.py`: every outcome stays in the bounds at a strength where the linear shift leaves them, rows at a bound stay, and both laws are the identity at zero strength. The normal-score law matches a hand computation at tied values, and its clip is a mutation control |

**Longitudinal latent of X82 part F.** One standard-normal latent value per unit is shared by
every treatment node and the outcome. The contract covers `LTMLE`, `SDR`,
`SequentialGComputation`, `SequentialIPW`, and `ParametricGFormula` fits. The panel has no
time-varying covariate after the first node, binary or continuous nodes, and no cluster. Its
outcome is either an uncensored end-of-study outcome, or a survival or competing-risk outcome
with the treatment held from baseline, censored or not. The second kind replays its follow-up,
as the survival replay subsection below describes. The table gives
the law and the test module that checks it.

| item | law | witness |
| --- | --- | --- |
| node law | a binary node flips on $U \ge \Phi^{-1}(1 - s_t)$, and a dose adds $k_t U$. A one-axis grid applies each strength at every node, and a mapping keys strengths by node column | `test_simulated_confounding_longitudinal.py`: a two-node discrete panel fitted by saturated sequential regressions gives a cell equal to the hand g-formula on the perturbed table. A law that moves node 1 alone gives another value |
| nested flips | every node reads one latent, so the flipped row sets are nested in strength order | the flipped rows of the weaker node sit inside those of the stronger node |
| later nodes | each cell reports, node by node, the weighted correlation of $U$ and $A'_t$. It includes the path through $A'_1, \dots, A'_{t-1}$, because the data generated $A_t$ under the original history | the association of each node equals a hand computation |
| held decision | node 1 moves, and the identity nodes repeat it | the refit data repeat the flipped node 1 at node 2 |
| declared mechanism | a declared node-1 factor becomes $(1 - s)\,g + s\,g(1 - a)$. A declared later node is refused | the refit carries the flipped factor |
| outcome | the point outcome law, with the bounded laws on a `q_bounds` fit | a cross-fitted bounded fit keeps its folds and its bounds |

#### Survival and competing-risk replay

X91 part C covers a survival or competing-risk fit whose treatment is one baseline decision held
over every node. The latent moves the treatment by the node law above. The outcome strength
$\gamma$ shifts each unit's per-node event log-odds by $\gamma U$, and the follow-up is replayed
node by node, censoring first and the event second, as the panel orders them.

Each replayed indicator is coupled to the observed one. With fitted probability $p$ and observed
value $b$, the coupling uniform is $pR$ when $b = 1$, $p + (1 - p)R$ when $b = 0$, and $R$ where
nothing was observed, with $R$ uniform. The replayed indicator is $\mathbf 1\{V < p'\}$. When
the observed indicator has true probability $q$, the replayed one has probability $q p'/p$ for
$p' \le p$ and $q + (1 - q)(p' - p)/(1 - p)$ for $p' > p$. That is $p'$ exactly when $p = q$, and
the observed value wherever $p' = p$.

The replay fits its own pooled logistic models once per surface, with the observation weights:
the event, censoring, and on a competing panel the cause given an event. Each design is the
weighted-standardized baseline block, the treatment, and node indicators. A node whose
observed rows show one class is held at that class rather than fitted, clipped to
$[10^{-6}, 1 - 10^{-6}]$ on a binary model. A node with no observed rows reads the pooled fit
with a zero node coefficient, or the nearest held node when no node was fitted.
`replay_models` records each fit. The surface reports `outcome_family="survival"` or
`"competing_risks"`, and its plot and summary name the outcome strength as a shift of the
per-node event log-odds.

| item | law | witness |
| --- | --- | --- |
| identity | at zero strength every observed indicator is kept, so the replayed panel is the observed panel and its refit is the original estimate | `test_simulated_confounding_survival.py`: array equality on survival, competing, uncensored and weighted panels, and the refit equal to the estimate |
| censoring | redrawn from the censoring model at the perturbed treatment $A'$, kept where the treatment did not change. With a correct censoring model, $C'_k \perp (U, A) \mid W, A'$ among the replay's units at risk, so censoring stays at random given the replayed past | an exact chain over observed and replayed states, written in the test, gives $P(C'_k = 1) = c(k, W, A')$ to $10^{-12}$, and the coded coupling matches its transition on stratified uniforms. On the shipped replay with the true models, the censoring residual of flipped units stays within 4 standard errors. Keeping the observed censoring of a flipped unit fails the chain and moves the residual past 8 |
| event | the event model is read at the observed treatment and shifted by $\gamma U$. A flipped unit keeps the outcome process it had, as on the point surface | the test's exact chain gives the shifted model to $10^{-12}$. On the shipped replay the event residual of flipped units stays within 4 standard errors, and reading the event model at $A'$ moves it past 8 |
| competing risks | the default shifts the all-cause event. A kept event keeps its cause, and a new event draws its cause from the fitted shares. `outcome_cause=` instead shifts one cause's hazard among those free of every other cause and leaves every other cause-specific hazard unchanged | the cause of a new event matches the shares in simulation. A named cause's residual among flipped units stays within 4 standard errors of its shifted hazard at the observed treatment, and reading it at $A'$ moves the residual past 8 |
| extended follow-up | a unit kept past its observed exit continues on the fitted models with plain uniforms | every replayed panel passes the panel's own sweep over random strengths, including negative $\gamma$ |
| calibration | the outcome row is the benchmark's coefficient in the replay's event model, in event log-odds per standard deviation, the scale of $\gamma$ | the coefficient equals an in-test penalized Newton fit of the same person-node table to $10^{-6}$ |

Each cell reports three weighted shares:

- `censoring_redrawn_share`: replayed person-nodes whose observed censoring was redrawn at a
  changed treatment;
- `extended_share`: replayed person-nodes past the unit's observed follow-up;
- `new_event_share`: replayed events at a node where the unit had no observed event.

Movement includes the replay models' error at those rows, and at every at-risk row in proportion
to $\gamma$. A correctly specified control shows that error is zero; nothing here bounds it when
the models are wrong. `coupling_seed` records the tagged stream of the uniforms, which every cell
shares.

Each refit passes the original draws' seeds when the root seed is the fit's own, so the refit at
zero strength reproduces the estimate. A fit that was itself refitted on `frozen_folds=` passes those
splits too, because its seeds do not draw them, and where every split is in sample no seed redraws anything. An explicit seed other than the fit's own redraws them,
and `refit_folds="redrawn"` then says that each cell's movement includes fold noise.

Calibration reads each named baseline covariate against each moved node and the outcome. It conditions on
the other baseline covariates, not on the earlier nodes. A benchmark names a baseline covariate.
A covariate measured before node 1 in the time-varying block is not a benchmark. `longitudinal_fit_refusal`, in
`src/cleverly/sensitivity/_simulated_confounding_longitudinal.py`, applies the ordered
longitudinal stops below. The point rule table hands a longitudinal result to it before any
point rule runs.

| stop | refuses | roadmap |
| --- | --- | --- |
| `estimator` | an `IPSI` fit, whose tilt reads the earlier perturbed nodes | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `eliminated` | a fit that eliminates competing causes | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `outcome_kind` | a repeated outcome, or a survival or competing-risk outcome whose treatment is not held from baseline | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `censoring` | a censoring node on an end-of-study outcome | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `separable` | a separable-effects fit, whose dismissible components the shared latent breaks | [X91](../roadmap.md#x91-survival-targets-across-the-estimators) |
| `known_censoring` | a declared censoring mechanism, which the redrawn censoring makes false | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `later_covariates` | a time-varying covariate after the first node | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `node_law` | a node with more than two levels, or a vector node | [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (j) |
| `cluster` | a clustered panel | [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (k) |
| `known_later_node` | a declared mechanism at a node after the first | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |

Every binary calibration uses the unpenalized fit, numeric covariates included, so one report
reads one fit. Complete or quasi-complete separation leaves no maximum-likelihood fit (Albert and
Anderson 1984). The surface tests for it with the linear programme of Konis (2007), extended to
$K$ classes.

The programme has one constraint per row and other class, so it is solved by
constraint generation: a subset of constraints at a time, adding the ones the subset's solution
violates, which ends at the whole programme's optimum and keeps memory to the subset. Each target
is tested and fitted once for every benchmarked covariate.

A separated fit reports a `nan` strength. A fit that stops at its iteration limit
also reports `nan`, with its own method text. `summary()` counts both kinds of row. A block
strength is unsigned and a numeric Gaussian strength is signed, and `summary()` says so.

Hartman and Huang (2024) place a latent inside the weight model. The estimated-weight law does not
do that, and regenerated weights would define a population that the fit never targeted. The
[hard-stop review](hard-stop-review.md) records both verdicts (row F11).

**Target populations.** The surface accepts one exact reported alias. Structured parameter metadata
identifies its arms, policy, and baseline stratum. The following contracts distinguish its populations.

| reported field | population contract |
| --- | --- |
| `stratum`, `strata_names` | The selected baseline values and their column names. A marginal parameter has no selected stratum |
| `population="baseline"` | Arm, regime, incremental, attributable, modified-policy, and MSM parameters use fixed baseline membership |
| `population="perturbed_treatment_group"` | ATT and ATC use observed-treatment membership after the cell's perturbation |
| `conditioning_arm` | The observed arm defining ATT or ATC. Other targets report `None` |
| `target_population_fraction` in each cell | The conditioning group's weighted share within the baseline population. Other targets report one |
| `association_population` | Correlation uses the selected baseline stratum, or all fitted rows for a marginal parameter. Both arms remain eligible |
| `calibration_population` | Numeric calibration uses the complete original fitted population |
| `refit_population` | Every non-anchor cell fits the complete perturbed dataset |

For baseline strata, the operation holds $S=f(W)$ fixed and changes only treatment and outcome.
The existing perturbation therefore acts on the conditional empirical law within each stratum.
One latent vector spans all rows and all strata. The operation never subsets rows before nuisance
fitting and never draws a new latent vector for each stratum. Two calls with the same seed and
different stratum aliases use the same perturbed datasets.

Ordinary TMLE supports conditional binary arm means, ATE, ratios, PAR, PAF, ATT, ATC, and regime
parameters. It also supports conditional incremental means and contrasts, MSM coefficients under
every built-in link, and modified-policy means and contrasts. Binary C-TMLE and DR-TMLE support
conditional arm means, ATE, and ratios. These paths retain fixed observation weights and estimator-owned repeat aggregation.

A DR-TMLE fit replays a requested stratum at every `guard`, through a complete refit.

ATT and ATC condition on the arm that the structured key names. Each cell recomputes that group's
membership from its perturbed treatment. Displacement combines changes in the fitted outcome
contrast and changes in population composition. It does not assess the effect among the original
treated or control rows held fixed. `target_population_fraction` makes the changing group share
visible. `CTMLE` and `DRTMLE` refuse ATT and ATC when they estimate, so this surface receives
ordinary-TMLE results only.

The DoWhy refit at `2116d5c` preserves effect modifiers and the target-unit selector. Its
propensity-weighting estimator recomputes ATT and ATC indicators from the perturbed data. This
supplies a finite-sample population convention, not a new sensitivity theorem. See the
[DoWhy source locators](../references.md#sensitivity-analysis). van der Laan (2010),
[Part I, Section 4](../references.md#point-treatment-and-stochastic-interventions), describes the
observed-treatment conditional target.

The post-fit assessment battery reads `target_population_fraction`. It reports `warning` when
`population` is `"perturbed_treatment_group"` and the smallest cell keeps less than half the anchor
cell's fraction. The anchor is the cell whose treatment strength and outcome strength are both
zero, so its fraction is the unperturbed share of the conditioning arm. The rule compares each
surface against its own anchor, so a small treated arm alone raises no warning.

The minimum covers every cell that recorded a fraction, and not the successful cells alone. A cell
whose conditioning arm empties fails its refit with `DataError`, and that cell holds the hardest
collapse on the surface. The surface records the fraction before it refits, so the failed cell
still carries the fraction.

A surface whose `population` is `"baseline"` never warns under this rule, because every cell
reports a fraction of one. The detail line carries the minimum fraction and the anchor fraction on
every surface. One test witnesses each part of the rule.

| claim | witness |
| --- | --- |
| the detail line carries both fractions | `test_post_fit_assessment_battery.py::test_descriptive_interpreters_complete_without_inventing_a_verdict` |
| the one-half threshold, from both sides | `test_simulated_confounding_populations.py::test_the_assessment_row_warns_when_the_conditioning_group_halves` |
| a failed collapsing cell still reports the collapse | `test_simulated_confounding_populations.py::test_empty_perturbed_conditioning_population_retains_a_failed_cell` |
| a `"baseline"` surface never warns | `test_post_fit_assessment_battery.py::test_a_baseline_surface_reports_no_population_collapse` |

Every file in that table sits under `tests/unit/`.

The diagnostic population differs from the ATT or ATC conditioning group. Treatment is constant
inside that group, so its correlation with the latent variable is undefined there. The surface
instead measures association across both arms within the selected baseline population. Numeric
calibration stays global; a conditional surface does not introduce a conditional calibration formula.

`tests/unit/test_simulated_confounding_populations.py` checks these contracts with complete refits
and nonzero population witnesses. Existing target instruments in the
[evidence manifest](evidence.md) establish the reused estimands. This wrapper adds no interval or
repeated-sampling claim and changes no estimator equations.

**The binary treatment axis.** The misclassification analysis below, its closed form, and the
treated-fraction table describe the binary tail flip only. The continuous law follows in its own
block.

The treatment law is non-differential misclassification. It flips a treated row and an untreated
row in the same latent tail. The association it induces between $U$ and the treatment therefore
depends on the treated fraction $\pi$. Write $q = \pi + (1-2\pi)k_A$ for the perturbed treated
fraction. When $A$ is drawn independently of $U$, the induced correlation is

$$
\operatorname{corr}(A', U) = \frac{(1-2\pi)\,\phi(\Phi^{-1}(1-k_A))}{\sqrt{q(1-q)}}.
$$

| treated fraction $\pi$ | $k_A = 0.1$ | $k_A = 0.3$ | $k_A = 0.5$ |
| --- | --- | --- | --- |
| 0.2 | +0.240 | +0.430 | +0.479 |
| 0.35 | +0.108 | +0.210 | +0.239 |
| 0.5 | +0.000 | +0.000 | +0.000 |
| 0.65 | -0.108 | -0.210 | -0.239 |
| 0.8 | -0.240 | -0.430 | -0.479 |

A 500,000-row simulation reproduces every entry to within 0.005. That bound is the Monte Carlo
error at that sample size. On a balanced design the treatment axis induces no association with
$U$. It moves the estimate through misclassification of the treatment alone. Above a treated
fraction of one half the sign reverses.

Sharma and Kiciman (2020) prescribe this construction, so the law does not change. The surface
instead reports what the law achieved on your data. Every cell carries the realised correlation
between the latent vector and its own treatment, in `induced_treatment_association`. Read that
value before you read a movement along the treatment axis as confounding. A cell near the anchor
value moved the estimate by misclassification of the treatment alone. The table above gives the
population value each cell approaches.

**The continuous treatment axis.** Under the continuous law, $U$ changes the dose by construction,
so $\operatorname{corr}(U, A')$ grows with $k_A$. A confounding path also needs $U$ to enter the
outcome. That happens only when the outcome strength is nonzero. A cell in the zero
outcome-strength column therefore carries no confounding path, whatever its association. Its
movement reports dose perturbation alone.

**The zero treatment-strength column.** A cell at $k_A=0$ leaves $U$ out of the treatment, so it
carries no confounding path either. Its movement reports the outcome perturbation alone. The
Gaussian law $Y'=Y-k_YU$ is a level shift, and the surface draws $U$ uncentred. An
`ate_policy[...]` contrast subtracts one policy mean from the other, so it removes most of that
level and the column stays small. An `ey_policy[...]` policy mean keeps it, so read the $k_A=0$
column of a policy-mean surface as an artifact of the outcome law.
`tests/unit/test_simulated_confounding.py::test_continuous_policy_mean_runs_a_real_ordinary_tmle_refit`
measures both columns on one fit.

**The reported association.** The surface measures the correlation on the analysis data. For binary
treatment, the value carries the treated fraction of your own fit. For continuous treatment, the
value reports what $A'=A+k_AU$ achieved on your dose distribution. The `(0, 0)` anchor cell
measures the original treatment, which gives the null level of the same data. A cell with constant
treatment reports no association, because its correlation is undefined. A failed cell keeps the
association of the treatment the surface built for it.

The `(0, 0)` cell returns the original estimate without a refit. A failed replacement or refit
remains visible as a `ReplicationFailure`. Successful cells report their displacement from the
original estimate, on the scale `movement_scale` names.

The surface supports these compositions with one or more cross-fitting draws.
Risk ratios, odds ratios, and PAF require a binomial outcome. The other rows support Gaussian and binomial outcomes.

| treatment | parameter | replayed estimator |
| --- | --- | --- |
| binary | backdoor-identified marginal ATE | ordinary TMLE, collaborative TMLE, complete-outcome DR-TMLE, or `AdaptiveIPTW` |
| binary | one explicitly named marginal `ey1`, `ey0`, or `ey[...]` counterfactual mean | ordinary TMLE, collaborative TMLE, complete-outcome DR-TMLE, or `AdaptiveIPTW` |
| binary | marginal `rr` risk ratio or `or` odds ratio | ordinary TMLE, collaborative TMLE, complete-outcome DR-TMLE, or `AdaptiveIPTW` |
| binary | marginal or baseline-stratum `par` population attributable risk or `paf` population attributable fraction | exact ordinary TMLE |
| binary | baseline-stratum arm mean, ATE, risk ratio, or odds ratio | ordinary TMLE, collaborative TMLE, complete-outcome DR-TMLE, or `AdaptiveIPTW` |
| binary | marginal or baseline-stratum ATT or ATC | exact ordinary TMLE |
| binary | marginal or baseline-stratum `ey_regime[...]` mean or `ate_regime[...]` contrast | exact ordinary TMLE or `AdaptiveIPTW`; any intervention whose density is declared known, frozen per row |
| binary, multi-arm, or continuous | marginal or baseline-stratum `msm[...]` coefficient | exact ordinary TMLE; any link registered in `cleverly.msm.LINKS`, with fixed projection measure |
| binary or multi-arm | marginal or baseline-stratum `ey_ipsi[...]` mean or `ate_ipsi[...]` contrast | exact ordinary TMLE; fixed odds multipliers with a refitted mechanism |
| continuous | one explicitly named marginal or baseline-stratum `ey_policy[...]` policy mean | exact ordinary TMLE |
| continuous | one explicitly named marginal or baseline-stratum `ate_policy[...]` contrast | exact ordinary TMLE |

Every row accepts fixed probability weights under its listed estimators.

A binary row admits an estimator whose class declares `simulated_confounding_replay = True`. `TMLE`, `CTMLE`, `DRTMLE` and `AdaptiveIPTW` declare it. `tests/unit/test_simulated_confounding_gate.py` collects every declaring class and checks a zero-strength refit and one nonzero cell for each.

An `AdaptiveIPTW` cell refits the stored estimator on the perturbed data (X82 part I). On a fit
with a declared mechanism, a cell that flips the treatment declares the mechanism of the flipped
treatment, $(1-k_A)\,g(a\mid W)+k_A\,g(1-a\mid W)$. The flip reads only the latent, so that
is the exact mechanism of the cell, and the refit keeps its interval. A regime surface of an
`AdaptiveIPTW` fit freezes each declared density per row, as the ordinary TMLE surface does, and
each cell is the `AdaptiveIPTW` regime fit on that cell's data: the deterministic key for a
density of 0 or 1, the stochastic key otherwise. `AdaptiveIPTW` fits no MSM, so an MSM request
is redirected to `TMLE` (`api_redirection`). `tests/unit/test_adaptive_iptw_refute.py` holds the
zero-strength reproduction, a nonzero cell, and the check that a known-mechanism cell equals a
direct fit with the flipped mechanism, on the arm and the regime axes. For a regime it also holds
the check that a nonzero cell equals a direct fit with the frozen densities, and mutation
controls for a reused mechanism, a stale outcome and an unflipped declaration.

**Fixed policies and projections.** A regime surface holds its declared density $q(a\mid W)$
fixed. It refits the observed treatment mechanism and outcome regression after each perturbation.
It then targets the same functional, $E_W\sum_a q(a\mid W)Q(a,W)$, on that cell's empirical law.
Static assignments and baseline rules are degenerate densities under this definition.

An MSM surface holds its grid design, link, and projection measure fixed.
The estimator recomputes the projection from the perturbed data. A coefficient uses additive
movement on its original scale. Projection weights define the working approximation; observation
weights define the empirical population. The surface preserves both without combining their roles.

The operation checks typed identification, parameter keys, replay configuration, and every fitted
repeat before it draws the latent vector. It evaluates the original policy or projection callbacks
through `RegimeSet.evaluate` or `MSMSet.evaluate`. Each evaluator checks the declaration of each
`Stochastic` density, or of the `MSM` design and weight, before it runs a callback. The operation
compares the callback output with the stored arrays. A refused declaration or a disagreement raises
`CapabilityError`.

The replay freezes baseline policy and grid arrays after validation.
Continuous observed-dose evaluations use the declared deterministic callbacks on each new dose vector.
This also prevents an assessment from changing the original estimator's configuration.

| input | what stays fixed |
| --- | --- |
| `Static` | the assigned treatment label |
| `Rule` | the assignment at each original baseline row |
| `Stochastic` | the complete probability vector at each original baseline row |
| finite-arm `MSM` | terms, link, arm-specific design, and known projection weights |
| continuous-dose `MSM` | terms, link, integration grid, grid design, and raw grid weights |
| `Incremental` | odds multiplier, intervention name, and reference label |
| baseline strata and observation weights | original row membership and normalized weight |

The regime functional and influence curve follow the existing
[known-regime contract](point-treatment-tmle.md#known-regimes), which cites Díaz and van der Laan (2013).
Van der Laan and Gruber (2010), Section 6, supplies the working projection.
The pinned DoWhy refuter preserves the target specification when it refits perturbed data.
Pinned `lmtp` and `tmle3` supply policy and projection implementation provenance.
The [source locators](../references.md#sensitivity-analysis) distinguish these roles.
None of these sources supplies a sensitivity-adjusted interval for this composition.

`tests/unit/test_simulated_confounding_policies.py` compares nonzero cells with independent complete
refits. It also checks static-arm identities, fixed densities, projection weights, callback drift,
metadata mutations, assessment routing, and persistence. The registered deterministic-regime,
stochastic-regime, and MSM studies validate the unchanged estimator paths.

**Incremental interventions.** Each cell preserves the declared multiplier $\delta$ and refits the treatment mechanism $g$.
The estimator rebuilds $q_\delta=\delta g/(\delta g+1-g)$ and retains its mechanism targeting contribution.
The surface therefore compares the same multiplier rule under different fitted laws.
It does not preserve the original intervention probabilities.

The summary states this reading on its `incremental reading` line.
On a multi-arm fit, $q_\delta(a \mid W) = \delta_a g(a \mid W) / \sum_b \delta_b g(b \mid W)$, and the cells swap the declared `arm_pair`.
Kennedy (2019), equation (1) and Corollaries 1–2, supplies the parameter and influence curve.
The [source audit](../references.md#sensitivity-analysis) separates that result from the qualitative perturbation.

A multiplier-one mean equals the natural-course mean and is refused before a random draw.
A contrast against that reference remains available. Means and contrasts report additive movement.
The operation validates every stored repeat against its own initial, untruncated propensity predictions.
It checks intervention names, multipliers, densities, clever weights, derivatives, and the reference.

**Learned rules.** A refit of a learned-rule fit relearns the rule inside each training fold.
A perturbed refit would then estimate the value of other rules.

The replay keeps the outer folds of the fit.
It also keeps the realized rule $d_v(W_i)$ of each row, which `result.nuisance.regimes` stores.
The perturbation changes no covariate, so each frozen rule value stays defined.
Each cell evaluates $\sum_v V^{-1} n_v^{-1} \sum_{i \in v} \bar Q(d_v(W_i), W_i)$ on the perturbed table.
The weights are the $1/V$ fold weights of the learned-rule record.
The [learned-rule contract](point-treatment-tmle.md#learned-rules) defines this target.

The summary states the reading on its `learned-rule reading` line, and `surface.rule_replay`
reads `"frozen"`.
A cell reads confounding of the value of these fixed rules, not of the learned-rule procedure.
`FrozenLearnedRule`, in `src/cleverly/interventions/learned.py`, carries the frozen values.
Each cell refits with the seeds of the fit's repeats, so an unseeded fit with a seeded learner
replays its own learner draws.

At a level $z$ of the intermediate the replay freezes the rules learned at that level, and every
cell holds the intermediate at $z$, so a cell reads the value of those rules at $Z = z$. The
intermediate axis of `ConfounderStrengthGrid` runs there, and a treatment strength keeps the
[F15](../roadmap.md#f15-controlled-direct-effect-simulated-confounding-replay) refusal. Beside known
regimes or a natural course, each cell also freezes the comparators at the densities the fit
stored; a stored draw that disagrees with the declared comparators refuses with
`invalid_declaration`. The targeting step fluctuates the rule and comparator columns jointly, so a
comparator cell is that joint refit, not a fit of the comparator alone. The natural-course value
beside the rule is $E[Y]$, which no common cause moves, so it refuses with `invalid_declaration`;
its contrast with the rule runs.

| check | witness in `tests/unit/test_simulated_confounding_learned_rule.py` |
| --- | --- |
| zero strength | the cell equals the reported estimate exactly |
| nonzero cells | each cell equals a manual frozen-rule refit of its perturbed table, at each level and for every alias beside comparators |
| frozen rules | a perturbed refit keeps every row's rule and the folds, and a relearning refit changes some rules; at a level it keeps that level's rules |
| fold weights | on folds of 81 and 80 rows, the cell equals the mean of the fold values and not the row-weighted mean, at a level and beside comparators |
| contrasts | each contrast cell is the rule cell minus the comparator cell |
| repeat seeds | `test_an_unseeded_frozen_level_fit_replays_with_its_own_seeds`: an unseeded fit with a random forest replays its estimate exactly, and the same refit without the repeat seeds moves it |

**The value of the optimal rule.** The value of the optimal rule moves with the rule, so its replay
relearns the rule in every cell. Each cell refits the stored estimator, which carries the declared
`LearnedRule`, on the fit's outer folds and with the seeds of its repeats, one relearning refit per
stored split, so `repeats` above 1 runs. A declared known mechanism is rebuilt for the flipped treatment,
as on any other fit. Each cell then estimates the optimal value of its perturbed law, and the
summary's `optimal-rule reading` line says that the rule moves with the confounding, and
`surface.rule_replay` reads `"relearned"`. An unseeded
fit replays with the seeds its repeats drew, and on a seeded fit an explicit `random_state` other
than the fit's own redraws them.

With baseline strata the rule is relearned once per fold and
shared by the strata, and each stratum cell reads its own rows. Beside known regimes or a natural
course the comparators are frozen at their stored densities, as in the frozen replay, and the
rule is relearned beside them. At a level of the intermediate the rules of that level are
relearned and every cell holds the intermediate there.

| check | witness in `tests/unit/test_optimal_rule_sensitivity.py` |
| --- | --- |
| zero strength | the cell equals the reported estimate, and a manual relearning refit on the fit's folds and seed reproduces it exactly. On an unseeded fit with a random forest, the refit a cell runs, rerun on the unperturbed table, reproduces the estimate exactly, and the same refit without the repeat seeds moves it by more than 0.0001 |
| relearned rules | a perturbed refit's fold rules differ from the fit's on more than 2% of the entries |
| nonzero cells | each cell equals a manual relearning refit of its perturbed table with the rebuilt mechanism, at `repeats=1` and `repeats=2`. The same refit with the original mechanism moves a flipped cell by more than 0.0005 |
| mutation controls | a replay that relearns the rule, or that redraws the folds, fails the nonzero cell check |
| strata | `TestTheRelearningReplayWithStrata`: every stratum cell is the relearning refit, the marginal cell is the share mixture of the stratum cells, and a replay that freezes the rules or redraws the folds fails |
| comparators | `TestTheRelearningReplayBesideComparators`: the comparators stay at their stored densities, a changed comparator callback refuses before any draw, and each contrast is the rule cell minus the comparator cell |
| a level | `TestTheRelearningReplayAtALevel`: every cell is the relearning refit at the level, and a flipped cell relearns that level's rules |

**Nonlinear and continuous MSMs.** The surface preserves built-in identity, log, and logit links.
It invokes the existing complete projection and targeting solver in each cell.
Movement remains a coefficient difference, including coefficients on log or logit scales.
It never substitutes a ratio-scale coefficient view.

For continuous treatment, the estimand is the integral over the declared dose range in every cell.
Each cell builds its own quadrature from its own doses $A'=A+k_AU$, as a fresh fit does, because
the density's bin edges, which the rule breaks at, move with the doses. The known design and
weight are evaluated at the cell's nodes on the original baseline rows, and a cell on other rows
is refused. The observed-dose design, raw weights, and support mask are recomputed at $A'$.
Freezing these observed arrays would evaluate the score at the original treatment.

Deterministic callbacks must accept the new dose vector. Callback and outcome-support failures remain recorded in their cells.
Custom MSM links require their own replay audit and remain refused.

A continuous MSM has no implemented dose-grid support diagnostic.
[X65](../roadmap.md#x65-sensitivity-analyses-beyond-the-shipped-scope) part (j) holds it.
Its combined assessment records that row as unavailable and continues to the requested surface.
Outcome diagnostics remain available; integration-grid positions never become treatment-arm calibration rows.
`tests/unit/test_continuous_msm_assessment.py` checks these reporting boundaries.

| witness | what it checks |
| --- | --- |
| `tests/unit/test_simulated_confounding_incremental.py` | nonzero complete refits, mechanism rebuilding, natural-course refusals, repeated provenance, and persisted assessment |
| `tests/unit/test_simulated_confounding_msm.py` | built-in links, fixed quadrature, observed-dose rebuilding, support masks, and corrupted cached arrays |
| `tests/unit/test_simulated_confounding_off_axis.py` | on a saturated finite law, a multi-arm incremental cell, a stratum incremental cell and a multi-arm MSM coefficient each equal the hand g-formula on the refitted table. A frozen-mechanism control misses the incremental cell. A stratum continuous-MSM cell equals a manual refit |
| existing incremental and MSM estimator tests | unchanged targeting, influence curves, and projections |

These are deterministic diagnostic checks, not new repeated-sampling or interval claims.
The registered incremental and point-MSM artifacts remain unchanged.
Stratified incremental, linked-MSM and continuous-MSM fits replay too, as do stratified
DR-TMLE fits at every `guard`. Every replay is a complete refit, which targets the stratum blocks
as the fit did. `tests/unit/test_simulated_confounding_strata.py` checks that the zero-strength
cell of a stratum alias equals the fit's own stratum estimate, and that every other cell equals
the manual refit of its replaced data.
The point-MSM study covers identity-link finite-arm estimation; it supplies no nonlinear or continuous-MSM interval validation.

For `repeats > 1`, each non-anchor cell calls the replay estimator once. The estimator owns all
repeat draws and reports their coordinatewise median. Additive displacement compares the refitted
median estimate with the original median estimate. Ratio displacement compares their median log
estimates. The result records `n_repeats` and `repeat_aggregation="coordinatewise_median"`.

The root seed gives every non-anchor cell the same repeat seed sequence. The perturbation cannot
move a fold. The draw reads the row count, the cluster labels and the seed, and it balances
neither the treatment nor the outcome, so the realized partition is the same under the same seed.

The root seed reproduces the folds of the original fit only when it equals that fit's seed. The
helper `resolve_assessment_seed` returns an explicit `random_state` first, the fit's own seed
second, and a fresh seed for an unseeded fit. A refit through `TMLE.refit` reuses the estimator's own seed
sequence only for a seed equal to its `random_state`. Under any other seed each non-anchor cell
rebuilds its folds, and the anchor keeps the original ones. Movement near the anchor can therefore
carry a fold artifact.

The binary mean path keeps the named counterfactual arm fixed. Each cell replaces only the
observed treatment and outcome before the complete refit. A sole reported mean needs only the
grid. A fit that reports several means also needs one explicit alias.

The binary ratio path keeps the numerator and denominator arms fixed. It validates their direction
and the stored log estimate before the latent draw. A ratio-only result needs only the grid.

**Population attributable parameters.** Let $\mu$ be the natural-course outcome mean and $\mu_a$
the counterfactual mean at the declared reference arm. Both means describe the selected baseline
population and use its fixed weights when declared.

| parameter | cell estimate | displacement scale |
| --- | --- | --- |
| `par` | $\widehat\mu_{\mathrm{cell}}-\widehat\mu_{a,\mathrm{cell}}$ | estimate difference |
| `paf` | $1-\widehat\mu_{a,\mathrm{cell}}/\widehat\mu_{\mathrm{cell}}$ | estimate difference |

Each non-anchor cell recomputes both means from its complete refit. Its natural-course mean uses
the perturbed outcome, rather than the original outcome. The reference arm and baseline membership
remain fixed. A sole PAR or PAF alias needs only the grid. A stratified result needs an explicit alias.

Hubbard and van der Laan (2008), Sections 1 and 3, define population-intervention contrasts and
their observed-outcome contribution. PAR reverses their intervention-minus-observed difference.
PAF takes the complement of their intervention-to-observed ratio. The pinned `tmle3`
`tmle3_Spec_PAR.R` composes the same two means, and `delta_functions.R` supplies both contrasts.
The [source locators](../references.md#point-treatment-and-stochastic-interventions) distinguish
that parameter construction from the descriptive stress surface.

PAF uses `movement_scale="estimate_difference"`, even though its definition contains a ratio.
A negative PAF remains valid and is not clipped or logged. A cell with zero observed outcome risk
cannot define PAF; the surface retains its failure. These conventions do not add sensitivity-adjusted inference.

The identified effect's method catalog refuses PAR and PAF under C-TMLE and DR-TMLE before fitting.
This includes outcome-adaptive C-TMLE. Their joint observed-law and intervention construction
needs separate estimator evidence. Low-level mean-group arithmetic does not remove that gate.
The surface preserves the same refusal and replays exact ordinary TMLE only for these targets.

The tests in `tests/unit/test_simulated_confounding_attributable.py` check the composition directly.

| instrument | test |
| --- | --- |
| weighted marginal and conditional cells equal a complete refit | `test_attributable_cells_equal_complete_weighted_refits` |
| observed and reference components remain distinct from frozen-mean, sign, denominator, and arm errors | `test_observed_and_reference_components_move_with_the_cell` |
| negative fractions retain identity movement, repeated fitting, and persistence | `test_negative_fraction_uses_identity_movement_and_repeat_aggregation` |
| zero observed risk retains a failed cell | `test_zero_observed_risk_retains_a_failed_fraction_cell` |
| the pandas and polars backends report equal cells, and a sole PAR or PAF alias reaches the surface with no named estimand | `test_attributable_backend_parity_and_sole_alias_facade` |
| C-TMLE and DR-TMLE refuse a PAR or PAF fit, and the surface withholds and refuses a forged result of either kind | `test_unevidenced_attributable_fit_refuses_upstream`, `test_unreplayable_attributable_estimators_are_withheld` |
| the surface refuses the natural-course mean, and no suggested alias offers it | `test_natural_course_refuses_and_is_absent_from_suggestions` |
| every registered point target runs or refused for a stated reason | `test_registered_point_targets_have_an_explicit_surface_disposition` |
| inconsistent result, identity, or registry metadata fails before randomness | `test_attributable_metadata_refuses_before_randomness`, `test_attributable_identity_and_registry_metadata_refuse_before_draws` |
| PAF refuses a Gaussian outcome before the first draw | `test_fraction_family_refuses_before_draws` |

The continuous path keeps the fitted modified treatment policies fixed. Each cell replaces only
the observed dose and outcome before the complete refit.

**Fixed observation weights.** Ordinary-TMLE surfaces accept declared fixed probability weights
for every row in the support table. Binary complete-outcome collaborative-TMLE and DR-TMLE
surfaces also accept them. The weights define $dP_w=w\,dP/E_P[w]$. The operation keeps each
normalized weight on its original row during both replacements and every complete refit.

The latent value stays independent and standard normal. Each weight depends only on its own
observed row, so the joint law factorizes:

$$
d(P_w\times\Phi)(o,u)=\frac{w(o)}{E_P[w]}\,dP(o)\,d\Phi(u).
$$

Benkeser et al. (2017), Theorem 1, supplies the complete-outcome DR-TMLE corrected curve and its
remainder conditions.
`tests/unit/test_remainder_drtmle.py::TestAWeightedFitTransportsToTheTiltedLaw`
transports its conditional expectations, mechanism, marginal means, and scores to $P_w$. It keeps
a wrong-transport control with a nonzero remainder.
`tests/unit/test_simulated_confounding.py::test_fixed_weight_drtmle_witnesses_the_weight_on_the_reduced_regressions`
adds the applied witness. It removes the weight from the reduced regressions alone, and it
requires the cell estimate to move.

Van der Laan and Gruber (2010), Sections 2, 5.1, and 6, define C-TMLE for a generic law and its
empirical distribution. Replacing that law by $P_w$ makes $P_{n,w}$ the empirical measure.
Selector strategies use the same normalized row mass in nuisance fits, targeting, outcome loss,
the influence-curve penalty, cross-validated risk, and the plug-in. The outcome-adaptive strategy
uses it in the outcome fits, the mechanism fits, targeting, and plug-in.

The fixed-weight C-TMLE tests cover greedy selection, both data-adaptive ordered preorders, an
explicit ordering, discrete selection, and outcome-adaptive fitting. They reconstruct a selected
path's weighted squared loss, weighted log-likelihood loss, influence-curve penalty, and nested
cross-validated risk term by term. They do not read the value that a production scoring method
returns. The nested reconstruction does call the production path search inside each training fold.
That search runs the production propensity fits, the targeting step, the loss, and the penalty. The
reconstruction discards the risk each candidate carries, and scores that candidate again on the
held-out rows.

The same test runs the production fold splitter on the surface's root seed. It compares the result
against the fold assignment the refit stored. Component mutations strip the weights from the loss,
the influence curve, the targeting step, the fold nuisance fit, the intercept mechanism, or the
candidate mechanism. Each mutation moves the stored nested-risk array.

Three tests ask whether a search decision reads the observation weights. The candidate risk is the
loss plus the penalty. A greedy search on a binomial fit and a logistic preorder on a Gaussian fit
each lose the weights from the loss. Each one moves the risk it is scored on. The
partial-correlation preorder never reaches the loss, so a third test removes the weights from that
ranking and asserts the order it produces. An explicit ordering carries no witness, because the
reader declares that order.

A fourth test pins the selected adjustment set, and not only the order the search visited. A moved
order that leaves the selection alone leaves the fitted mechanism identical. The fixture carries
two candidates that serve opposite weight blocks, in a mass ratio of nine to one. The weighted
search selects one candidate and the unweighted search selects the other, while the visited order
stays equal.

End-to-end mutations drop every selector weight or drop the shared outcome-adaptive
mechanism weights. Each mutation moves a manual refit that runs on the surface's seeds at
strengths 0.2 and 0.3. Neither control reads a surface cell, because its grid holds the anchor
alone and the anchor runs no refit. Each control requires a move above one part in a thousand of
the unmutated refit's estimate.

The per-arm outcome-adaptive design has its own weight controls in
`tests/unit/test_outcome_adaptive_per_arm.py`. Integer weights must equal duplicated rows, and a
cross-fitted longhand with fixed weights must agree to `1e-8`. Dropping the weights from the
per-arm mechanism, in sample or in each fold, fails these checks.

The tests rebuild the vector-target penalty and the ratio penalty once each. The `ey1`, `ey0`, and
`or` estimands reuse the same arm-curve and delta-method arithmetic, and they carry no separate
dropped-weight mutation.

The pinned R `drtmle` 1.1.2 implementation accepts no observation-weight argument. It supplies no
weighted numerical comparator. This surface therefore claims no weighted R parity and broadens no
interval claim.

The canonical R `ctmle` 0.1.2 source at commit `18de559` also accepts no observation-weight
argument. The `ctmleDiscrete` entry point, which the pinned selector-parity study calls, takes
none, and neither do its `stage2` and `cv` helpers. The `ctmleGeneral`, `stage2_general`, and
`cv_general` paths use unweighted operations. The archived `ctmle3` source supplies
outcome-adaptive control flow but no weighted comparison. The fixed-weight C-TMLE surface
therefore claims parity with neither implementation.

Conditional on the observed rows and fixed weights, the simulation draws each latent value
independently from a standard normal law without using either. After that draw, the realized
weighted empirical distribution is discrete. Its latent marginal need not have weighted mean zero
or variance one, and chance association with the original treatment need not vanish. The anchor's
reported association records that finite-sample imbalance. Each cell reports the same parameter
functional on its perturbed weighted empirical law. This statement does not claim that the
operation reproduces the sampling or selection mechanism.

Hartman and Huang (2024) treat sensitivity to a confounder that the weighting model omits. They
report a bound, a robustness value, and a benchmark. This surface reports none of those, so their
method does not govern it.

The induced treatment association uses weighted means, variances, and covariance. Numeric
calibration also uses weighted scaling, model fitting, prediction-change fractions, and moments.
Constant weights use the exact unweighted calculation path. A common weight scale leaves the cell
estimates, the displacements, the induced associations, and the calibration strengths numerically
unchanged. The agreement is numerical rather than bitwise, because `check_weights` normalizes each
weight vector to mean one.
`tests/unit/test_simulated_confounding.py::test_fixed_weight_surface_is_invariant_to_a_common_weight_scale`
pins ordinary TMLE to 1e-12.
`tests/unit/test_simulated_confounding.py::test_fixed_weight_drtmle_surface_is_invariant_to_a_common_weight_scale`
applies the same tolerance to the DR-TMLE cells. The supplied scale is itself a descriptive
measurement, so
`weight_report.scale` does change with it.
`tests/unit/test_simulated_confounding.py::test_fixed_weight_ctmle_surface_is_invariant_to_a_common_weight_scale`
applies the same tolerance to selector-based and outcome-adaptive C-TMLE cells.

**Refusals.** `_FIT_WIDE_RULES`, in
`src/cleverly/sensitivity/_simulated_confounding_request.py`, is one ordered table. It names every
boundary that neither the requested estimand nor the strength grid can move. `_fit_wide_refusal`
walks that table and returns the first reason that applies.

The stops that the science decides apply in this order: longitudinal fits (`longitudinal`), the
projection of a conditional contrast (`projection`), risk-ratio tilt fits (`risk_ratio_tilt`), then
the learned-rule stop (`learned_rule_splits`). The
longitudinal stop waits on a declared law, and it applies the ordered stops of the longitudinal
latent; a longitudinal result that passes them meets no point rule. The tilt stop waits on a typed
study request ([X85](../roadmap.md#x85-typed-study-requests-for-the-risk-ratio-tilt)). Each of these
stops has a row in the refusal table below. The missing-outcome, missing-treatment, and
intermediate stops read the grid, so they run in `_validate_request` and not in this table.

The provenance and shape stops read the object you hold rather than the state of the science.
The `riesz_tmle` stop runs first, so a regimen Riesz fit names its missing adapter rather than the
longitudinal stop. The `result_type` stop runs third, before the projection stop, because every later rule reads a
field that only a `TMLEResult` declares. `missing_estimator` and `repeat_provenance` follow the
risk-ratio tilt stop, and the rest follow the learned-rule stop, in the order of the table.

| rule | refuses |
| --- | --- |
| `riesz_tmle` | a `riesz_tmle` fit, point or regimen, whose replay adapter is not built ([R2](../roadmap.md#r2-evidence-gated-riesz-catalog-expansion)) |
| `result_type` | an artifact that is not exactly a point-treatment `TMLEResult` |
| `missing_estimator` | a result that stores no replay estimator |
| `repeat_provenance` | a stored draw count, a `config.crossfit.repeats`, and a replay estimator `repeats` that disagree |
| `binary_estimator` | a binary fit made by an estimator whose class does not declare `simulated_confounding_replay = True` (`TMLE`, `CTMLE`, `DRTMLE` and `AdaptiveIPTW` declare it) |
| `continuous_estimator` | a continuous fit made by anything but exact ordinary `TMLE` |
| `outcome_family` | an outcome family other than `gaussian` or `binomial` |
| `weight_kind` | a weight kind other than `probability` |
| `weight_provenance` | a `weights_name` and a `WeightSpec` name that disagree |
| `undeclared_weights` | nonconstant observation weights with no declared weight column |
| `identification` | a fit that records no identification metadata |
| `functional` | an identified functional other than a backdoor mean contrast |
| `provider` | backdoor provenance from anything but a registered explicit adjustment set |

`_validate_request` applies the first reason before calibration, a random draw, or a refit. The
assessment capability walks the same table, so `available`, `status`, `reason`, and direct
execution name the same stop for every rule. A fit that reaches the `provider` stop reports
`reason="simulated_confounding needs registered explicit-adjustment backdoor provenance"` on its
capability row.

The rows below record the fit-wide stops that the science decides and the grid stops, plus the estimands and compositions the
surface refuses. The `code` column holds the reason code of the raise site. The codes are those of
[how to read a refusal](scope-and-refusals.md#how-to-read-a-refusal). A row that cites an `F` item
of the roadmap also has a part that waits on published theory, as the
[roadmap's eligibility rules](../roadmap.md#eligibility) define the term.

| refused | code | why |
| --- | --- | --- |
| a longitudinal result outside the time-fixed latent | `implementation_gap` | no time-indexed latent law covers censoring on an end-of-study outcome, a survival outcome whose treatment is not held, eliminated causes, a repeated outcome, a time-varying covariate after the first treatment node, a declared later-node mechanism, an `IPSI` tilt, or a time-varying latent. See [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay). A node with more than two levels, a vector node, and a clustered panel wait on [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) parts (j) and (k) |
| a risk-ratio tilt fit | `implementation_gap` | no typed study request reports a tilt, so no tilt fit carries the backdoor identification that the surface reads. See [X85](../roadmap.md#x85-typed-study-requests-for-the-risk-ratio-tilt) |
| the projection of a conditional contrast | `implementation_gap` | the surface is defined for a mean or a contrast of means, and a working-model coefficient of a conditional contrast has no derivation of it. Run it on `ATE()` or `RiskRatio()` on the same study |
| the natural-course value beside a learned or optimal rule | `invalid_declaration` | it is $E[Y]$, with no counterfactual treatment dependence for a simulated common cause to move. The contrast of the rule with the natural course runs |
| stored comparator densities that disagree with the declared comparators on a stored draw | `invalid_declaration` | the replay freezes the comparators at the stored densities, and a changed declaration would mix two comparators in one surface |
| a learned-rule fit of several splits (`repeats` above 1) | `different_estimand` | each row has one rule per split, and the reported target is the mean of the split targets, so a replay of one rule per row answers for one split. Refit with `repeats=1` |
| a cell that moves the treatment of a fit with a missing outcome, and no `observation_reads=` | `implementation_gap` | the observation mechanism may read the treatment, and then the flip breaks missing at random. Outcome-axis cells run. See [F12](../roadmap.md#f12-missing-outcome-simulated-confounding-replay) |
| a cell that moves a declared missing treatment, and no `observation_reads=` | `implementation_gap` | as the missing-outcome row. See [F12](../roadmap.md#f12-missing-outcome-simulated-confounding-replay) |
| a cell that moves the treatment of a controlled direct effect | `implementation_gap` | a flip of the treatment makes the latent confound the intermediate and the outcome by an unnamed path. The intermediate and outcome axes run. See [F15](../roadmap.md#f15-controlled-direct-effect-simulated-confounding-replay) |
| a cell that moves a dose with declared atoms (`dose_atoms=`), at a point treatment or a longitudinal node | `implementation_gap` | the scaled latent spreads each atom's recorded mass over a continuum, so the refit reads no mass at the declared atoms and cannot replay the declared design. Outcome-axis cells run, and refit a tuned cap or a fitted policy on each cell. See [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (m) |
| identification other than a backdoor mean contrast with explicit adjustment | `invalid_declaration` | the surface reads registered explicit-adjustment provenance |
| ATT or ATC under C-TMLE or DR-TMLE | `implementation_gap` | `CTMLE` and `DRTMLE` refuse these functionals when they estimate, so no such fitted result exists |
| a binary fit under an estimator class that does not declare `simulated_confounding_replay = True` | `implementation_gap` | the surface refits the stored estimator, and the declaration states that its `refit` refits every nuisance. The class itself must declare it, so a subclass does not inherit it. See [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part F, further replays (e) |
| a regime, incremental target, or MSM under C-TMLE or DR-TMLE | `implementation_gap` | the method catalog lacks the corresponding collaborative score or reduced-dimension correction. See [X50](../roadmap.md#x50-further-dr-tmle-compositions) and [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) for regimes and MSMs, and [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions) for incremental targets |
| continuous-treatment C-TMLE and DR-TMLE | `implementation_gap` | both estimators refuse a modified-policy functional. See [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions) |
| PAR or PAF under C-TMLE or DR-TMLE | `implementation_gap` | the method catalog lacks a score or correction for these observed-law contrasts. See [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (h), which depends on [X50](../roadmap.md#x50-further-dr-tmle-compositions), [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets) and [X62](../roadmap.md#x62-other-dr-tmle-and-c-tmle-compositions) |
| `NaturalCourseMean`, reported as `ey_obs` | `invalid_declaration` | $E[Y]$ has no counterfactual treatment term. Outcome perturbation alone cannot make it a confounding diagnostic |
| the policy mean of a zero-delta shift | `invalid_declaration` | $d_0(a, w) = a$ on both branches, so the policy is the natural course. Its mean is $E[Y]$, and no counterfactual treatment dependence remains for a common cause to move. The `ate_policy[...]` contrast that uses this policy as its reference is still accepted |
| an incremental mean at multiplier one | `invalid_declaration` | its mean is $E[Y]$. Contrasts with this reference remain available |
| a row-level or mixed latent that moves a treatment constant within every cluster | `invalid_declaration` | the latent varies within a cluster, so it would move single rows of a cluster-level assignment. `latent_level="cluster"` and an outcome-only grid run |
| a generated indicator of a categorical covariate as a benchmark | `invalid_declaration` | one indicator does not define a covariate's strength. The message names the logical covariate, which calibrates as a block |

Some rows above record an upstream limit rather than a surface limit. The identified effect's
method catalog refuses unsupported variant targets at `estimate()`, before it builds an estimator.
`DRTMLE` itself refuses a baseline stratum at a non-empty `guard` before any learner. No fitted
result reaches the surface guard in these cases, and `_replay_refusal` keeps that guard as defence
in depth.

A `DRTMLE` fit at `guard=()` is the exception. It fits strata, so a request for one of its
stratum-specific aliases reaches `_replay_refusal`. The stratum guard is the only refusal of that
request. The surface covers marginal DR-TMLE targets only, and the message tells the caller to fit
the ordinary TMLE, which `guard=()` is.

| composition | layer that refuses | when | message |
| --- | --- | --- | --- |
| ATT or ATC under C-TMLE or DR-TMLE | the identified effect's method catalog | `estimate()` | `method 'collaborative_tmle' cannot estimate ATT: no collaborative score is evidenced for this functional`. `DRTMLE` names its reduced-dimension correction instead |
| a modified-treatment policy under C-TMLE or DR-TMLE | the identified effect's method catalog | `estimate()` | `method 'drtmle' cannot estimate ModifiedTreatmentPolicy: no reduced-dimension correction is evidenced for this functional` |
| PAR or PAF under C-TMLE or DR-TMLE | the identified effect's method catalog | `estimate()` | `method 'collaborative_tmle' cannot estimate PopulationAttributableRisk: no collaborative score is evidenced for this functional`. DR-TMLE names its reduced-dimension correction; PAF names its own type |
| regime or MSM under C-TMLE | the identified effect's method catalog | `estimate()` | `method 'collaborative_tmle' cannot estimate RegimeMean: no collaborative score is evidenced for this functional`. Other targets name their own type |
| regime or MSM under DR-TMLE | the identified effect's method catalog | `estimate()` | `method 'drtmle' cannot estimate RegimeMean: no reduced-dimension correction is evidenced for this functional`. Other targets name their own type |

The surface also refuses a constant benchmark covariate. That check reads the requested covariate
rather than the fitted result, so it sits outside the fit-wide table. The latent-level, observation,
intermediate, and bounded-law checks read the request too.

`simulated_confounding_refusal` returns the refusal of one request before any draw. It reads the
fit-wide table and then the parameter and calibration checks that the call runs. The capability
row reads it for each request, with the request's `benchmark_covariates` held fixed.

| request | row |
| --- | --- |
| a refused parameter, such as `ey_obs` or a zero-delta policy mean | `unavailable`, with the call's sentence |
| a categorical indicator or a constant benchmark covariate | `unavailable`, with the call's sentence |
| no `estimand` on a natural-course fit | `unavailable`, because no reported parameter runs |
| a malformed argument | unchanged. The call raises `ValueError` or `TypeError` |

A malformed argument is a duplicate, non-string, or unknown covariate name, an unknown estimand, or
a grid strength out of range. A request on a continuous fit that names no policy parameter is
malformed too. The call reports a malformed name before any parameter or calibration refusal.
`TestTheSimulatedConfoundingRowResolvesEachRequest` in
`tests/unit/test_capability_row_predicates.py` checks four study fits.

`test_a_fit_that_breaks_two_rules_hears_the_first` in `tests/unit/test_simulated_confounding.py`
checks the orders of the fit-wide table that matter. In the same file,
`test_real_mar_fit_refuses_a_moved_treatment_before_calibration_draw_or_refit` fits an ordinary
MAR estimator, finds no fit-wide stop, and checks that a moved treatment without
`observation_reads=` refuses. `test_randomized_missing_outcome_fit_refuses_simulated_confounding_before_work`
in `tests/unit/test_drtmle_missing.py` runs the same request on the randomized DR-TMLE
construction. Both tests fail if refusal reaches calibration, the latent draw, or a refit.

`tests/unit/test_simulated_confounding.py::test_weight_refusals_and_provenance_tampering_precede_draws_and_refits`
pins the three weight stops before the first draw and refit. It also tampers with stored
provenance, so a passing run witnesses each refusal on a real fitted result.

Numeric calibration follows the maintained DoWhy source as secondary implementation provenance.
For a binary variable, it reports the class-prediction change after one standardized column is set
to zero. For a Gaussian outcome or continuous dose, it reports `corr(W_j, V) * sd(V)`.
All terms use $P_w$ when the fit declares fixed probability weights.

The Gaussian calibration is signed. It carries the covariate's own direction of association with
the outcome or with the dose. Each axis converts a calibrated value into a declared strength by its
own rule, because the two perturbation laws carry opposite signs.

| axis | law | conversion |
| --- | --- | --- |
| outcome | $Y'=Y-k_YU$ | the law subtracts, so an outcome strength of $k_Y$ calibrates at $-k_Y$. To match a covariate that calibrates at $+c$, declare an outcome strength of $-c$ |
| treatment, continuous dose | $A'=A+k_AU$ | the law adds, so a treatment strength of $k_A$ calibrates at $+k_A$. To match a covariate that calibrates at $+c$, declare a treatment strength of $+c$ |

A binary treatment or a binomial outcome has no such conversion. Its calibration is the
class-prediction change fraction, which carries no sign.

Calibration does not select or modify the grid. It is not partial R-squared and does not reuse the
omitted-variable `benchmark()` scale.

The maintained source is pinned at revision `2116d5c`. The implementation does not copy its
cumulative cell mutations, schedule-dependent random draws, non-exact zero refit, automatic
ranges, categorical encoded-column deletion, or unstructured failure behavior.

#### Continuous-time survival replay

X101 part (b) covers a `ContinuousSurvivalTMLE` fit: a binary treatment fixed at baseline, one
cause or several, censored or not. The treatment moves by the binary tail flip. The outcome
strength $\gamma$ shifts each cause-specific log-hazard by $\gamma U$. Under `outcome_cause="j"`
only cause $j$ is shifted, and every other cause-specific hazard is unchanged. Outcome strengths
are any finite real number, and treatment strengths are flip shares in $[0, 0.5]$.

**Replay models.** The surface fits its own Cox models once: one per cause and one for censoring,
each with Breslow ties and the Breslow baseline, on the design $[A, \tilde L]$, where $\tilde L$ is
the baseline block standardized to unit standard deviation. The censoring fit moves each event
unit's time back by half the smallest gap between distinct times, so an event unit is at risk of
censoring up to $T^-$. A censoring at the last observed time $E$ is the end of follow-up, which the
replay draws itself, so the censoring fit leaves it out, and with no censoring before $E$ the
surface fits no censoring model.

Each fit is read as a grouped proportional-hazards law (Prentice & Gloeckler 1978): at an atom
$u$ of the baseline, the event probability given survival to $u^-$ is $1 - \exp\{-h(u)\}$, with
$h(u) = e^{\eta}\Delta\Lambda_0(u)$. On a continuous baseline this is the continuous
proportional-hazards law. The engine's own product limit reads the same fit as $h(u)$, and the two
agree at the zero cell, which keeps the data. Wherever the replay draws from the fitted law,
including the follow-up of flipped units in a treatment-only cell, they differ by
$h^2/2 + O(h^3)$ per atom: small where many units are at risk, and large at late atoms with few.
The difference lowers late risk relative to the engine, and the surface reports it as movement.

**Latent times.** Each cause $k$ has its own latent level $E_k$ on its baseline
cumulative-hazard scale, and its latent time is the first atom where $\Lambda_{0k}$ exceeds
$E_k e^{-\gamma_k U}$ (Bender, Augustin & Blettner 2005). The first latent time is the event, and
the cause-specific hazards then determine the joint law of time and cause (Prentice et al. 1978).
Censoring has its own level $E_c$. Every level is drawn once per surface from its posterior given
the observed outcome, so a zero strength returns the data:

| observed | own cause $k$ | other causes | censoring |
| --- | --- | --- | --- |
| event of cause $k$ at $u$ | on its jump at $u$: $E_k \in [\Lambda_{0k}(u^-), \Lambda_{0k}(u))$ | a tied set $S$ drawn from its exact posterior, $P(S) \propto \prod_{i \in S} p_i \prod_{i \notin S}(1 - p_i)\, h_k / (h_k + \sum_{i \in S} h_i)$ with $p_i = 1 - e^{-h_i}$ at $u$; members on their jump at $u$, the rest past $u$ | past $\Lambda_{0c}(u^-)$, so $C \ge u$ |
| censored at $c$ | past $\Lambda_{0k}(c)$ | past $\Lambda_{0k}(c)$ | on its jump at $c$ |

For one observed event, write $P_0(S)$ for the independent Bernoulli mass in the table and
$w(S)=h_k/(h_k+\sum_{i\in S}h_i)$ for the winner's share. Order the $d$ positive competing
jumps from largest to smallest, breaking ties by cause index. Group sets by their first
included competitor $r$. The group has prior mass $b_r=p_r\exp(-\sum_{i<r}h_i)$ and
$w(S)\le a_r=h_k/(h_k+h_r)$. The empty group has $b_0=\exp(-\sum_i h_i)$ and $a_0=1$.

Draw a group with probability $b_r a_r/B$, where $B=\sum_{r=0}^d b_r a_r$.
Accept the empty set immediately. Otherwise include $r$, exclude its predecessors, draw the
remaining competitors independently at their original probabilities and accept with probability
$w(S)/a_r$. The joint mass of proposing $S$ and accepting is $P_0(S)w(S)/B$, so repeating
independent trials until acceptance gives the posterior in the table. Each included jump is
at most $h_r$, so for $d>1$ acceptance is at least $1/d$, the expected trial count is at most
$d$, and the probability of needing more than $t$ trials is at most $(1-1/d)^t$.
There is no fixed retry limit.

A level on a jump is drawn additively in hazard units, with one `nextafter` that keeps a rounded
level inside the jump. On a continuous baseline the level is $\Lambda_0(t)$ exactly. A unit
censored at the last observed time where a grouped baseline has no atom was censored by the end
of follow-up, so its level is drawn past that time. Off an atom before the last time no level
reproduces the data, and the draw fails every non-anchor cell.

**One cell.** Cause $k$'s level is scaled by $e^{-\gamma_k U}$ and inverted at the observed
treatment, so the event model is read at $A$. The censoring level is scaled by
$e^{\eta_c(A) - \eta_c(A')}$ where $A' \ne A$ and is left exact elsewhere, so censoring is redrawn
at $A'$ only for flipped units.

When several causes land on one atom, a tie uniform $R_X$ picks
one in proportion to their shifted jumps. That is a convention of the replay, and $R_X$ is
conditioned so that the observed cause wins at zero strength. An event is recorded before
censoring at the same time. A unit followed past $\tau$, the largest observed time, is censored
at $\tau$.

The coupling streams are the $J + 3$ rows of one uniform draw from `coupling_seed`: one
per cause, censoring, the tied set, and $R_X$. With no competitor the winner stands alone.
With one, the set uniform selects directly between the empty and singleton groups.
With more, its 53 bits seed a generator for that unit alone. Retries leave the other streams
untouched, so the same seed and data reproduce the draws across grid orders and sufficient
memory budgets.

Preparation builds the standardized design and fits one Cox model per cause plus one for
censoring if anyone is censored before the last observed time. It computes predictors and baseline
jumps, draws levels by observed winner and checks the zero replay once per surface.
After the $O(nJ)$ scan of jumps, sampling sets takes expected work
$O(\sum_u [d_u\log(d_u+1)+d_u^2])$ for competitor counts $d_u$ at event units $u$.
Beyond the rectangular arrays, the scan uses $O(n)$ space for counts and indices and the
proposal uses $O(J)$ scratch space for one unit at a time. The memory prediction includes both.

The level draw loops over all causes within each winner group for baseline lookups.
The zero replay and each moved cell invert the baselines and look up jumps again for ties.
Optional calibration runs once per surface. Each moved cell that completes replay refits the
estimator once for its point estimate, skipping the bootstrap.

Let $n$ count units, $J$ count causes, $m=J+1$ and $q$ equal one plus the number of baseline
columns. The predicted extra bytes through the zero check are

$$
8\left(16nm+16nq+10q^2+12mq+64n+32m\right).
$$

The prediction counts masks and indices as eight-byte slots and adds scratch arrays across
phases. It excludes existing data, Python objects, internal solver workspace, calibration and
refits. Before fitting replay models, the surface raises `MethodConfigurationError` if this
estimate exceeds the estimator's `max_memory_bytes` or, by default, available memory when
known. If physical memory permits, refit with at least the byte count in the error.
Each refit still has its own [memory check](continuous-time-survival.md#memory).

**Reading.** At zero strength the replayed data equal the observed data for any models that pass
the replay's numerical check, and the anchor cell is the original estimate. Suppose the
cause-specific and censoring hazards given $(A, L)$ are the replay's models and censoring is
independent of the event given $(A, L)$. Then the posterior draws return the levels' prior law,
and given $(L, A, A', U)$ the replayed event has cause-specific jumps
$e^{\gamma_k U} h_k(\cdot \mid A, L)$ with the tie convention. The replayed censoring has the law
at $(L, A')$ and $C' \perp (T^{e\prime}, D', U, A) \mid (L, A')$, so censoring stays at random
given the replayed past, for every unit. When the models are wrong, censoring-model error enters
where $A' \ne A$ and where follow-up extends, and event-model error enters every unit in
proportion to $\gamma$ and wherever follow-up extends. Nothing here bounds that error, and the
surface claims no bound.

| item | law | witness |
| --- | --- | --- |
| identity | the general path at zero strength returns `time`, `event` and `treatment`, and a preflight checks it before any cell; a mismatch is a package defect that every non-anchor cell records | `test_simulated_confounding_continuous.py`: array equality on the sweep fit, its restricted-mean kind, a one-cause fit, an uncensored fit, a named cause, and a fit with times rounded to 0.1 (event-event and event-censoring ties). On the step law below, every unit observed at the shared atom keeps its cause, tied sets of two causes included, and the raw tie uniform reassigns some. A broken level makes every non-anchor cell record the package defect. A plain level for a censored unit's cause and a plain $E_c$ for an event unit each break it. In a treatment-only cell every unflipped unit is bit-identical, and a redraw of every unit's censoring breaks that |
| tied sets | conditioning on acceptance gives the winner-weighted posterior | `test_continuous_tie_law.py` integrates one trial against exhaustive small sets and checks dense zero replay. Dropping the winner's share or misassigning cause indices changes the masses |
| preparation | one draw serves the grid after a single preparation budget check | `test_continuous_tie_resources.py` checks 24 causes, reproducibility across grid orders and budgets, live arrays and refusal before model fitting |
| known hazards | with constant proportional cause hazards supplied through the model seam, $T' = \min(T e^{-\gamma U}, \tau)$ and $D' = D$ below $\tau$; a named cause moves only its own latent time | equal to relative $10^{-12}$. The sign flip of $\gamma$, and a named cause that shifts every cause, each fail |
| exact discrete law | on a step law with two causes sharing an atom and censoring sharing an atom with a cause, the replayed $(T', D')$ is the grouped law above and $(T^{e\prime}, D^{e\prime})$ is independent of $C'$, whose law is the censoring law at $A'$ | the coded replay integrated over its uniforms on exact breakpoint cells equals the declared law to $10^{-12}$ in every stratum of $(L, A, A')$ and at four $(U, \gamma)$. Rev 1's conditioning of the other causes past a shared atom, the event model read at $A'$, $E_c$ kept at the observed arm, and $E_c$ conditioned past $\Lambda_{0c}(T)$ instead of $\Lambda_{0c}(T^-)$ each fail it |
| correct-model control | at n = 2,000, treatment strength 0.3 and $\gamma = 0.5$ with the true models, each cause's Cox fit on $(L, U)$ within each observed arm reads $\gamma$, and censoring's within each perturbed arm reads 0 | each $\lvert t \rvert$ below 4. Reading the event at $A'$, and keeping the observed censoring, each push one past 8 |
| sign | at treatment strength 0, the correlation of $U$ with an event by the last target time has the sign of $\gamma$ | on the sweep fit at $\gamma = \pm 0.5$ |
| calibration | the outcome row is the benchmark's coefficient in the replay's Cox model of each cause, a log-hazard ratio per standard deviation, the scale of $\gamma$ (`family="hazard"`, the cause in `component` on a competing fit). A Cox fit that did not converge, or models that cannot be read, give `nan` with their own method text | equal to an in-test Newton fit of the Breslow partial likelihood to $10^{-8}$, on a covariate with standard deviation near 5; reading the raw covariate fails. A covariate outside the hazards reads within 3 standard errors of 0 |
| folds | when the root seed is the fit's own, each refit reuses the fit's fold plan (outer labels, each fold's inner labels and the generator state) and reports `refit_folds="original"`; an explicit other seed skips the plan, draws every split afresh, and reports `"redrawn"`, so each cell's movement then includes fold noise | a refit of the observed data under the plan equals the fit bit for bit, in sample and cross-fitted; a plan with another generator state changes `off_grid_share` |

Each non-anchor cell reports three shares per unit, where a survival panel reports them per
person-node:

- `censoring_redrawn_share`: units whose treatment changed, so their censoring time was drawn at
  $A'$, over all units; `None` without a censoring model;
- `extended_share`: units whose replayed time exceeds the observed time, over all units;
- `new_event_share`: replayed events whose time or cause differs from the observed event, over
  replayed events; `None` when the cell has no event.

The anchor cell reuses the fit and reports no shares. Each refit runs the engine's own guards. A
cell with $\gamma > 0$ adds events and lowers late survival, so the engine's refusal of a
survival at a unit's received arm below $10^{-250}$ by its own observed time (`SURVIVAL_UNDERFLOW`
in `src/cleverly/survival/_targeting.py`, a `DataError`) becomes more frequent as $\gamma$ grows.
Such a cell is a recorded failure. A survival that underflows only at the counterfactual arm, or
after the unit left follow-up, is computed rather than refused
([Survivals that underflow](continuous-time-survival.md#survivals-that-underflow)).

A replay model with a non-finite linear predictor, or a zero or non-finite
jump at an observed unit's own time, fails every non-anchor cell with that reason, and
`replay_models` records each fit. If the level draw or the zero check fails, every non-anchor
cell records the failure and skips the refit. The surface describes movement without grading
the result or assuming a direction or monotonic trend.

### E-value

The limit E-value uses the reported ratio limit nearest 1 and equals 1 if the
interval contains 1. A wider asymmetric interval can therefore reduce it.

**How.** [`sensitivity/evalue.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/evalue.py)
implements VanderWeele and Ding (2017): $E = RR + \sqrt{RR(RR-1)}$. It computes the E-value for the
point estimate and, separately, for the confidence limit, because the second is the one an
adversarial reader asks for.

The E-value is the threshold when the two confounder associations have equal strength.
Unequal strengths can trade off under the bounding factor of
[Ding and VanderWeele (2016)](https://arxiv.org/html/1507.03984).
For $RR=2$, the E-value is $3.414$. Associations of $3$ and $4$ give a bounding factor of
$3\times4/(3+4-1)=2$, so both associations need not reach $3.414$.

For a single bounding factor and $RR>1$, two kinds of confounder cannot explain the estimate away:
one with both associations below the E-value, and one with either association below $RR$. The reason
is that $B(x, y)=xy/(x+y-1)$ increases in each argument and is smaller than both.
The confidence limit follows the same rules with its own ratio and E-value.
For two static arms use the nearest reported limit after any
[log risk ratio widening](inference.md#risk-ratios-of-static-arms). An interval
containing 1 gives a limit E-value of 1.
The E-value does not decide whether a confounder of either strength is plausible.

`EValue.plot()` draws the level set $B(x, y) = RR$ of that bounding factor, the curve
$y = RR(x - 1)/(x - RR)$ for $x > RR$, once at the point ratio and once at the confidence limit
nearest the null. Each curve meets the diagonal $x = y$ at its E-value. A ratio below 1 is drawn
at its reciprocal. The limit curve is omitted when the limit E-value is 1. The curves are a
deterministic function of the stored ratio and limit, so the figure adds no inference; the limit
keeps the reading the E-value records. `tests/unit/test_plotting_evalue.py` checks every drawn
vertex against the bounding factor.

The selected path depends on the reported contrast and retained artifacts.

| request | E-value path |
| --- | --- |
| reported risk ratio | use it directly and mark the result exact |
| unambiguous default binary marginal ATE or odds ratio from `TMLE`, `CTMLE` or `DRTMLE` | retarget cached nuisances to the matching risk ratio and mark the result exact; combined runs include this cheap retarget by default |
| explicit reported odds ratio, or default odds ratio without exact retarget support | use the common-outcome approximation $\sqrt{OR}$ and mark the result approximate |
| binary ATE without exact retarget support, with a usable reported reference-arm mean | hold the baseline risk fixed and mark the result approximate; includes CV evaluation |
| Gaussian ATE, ATT, or ATC with every outcome observed | standardize by the observed outcome standard deviation, weighted on a weighted fit, and mark the result approximate |
| Gaussian ATE, ATT, or ATC on a fit with a response mechanism | standardize by the missing-at-random plug-in of the population `sd(Y)` and mark the result approximate. The plug-in fits one more outcome regression, so the default assessment defers it. A fit that also misses treatments reports `unavailable`, because an unrecorded row has no $A$ for the regression |
| a contrast within a baseline stratum, from `strata=` | apply the path of the marginal contrast to the stratum's rows. The derived risk ratio and the standardizing `sd(Y)` read the stratum |
| two reported risks at one horizon of a `TimeToEvent` fit, `estimand=(numerator, denominator)` | read their risk ratio from `result.ratio(numerator, denominator, kind="rr")` and mark the result exact. Both regimens must be static |
| binomial ATT or ATC | refuse because the conditional baseline risk and conditional ratio target are absent |
| level or non-arm parameter | report `not_applicable` because no eligible two-arm contrast exists |
| two-arm contrast on a fit whose status withholds its interval, such as a selector-path or generated-design collaborative fit, or a clustered fit under `"no_cluster_variance_plugin"` ([inference status](inference.md#inference-status)) | report `unavailable`. Each branch reads the estimate's interval or the reference arm's standard error, and this fit supplies neither. The reason of the status follows |
| any request on a learned-rule fit | report `unavailable` before the estimand is resolved. No E-value of a regime contrast ships, and a learned-rule contrast is not a contrast of two exposure levels. See [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) |
| any request on a controlled-direct-effect fit with a discrete treatment, which is such a fit with `intermediate=` | take the path of the same request without the intermediate variable, then invert the per-arm product below. A result that names only the column or only the level reports `unavailable` |
| a `TimeToEvent` fit without an explicit pair | report `deferred` and name pairs of its reported risks that the E-value can read: two static regimens at one cause and one horizon, with the fit's reference as the denominator, whose risks supply inference and have a ratio. The report names the first four pairs and counts the rest |
| a `TimeToEvent` fit that reports no such pair, such as one fitted with `RegimeContrast` | report `unavailable`. When no two regimens share a cause and a horizon, the refusal says to fit again with `RegimeMean` |
| a `TimeToEvent` pair at two causes or two horizons, or that names a contrast | report `unavailable`, say what was wrong, and name the pairs that this fit answers. No name is replaced by another |
| the two arms' risks at one cause and target time of a `ContinuousSurvivalTMLE` fit, `estimand=(numerator, denominator)` | read their risk ratio from `result.ratio(numerator, denominator)` and mark the result exact. No coverage study registers the confidence-limit E-value, so the limit prints as descriptive. Without a pair the row reports `deferred` and names pairs, as on a `TimeToEvent` fit; two names that are not the arms' risks at one cause and time, or a risk whose status withholds its interval, report `unavailable` ([continuous-time survival](continuous-time-survival.md#restricted-means-ratios-and-the-curve)) |
| any other longitudinal fit, or a `TimeToEvent` pair with a dynamic regimen | report `unavailable` and name [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) or [F34](../roadmap.md#f34-e-values-beyond-the-total-population-arm-contrast) |
| binomial ATE without exact retarget support or a usable reported baseline | report `unavailable` and name the missing evidence, artifact, or target |
| several eligible contrasts and no explicit estimand | report `deferred` and name `estimand` in the next step |

`_select_evalue` in `cleverly.sensitivity.evalue` runs four fit-wide checks before it resolves
the estimand. The table gives them in the order they run.

| check | status |
| --- | --- |
| a longitudinal fit, other than a `TimeToEvent` pair | `unavailable`, or `deferred` on a `TimeToEvent` fit |
| a continuous treatment | `not_applicable` |
| a learned-rule fit | `unavailable` |
| a result that names only one half of an intermediate variable | `unavailable` |

So a continuous-treatment fit with an intermediate variable reports `not_applicable`.

The status refusal follows the `not_applicable` check of the request. A request for `ey1` on a
collaborative fit therefore still reports `not_applicable`. Several eligible contrasts require an
explicit alias, which is the `deferred` row above.
[The status contract](#the-status-contract) states that rule for every operation that shares it.
Combined runs select availability and cost from the alias before they apply the cost flags.

Raw results compose arm identities forward from fitted treatment metadata.
Explicit structured keys remain authoritative. No routing step parses display aliases.
The fixed-baseline approximation ignores baseline sampling error and requires the contrast's matching reference arm.
Its availability does not depend on persistence or estimator retention.

A usable reference-arm mean is finite, positive, and separated from zero by its own standard error.
The conversion divides by that mean, so a mean at zero leaves the ratio without a stable denominator.
The library also refuses a risk difference at or below the negative of that mean.
Such a difference implies a nonpositive risk in the contrast arm, and no risk ratio describes one.
Both refusals report `unavailable` and name the two reported numbers.
Each keeps the refusal code and alternative of the exact risk-ratio refusal it falls back from,
`implementation_gap` or `invalid_declaration`, because the exact route stays the remedy.

The conversion is affine, so the lower interval bound can leave the parameter space while the point ratio stays inside it.
Only the lower bound can leave it. `wald_ci` gives `high >= psi`, and the refusals above force `baseline.psi > 0` and `baseline.psi + psi > 0`.
The report truncates the lower bound at 0, records the untruncated value in `truncated_bound`, and repeats it in the note.
The `to_dict` mapping and the battery row both carry that value, so no surface presents the 0 as a converted confidence limit.

What the truncation means for the confidence limit depends on the side of the null the point ratio is on.

| point ratio | bound the E-value reads | effect of the truncation |
| --- | --- | --- |
| at or above the null | the truncated lower bound | the interval covers the null, so the confidence-limit E-value is 1 |
| below the null | the untruncated upper bound | none. The interval can still exclude the null, and the confidence-limit E-value can exceed 1 |

For rare outcomes, the odds ratio itself approximates the risk ratio. The square-root
transformation addresses common outcomes and can lie above or below the risk ratio.
See [VanderWeele's analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC5617805/).

The Gaussian path first applies Chinn's odds-ratio to standardized-mean-difference relation.
It then applies the common-outcome square-root approximation before calculating the E-value.
The resulting conversion is $RR \approx \exp((1.81 / 2)d) = \exp(0.905d)$.
This retains an approximate analysis, not an exact continuous-outcome risk ratio.

The standardized difference $d$ divides by the marginal outcome standard deviation, which is the
conservative reading of the E-value's authors. Their target for a regression is the residual
standard deviation given the treatment and the covariates. That is no larger than the marginal
one, so it gives a larger $|d|$ and a larger E-value
([EValue](https://cran.r-project.org/package=EValue) 4.1.4, `evalues.OLS`). Both readings treat
the standard deviation as known in the confidence limit. The EValue package rounds the constant
to 0.91.

#### Controlled direct effect

A fit with `intermediate=` reports the risk ratio of arms $a$ and $a'$ at the fixed level $z$. The
bias of that ratio splits into one factor per arm. The split is an identity. Ding and VanderWeele
(2016), arXiv:1507.03984v1, eAppendix Proposition A.2, bounds each factor by its own bounding
factor. Smith, Mathur and VanderWeele (2021), arXiv:2005.02908v1, Result 1, uses the same per-arm
product.

| term | definition |
| --- | --- |
| treated-arm strength | $\sup_u P(u \mid A = a, Z = z, W) / P(u \mid W)$. It mixes the association of $U$ with $A$ and with $Z$ |
| control-arm strength | $\sup_u P(u \mid W) / P(u \mid A = a', Z = z, W)$, the reciprocal direction |
| outcome strength | one $RR_{UY}$ for each arm |
| conditions | $Y_{az} \perp A \mid W, U$ and $Y_{az} \perp Z \mid A, W, U$; $U$ is a baseline latent that $A$ does not affect; positivity given $(W, U)$; no confounder of $Z$ and $Y$ that $A$ affects |
| inversion | with four equal strengths the product is $BF(E, E)^2$, so the E-value is the ordinary E-value of $\sqrt{RR}$ |
| figure | `EValue.plot()` draws the slice where both arms share one pair $(x, y)$, so the product is $B(x, y)^2$ and the curve is $B(x, y) = \sqrt{RR}$. Arms with unequal strengths can trade off, which the slice does not show |

With one factor per arm, a confounder with all four links below the E-value cannot explain the
estimate away. One link below the risk ratio is not enough to rule it out.

The square root comes after the path's own conversion. An odds ratio therefore enters as
$OR^{1/4}$, and a Gaussian contrast as $\exp(0.905d)^{1/2}$. The confidence limit takes the root
of the limit nearest the null. The report states the four strengths and the conditions. The
derived risk ratio passes the fitted level of $Z$ to the retarget.

`tests/unit/test_evalue_part_g.py` checks the bound on two finite laws. On the first law each
per-arm factor alone, and the treated factor squared, is below the bias, and the product bounds it.
The second law explains its ratio away with every strength at most 9. The per-arm E-value of that
ratio is 4.76, and an inversion without the square root asks for 13.6.

VanderWeele (2010) assumes that the latent confounds only the intermediate and the outcome, so it is
context and not the base. The table below lists the other sources that the review read.

| source, and the version read | what it covers | what it does not cover |
| --- | --- | --- |
| VanderWeele (2010), [PMC4231822](https://pmc.ncbi.nlm.nih.gov/articles/PMC4231822/) | Theorem 1 and Appendix 1 give controlled-direct-effect bias formulas when the latent confounds only the intermediate and the outcome | a latent that also confounds the treatment. The [hard-stop review](hard-stop-review.md) records it as context for X82 part G |
| Smith and VanderWeele (2019), [author PDF](https://www.louisahsmith.com/publications/smith2019mediational.pdf), pages 835–837, and [supplement](https://download.lww.com/wolterskluwer_vitalstream_com/PermaLink/EDE/B/EDE_2019_07_22_SMITH_EDE18-0696R2_SDC1.pdf), Sections 1–2 | an approximate mediational E-value for natural direct and indirect effects under its stated confounding model | no mapping in this source to the fitted population controlled direct effect at fixed $z$ |
| Ding and VanderWeele (2016), *Biometrika*, [arXiv 1601.05155](https://arxiv.org/html/1601.05155), Sections 2–4 and Appendix D.4 | bounds for natural direct and indirect effects; Appendix D.4 drops treatment-confounder independence and changes the target to the unexposed population | no stated mapping to this package's population controlled direct effect at fixed $z$ |
| Ding and VanderWeele (2016), *Epidemiology*, [arXiv 1507.03984](https://arxiv.org/html/1507.03984), Sections 2–3 and Appendix 2.5 | a bounding factor for an exposure contrast with general, possibly multivariate confounders and averaging over measured covariates | a composite exposure such as $(A,Z)$ needs an explicit confounding and standardization mapping before the factor describes the fitted target |
| Gilbert, Fong, Kenny and Carone (2023), [*Biostatistics*](https://academic.oup.com/biostatistics/article/24/4/850/7320953), Sections 2.1 and 4.1 | a controlled direct effect and an E-value for a marker contrast within a fixed vaccination arm | its E-value compares marker interventions within one vaccination arm, not treatment arms at fixed marker value |
| Mathur, Ding, Riddell and VanderWeele (2018), [PMC6066405](https://pmc.ncbi.nlm.nih.gov/articles/PMC6066405/) | software for ordinary E-values and effect-scale conversions | no mapping of that software's ordinary conversion to this fitted controlled direct effect |
| Tingley, Yamamoto, Hirose, Keele and Imai (2014), [*Journal of Statistical Software*](https://www.jstatsoft.org/article/view/v059i05) | the `mediation` package and its mediation sensitivity analysis | no E-value bound for this fitted controlled direct effect is supplied by its software account |
| the R package `EValue` 4.1.4, [CRAN manual](https://cran.r-project.org/web/packages/EValue/EValue.pdf) | software for confounding, selection bias, and measurement error | its lack of a mediation API is a software limit, not a mathematical impossibility |

The search did not read these sources.

| source | title |
| --- | --- |
| VanderWeele and Ding (2017), appendix | the online appendix of *Sensitivity analysis in observational research: introducing the E-value* |
| VanderWeele, Ding and Mathur (2019) | [*Technical considerations in the use of the E-value*](https://biostats.bepress.com/harvardbiostat/paper215/), *Journal of Causal Inference*. The abstract was available; the full text was not |
| VanderWeele (2015) | *Explanation in Causal Inference: Methods for Mediation and Interaction*, a book |

The Smith and VanderWeele supplement was read in the present review. The 2017 appendix and
the full text of the 2019 technical discussion remain unread. A search that did not locate a
target-specific theorem does not establish that none exists.

A weighted fit standardizes by the weighted outcome standard deviation.
The estimate targets the population the observation weights describe, and the standardizing scale describes the same population.
The weighted form divides by the reliability-weight correction $\sum w - \sum w^2 / \sum w$.
That correction is $n - 1$ when every weight is one, so an unweighted fit reports the plain sample standard deviation.

#### Confidence limits and their coverage evidence

Each report asks the evidence registry before it prints a confidence-limit E-value, with the
instrument `evalue_limit` and one rule per configuration. Two configurations on one fit join with
`+`, for example `cde+stratum`.
[E-value limit coverage](method-evidence/evalue-limit-coverage.md) registers L2 rows for two rules.

| rule | configuration | registry row |
| --- | --- | --- |
| `cde` | a controlled direct effect | none |
| `stratum` | a contrast within a baseline stratum | in-sample `TMLE` risk ratios of two strata, `rr[V=0]` and `rr[V=1]`, unweighted rows, the default settings or `g_bounds=(0.01, 0.99)`, at least 200 events |
| `response_sd` | the standardized path with a response mechanism | none |
| `derived_collaborative_tmle`, `derived_drtmle` | the derived risk ratio of a `CTMLE` or `DRTMLE` fit | none |
| `time_to_event` | the risk ratio of a `TimeToEvent` pair | in-sample hazard `LTMLE`, one held treatment, the risks at the last of five nodes, at least 100 events |

Each row also requires a binary or survival outcome and $n \geq 2{,}000$. The cells ran logistic
learners; another learner in the Donsker classes is covered under the rate condition, which no cell
measured. The `time_to_event` row covers only the algorithm that its cell ran: `targeting="iterative"`,
a hazard per node, estimated censoring, unweighted rows, no `isotonic=`, no `node_bounds=`
narrower than 0 to 1, the default `alpha=`, and targeting no looser than the default.

Both rows cover the limit of a two-sided 95% interval only, the default `alpha_sig=0.05`. An
in-sample outcome model past its
[width limit](inference.md#width-of-an-in-sample-outcome-model), or one in the Donsker classes whose
columns could not be counted, withdraws the license. That rule also reaches an E-value with no rule
in the table, such as that of a complete-data ATE, whose limit otherwise carries no reading. A fit
outside a row prints its limit as descriptive, and names the level or the width when either is the
cause. `EValue.limit_reading` holds the
resolution, and `EValue.limit_descriptive` is true for a descriptive limit. A `DRTMLE` fit with an
estimated mechanism also states that its remainder is linear in the mechanism error.

### Marginal sensitivity model bounds

**How.** [`sensitivity/marginal.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/marginal.py)
bounds the arm means and the ATE of a two-arm fit under the marginal sensitivity model of Tan
(2006, Section 4.2, eq. (9)). The parameter $\Gamma \ge 1$ bounds the factor by which an
unobserved $U$ moves the odds of treatment, given $W$:

$$
\Gamma^{-1} \le \frac{P(A = 1 \mid W, U) / P(A = 0 \mid W, U)}{e(W) / (1 - e(W))} \le \Gamma .
$$

$\Gamma = 1$ is no unmeasured confounding. Call `result.sensitivity.marginal_bounds(gamma=...)` or
`cleverly.sensitivity.marginal_sensitivity_bounds(result, gamma=...)`. Without `gamma=` the grid is
$\Gamma \in \{1, 1.5, 2\}$, the default of `marginal_sensitivity_bounds`; `gamma=` replaces
it with a single value or a sequence.

| term | definition |
| --- | --- |
| $\tau$ | $\Gamma / (1 + \Gamma)$ for an upper bound, $1 / (1 + \Gamma)$ for a lower bound |
| $q(W)$ | the $\tau$-quantile of $Y$ given $A = 1$ and $W$ |
| $\varphi_\Gamma(u)$ | $\Gamma u_+ - \Gamma^{-1} u_-$ |
| $R(q)$ | $q + \varphi_\Gamma(Y - q)$ |
| $\rho(W)$ | $E[R(q) \mid A = 1, W]$, the largest value of $E[Y(1) \mid A = 0, W]$ that the model allows |

The model allows $E[Y(1) \mid A = 0, W] = E[wY \mid A = 1, W]$ for any weight $w$ in
$[\Gamma^{-1}, \Gamma]$ with conditional mean one. The largest such value is a linear program.
Its dual is $\min_q \, q + E[\varphi_\Gamma(Y - q) \mid A = 1, W]$, and the $\tau$-quantile solves
it.

Any other $q$ gives a larger value, so it gives a valid bound that is not sharp. These
statements hold for a continuous and for a binary outcome. The upper bound of $E[Y(1)]$ is
$E[AY + (1 - A)\rho(W)]$. The lower bound applies the same step to $-Y$. Arm 0 exchanges the arms.

| quantity | value |
| --- | --- |
| upper bound of the ATE | upper bound of $E[Y(1)]$ minus lower bound of $E[Y(0)]$ |
| lower bound of the ATE | lower bound of $E[Y(1)]$ minus upper bound of $E[Y(0)]$ |
| bounds at $\Gamma = 1$ | the cross-fitted AIPW estimate |

The arm-mean bounds are sharp. The ATE set is the componentwise difference, and this page makes
no sharpness claim for it.

**Estimator.** The bound is the cross-fitted mean of
$AY + (1 - A)\hat\rho(W) + A\,\frac{1 - \hat e(W)}{\hat e(W)}\bigl(R(\hat q) - \hat\rho(W)\bigr)$.

| nuisance | continuous outcome | binary outcome |
| --- | --- | --- |
| $\hat e$ | the fit's out-of-fold propensity, bounded at its `g_bounds` | the same |
| $\hat q$ | a quantile regression on $W$ among the arm, cross-fitted on the fit's folds | $1\{\hat\mu > 1 - \tau\}$ |
| $\hat\rho$ | $\hat\mu / \Gamma + (1 - 1/\Gamma)\,\hat c$. $\hat\mu$ is the fit's out-of-fold outcome regression, and $\hat c$ regresses $q + (Y - q)_+ / (1 - \tau)$ on $W$ | $\min(\Gamma\hat\mu, 1 - (1 - \hat\mu)/\Gamma)$ |

For each predicted fold, the quantile trains on one half of the other folds, and the tail
regression trains on the other half. So no training pseudo-outcome reads a quantile fitted on
its own row. The authors' code uses the same split (`DVDS.R`, `semiadaptive = FALSE`). The
default quantile learner selects a linear quantile regression or a shallow boosted quantile
regression by out-of-fold pinball loss.

The linear quantile regression is the exact unpenalized
fit, solved through the linear-programming dual of the check-loss programme, which has one
constraint per coefficient rather than one per row; on a nearly collinear design, or when the
dual solution fails its feasibility and duality-gap checks, it solves the primal programme with
scikit-learn's `QuantileRegressor` instead.

The default tail learner selects a linear regression or
a shallow booster by out-of-fold squared loss. `quantile_learner=` and `pseudo_outcome_learner=`
replace them. A fit with fewer than three folds gets its own five-fold split for these regressions.

**Cost.** A binary outcome fits no regression of its own: its quantile and tail are closed forms
of the outcome regression. A continuous outcome fits a quantile and a tail regression for each fold
half, side, arm and non-unit $\Gamma$, each a selection over the default candidates, so the bounds
cost many times the fit at large $n$. The capability row reads cost `expensive` on a continuous
outcome. `quantile_learner=` and `pseudo_outcome_learner=` replace the default learners with ones
whose cost suits the data.

| property | condition |
| --- | --- |
| valid bound | $\hat e$ is consistent, or both $\hat\mu$ and $\hat c$ are consistent |
| sharp bound | also, $\hat q$ converges to the quantile. For a binary outcome, $\hat\mu$ puts little mass near $1 - \tau$ (a margin condition) |
| second-order quantile error | the outcome is continuous at the quantile, so the derivative of $E[R(q) \mid A = 1, W]$ in $q$ is zero there |

The formulas match the authors' replication code for Dorn, Guo and Kallus,
[`CausalML/DoublyValidDoublySharpSensitivity`](https://github.com/CausalML/DoublyValidDoublySharpSensitivity)
at `26cbbf6e`, `simplified_dvds.R` (`phi.continuous`, `dvds.binary`). This page cites no theorem
of that paper, because the published version was not read.

**Interval.** The set interval is $[\text{lower} - z\,\text{se}_-, \text{upper} + z\,\text{se}_+]$
with $z = \Phi^{-1}(1 - (1 - \text{level})/2)$. By the union bound it covers the identified set
with asymptotic probability at least `level`. Each standard error is the variance of the side's
influence curve, summed within clusters on a clustered fit. A fit with `repeats > 1` applies the
median rule to each side. Each limit is the matching side of the bounded estimate's own interval
rule about that end (`cleverly.inference.interval_reference`), so a binary mean, a bounded
difference and a continuous outcome keep the logit, MOVER or skew-widened t shape of their
`ci` in place of the normal $z$; each converges to $z$, which leaves the union-bound coverage
unchanged asymptotically. The interval of Imbens and Manski (2004) for the parameter alone is
narrower and is not shipped.

**Reference distribution.** A clustered fit below the few-cluster threshold replaces $z$ with
the fit's own reference, the Student $t$ quantile with $\max(K_{df} - 2, 1)$ degrees of
freedom over the clusters the bounded parameter reads (`reference_df` on the result), $J - 2$ at
equal cluster masses. That is
the rule of the fit's own clustered interval, except on a fold-evaluated fit, whose estimate reads
$J - V$ while the bounds pool the cluster variance and keep $J - 2$. Those clustered limits stay
descriptive.

**Default parameter.** With no `estimand`, the bounds answer for the parameter the fit reported:
the ATE when the fit reports it, else the one reported parameter they can take (`att` on an ATT
fit, `rr` on a risk-ratio fit). A fit that reports two or more of them and no ATE, or none of
them, has no default: the call raises and names the choices, and `result.sensitivity` reports the
row as deferred until an `estimand` is passed.

**Breakdown.** `breakdown` is the smallest grid $\Gamma$ whose bounds contain the null.
The null is zero for a difference and one for a ratio. `limit_breakdown` reads the set
interval. An arm mean has no null, so both are `None`.

**Compositions.** Each arm bound is the mean of a per-row summand $s_a$. The table states how
each composition uses $s_a$. $o_a$ is the observed-arm part of $s_a$, the indicator of arm $a$
times the arm's augmented outcome.

| composition | the bound |
| --- | --- |
| more than two arms | the model restricts the odds of $A = a$ against $A \ne a$. $e$ is $P(A = a \mid W)$ |
| `att` (two arms) | $E[o_1 - (s_0 - o_0)] / P(A = 1)$, with a delta-method curve |
| `atc` (two arms) | $E[(s_1 - o_1) - o_0] / P(A = 0)$ |
| `rr`, `or` | the ratio of the arm bounds: $\mathrm{RR}^+ = \psi^+_1 / \psi^-_0$, and the odds for `or`. The limits come from the log-scale curve. The set is componentwise |
| sampling weights | weighted means, and weighted quantile and tail regressions |
| a stratum-conditional alias | the mean over the stratum's rows, divided by the stratum's share |
| missing outcomes | the residual terms of $s_a$ take the factor $\Delta / P(\Delta = 1 \mid A, W)$. The quantile and tail regressions train on observed rows |
| a selecting `CTMLE` | one refit of the fit's treatment learner on every mechanism covariate, on the fit's folds. At $\Gamma = 1$ the bounds give the AIPW estimate with that mechanism, not the C-TMLE estimate |

The missing-outcome row assumes $\Delta \perp Y \mid A, W$, and it assumes that $U$ acts on $A$
only. A ratio reports its ends and limits on the ratio scale, and its standard errors on the log
scale (`scale="log"`). An arm bound at or below zero has no logarithm, so a ratio at that
$\Gamma$ raises `CapabilityError` with the code `invalid_declaration`. The message names the
largest grid $\Gamma$ at which the ratio is defined.

**Scope.**

| fit | result |
| --- | --- |
| `TMLE` (CV-TMLE included), `DRTMLE` or `CTMLE`, Gaussian or binary outcome | ships, with clusters, repeats and every composition in the table above |
| a per-arm outcome-adaptive `CTMLE` | `implementation_gap`, [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator): no learner for the mechanism on every covariate exists |
| `AdaptiveIPTW` | `api_redirection` to `TMLE`: the fit has no outcome regression |
| `att` or `atc` on more than two arms, a controlled direct effect, a missing treatment | `implementation_gap`, [X87](../roadmap.md#x87-marginal-sensitivity-model-bounds-that-need-a-second-sensitivity-parameter) |
| `or` on a Gaussian outcome, `rr` on an outcome with negative values | `invalid_declaration` |
| a longitudinal fit | `implementation_gap`, [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) |
| a kernel-smoothed dose-response fit; a mediation fit (natural or interventional effects), whose identification rests on three no-confounding conditions | `implementation_gap`, [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator): the free function and the capability row raise one record |
| a continuous treatment, a policy, a regime, an incremental intervention, an MSM, a structural nested mean model | `different_estimand` |
| a fit whose estimate has no influence-curve inference | `inference_gap`. A selecting `CTMLE` is exempt, because the refit replaces its selected mechanism |
| an estimate of any outcome whose own status withholds its interval, such as `constant_arm_cell_plugin`, or an unreported estimate that reads an arm with one observed outcome value | `inference_gap`, with the status text. At $\Gamma = 1$ the set interval would be a confidence interval for that estimate. `tests/unit/test_constant_target_in_fold.py` checks it, and its mutation drops the check and sees the interval return |

**Evidence.** `tests/unit/test_marginal_sensitivity.py` solves the linear program on a finite law
with `scipy.optimize.linprog`. On the same law, rows in exact proportion to the probabilities make
the estimator's mean equal to the population value. The binary branch and the continuous branch,
with oracle nuisances, each reproduce the sharp bound to `rtol=1e-12`. Mutation controls move the
quantile to the other side, change the correction weight to $1/\hat e$, and replace both
nuisances. Each moves the value off the sharp bound. At $\Gamma = 1$ the bounds equal an
independent AIPW computation.

On a Gaussian law, a quantile error $\delta$ moves the continuous side by $O(\delta^2)$. The
control at the quantile of the other side moves it by $O(\delta)$.
A parametrized test refuses each composition in the scope table before a learner fits.
`tests/unit/test_marginal_sensitivity_compositions.py` checks each composition against a
hand-written estimating function on the fit's own nuisances. Each check also has a nonzero
witness: the weight, the stratum share, the response probability, the conditioning share, the
arm's own mechanism column, or the refitted mechanism moves the value.

**Confidence limits.** The limits resolve through the evidence registry with the instrument
`msm_bound_limit`. The rule is `continuous` or `binary`, followed by one feature per
composition, in this order: `+multi_arm`, `+conditional` (`att`, `atc`), `+ratio`, `+stratum`, `+weighted`,
`+missing_outcome`, `+refit_mechanism`, `+repeats` (more than one cross-fitting draw) and
`+clustered`. Study [SH](method-evidence/marginal-bound-limit-coverage.md) registers the
`continuous` and `binary` rows. Each row covers the ATE of a five-fold cross-fitted `TMLE` with
two arms, unweighted rows, the default targeting and probability limits, $n \ge 8000$ and at most
0.0025 adjustment columns per row, at a two-sided `level=0.95`, the default. At another level every
row of the grid reads descriptive and the summary names the measured level. The `binary` row also
needs at least 875 events and non-events in each arm.

Each row covers
$\Gamma \le 1.5$, the value the cells measured: at $\Gamma = 1$ the limits are the fit's own interval
of the AIPW estimate, and values in between rest on the pointwise validity of the limits at each
fixed $\Gamma$ with those two anchors, not on a measurement. A larger $\Gamma$ moves the quantile
level $\Gamma / (1 + \Gamma)$ into the tail, where no cell measured the quantile and tail
regressions. The registry reads each grid value on its own (`MarginalSensitivityRow.limit_licensed`),
so one grid can print licensed limits at small $\Gamma$ and descriptive limits above 1.5;
`MarginalSensitivityBounds.descriptive_gammas` lists the descriptive values, and
`limit_breakdown_licensed` says whether the interval's breakdown $\Gamma$ is a licensed one.
`MarginalSensitivityBounds.studied_gamma` holds the largest measured value, and is `None` on a fit
that lies outside every row for a reason other than its level. Every other fit prints its limits as descriptive.

The summary, the repr, the plot and the combined report print each $\Gamma$ at six significant
digits. They raise the digits only until distinct values print apart, and until a value above the
studied $\Gamma$ prints apart from it.

### Missingness tilt and tipping gamma

**How.** [`sensitivity/missingness.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/missingness.py)
implements the Scharfstein, Rotnitzky and Robins (1999) tilt. It sets

$$
\bar{Q}^{\text{miss}}_\gamma = \operatorname{expit}\{\operatorname{logit} \bar{Q}^* + \gamma\}
$$

for the unobserved outcomes, and mixes it with $\bar{Q}^*$ by the estimated missingness
probability. At $\gamma = 0$ it reproduces the missing-at-random estimate by construction, which is
the control that says the tilt is wired in. Without `gamma=` the grid is
`cleverly.sensitivity.DEFAULT_TILT_GRID`, from $-2$ to $2$ on the logit scale. `arm_gamma=` gives
per-arm tilt directions and must name every arm. `tipping_gamma()` inverts the tilt for the value at which the conclusion changes.

The search looks for a crossing of `null_hypothesis`, which defaults to the parameter's own null:
0 for a difference (an arm contrast, a regime contrast, `par`, `paf`, and the treatment term `a`
and its `a:*` interactions of `MSM.linear`), and 1 for `rr` and `or`. A level has no null of its
own: an arm mean, `ey_obs`, a regime mean, the intercept and modifier terms of `MSM.linear`, and
every coefficient of a design the user wrote, where a term named `a` need not be the treatment.
For a level the call raises `invalid_declaration` until `null_hypothesis` names the threshold, and
its capability row reads `deferred` with `null_hypothesis` among the required arguments. The
combined report prints the null it searched. `tests/unit/test_tipping_null.py` checks each kind,
and checks that a ratio tips where its difference does on a law where both cross (X176-F3).

The search returns the detected crossing nearest $\gamma = 0$. An arm-specific direction can make a
contrast nonmonotone, so two crossings can share an interval whose ends lie on one side of the null.
The search evaluates 65 points over the range (and over each multiplier's logit transition range).
It bisects an interval whose ends cross down to the dense grid's finest spacing before it solves
the crossing, so a nearer crossing inside the same interval is found first. It bisects an interval
whose ends do not cross only where a crossing can hide, and two heuristic rules say where.

Every search bisects where the nearer end lies within four widths of the largest secant slope over
the interval and its neighbours. The interval search, which follows a confidence limit, has this
rule alone. The point search of an arm mean or contrast, `ey_obs`, `par`, `paf`, `rr` and `or` also
has a curvature floor: a curve with curvature at most $M$ can reach the null between two ends only
if the nearer one lies within $M h^2/8$ of it. $M$ is the larger of twice the largest second
difference over the coarse grid and an analytic value: each tilted regression
$\operatorname{expit}(\operatorname{logit} \bar{Q} + m\gamma)$ has second derivative at most
$m^2/(6\sqrt{3})$ in $\gamma$, weighted by the share not observed at the starting fit and doubled for
the targeting step. The analytic value is not a bound, because the targeting step solves the
regression and the missingness mechanism again at each $\gamma$: on fits of 200 to 300 rows with
half the outcomes missing, the measured curvature exceeded it by 2 to 230 times.

Intervals are visited outward from $\gamma = 0$, and none farther than a
crossing already found is refined. The point search solves each tilt without forming its interval.
`tests/unit/test_tipping_search.py` checks the answer against the previous dense 1,025-point search
on six laws, and puts two crossings inside one coarse interval with mutation controls (X176-F4).

For binary point means, differences and ratios at $\gamma=0$, the
[missing-outcome allowance](inference.md#binary-risks-with-missing-outcomes)
comes from the original solve in each split. At nonzero tilt this allowance does
not apply. Standard errors and limits can therefore jump at zero even when the
point estimate varies continuously. A change of interval inclusion across this
jump need not correspond to a limit equal to the null.

The tilt applies $\gamma$ on the logit of the outcome scale that the fit uses.
A binary outcome uses that scale directly.
A continuous outcome maps onto $[0, 1]$ through the declared `q_bounds`.
Without `q_bounds`, `OutcomeScaler.from_outcome` takes the observed range and widens it by 10% on each side.
Declare `q_bounds` to fix what one unit of $\gamma$ means for a continuous outcome.

Away from $\gamma = 0$ the curve has two constructions. The arm means, their contrasts, `att`,
`atc`, `rr`, `or`, `ey_obs`, `par` and `paf` are re-targeted at each $\gamma$, as
[targeted missingness tilt](#targeted-missingness-tilt) states. A regime mean or contrast, an MSM coefficient, and every parameter of a fit
that the targeted tilt excludes publish a plug-in value instead. `_tilted_value` reuses the
targeted $\bar{Q}^*$ of the $\gamma = 0$ fit and the untargeted mechanism $\pi$, and does not
target again. $\bar{Q}^*$ solves the missing-at-random score and not the tilted one, so with
data-adaptive learners the plug-in can carry a first-order bias.

This is a retarget operation and not a refit.

The tilt re-mixes each reported parameter in the table below. Each row repeats the arithmetic of
the target that reported the parameter on the tilted regressions, so each curve passes through
the reported estimate at $\gamma = 0$. $\bar{Q}_\gamma(a, W)$ is the mixture above, and
$\gamma_a$ is the tilt of arm $a$.

| parameter | point curve at $\gamma$ | spread at $\gamma \neq 0$ |
| --- | --- | --- |
| an arm mean, a contrast, `att`, `atc` | the same functional of the re-targeted $\bar{Q}_\gamma(a, W)$ | `std_err` and the interval from the tilted curve |
| `rr`, `or` | the ratio of two re-targeted tilted arm means | `std_err` on the log scale, from the tilted curves by the delta method |
| `ey_obs` | $P_n[\pi(A, W)\,\bar{Q}(A, W) + \{1 - \pi(A, W)\}\,\operatorname{expit}\{\operatorname{logit}\bar{Q}(A, W) + \gamma_A\}]$ at the re-targeted $\bar{Q}$ and $\pi$ | `std_err` and the interval from the tilted curve |
| `par`, `paf` | the tilted `ey_obs` and the tilted reference-arm mean | from the two tilted curves, `paf` by the delta method |
| a regime mean or contrast | the plug-in $P_n[\sum_a g^\star(a \mid W)\,\bar{Q}_\gamma(a, W)]$ | the reported standard error centred on the tilted point, under `plugin_std_err` |
| an MSM coefficient | the plug-in projection of $\bar{Q}_\gamma(a, W)$ onto the working model, with its design, weights and link | as above |

The `plugin_` spread of the last two rows, and of every row of an excluded fit, is a diagnostic
and not a confidence interval. The reported influence curve is the missing-at-random curve, and
the tilted parameter has its own. At $\gamma = 0$ each row publishes the fit's own spread. A
frame that sweeps both kinds of row carries both sets of columns, with NaN where a row has no
value. `missingness_tilt()` returns a `MissingnessTilt`, whose `to_frame()` gives that frame and
whose `summary()` prints one table per estimand. The final `interval_status` column marks
the fit's interval at zero as `original` and any diagnostic spread as `diagnostic`, even
at zero. For each nonzero shift with a targeted interval, the evidence for that estimand
and shift determines whether it reads `targeted` (covered) or `targeted_descriptive`
(outside the evidence). The object's `descriptive` lists the latter pairs.

The `ey_obs` row reads the natural-course fluctuation at the received arm, and the mechanism at
that arm. It replaces the observed $\Delta Y$ by its regression $\pi \bar{Q}$. That form and
$P_n[\Delta Y + (1 - \Delta)\bar{Q}_\gamma(A, W)]$ estimate one functional. Only the regression
form passes through the reported estimate at $\gamma = 0$, because targeting solves the weighted
residual equation and not the unweighted one.

`tests/unit/test_missingness_tilt_part_g.py` checks each plug-in row against the reported
estimate at $\gamma = 0$ to `rtol=1e-12`, and against a hand computation at $\gamma = 1$. Two
mutations move the plug-in: a mechanism that tilts the observed rows too, and a mechanism that
tilts no row. A two-arm saturated MSM matches the arm-mean contrast. An MSM with an effect
modifier matches a stacked weighted least squares. The same file checks that the re-targeted
`rr`, `or`, `ate`, `par` and `paf` equal the arithmetic of the re-targeted arm and
natural-course means.

`tipping_gamma(use_ci=True)` follows the confidence limit of the targeted tilt, so it answers for
every row the targeted tilt covers. It refuses a regime mean, an MSM coefficient and every row of
an excluded fit, because their spread off $\gamma = 0$ is a diagnostic.
`tipping_interval_refusal` gives the sentence, and the argument-aware capability row quotes it.
The default point search answers for every row.

The interval search returns the crossing nearest 0 on either side. A returned $g$ therefore also
claims that no limit crosses nearer 0, so it speaks for every $\gamma$ of the search between
$-|g|$ and $|g|$, and `None` speaks for the whole search. The value is licensed only when
[each interval in that span](#targeted-missingness-tilt) is: a fit the study covers, 95% limits,
a span inside $[-1, 2]$ and an eligible starting estimate. The default search runs from $-8$
to 8, so a result of `None` there is descriptive, and a crossing at 1.5 is descriptive unless
`search=` starts at $-1$ or above. A returned 0 reads the fit's own interval alone and carries no
qualification. The function returns a number, so the combined report's row gives the reading.

`fit_wide_tilt_refusal` holds every refusal that no argument lifts. `missingness_tilt()` and
`tipping_gamma()` raise its sentence first, and both capability rows quote it. The table is
ordered, and each rule assumes that the rules above it passed.

| order | rule | refuses | row status |
| --- | --- | --- | --- |
| 1 | `riesz_tmle` | a regimen `riesz_tmle` fit, or a point one with a missing outcome. A direct or provided representer has no missingness mechanism to tilt, and the analytic adapter waits on [R2](../roadmap.md#r2-evidence-gated-riesz-catalog-expansion) | `unavailable` |
| 2 | `longitudinal` | a longitudinal result | `unavailable` |
| 3 | `adaptive_iptw` | an `AdaptiveIPTW` fit, which has no outcome regression to tilt | `unavailable` |
| 4 | `learned_rule` | a learned-rule fit, which refuses missing outcomes before any learner. [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) holds that refusal | `unavailable` |
| 5 | `missing_outcome` | a fit with no missing outcome | `not_applicable` |
| 6 | `continuous` | a continuous dose | `unavailable` |
| 7 | `incremental` | an incremental fit | `unavailable` |
| 8 | `tiltable_parameters` | a fit that reports no parameter of the first table | `unavailable` |

On a composite fit with a missing treatment and a missing outcome, the tilt re-mixes the targeted
regression with the response mechanism $\pi(a, W) = P(\Delta = 1 \mid A = a, \Delta_A = 1, W)$.
Both are defined there, so the formula does not change. The tilt holds the treatment-missingness
condition fixed: it moves the outcome's recording away from missing at random and leaves the
treatment's recording at it.

A bare `tipping_gamma()` searches a reported `ate`. On a fit with several tiltable parameters and
no `ate` it reads `deferred` and requires `estimand`, and the free function raises the same choice. On a fit whose resolved parameter is a level it reads `deferred` and requires
`null_hypothesis`. `tests/unit/test_attributable_mar_capabilities.py` checks the natural-course rows.

The omitted-variable bound also answers on a fit with a response mechanism, with a joint strength
over the treatment and response mechanisms
([second mechanisms and strata of the bound](#omitted-variable-bounds-robustness-value-benchmark-and-contours), under the omitted-variable bounds). The two analyses
answer different questions. The tilt moves the recording of the outcome away from missing at
random. The bound measures an omitted confounder. `TestTheTiltRowsReadTheCallsPredicate` in
`tests/unit/test_capability_row_predicates.py` checks the tilt rows.

The curve is a point-estimate sweep, so a selector-based C-TMLE fit receives all of it. Only the
three spread columns read an interval that those paths refuse. Such a fit therefore receives
`plugin_std_err`, `plugin_interval_lower`, and `plugin_interval_upper` in place of `std_err`,
`ci_lower`, and `ci_upper`, which is the swap the truncation curve above already makes.
`tipping_gamma()` keeps its default point-estimate search on that fit, and refuses `use_ci=True`
there because a `CTMLE` fit keeps the plug-in diagnostic off $\gamma = 0$.
[Collaborative TMLE](collaborative-tmle.md) states the refusal these columns come from.

### Targeted missingness tilt

Tilted `par` and `paf` use a skew-widened $t$ on the identity scale. Each tilt
recomputes its slopes and the outcome residuals of both solves. The response residual
gives no credit for outcome variation. The slope of the tilted mean in the arm
regression multiplies the mass and both loads. On the same cuts, compare its reach
with the exact change in the tilted mean from 0 to $q$ or from 1 to $1-q$, with
$q=1-(\alpha/2)^{1/m}$ for $m$ followers. An empty cut allows a change of one.

For a binary outcome also move both reported means. Write
$M_t(x,p)=px+(1-p)\operatorname{expit}(\operatorname{logit}(x)+t)$,
with endpoints fixed. Let $F$ be the tilted risk in the reference solve and
$D$ the tilted risk at received treatment in the natural solve. Each uses
its own updated response probability, $P_B$ or $P_O$, so $B=\sum u F$
and $O=\sum u D$ for normalized weights $u$.

Use the [same orders and whole ties](inference.md#small-sample-scale) as at zero.
For arm $a$, use its shift $t$, reference indicator $J$ and received-arm
indicator $K$. Try $T=q$ after zeros, $1-q$ after ones and both endpoints
separately if empty. On each qualifying prefix compute

$$
B'=\operatorname{clip}_{[0,1]}\left(B+\sum uJ[M_t(T,P_B)-F]\right),\qquad
O'=O+\sum uK[M_t(T,P_O)-D].
$$

For PAR use $|(O'-B')-(O-B)|$, even at $O'=0$. For PAF use
$|B/O-B'/O'|$. Skip just the fraction candidate if its denominator is at most
eight floating-point steps at the largest original, removed or inserted natural
risk, or its change or variance overflows. A positive denominator near zero
can still give a very wide interval.
After a large tilt, if the few responders all agree, a very wide interval gives no useful
information about the change (in our examples the median width reached about five times
the largest possible change).

Take the largest of the three reaches per arm, divide by the reference quantile,
square and subtract the joint outcome variance credit once. Keep positive additions.
Repeated fits combine the adjusted split variances before applying the fit's leverage
correction.

This sensitivity calculation gives no simultaneous guarantee over selected
prefixes. It restores limits previously hidden for few responders. Mixed
prefixes, even one success and one failure, get no replacement. With weak
overlap (`poor_overlap`), intervals can still miss. Check response counts and
validate the regressions for the data at hand.

A [study](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x399.md), declared
before the registered run, measures the coverage of pointwise 95% intervals at $\gamma=2$ with
2,000 rows per sample. In each law except `ordinary` one or two groups seldom respond. A restored
interval is one that the earlier rule withheld.

| law, samples | PAR, all | PAR, restored | PAF, all | PAF, restored |
| --- | ---: | ---: | ---: | ---: |
| `ordinary`: 65% of the group responds, 4,000 | 95.6% | none | 96.1% | none |
| `few`: about two treated responders, 12,000 | 97.9% | 99.3% | 97.3% | 99.1% |
| `ref_p2`: about two untreated responders, 12,000 | 99.8% | 99.8% | 99.9% | 100.0% |
| `extrap`: about one responder, 12,000 | 98.9% | 98.9% | 98.9% | 99.0% |
| `multi_logit`: two such groups, five folds, 4,000 | 91.9% | 91.0% of 500 | 95.3% | 92.4% of 489 |
| `multi_tree`: the same with an outcome tree, 4,000 | 89.8% | 93.8% of 373 | 93.8% | 95.0% of 360 |

These requirements were declared, and all hold:

- In the first four laws, the lower end of the two-sided exact 99% binomial interval reaches 92%
  for both targets, over all samples and, except in `ordinary`, over the restored ones.
- In `multi_logit`, the restored intervals of both targets cover at least 90%.
- Three controls that switch off a part of the rule miss the 92% line over all samples and over
  the restored ones: one for the PAR and two for the PAF.

The other numbers are descriptive: `multi_logit` over all samples, everything in `multi_tree`,
and the groups of samples below. The study does not change what a user sees. Every PAF here, and
18,700 of the 48,000 PAR estimates, has the status `targeted_descriptive`.

The averages hide weak corners. The next table splits the samples by what the responders of the
small groups showed. In the two `multi` laws it pools both small groups, so "both outcomes" can
mean one outcome in each.

| law | small groups showed | samples | PAR covers | PAF covers |
| --- | --- | ---: | ---: | ---: |
| `few` | both outcomes | 3,365 | 93.0% | 91.0% |
| `extrap` | both outcomes | 89 | 8 samples | 0 samples |
| `extrap` | one responder, with the outcome | 47 | 0 samples | 0 samples |
| `multi_logit` | both outcomes | 2,253 | 85.6% | 91.6% |
| `multi_tree` | both outcomes | 2,221 | 81.7% | 88.7% |

In these rows every miss in `few` and `extrap` lies above the truth. In `extrap` the earlier rule withheld all 47
intervals of the third row. The new rule shows them, and every one misses. In `multi_tree` the PAR
misses lie above the truth in 313 samples and below it in 94.

In 26 of the 4,000 `multi_tree` samples the tree puts the natural risk at about $10^{-9}$, while
the risk under the reference arm is 0.057 to 0.088. The PAF divides by the natural risk. Its
estimates there run from $-8.8\times10^7$ to $-5.7\times10^7$, with median limits of
$-7.2\times10^{14}$ and $7.7\times10^{14}$ and a largest limit of $1.1\times10^{17}$. Such an
interval covers, but gives no information.

[`sensitivity/_tilt_targeting.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/sensitivity/_tilt_targeting.py)
holds the estimator. For an arm mean
$\psi_\gamma(a) = E_W[\pi_a \bar{Q}_a + (1 - \pi_a) h_a]$, with
$h_a = \operatorname{expit}(\operatorname{logit} \bar{Q}_a + \gamma_a)$, the efficient influence
function is

$$
D_a = m_a - \psi_\gamma(a) + \frac{\mathbb{1}\{A = a\}}{g_a} R_a, \qquad
R_a = \frac{\Delta\,\kappa_a (Y - \bar{Q}_a)}{\pi_a} + (\bar{Q}_a - h_a)(\Delta - \pi_a),
$$

with $m_a = \pi_a \bar{Q}_a + (1 - \pi_a) h_a$ and
$\kappa_a = \pi_a + (1 - \pi_a) h_a (1 - h_a) / \{\bar{Q}_a (1 - \bar{Q}_a)\}$. The outcome
residual is weighted by $\kappa_a$, and the curve gains the mechanism term
$(\bar{Q}_a - h_a)(\Delta - \pi_a)$. Both reduce to the missing-at-random curve only at
$\gamma = 0$.

The update starts from the fit's targeted $\bar{Q}^*$ and its bounded mechanism $\pi$, and
fluctuates both on the logit scale: $\operatorname{logit}\bar{Q} \mathrel{+}= \varepsilon\, b\,
\kappa / \pi$ and $\operatorname{logit}\pi \mathrel{+}= \varepsilon\, b\,(\bar{Q} - h)$, with one
coefficient per column $b$ shared by the two submodels. Newton steps on the summed weighted log
likelihood run until every column's score is below the fit's `tol` relative to its scale. The
derivative of the summed loss in a column's $\varepsilon$ is the weighted sample mean of
$b\,\mathbb{1}\{A = a\}\{\Delta\kappa_a(Y - \bar{Q}_a)/\pi_a + (\bar{Q}_a - h_a)(\Delta - \pi_a)\}$,
which is that column's full residual block $b\,\mathbb{1}\{A = a\} R_a$. Solving it, with the
plug-in $\psi$ centring $m_a - \psi$, gives $P_n D = 0$, so the tilted estimating equation holds.

Sharing the coefficient keeps the curve continuous at $\gamma = 0$, where the mechanism covariate
vanishes: a coefficient of its own would solve the mechanism score along that vanishing direction
at every $\gamma \neq 0$, and the estimate would jump. At $\gamma = 0$ the row is the reported
estimate by construction. The fit's $\bar{Q}^*$ solves the score only to the fit's own stopping
rule, so near $\gamma = 0$ the solve may still take steps, and the row moves by about the score
that rule left.

| target | columns $b_{j,a}(W)$ | curve |
| --- | --- | --- |
| arm means | $\mathbb{1}\{a = j\} / g_j$, one column per arm | $D_a$ |
| `att`, `atc` of arm $k$ against $r$ among arm $c$, share $p$ | $g_c / g_k$ at $k$ and $-g_c / g_r$ at $r$ | $[\mathbb{1}\{A = c\}(m_k - m_r - \psi) + g_c\{\mathbb{1}\{A = k\} R_k / g_k - \mathbb{1}\{A = r\} R_r / g_r\}] / p$ |
| `ey_obs` | 1 at every arm | $m_A - \psi + R_A$ |

A contrast is the difference of two arm curves. `rr` and `or` use the delta method on the log
scale, `par` is the difference of the `ey_obs` and reference-arm curves, and `paf` uses the delta
method on the fraction scale. Observation weights multiply each curve, and `id=` gives the cluster
variance. `repeats=` combines the draws by the median rule of the fit's own report. On a
stacked cross-fitted fit the update runs on the stacked out-of-fold predictions. Under
`cv_evaluation=True` the update uses the fit's fold-normalised weights and, for `att` and `atc`,
each validation fold's share of the conditioning arm, and the report is the equal average of the
fold plug-ins with the cross-validated variance, which is the fit's own fold-evaluated
construction.

The tilted parameter is not doubly robust in $\bar{Q}$: $h_a$ reads $\bar{Q}_a$ directly, so a
wrong outcome regression moves the tilted target even with a correct $g$ and $\pi$. The interval
therefore needs consistent $\bar{Q}$, $g$ and $\pi$ with the usual product-rate condition, and it
inherits no one-wrong-nuisance guarantee. The table lists the fits that keep the plug-in
diagnostic, with the reason each gives.

| fit | reason |
| --- | --- |
| `DRTMLE`, or a fit with `solved_corrections` | the tilted parameter is not doubly robust in $\bar{Q}$, so no tilted interval can inherit the fit's one-wrong-nuisance guarantee, and a plain tilted TMLE from its nuisances would claim less than the fit's label implies |
| `CTMLE`, every strategy | a collaborative fit estimates $g$ only as far as the missing-at-random parameter needs, and that this suffices for the tilted parameter, whose clever covariates read the tilt, is not shown |
| any other estimator than `TMLE` | no targeted tilt is derived from its nuisances |
| a composite missing-data route (a missing treatment too) | the tilt is defined on the outcome-missingness mechanism alone |
| a fit with an intermediate | no targeted tilt is derived for a controlled direct effect |

`tests/unit/test_missingness_tilt_targeted.py` checks the estimator. On a discrete law the
curve's mean is zero and its Gateaux derivative matches the numerical one at three values of
$\gamma$. Two mutations break that check: $\kappa = 1$, and a curve without the mechanism term.

At $\gamma = 0$ the targeted tilt equals the reported estimate and standard error in sample, on
a stacked cross-fitted fit, under repeats, under `cv_evaluation=True` with and without weights,
and for the natural-course targets. The curve is continuous across $\gamma = 0$. The update
solves the score for a flexible and for a wrong outcome regression, and the untargeted start does
not. On a law with 5,000 units per arm, no prognostic covariate, $\bar{Q} = 0.1$, $\pi = 0.3$ and
$\gamma = 2$, the published standard error is the delta-method value 0.0174, 2.2 times the
missing-at-random standard error of 0.0078 that the tilt published as an interval before
CDR-001.

The registered study [`missingness-tilt-inference`](method-evidence/missingness-tilt.md) measures
these intervals at $\gamma \in \{-1, 1, 2\}$ and registers the 17 `missingness_tilt_interval`
rules of `_tilt_rows()`. The rows cover binary outcomes only, because each scope names the
outcome family `binomial`, so the tilt interval of a continuous outcome reads descriptive. They
also need `TMLE`, two arms and $n \ge 1000$, and they cover the in-sample, stacked cross-fitted,
fold-evaluated and weighted fits that the study measured. An in-sample fit needs learners in the
Donsker classes.

The study ran correctly specified GLMs. Another treatment or response model is
covered under the product-rate condition, which no cell measured. An outcome model with [no column
count](#learners-with-no-column-count), such as a tree or the default library, is not covered. Every other fit, `atc`, `or` and `paf` among them,
prints its interval as descriptive.

On a fit that a row covers, each interval has its own reading, by its $\gamma$ and its level.

| interval | reading |
| --- | --- |
| $\gamma = 0$ | none. The row is the fit's own estimate, and its own conditions apply |
| $\gamma \in \{-1, 1, 2\}$ at 95% | licensed by the study's own cells |
| another nonzero $\gamma$ in $(-1, 2)$ at 95%, on an eligible estimate | licensed by interpolation between the cells |
| the same $\gamma$, on an ineligible estimate | descriptive |
| $\gamma < -1$ or $\gamma > 2$, so $-2$ and $-1.5$ of the default grid | descriptive |
| any nonzero $\gamma$ at another level | descriptive |
| any nonzero $\gamma$, $-1$, 1 and 2 included, on an in-sample fit whose outcome model is past the [width limit](inference.md#width-of-an-in-sample-outcome-model) or could not be checked against it, except the studied design below | descriptive |
| any nonzero $\gamma$, on a fit with more covariates for its rows than the study ran, or a model with more columns for them, or one whose columns cannot be counted | descriptive |
| any nonzero $\gamma$, on a fit whose outcome model has [no column count](#learners-with-no-column-count) | descriptive |
| any `arm_gamma`, with equal multipliers too | descriptive. No cell gave a direction |

*Covariates and columns.* Every row caps $p/n$ at 0.002, $p^2/n$ at 0.004 and $d^2/n$ at 0.025, the
values of its cells, with $p$ the covariates and $d$ the most covariate columns that a nuisance model
builds. That allows 2 covariates at 1,000 rows, 6 at 10,000 and 14 at 50,000, and all pairwise
products of 4 covariates at 10,000 rows.

The tilted parameter is not linear in $\bar{Q}$, so its error keeps the term
$-(1 - \pi)\,h''(\bar{Q})(\hat{Q} - \bar{Q})^2/2$ beside the usual products, with
$h(q) = \operatorname{expit}(\operatorname{logit} q + \gamma)$. In standard errors it grows as
$d/\sqrt{n}$. Out of fold it moves the estimate up for $\gamma > 0$ and down for $\gamma < 0$, and in
sample the other way. With the study's outcome model and 20 covariates at $n = 4{,}000$, the
cross-fitted 95% interval of `ey1` at $\gamma = 2$ covered 0.90 in simulations. At the caps, with
$n = 100{,}000$, its bias was 0.03 standard errors, as in the cell. The summary, the figure and the
tipping row of the combined report name this cause.

*Between the cells.* At each fixed $\gamma$ the targeted tilt solves the efficient influence curve
of its own functional, so its interval is pointwise valid under the conditions above. The curve,
the update and the interval are smooth in $\gamma$, and the study measured both ends of the range
and one value inside it. No registered cell measured another value. On the study's law, the excess
kurtosis of each target's influence curve stays at or below its largest value at the three cells
at every step of 0.05 in $[-1, 2]$, and so does the absolute skewness, except for the unweighted `att` (0.611
against 0.585) and `par` (0.582 against 0.571).
`tests/unit/test_missingness_tilt_interval_registry.py` computes both from the law by quadrature,
without simulation. That is a property
of one law, and it does not measure coverage.

*Why the starting estimate matters.* As $\gamma$ tends to 0 the tilted interval tends to
the fit's own. The study has no cell there. A tilt at 0.05 cannot claim stronger evidence
than the row at 0. The same restriction applies to every unmeasured value in the range.
A measured $\gamma$ rests on its own cells but still needs the width check.

*Why the width reaches every $\gamma$.* An in-sample outcome model with too many columns shrinks
its training residuals, and the tilted influence curve reads those residuals at every $\gamma$, as
the curve of the estimate itself does. See the [width check](inference.md#width-of-an-in-sample-outcome-model).

*The studied design past the limit.* The study's own fits have 3 columns within an arm. On 1.5% of
its 8,400 unweighted draws of 1,000 rows the arm with the fewest events holds fewer than the 37.5
that the limit asks for, and its cells passed with those draws in them. So a measured $\gamma$ keeps
its license with at most 3 columns within an arm and at least 34 effective events as the fit
prints them. More than 99.5% of those draws hold as many. A weighted fit takes the same floor. A fit
with a second count past its limit, such as the columns of the whole model per event, does not keep
the license, because no draw of the study had one.
`tests/unit/test_missingness_tilt_interval_registry.py` counts the events of 2,000 draws, and checks
the rule on a fit of each kind.

*Outside the range.* Above 2 the influence curve's tails grow fast: the excess kurtosis of `ate`
at $\gamma = 5$ is more than ten times its largest value at the three cells. Below $-1$ no cell
bounds that side. The range is signed, because the outcome's mean is not one half and a tilt of
$-2$ is not the mirror image of a tilt of 2.

*Another level.* Coverage at 95% and an SE ratio near 1 do not determine the coverage at 80% or
99%, which depends on other quantiles of the studentized estimate.

`MissingnessTilt.readings` holds the reading of each interval, and `MissingnessTilt.descriptive`
lists the `(estimand, gamma)` pairs that no study licenses. The numbers print either way. The
summary, the figure and the combined report name every cause that holds.

### The scope rule

A point-treatment sensitivity formula is not reused on longitudinal data. A longitudinal fit runs
a sensitivity operation only where a longitudinal derivation exists: the
[E-value](#e-value) of two static-regimen risks of a `TimeToEvent` fit or of the two arms' risks of
a `ContinuousSurvivalTMLE` fit, and the
[simulated common-cause surface](#simulated-common-cause-stress-surface) under its time-fixed
latent. The omitted-variable bound, the marginal sensitivity model bounds and the missingness tilt
report `unavailable` with the reason the fit's capability row declares, and the E-value of any
other longitudinal fit does the same. Stagewise support, scores, and nuisance loss are available
longitudinally, because each has its own derivation.

Tan (2025) derives population sensitivity bounds for binary, static longitudinal strategies, but
no sample estimator for them. [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation)
states the contracts that source leaves open.

On a [replicate-weight design](replicate-weights.md), each limit reads the replicate variance of
its bound or tilted point. A fit with `replicate_variance="refit"` reports no omitted-variable
limit, marginal sensitivity limit, truncation-curve interval or tilt limit, and gives
`inference_gap` instead, because each such limit would need one refit per replicate column at
every point ([F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals)). The default
linearized variance reports them.

## Refutation and simulation you run

These fit new models. They cost what a fit costs, multiplied by the number of draws.

### Refutation operations

**Why.** A diagnostic reads the fit you have. A refuter constructs a case whose answer is known and
checks that the workflow returns it.

**What each tells you.** [`validation/refute.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/refute.py)
ships the operations in the table below, one row each. The negative-control outcome and the
future-treatment control test a design, and the negative-controls subsection below states their
boundaries; the others test the implementation. Each operation prints a statistic against a stated
reference. It prints `passed` or `failed` only where the evidence registry covers the fit, and
`no pass or fail` otherwise. `summary()` gives one row per test, the statistic behind each
reading, and one note per test with its purpose, its conditions and its rung in words.

| refuter | what it does | statistic and reference | what it tests |
| --- | --- | --- | --- |
| `placebo` | permutes the treatment column and refits. A dose whose declared support is a function moves each dose's position within its band instead (below) | one-sample t of the deviations from the exact null, on R - 1 degrees of freedom | the pipeline, not the data |
| `random_common_cause` | adds an irrelevant covariate and refits | the paired shift against the original fit, in standard errors | how far the learners move when a noise column joins the adjustment set |
| `subset` | refits on random subsamples; a tuple `subset_fraction` refits at each fraction (the ladder below) | the scatter ratio rho against `SE * sqrt((n/m - 1) * n/(n - 1))`; `(R - 1) * rho^2` follows a chi-square law on R - 1 degrees of freedom | the reported standard error is the right size |
| `negative_control_outcome` | refits on an outcome the treatment cannot affect | the control refit's own Wald test of the exact null, on its interval scale and reference distribution (a few-cluster t, `tests/unit/test_refutation_reference.py`) | the design, under the control assumptions the paragraph below states |
| `dummy_outcome` | draws an outcome independent of `W` and `A` and refits | bias, standard-error ratio, and coverage against equivalence bands | outcome replacement and the full estimator pipeline |
| `simulated_outcome` | draws `Y` from a declared mean `m(a, W)` and refits | the same three readings, against the exact truth of the target | adjustment and treatment terms in the full pipeline |
| `plasmode` | resamples units, draws `A` from a frozen treatment model, draws `Y` from `m(a, W)`, and refits | bias, standard-error ratio, and coverage against the same bands | operating characteristics on a law fitted to resemble the data |
| `reassignment` | keeps the rows, covariates and outcomes, draws `A` from a cross-fitted propensity model of the real treatment, imputes the other arm's outcome by a reference effect, and refits | bias, standard-error ratio, and coverage against the exact finite-sample truth, with intervals widened by the first-order withheld variance `U_n`; a confident fail or nothing, never a pass | operating characteristics on a law that keeps the real outcomes (below) |
| `bootstrap_measurement_error` | bootstraps, perturbs declared adjustment variables, and refits; each copy of a unit keeps the unit's original fold | how far the estimate moves from the original; no verdict | stability under the declared measurement error |
| `bootstrap_stability` | bootstraps units that keep their original folds and seeds, and refits | the spread, and the shift of the mean against the original fit; no verdict | how far the estimate moves under resampling |
| `future_treatment` | fits a point-treatment TMLE of a declared control `C` on the longitudinal treatment at node `t + 1`, adjusted for the history | the control fit's own Wald test of the exact null, as for the negative-control outcome | the design: no unmeasured confounding of the later treatment, under the control conditions the negative-controls subsection below states |

On a [replicate-weight design](replicate-weights.md), `bootstrap_measurement_error` and
`bootstrap_stability` refuse with `invalid_declaration`. Each draws rows with replacement, and a
duplicated row would carry its replicate weights twice, so the columns would no longer describe
the design.

**The placebo on a sampling design.** A two-phase fit permutes the recorded treatment among the
phase-two rows and keeps every phase-one fill; phase two is selected on phase-one data, so the
placebo is independent of $(W, Y)$ under the design weights. A case-control fit permutes the whole
column. Its weights read only the outcome (and the matched set and matching level in design II),
never the treatment, and the permutation does not depend on the data, so
$E_w[Y \mid A', W] = E_w[Y \mid W]$ under the weighted law and every contrast is exactly 0. A
permutation within outcome strata would keep $P(A' \mid Y) = P(A \mid Y)$, the crude association,
and one within matched sets leaks through each unit's own treatment when the adjustment set holds
more than the matching variable. The exact-law witnesses are
`TestRefutations` in `tests/unit/test_case_control.py`.

The placebo reads an MSM coefficient of a point treatment against its value under the placebo
law. The table names the two cases. The code reads the case from the realised design and weight
arrays.

| case | reference | reading |
| --- | --- | --- |
| identity link, and the coefficient is 0 for every function of the covariates | exactly 0 | the `t` rule |
| any other coefficient, weight, or link | the projection of the fitted regression `sum_a g(a given W) Qbar(a, W)` | descriptive, with no verdict |

A product weight and a tensor design whose arm factor holds an intercept give the first case. The
`TestMSMPlacebo` witnesses in `tests/unit/test_refutation_gate.py` enumerate a finite law for each
case.

**The band-rank placebo.** A declared support `Support(lower, upper)` with a callable bound gives
each unit its own band `[L(h), U(h)]`. A plain permutation ignores the receiving unit's band, so
`refute()` draws each dose's position within its own band and maps it into the receiving unit's
band. The refit then meets the same declared support as the fit. Source:
[`validation/_band_placebo.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_band_placebo.py).

| band on the rows that record a dose | position `u` | placebo dose |
| --- | --- | --- |
| both bounds finite | `(A - L) / (U - L)` | `L' + u (U' - L')` |
| only the lower bound finite | `A - L` | `L' + u` |
| only the upper bound finite | `U - A` | `U' - u` |
| zero width | none: the row keeps its bound and gives no position | `L'` |
| a declared atom | the atom | the atom |

The primed bounds are the receiving unit's, read on the frame that the refit reads. A point dose
reads its covariates. A vector component reads the covariates, the donor's categorical components,
and the placebo doses of the components before it.

The positions are a permutation (or an i.i.d.
draw with `placebo_mode="draw"`) of the position column. They are independent of every
non-treatment variable, and the placebo dose is a function of the unit's own frame and its
position. So `E[Y | A', W] = E[Y | W]` on the pooled placebo law, and every policy contrast is
exactly 0. A support with constant bounds keeps the plain permutation, bit for bit.

The placebo dose can still depend on the covariates through the band, so the report does not call
it independent of them. It says how the draw places a dose, which differs between one dose, a
vector, a panel, and a panel whose doses are constant within clusters. It adds that a rejection can
also show a treatment model that cannot follow a band.

`refute()` draws every placebo data set first and runs the refit's own declaration checks on each.
A draw that a check refuses stops the call before any refit, with the check's reason code. Each checked data set is
then dropped and drawn again, identically, from the recorded generator state at its refit, so
the test holds one data set at a time. A declared support must therefore be a function of the
frame it reads: a bound that kept state between calls would give the refit a different placebo
data set from the one the checks passed.

The support check also runs with every row at the smallest and the largest pooled position. On a panel with up to four banded
nodes, it runs at each combination of the two extremes across the nodes. A regimen with a tuned cap or a fitted policy gets the
per-draw check only.

The banded placebo prints a verdict only on the two configurations of the
[band-rank placebo study](method-evidence/refuter-calibration-band.md). The original fit and every
placebo refit must each use a classifier to estimate the density ratio. With `ratio=None`, the
fit normally selects a classifier for these policies, but setting `density_bins` selects conditional
density estimation. If any fit used conditional densities or `refute()` cannot verify the method
for any fit, including a refit read from a checkpoint, it reports the numbers without a verdict.

Both cells measured one classifier for the density ratio, a logistic regression on
quadratic terms and the policy's breaks. The scope does not name the classifier, so a fit inside it
that uses another one also gets the verdict. That extension holds under the product-rate
condition, which no cell measured. A ratio of conditional densities is another method rather than
another classifier, and no cell ran it. You
[choose and check your learners](../user-guide/methods-learners.md#choosing-and-checking-learners)
even when the placebo gives a verdict.

| case | `refute()` | reason code |
| --- | --- | --- |
| a bound finite on some rows and infinite on others, or both bounds infinite on every row | refuses | `implementation_gap` |
| a declared atom outside the band of a row that records a dose | refuses | `implementation_gap` |
| an atom or a zero-width band on a banded vector component | refuses | `implementation_gap` |
| a callable bound that is not a row-wise function of its frame, such as a closure over the observed dose | refuses | `invalid_declaration` |
| a policy that leaves the band on a placebo draw, or at a pooled extreme position | refuses, naming the draw | the refusal of the check |

`tests/unit/test_band_placebo.py` enumerates all 720 permutations of a six-row law whose band
reads `W` in its location and its width. The pooled law gives `E[Y | A', W] = E[Y | W]` within
`1e-12`. Its mutation controls are a draw that reads `Y`, and the permutation restricted to
in-band raw doses, which keeps a row's own dose with probability above `1 / n`.

The plasmode follows Franklin et al. (2014). Each draw takes `n` units from the empirical law of
`W`. It draws `A` from the known mechanism of the fit, or from a logistic model fitted once.

A model with more than two arms is multinomial. A two-arm model is clipped to the `g` bounds of
the fit, or to `[0.01, 0.99]` when the fit records none. A multi-arm model floors each
probability at the lower bound and renormalizes each row. The report prints the smallest arm
probability.

The plasmode draws `Y` from the `simulated_outcome` declaration, with the covariate term
standardized on the original data. The truth is a finite sum over the `n` support points, so all
three readings have an exact reference.

The plasmode draws each observation process of the fit from a frozen logistic model with the
same clip. The table lists the models.

| fit structure | plasmode draw | truth |
| --- | --- | --- |
| missing outcome | `Delta*` given `(W, A*)` | unchanged: the outcome is missing at random given `(W, A)` |
| missing treatment | the recording indicator given `W`. The treatment model is fitted on the recorded rows | unchanged |
| intermediate | `Z*` given `(W, A*)` | the contrast at the declared value of `Z` |
| clusters | whole clusters with replacement. Each drawn copy gets its own cluster id | unchanged: each support point has expected count 1 in a draw |
| baseline strata | each unit keeps its stratum | the sum over the support points of the stratum |

A Gaussian process with `cluster_sd > 0` adds one mean-zero intercept to each drawn cluster, so
no truth changes. The plasmode refuses weights, because rows drawn from the unweighted
empirical law that keep their weights describe a mixed law. It also refuses a fit with two of the
three observation processes, because each frozen model reads `(W, A)` only.
`tests/unit/test_plasmode_refutation.py` holds the witness and a mutation that keeps `W` fixed.

#### Counting the refits before they run

`cleverly.validation.planned_refits(result, **refute_keywords)` and
`result.diagnostics.planned_refits(**refute_keywords)` return a `PlannedRefits` record: for each
requested test, its draws, its refits, and the learner fits and base-estimator fits those refits
make. The call takes exactly `refute()`'s keywords and runs the same preflight function
(`_refute_preflight`), so a request that `refute()` refuses before its first refit raises the same
record. It fits no learner and caches nothing. Each refit is counted by the estimator's own refit
preview, the one `refit_plan` uses
([`validation/_planned_refits.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_planned_refits.py)).

| test | refits | count |
| --- | --- | --- |
| `random_common_cause` | `R`, plus `R` at child seeds with `seed_spread=True` | as exact as the estimator's own refit preview (`refit_plan`) where the fit's seed is known; the noise column changes no fold |
| `negative_control_outcome`, `future_treatment` | 1 | as above, plus the two least-squares fits of the control's residual check where it runs |
| `placebo`, `subset`, `bootstrap_stability`, `bootstrap_measurement_error` | `R` | upper bound: each draw is counted at the learners' nominal folds, with no fold of a binary target fitted as a constant |
| `dummy_outcome`, `simulated_outcome`, `plasmode` | `R` | upper bound, as above; a plasmode adds the models of its frozen law |

An upper row also carries `min_fits`, the fewest fits the test makes when no draw fails. A
continuous-time survival fit is counted on the estimator its refits use, which drops the fit's
bootstrap. A draw that a check refuses part way through, such as a subset that loses an arm or a
band-rank placebo draw on a fit whose seed is drawn at the call, can still stop `refute()` after a
preview that accepted the request. The check that a pre-treatment control is not nearly a function
of the adjustment set fits two least-squares regressions in the shared preflight, so the preview
makes those two fits too and counts them as the test's preparation. The placebo of a learned-rule
level at a level of an intermediate fits its estimated reference once before the first draw; the
preview counts that fit at the reference's own refit preview, its top-level fits as preparation
and its candidate and minimum fits in those totals, and raises the reference's refusal as
`refute()` does. A seeded fit of an engine
whose own preview is an upper bound, such as a DR-TMLE or an LTMLE fit, gives upper rows
throughout. `tests/unit/test_planned_refits.py` runs each test
on each adapter and checks the realized fits against the record.

#### Checkpoints and progress

`refute(..., checkpoint=RefutationCheckpoint(directory), progress=callback)` stores each finished
draw of `dummy_outcome`, `simulated_outcome`, `plasmode`, `bootstrap_stability` and
`bootstrap_measurement_error` as one JSON file, written under a temporary name and renamed with
`os.replace`, so an interrupted write never leaves a partial file under the draw's name. These
five tests run each draw from its own seed (the generated tests from
`_generated_child_seeds(root, test, R)`, the bootstrap tests from the spawned sequence of
`_bootstrap_design`), and never from the call's shared generator. A draw's record is therefore a
function of the fit, the request, the library versions and its seed, so a resume that loads the
stored draws and refits the missing ones in order returns the uninterrupted report bit for bit.

The placebo, subset and `random_common_cause` tests draw from the call's shared generator
(X174-F1). Each of their stored draws is keyed by a SHA-256 digest of the generator's state
before the draw (`state_key`) and records the state after it. A resume that reaches the draw at
the recorded state loads it and sets the generator to the recorded state after it, so every
later draw, of this test or of the next, is the draw an uninterrupted call makes, and the report
is the same bit for bit. A draw that replays a recorded state (the band-rank placebo sets, the
structural subset draws) is keyed by that state, and a seed-only refit of `seed_spread=True` by
its seed; neither moves the generator. A stored draw reached at another state refuses. The
preview (`planned_refits`) cannot reach those states, so it counts every draw of these three
tests.

The directory's `request.json` records, on first use:

| part | what is recorded |
| --- | --- |
| estimator | class and, for each constructor parameter, the attribute of that name, keyed by content: a learner by class and `get_params(deep=True)`, a dataclass by its fields, a function by module and qualname |
| data | the provenance data fingerprint, plus the weights and cluster ids by content |
| seeds | the resolved root seed and the fit's repeat seeds |
| estimates | every estimate and plug-in standard error, as `float.hex` |
| request | the estimand |
| per test | draw count; process and bands (generated tests); resolved resampling, and the declaration and rule (measurement error); the draw and bands (`placebo`), `noise_nodes` (`random_common_cause`) and the fractions (`subset`) |
| library versions | `cleverly`, NumPy, SciPy and scikit-learn |
| sampling | for a sampled call, the limit, the rule, the unit count and the sample seed, and `null` for an unsampled call; each stored test's part also records the sampled baseline's estimate and standard error |

A call whose request differs in any part refuses with `INVALID_DECLARATION`, naming the part, and
so does a stored draw whose seed differs from the one the call derives. No part is keyed by a
`repr` that holds a memory address: a lambda or local function refuses the checkpoint by name,
and so does an object whose only description holds an address. A bound method keys by its name
alone and an object with neither `get_params` nor dataclass fields by its `repr`; the estimates
part separates fits that differ only there.

The version check does not separate two development
commits with one `cleverly` version, so give each commit its own directory. A directory that
holds no draw yet takes a new request, and the request file is not locked, so run one call per
directory at a time. An unseeded fit draws its root seed at the first call; the directory
records it, and the refusal of a later call names it as the `random_state=` to pass. Each stored
draw is the raw record or retained failure, before the ratio filter, so the filter runs on the
merged draws as it does on an uninterrupted call.

`progress` receives a `RefutationProgress(test, completed, requested, failed, resumed,
candidate)` in the calling process after each draw's file is in place. It is called outside the
blocks that retain a refit failure, so an exception it raises stops the call and is never
recorded as a failed draw. Loading a stored draw marks the call as having fitted learners, so the
facade keeps the answer as it keeps a refitted one.

The facade's cache keys, `run_all`'s included, leave out `checkpoint` and `progress`, so a
repeated request returns the cached answer without reading the stored draws. An
exposure-ranking run gives each candidate a subdirectory named by a digest of its name.
`planned_refits(..., checkpoint=...)` reads the directory without writing, refuses as `refute()`
would, and reports `stored` draws per test, counting only the rest; it ignores `progress`.
`tests/unit/test_refute_checkpoint.py` holds the witnesses: resume equals uninterrupted for every
stored test and family, including a stop and resume in fresh processes; stored draws are never
refit, with a mutation control; each mismatch refuses; and the calls without the keywords equal a
copy of the loop they replaced.

#### The subsample ladder

A tuple `subset_fraction` refits at each fraction and gives no verdict:
every rung is a reading. Over data sets `rho` scatters enough that a valid pipeline on a realistic
law is often rejected: in a pre-study measurement on the X130 study's law at `n = 1000` and
`R = 120`, `sd(log rho)` was 0.135 to 0.154 and valid pipelines were rejected in 43% to 50% of data
sets. The X130 study's subsample cell will register these rates. A small p-value is a reason to look
further. The record reads the largest fraction. A scalar `subset_fraction` on a point fit is a
reading too: "Verdicts and evidence" under
[Refutation operations](#refutation-operations) gives the measurement.

`learners(checks=("subsample",))` uses `(0.7, (b + 0.5) / n)` with `b = max(200, ceil(n^(2/3)))`
when `4b <= n`, and 0.7 alone otherwise (`_subsample_ladder.py`). The small rung reads the reported
SE at `m = b`. The subsample estimator is consistent there whenever the estimator has a limit law
and `b / n -> 0` (Politis and Romano, 1994), so the reading labels the rung nearer that regime only
when `b <= 0.1 n`, from about `n = 2000`; below that the small rung is only a smaller fraction. At
0.7 the reference also needs the variance to scale as `1 / m` between `m` and `n`. Each rung prints
`rho` with the interval `rho * sqrt((R - 1) / chi^2_{R-1})` at its two quantiles and its p-value.
Without a `random_state`, `learners()` uses the fit's own seed, or draws one for an unseeded fit,
and records it on the assessment.

#### The reassignment plasmode

`refute(tests=("reassignment",))`, and `learners(checks=("reassignment",))` through it, build a law
from the fit's own rows
([`_reassignment.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_reassignment.py),
[`_reassignment_test.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_reassignment_test.py)).
Every row is kept once with its covariates `W_i` and observed outcome. A propensity `e` is
cross-fitted on the real treatment over 10 stratified folds and chosen by out-of-fold log loss from
main terms, pairwise interactions, splines, gradient boosting and the fit's own propensity learner
(`"yours"`); it is clipped to the fit's recorded `g` bounds. A reference AIPW, with gradient
boosting per arm (`ReassignmentLaw(reference_learner=)`) cross-fitted over the same folds, gives the
imputed effect.

The default library leaves out its pairwise and spline members when the dense expansion of one
training fold, times a peak factor (1.5 for the interactions, 2 for the splines), would pass the
selection's memory budget, the larger of four covariate designs and 1 GiB (`skipped_members`).
For the splines the 1 GiB term always decides, so they drop once rows times encoded columns passes
about 10.6 million. At 100,000 rows and 355 encoded columns both members are left out, and every
scope the registered study covers keeps the whole library (`tests/unit/test_reassignment.py`). The
result and `planned_refits` name, count and note each skip. A library you pass is never trimmed;
a `PolynomialFeatures` or `SplineTransformer` step in it that passes the same budget gets a note
in `planned_refits`.

A continuous outcome shifts by the reference effect `tau`; a binary one thins or flips by the
reference ratio, so `m_{1i}` and `m_{0i}` are known for every row. Each draw takes `A~_i ~
Bern(e_i)`, sets the observed outcome from the imputed pair, and refits the pipeline as the fit ran.
The levels, ATE, ATT, ATC, risk ratio and odds ratio have exact truths, finite sums over the rows
(`SHIPPED_TARGETS`); `effect="cate"` imputes each row's cross-fitted reference effect instead, for
continuous outcomes only.

The draws are conditional on the sample, so their spread misses the variance of the imputed outcomes
between samples. Writing the pipeline's error as the centred efficient-influence term plus the
remainder `b_i = (e_i - g_i){(m_{1i} - Q_{1i})/g_i + (m_{0i} - Q_{0i})/(1 - g_i)}` (the ATE; the
other targets by their estimating equations, and the ratios by the delta method), the test averages
the refits' `(g, Q_0, Q_1)` and computes the withheld variance `U_n = sum_i (t_i + b_i - b_bar)^2 /
n^2`, where `t_i` is the centred effect term, and the coverage jitter `J_n = max(0, Delta_n + 2
Cov_n(t, b) / n)`. The bias interval is `bias_hat +/- 1.96 sqrt(s^2 / R + U_n)` in units of the
draws' SD `s`; the standard-error ratio divides by `sqrt(s^2 + U_n)`; coverage counts draw `r` as
covered when `|psi_r - T - sqrt(J_n) Z_r| <= 1.96 se_r` (`band_readings(withheld_variance=,
jitter_variance=)`). `U_n` is a first-order, conservative plug-in at the averaged nuisances, not
an exact variance, so the bias interval errs wide. For the levels and the ATE,
`tests/unit/test_reassignment.py` checks `E[sum D*^2] / n^2 = V_c + U_n` exactly by enumeration. For
the ATT and ATC the estimating equation at `psi_n + b_bar` centres each row at `t_i + b_i - e_i
b_bar / e_bar`, so `U_n` differs from it by a term in `b_bar`, which the same file pins to its closed
form and to order `b_bar^2` under a constant effect. The ratios are delta-method combinations of the
levels. Each check carries a sign or mutation witness, and an end-to-end test recomputes `U_n` from
every refit's own nuisance fits with `b` far from zero.

The verdict is fail-only (`RefutationTest.fail_only`), and only a fit inside the registered
study's scope gets one. A reading carries a verdict (`BandReading.carries_verdict`) when a `reassignment` row of the
verdict registry covers the fit, every refit succeeded, the bands are `EquivalenceBands()`'s, `R =
400` exactly (the rows were measured at 400 draws, and the withheld-variance interval changes with
`R`, so 800 draws print with no verdict), and, for the standard-error ratio and coverage, the fit reports an interval.

The nine rows
(`bias_band`, `se_ratio_band` and `coverage_band`, on three scopes) are not exact.
Each cites the arms of the registered study committed in
`tests/canonical/learner_assessment_reassignment/run`, and
`tests/unit/test_learner_assessment_reassignment_run.py` recomputes every rule from those rows and
checks that each row's scope lies inside the arms it cites. They cover method `TMLE`, the ATE, a
binary treatment, cross-fitting in 5 folds, influence-curve inference, unweighted pooled targeting
and `R = 400`. Every arm ran six covariates, and no row admits more covariates at a size than the
arms of that size ran. The three scopes are:

- a gaussian outcome from `n = 1000` to `n = 4000`, with at most 0.0015 covariates per row (six at
  `n = 4000`);
- a gaussian outcome at `n = 1000`, with at most 0.006 covariates per row (six), citing only the
  arms of that size;
- a binomial outcome at `n = 4000`, with at most 0.0015 covariates per row and at least 565 events
  and non-events in each arm, the smallest count of the detection arm's samples.

Each scope stops at the sizes its arms ran (`n_min` and `n_max`). A valid pipeline's
product of nuisance errors can grow with `n` in units of its SD, and `U_n` is first order, so the
false-fail rate at a larger `n` is unmeasured.

Binary detection ran at `n = 4000` only, so a binary
fit at `n = 1000` gets readings, although none of its 120 valid samples there gave a false fail. Any other fit, DRTMLE,
C-TMLE, the ATT, ATC, levels, risk ratio and odds ratio among them, gets readings only, each noted
"no calibration covers this fit", because no cell measured a false-fail rate there. `passed` is `False` when a carrying reading lies wholly outside its band and
`None` otherwise; it is never `True`, so `bool()` of a report holding this test raises unless some
test failed. The `result` column says `no confident fail`, or `no verdict` where none carries. Where the selected
propensity ties the fit's own learner within one paired standard error of log loss, the bias reading
cannot see the outcome model; the report says so (`yours_tied`) and points to the outcome-only line,
the bias of the plug-in from the refits' outcome models alone. The test also prints the propensity
recovery, `U_n / s^2` with its effect and remainder parts, the selection table with paired SEs, the
share of `e` at the clip, the reference effect, and the false-fail rate the bands alone give a
pipeline that recovers `e`.

The scope sentence
([`SCOPE_SENTENCE`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_reassignment.py))
states what the law cannot show: the generated law has no unmeasured confounding, both potential
outcomes share one noise term (Advani, Kitagawa and Słoczyński, 2019, sec. 3.2.1), and a pipeline's
outcome error shows in the bias only through structure in `e` that its propensity model misses (sec.
3.2.2). The test runs on a point-treatment TMLE fit of a binary treatment with a continuous or
binary outcome, unweighted, with no missing outcome or treatment, no clusters and no intermediate;
[Refutation runs](scope-and-refusals.md#refutation-runs) lists the refusals.

The registered study (`tests/studies/learner_assessment_reassignment.py`) read 80 samples of each
valid witness pipeline and 120 of each quadratic-propensity pipeline at its gated size. Its nine
false-alarm gates hold a family-wise level of 0.95 at a 2% per-sample rate. None of the nine arms
gave a user-visible fail. P-mis was detected in 27 of 30 samples on the continuous law at
`n = 1000`, 30 of 30 at `n = 4000`, and 27 of 30 on the binary law at `n = 4000`. The in-sample
P-ins read a standard-error ratio below its band in 30 of 30.

The two controls failed as declared.
Forcing P-mis's propensity to main terms removed its detection, and the plain readings, without
`U_n` and the jitter, failed 22 and 17 of 120 quadratic-propensity samples. The
[registered study's page](method-evidence/learner-assessment-reassignment.md) publishes the
property rows mapped from the run and its primary phase, whose two rows held their margins.

#### The dose checks

On a point `TMLE` fit of a continuous dose, `learners()` adds two checks of the treatment
mechanism, `density` and `ratio_balance` (`src/cleverly/validation/_density_checks.py`). Neither
refits. Each keeps its own 5% family, apart from the other's, and neither prints that a density or
a ratio is adequate. The share refits of `drift` draw whole units on a dose fit, and whole
clusters on a clustered one: each unit is kept with probability $f$, so the density's expanded
hazard records, an atom classifier, a vector's cell model and the classifier route's stacked
copies keep or drop a unit alike, and a fit that would lose an atom class keeps its smallest-key
carrier unit (`_training_share.py`). The swaps refit on all rows, and the ladder subsamples units
through `refute`.

**Coverage tests.** For each row the check reads the probability integral transform
$u_i = \hat F(A_i \mid x_i)$ of the out-of-fold density, with $x$ the full conditioning set: every
adjustment covariate and, for a factor of a vector dose, the categorical components one-hot and
the earlier doses. At a declared atom it is randomized, $u = \hat F(a^-) + V \hat p(a)$ with
$V \sim U(0, 1)$. When $\hat F$ is the true conditional law and was fitted without the row,
$u \sim U(0, 1)$ independently of $x$. Off the atoms this is the probability integral transform
of a continuous law. At an atom $a$, $u$ is uniform on $[F(a^-), F(a)]$, an interval of length
$p(a)$, so $P(u \le t \mid x)$ gains exactly the share of that interval below $t$, and the
pieces add up to $t$.

The global test (Zhao et al. 2021, Alg. 3) regresses
$1\{u < \alpha\}$ on a fixed basis $B(x)$ for $\alpha = 0.1, \dots, 0.9$ and reads
$S = \operatorname{mean}_{\alpha} \operatorname{mean}_i (\hat r_\alpha(x_i) - \alpha)^2$ against
199 draws of the same statistic on i.i.d. uniforms at the same $x$. The p-value
$(1 + \#\{S^* > S\} + V \#\{S^* = S\}) / 200$ has level exactly 0.05, since $0.05 \times 200$
is an integer, and the tie term keeps it exact on a discrete basis.

$B$ is an intercept, a cubic
B-spline of each continuous column with 4 degrees of freedom, and each indicator; above $n/20$
columns it falls back to the standardized linear terms, and above $n/20$ again to the leading
$\lfloor n/20 \rfloor - 1$ principal components. A user `coverage_basis` must read $x$ alone. The
local tests (Alg. 1) read $T(x_0)$ at the rows nearest the 10th, 50th and 90th percentiles of the
first principal component, Bonferroni over the points; they say where to look and never flag. The
component's sign makes its largest loading positive (the earliest column among tied loadings), so
the first point is where that column is low, and a tie between rows goes to the lowest row index.

A density fitted on a reduction $W_g$ of the covariates can be exactly calibrated given $W_g$
(Zhao et al. 2021, Thm. 1), so a test regressed on $W_g$ alone does not reject it, and nor does a
uniformity test of the PIT histogram, the intercept-only basis. The default basis spans the full conditioning set for
that reason. The null is exact calibration of the fitted density, which a learned density never
meets: at a large $n$ almost any learned density is rejected. A rejection says the miscalibration
exceeds what $n$ can hide; whether it moves the estimate is what drift and the swaps read.

On a law that the hazard learner represents, the test read conservatively. The bin edges are
quantiles of the whole sample's dose, so the share of rows below each edge is fixed by construction, and the marginal
part of $S$ varies less than it does on i.i.d. uniforms. On a uniform dose that the default hazard
learner represents, the cumulative PIT counts at $\alpha = k/10$ deviated from $1000\alpha$ with an
SD of about 4.6, against 13.3 for i.i.d. uniforms, and the p-values of 30 data sets averaged 0.69:
on this law and learner the test read conservatively. The logistic hazard's per-bin intercepts
pin the marginal bin masses too. The power against a density that is wrong along $x$ comes from
the covariate part of $S$, which the edges do not fix.

On the dose study's law the conservative reading did not carry over. There a cross-fitted
logistic hazard with pairwise terms, whose free bin intercepts and shared covariate effects
cannot represent the Gaussian dose exactly, was flagged on 0.1600 of data sets at $n = 1000$.
Its pipeline's interval still covered 0.9725, and the same density went unflagged on 0.84 of
data sets. At $n = 4000$ the study's supplement flagged it on all 200 data sets: the misfit is
fixed, and the test resolves it as $n$ grows. A flag reads the density, not the estimate, and no
flag is not a finding that the density is right.

On a clustered fit the test reads one row per cluster, drawn uniformly, so the null stays exact;
the 100-cluster floor is a declared power floor, not a theorem. The check is a status, not a
raise, in these cases:

| case | status | why |
| --- | --- | --- |
| an in-sample density | refused; the PIT histogram is drawn | the density saw the rows it is tested on, so the PIT is not uniform even when the density is right |
| the classifier route | refused | no dose density was fitted; the balance check reads the ratio |
| a clustered fit with fewer than 100 clusters | refused; the histogram of every row is drawn | the one-row-per-cluster test sees only gross miscalibration |
| a weighted fit | refused; the weighted histogram is drawn | the null treats each row as one draw from the law the density describes |
| a vector factor with declared atoms | refused for that factor | the fit stores only the factor's continuous part, not the atom probabilities the transform needs |
| an arm-coded fit, requested by name | refused | the calibration check reads a probability per arm |

**Ratio balance.** For a policy component $d$ with pushforward density $g^d$ and ratio
$r = g^d / g$, $E[r(A, W) h(A, W)] = \int h(a, w) g^d(a \mid w)\, da\, dP(w) = E[h(d(A, W), W)]$
for every bounded $h$. The identity needs $g^d$ absolutely continuous with respect to $g$, so
that $r$ exists: a policy must not move mass to doses the law never takes given $w$, which is the
support condition the fit needs too. A ratio estimated on a reduction $W_g$ of the covariates,
$r_g = g^d(a \mid w_g) / g(a \mid w_g)$, satisfies the same identity for every bounded $h$ of
$(A, W_g)$, so moments in $W_g$ alone cannot see it; the default set holds every adjustment
covariate for that reason. The check reads $\bar\phi_h$, the mean of
$\hat r(A, W) h(A, W) - h(d(A, W), W)$ over the rows the component reads (its `component_rows` on
a fold-average fit), for $h \in \{1, t(A), t(A)^2, X_j, t(A) X_j\}$, with $t = \tanh$ of the
standardized value, indicators centred, and $X_j$ over the leading principal components when $X$
has more than 10 columns. On a vector the other components enter $X$, read on the right side at
the value the policy assigns. The SE is the sandwich over rows or clusters with the $k/(k-1)$
factor, weighted by `data.weights`, and a moment flags beyond $t_{k-1}(1 - 0.025/m)$ over the $m$
moments.

On the oracle ratio the rejection rate was 0.0415 at $n = 1000$ and 0.041 at $n = 250$
on D1 (4,000 data sets each), and 0.045 with the cluster sandwich on D1-C; the row sandwich there
rejected 0.091. In the registered study a correctly specified logistic ratio was flagged on 11
of 200 data sets (0.0550). A ratio that omits the $W_3 B_1$ interaction was flagged on 0.0100:
the default set holds no product of covariates, and a `balance_functions` entry holding the
product would read it.

Balance on finitely many functions is necessary only. The vector density route's estimate bounds the
categorical factor by `g_bounds`; the check balances the unbounded estimated ratio. A dose MSM
declares no policy, so the check is refused there.

The sandwich needs $E[r^2] < \infty$, a finite chi-square divergence of $g^d$ from $g$, which the
fit's influence curve needs too. It can fail for a well-posed policy: `Scale(1.5)` on a Gaussian
dose has tail index $s^2/(s^2-1) = 1.8$. No test can confirm a moment from one sample, so the
reading prints the Hill estimate of the tail index of $\hat r$ over the $k$ units it reads,
$q = \lceil \sqrt{k} \rceil$, and warns below 2.5.

On true ratios the warning fired in 0.88 of
`Scale(1.5)` data sets at $n = 1000$ (0.76 at 250), 0.34 of `Scale(1.3)` (tail index 2.45), and in
none of 4,000 on D1's shift ratio. On `Scale(1.5)` the balance test rejected the true ratio in
about 0.09 of data sets at $n = 1000$ (0.094 in the pilot; the design test's recomputation with
the dose's one covariate reads 0.12): that is the measured cost of the violated condition. Among
the data sets it flagged the warning had fired in 0.61, against 0.88 overall, because a sample
that misses the extreme ratios understates the SE and flags with no warning. A flag without the
warning is therefore not evidence that the tail is harmless.

On a binned density's learned ratio the warning can fire although the true ratio has every
moment, because the estimated ratio's tail follows the fitted bins. The dose study's supplement
measured it on 0.72 of a valid density-route pipeline's ratios at $n = 1000$ and on 0.925 at
$n = 4000$, while that pipeline's interval covered 0.9725 at $n = 1000$. It fired on none of 600
correctly or incorrectly specified classifier-route ratios. On the density route the reading
therefore says the warning reads the fitted bins' tail and not the fit's interval; on other
routes it keeps the interval clause. The threshold of 2.5 is unchanged.

**Evidence.** The registered [learner-assessment study on a dose](method-evidence/learner-assessment-dose.md)
(`learner-assessment-dose`, reporting) passes every gated rule at $n = 1000$. On the true density
the coverage test rejected 0.0500 of 1,000 data sets on D1 and 0.0490 on D1-C with one row per
cluster, and on the true ratio the balance test rejected 0.0440 and, with the cluster sandwich,
0.0580. A density fitted without $W_2$ was flagged on all 200 data sets, against 0.0050 for the
intercept-only basis and 0.1100 for the basis on the declared covariates; a classifier ratio
without $W_2$ was flagged on all 200, against 0.0250 for moments in the declared covariates.

On the pipelines whose estimates are valid, the coverage test flagged the cross-fitted Super Learner
pipeline's binned density on 0.1600 of data sets, the balance check flagged its density-route
ratio on 0.1700, and a correctly specified logistic classifier ratio on 0.0550. At the ladder's
0.7 rung an in-sample random forest rejected with `rho > 1` on 106 of 200 data sets, 107 on the
clustered law and 169 with missing outcomes, against 3, 0 and 8 for the cross-fitted or correct
pipelines.

The cross-fitted pipeline was rejected on 41 of 200, 38 of them with `rho < 1`,
where its direct-simulation SE ratio was 1.0980. A rung whose interval lies below 1 says the
refits scatter less than the SE predicts: the SE may be longer than needed, or the variance may
not shrink as $1/m$. It is not the short-SE direction, which is `rho > 1`. A valid adaptive
pipeline can thus read a ladder rejection, which is a reading about the SE, not a finding that
the pipeline is wrong.

A declared supplement replayed the 1,000 coverage and balance data sets on their committed seeds,
reproduced every committed row, and recorded what the run's rows had dropped. The local tests
rejected on 0.565 to 0.605 of the density fitted without $W_2$ and on 0.01 to 0.025 of the
cross-fitted pipeline's at $n = 1000$. That density's pooled PIT histogram held between 0.0895
and 0.1099 of the PITs in each tenth, which is why the PIT uniformity test cannot see it.
`tests/unit/test_learner_assessment_dose.py` holds the exact checks (T1 to T10).

#### Longitudinal learner checks

On a longitudinal `LTMLE`, `SDR` or `IPSI` fit, and on the collaborative and drift-corrected
survival variants, `learners()` reads each node's models
(`src/cleverly/validation/_learner_longitudinal.py`). No check prints that a learner is
adequate. The [registered study](method-evidence/learner-assessment-longitudinal.md)
(`tests/studies/learner_assessment_longitudinal.py`) measures each check on pipelines of known
status and passes every gated rule. Its page states the rates, including what a flag does not
mean: a valid estimate with an inexact hazard density was flagged on 62 of 200 data sets, and at
the 0.7 rung the ladder rejected upward on 71 of 200 valid `LTMLE` fits. This section states what
each check computes and the conditions it needs.

A check that refits keeps every warning of its refits, with its count, in
`LearnerCheck.refit_warnings`, and the call shows one warning for each distinct issue
(`tests/unit/test_learner_refit_warnings.py`).

**Where each nuisance error enters.** Each estimator's remainder is a sum over nodes of products,
so a flagged mechanism does not by itself bias the estimate.

| estimator | remainder | outcome factor a slope reads |
| --- | --- | --- |
| `LTMLE` | Luedtke, Sofrygin, van der Laan and Carone (arXiv 1705.02459v2), Lemma 1, eq. (2) to (4), p. 12: node $s$'s treatment error $(1 - \pi_s / \hat\pi_s)$ times the **total** error $\hat Q_s - Q_s$ of node $s$'s regression, weighted by the estimated earlier weights | one regression step against its fold's composed target, not the total error, which also carries every later node's error through the target |
| `SDR` | Díaz, Williams, Hoffman and Schenck (2023), Lemma 3, eq. (7) and (8), and Theorem 4, p. 854: $\sum_t \lVert \hat r_t - r_t \rVert \, \lVert \check m_t - \check m_t^\dagger \rVert$, with a bounded-ratio condition | the regression's own error against its estimated pseudo-outcome |
| `IPSI` | Kennedy (2019), Theorem 3, assumption 4, and Lemmas 5 and 6 (arXiv 1704.00211v3): outcome-by-treatment products, treatment-by-treatment products $\lVert \hat\pi_s - \pi_s \rVert \lVert \hat\pi_t - \pi_t \rVert$, and a term in $(\bar\pi_t - \pi_t)^2$ | the regression's own error against its estimated next stage |

On `IPSI` each propensity must converge faster than $n^{-1/4}$, so its error enters squared and
through products across nodes, which is why the history test of an incremental fit reads the
nuisance that assumption constrains. Petersen et al. (2012) and Jackson (2016) are context for
what to inspect and tabulate over time (fitted probabilities, history-conditioned balance,
cumulative weights); neither gives a test or a threshold, and none is claimed from them.

**Unit thinning across nodes** [derivation]. The share refits of `drift` wrap every role learner
with one seed. Each learner fit passes the panel unit of each record, and the wrapper keeps unit
$u$ when $\text{keys}[u] < f$, with one uniform key per unit code from `default_rng(seed)`: the kept set
$K$ is one Bernoulli($f$) draw per refit, shared by every node, role, fold and pooled or
long-format fit. Node $t$'s regression and node $t + 1$'s regression, which composed node $t$'s
target, therefore train on $K$ intersected with their rows.

On a clustered fit the keys are drawn
per cluster. A class a fit would lose gains its smallest-key carrier unit, and the drift detail
counts those padded fits. The pseudo-outcome learner is wrapped only where the fit regresses a
pseudo outcome, so the hazard design with no covariate after baseline keeps its estimator's own
refusal of a set pseudo learner (`_fits_pseudo_regression`). At $f = 1$ a refit reproduces the
fit to $10^{-12}$ (`tests/unit/test_learner_assessment_longitudinal.py`, T2).

**Sequential-regression slopes** [derivation]. On a cross-fitted fit each fold's regression is
tested against its own fold's composed target with one intercept per fold, the recalibration
Part B uses for the point outcome, and its SE is summed over clusters. The pairing is out of fold
for the regression but not for its target: an overfit later node composes a noisier target for
the node before it, so a slope flag at node $t$ can come from node $t + 1$. On a cross-fitted
parametric regression the other folds' score equations make the stitched residuals nearly
orthogonal to its regressors, so the slope reads attenuated and its SE too wide, and a correct
parametric recursion is flagged far less often than the nominal rate. An in-sample fit tests no
slope. At a categorical node each non-reference level gets a one-vs-rest slope in `learners()`.

**The history test** [derivation]. For each estimated binary or categorical node mechanism
(treatment, retention or competing event) on the rows at risk, with out-of-fold probabilities
$\hat p_k$ and residuals $e_k = 1\{A = k\} - \hat p_k$ of each non-reference level,

$$S = \frac{1}{n} \sum_k \lVert Q^\top e_k \rVert^2,$$

where $Q$ is an orthonormal basis of a fixed basis $B(H)$ of the node's history window: Part B's
coverage basis (intercept, cubic B-splines of each continuous column, each indicator), or a
callable `history_basis` fixed before the residuals are seen. The reference redraws every label
from $\hat p$ held fixed, with no refit, and recomputes $S^*$. When $\hat p$ is the true mechanism
fixed apart from the labels the p-value $(1 + G + V E) / (M + 1)$, with $G$ strict exceedances,
$E$ ties and $V \sim U(0, 1)$, is exact. On a fitted mechanism it is a plug-in redraw reference,
and its level rests on the study's measured rates. A cross-fitted parametric mechanism reads
conservatively, because its score equations make the residuals nearly orthogonal to the
directions its own model spans.

A mechanism fitted on a reduction of the history can be exactly calibrated given that reduction
(Zhao et al. 2021, Thm. 1), so a basis on the reduced columns does not see it, and nor does the
calibration slope; the default basis spans the full window for that reason. The window is the
one the fit used: under a declared `markov_order` the test reads the learner given that
restriction and does not test it, and `history_basis="full"` reads the whole history instead.

The redraws per node are $M + 1 = \max(200, \lceil 20 k / 0.05 \rceil)$ for $k$ node models, so the
smallest Bonferroni-adjusted p-value $k / (M + 1)$ is at most $0.05/20$ and a family of any size
can flag. A node stops once 20 redraws strictly exceed $S$ and reports $(20 + E_L) / L$ after $L$
redraws with $E_L$ ties (Besag's 2004 lecture notes, Section 2.2.1; Fischer and Ramdas, arXiv
2401.07365v5, eq. (8)). The ties count as losses, so a node the fixed-$M$ test flags at the family
threshold never stops early, and the sequential and fixed-$M$ flags agree.

A clustered fit reads one row per cluster and refuses below 100 clusters. With
`plan_only=True`, the check skips the default basis and reports each node's $n_t$, the basis
width $c$ (an upper bound on $\dim B$ after dropping collinear columns), $M$ and a time bound
for the whole call. The bound includes building and factoring the basis, drawing labels and
forming residuals, and $M(n_t c + b c^2)$ multiply-adds per nonreference level for projection
and merging across $b$ row blocks. It allows one millisecond per block and level for the
observed labels and for each chunk of up to 256 redraws, then adds 25% for changes in load.
A callable `history_basis` runs on each node's rows to measure its width, so a full call builds
it twice. `learners()` warns once before the first node if the bound exceeds ten minutes.

The check measures each rate once per process over at least a quarter second to account
for CPU quotas. In a fresh process, the default basis adds at least one second for four
measurements. A callable basis supplies its own elapsed time, leaving three rates to measure
(QR, draws and projections) at a cost of at least 0.75 seconds.

The check times draws and projections
separately in the order the test runs them, using two blocks of 8,192 rows, 256 redraws and
33 basis columns. Once either phase reaches a quarter second, each phase finishes its own
measurement independently. Each needs at least five blocks unless it reaches half a second
first. A block always runs to completion, so a slow multiplication can exceed that time.

The basis is built and factored in row blocks: a blocked Householder QR (TSQR) of the $n_t \times c$
basis gives an orthonormal factor held once, and the SVD of its $c \times c$ triangular factor
applies the rank rule a thin SVD of the whole basis applied, $s > s_{\max} \max(n_t, c)
\varepsilon$. The redraws are drawn and projected one row block at a time on the stream a whole
draw reads. The coverage test's local fits use the minimum-norm solution with the same rank rule.
They used `numpy.linalg.pinv`, whose default cut is $10^{-15} s_{\max}$: a near-collinear direction
whose singular value fell between that and the rank cut was kept at a weight near $1/s$ (X142
part 1).

**Continuous nodes.** Part B's coverage test reads each continuous node's out-of-fold density on
the rows at risk, with the node's history window, earlier doses included, as regressors, and its
family's $M$ follows the family size as above. Part B's balance identity holds per node on the
rows at risk [derivation]: with the policy's node ratio $r_t$ evaluated at the observed history,
$E[r_t(A_t, H_t) h(A_t, H_t) \mid \text{at risk}] = E[h(d_t(A_t, H_t), H_t) \mid \text{at risk}]$
for every bounded $h$, read with the node's ratio from `policy_numerators` and its dose from the
policy's carried targets.

When the final regimen labels are distinct, a fitted policy uses each held-out row's stored
fold map on the right. Randomization averages $h$ over the mapped values with that row's
branch probabilities. For a population-target cap the stored map uses the full sample,
even if a classifier trained on assignments from fold-specific caps. At a mixed density
node, the rows at risk with positive weight determine the categorical cells and their order
in the fitted probability matrix. A cell whose rows all have zero weight has no column.
The same rows enter the balance and calibration moments. The calibration check needs at
least two cells.
Categorical visits contribute mapped arm probabilities to calibration and have no dose balance row.

The cumulative ratio's Hill tail index is printed per node: Díaz et al.
(2023) Theorem 3 (p. 853) and Theorem 4 (p. 854) assume ratios bounded by one constant, and a
low index says the largest cumulative ratios dominate. On an incremental fit no weight reading is
printed: the tilt's node factor is at most $\max(\delta, 1/\delta)$ by construction, and
`g_bounds` bounds the cumulative product of the other factors.

**Mixed nodes** [derivation]. On the density route a mixed node's law factors by the chain rule
as $g_C(c \mid H_t) \prod_k g_k(d_k \mid d_{<k}, c, H_t)$. The categorical factor $g_C$ is one
multinomial over the observed cells of the categorical components, fitted out of fold on the
node's history window, so the history test reads it as a categorical node mechanism. Each dose
factor gets Part B's coverage test, with the categorical components and the earlier doses among
its regressors. A dose with declared atoms is refused per factor, as in Part B (R-B10).

The fit stores the policy's numerator divided by the dose factors and carries $g_C$ in its bounded
denominator, so the balance moments and the Hill reading divide the numerator by $g_C$ at the
observed cell to read the whole ratio. On the classifier route the stacked classifier's ratio is
the whole ratio and no $g_C$ is fitted, so the history test lists that node as an omission
(`tests/unit/test_learner_assessment_longitudinal.py`, T6(d) and the mixed-node tests).

**IPSI at $\delta = 1$** [derivation]. With no censored unit and no competing event, the tilt
factor at $\delta = 1$ is 1 and the shipped
$\varphi = \bar m_1 + \sum_t W_t \{Z_{t+1} - m_t(A_t)\} + \sum_t W_{t-1} \{m_t(A_t) - \bar m_t\}$
telescopes to $Y$, so the estimate is the sample mean of the outcome and reads no nuisance
(Kennedy 2019, Theorem 2). On a survival fit it telescopes to the event indicator at the horizon.

Drift, the overfit gap and the swaps are then reported as refused with that reason, calibration
and the history test carry a line that their readings have no bearing on the estimate, and the
ladder reads the SE of a mean.

With censoring,
$W_t = W_{t-1} 1\{C_t = 1\} / \omega_t$, the sum does not telescope, and $\varphi$ is an augmented
inverse-censoring-weighted mean that reads the censoring mechanism, every $m_t$, and the
propensity through $\bar m_t$; a known censoring node still censors units, so it is not exempt.
Every check then runs, with a line that says so. The unit tests check the identity row by row and
its failure under censoring (T1).

**What refuses.** A panel with replicate weights refuses every learner tool before any refit
(R-C2). A Deep LTMLE joint learner refuses drift, the gap and the swaps (R-C3), and a direct Riesz
representer refuses every refit check (R-C4). A weighted fit refuses the history test (R-C5), and
the collaborative survival fit omits it, since its mechanisms are candidates the estimator selects
(R-C8). The overfit gap refuses before any refit when the switched configuration would be refused
by the estimator, such as an in-sample continuous outcome without `q_bounds` switched to
cross-fitting (R-C6). The density checks on a fit with no continuous node refuse (R-C10), and the
role refits of an uncensored incremental fit at $\delta = 1$ refuse (R-C11).
[Scope and refusals](scope-and-refusals.md) gives each text.

#### Learner checks on the remaining families

X130 Part D carries `learners()` to a static or incremental `MediationTMLE` fit, a
continuous-time survival fit, a continuous-time longitudinal fit (calibration and a per-visit
history test of the treatment mechanism only), a blip projection, an effect curve through the fit
that produced it, an augmented trial (`ATMLE`), and point fits on two-phase, case-control and
replicate-weight samples (`src/cleverly/validation/_learner_families.py`). On a point `TMLE`,
`CTMLE` or `DRTMLE` fit, `checks=None` now adds the history test of each estimated binary
mechanism; on `CTMLE` the selected propensity is read with numbers only, since the estimator
chose it. No check prints that a learner is adequate. The exact checks are in
`tests/unit/test_learner_assessment_families.py`.

**Where each nuisance error enters.** A flag on one nuisance can show a problem in that nuisance,
never that the estimate is biased, because each family's remainder is a sum of products.

| family | remainder | what follows for a flag |
| --- | --- | --- |
| static mediation | Díaz, Hejazi, Rudolph and van der Laan (2021), Theorem 2 as corrected (Biometrika 2024, p. 724) | $h$ and $r$ enter only multiplied by the outcome regression's error, so a flag on either matters only beside an outcome-regression error |
| incremental mediation | Hejazi, Rudolph, van der Laan and Díaz (2023), Theorem 4.1, as amended on the [mediation page](mediation.md#robustness-and-rate-conditions) | the products listed there |
| continuous-time survival | Rytgaard, Eriksson and van der Laan (2023), Lemma 1 (p. 3045) and bound (VI.16) of the supplement; uniform over target times [derivation] | the propensity enters only multiplied by the hazards' errors |
| continuous-time longitudinal | Rytgaard, Gerds and van der Laan (2022) | the treatment mechanism's place in the remainder is not read; the readings name the nuisances and claim no product form |
| blip projection | the longitudinal TMLE remainder per node panel, through the pre-node retention weight | as the longitudinal learner checks above |
| augmented trial | van der Laan, Qiu, Tarp and van der Laan (2026), Theorem 1: with the working model held, a refit is the TMLE of one fixed parameter | the refit checks read the nuisances' response for that parameter |

**The history test on these mechanisms** [derivation]. The statistic, the redraw reference, the
redraw count, the sequential stop and the one-row-per-cluster rule are those of
the longitudinal learner checks above. What each family adds is the stored
array, the rows and the window each mechanism reads, every one before any probability bound:

| family | mechanisms | window |
| --- | --- | --- |
| static mediation | $g(a \mid W)$; $h(a \mid M, W)$; $q(1 \mid a, W)$ and $r(1 \mid a, M, W)$ when $Z$ is binary | $W$; $(M, W)$; $(A, W)$; $(A, M, W)$ |
| continuous-time survival | the propensity $\pi(1 \mid L)$ | $L$ |
| continuous-time longitudinal | $P(A_k = 1 \mid \text{history})$ at each decision visit, on the units deciding there | the visit's history |
| augmented trial | the treatment, source and missingness mechanisms the fit estimates | each mechanism's covariates |
| point | the propensity, missingness and intermediate mechanisms the fit estimates | each mechanism's declared covariates |

A mechanism fitted on a reduction of its window can be calibrated given that reduction, so the
calibration slope does not see it (Zhao et al. 2021, Thm. 1); the history test's default basis
spans the whole window for that reason.

**Share refits: stratified unit thinning** [derivation]. Drift's share refits keep one global set
of units, and every learner fit in every role and fold trains on that set intersected with its
rows. Each unit carries a key from the check's seed stream; within each design stratum $s$ (one
stratum when the fit has no design) the $\lfloor f n_s \rfloor$ units with the smallest keys are
kept, so the shares are nested.

A share at which a non-empty stratum would keep no unit, or too
few for positivity, is omitted and named before any refit. The design strata are the phase-two
sampling strata of a two-phase fit, the outcome strata of case-control design I (whose weights
are recomputed from the kept counts), whole matched sets in design II, the PSUs within their
survey strata on replicate weights, and the trial and external rows of an augmented trial.

No published source studies subsampling of these designs: the rule rests on one line, that uniform
thinning within each stratum keeps each stratum's conditional law of the training units, and the
units keep their weights. The estimate and its variance are always computed on every row.

On a continuous-time survival fit the hazard library's and the default propensity's selections rerun
on the kept units, so drift includes their response; drift's 80 refits on a default-library fit
take minutes, so run `plan_only=True` first, which counts the library's fits in them. An augmented trial's refits hold the fit's working
models fixed.

**The ladder on these families** [derivation]. A mediation, continuous-time survival or blip fit
subsamples rows (whole units on a panel) with their fold labels against Part A's reference. A
two-phase or case-control design I fit subsamples within the design's strata and reads against
the per-stratum reference $\sum_h W_h^2 S_h^2 (1/m_h - 1/n_h)$ at the counts actually kept, with
$S_h^2$ the within-stratum variance of the influence contributions ($n_h - 1$ denominator). It is
exact for design I, whose stratum weights are fixed, and exact to first order for two-phase, up
to an $O(1/m)$ rounding shift.

Case-control design II drops whole matched sets and reads the
clustered reference over sets. A replicate-weight fit refuses the ladder, because no predicted
spread is derived for part of the survey's sampling units. Every rung is a reading with no
verdict.

**Evidence.** The registered
[learner-assessment study on the remaining families](method-evidence/learner-assessment-families.md)
measures the history test and the ladder at three laws, each at one size: law S (the static
mediation law, $n = 2000$, three covariates, two mediators), law CS (continuous-time survival,
$n = 1000$, four baseline covariates) and law L1 (a point fit, $n = 1000$, six covariates). On
the true mechanisms the history test rejected the target mechanism on 4.6%, 5.6% and 5.7% of
1,000 data sets. It flagged a mechanism fitted without a variable it depends on in all 200 data
sets on each law, at $n = 2000$ on law S, while the calibration slope flagged those at most 1%
of the time. At $n = 1000$ it flagged the same mediation mechanism on 69.5%.

On law S the ladder rejected an in-sample pipeline, whose SE is about 11% short, with $\rho > 1$
on 50.5% of data sets, against 5.5% for the cross-fitted one. On law CS no SE-short pipeline was
found, so the continuous-time survival ladder gives no verdict. The valid pipeline rejected with
$\rho > 1$ on 13.5% and with $\rho < 1$ on 8.5% at the 0.7 rung, with five folds. The
registered refutation study's 0.076 to 0.093 for the subset rule was measured with ten folds and
the default learners, so the two are not one configuration. Every other family and design runs
with exact wiring tests and no rate claimed.

[Scope and refusals](scope-and-refusals.md) gives each refusal's text.

#### Refuting a sample of the units

`refute(result, sample_limit=m, sampling=None)` draws a simple random sample `S` of `m` of the
fit's `N` independent units without replacement: subjects on an unclustered fit, whole clusters
on a clustered fit (`sampling` may name the rule and must match it), each subject with its whole
trajectory on a longitudinal, structural or continuous-time survival fit. The draw comes from
its own child of the root seed (`_generated_child_seeds(root, "sample", 1)`) and reads no data,
so every unit has inclusion probability `m / N` and no design weight is added; supplied
observation weights travel with their units and are renormalised to mean one on `S`. The call
refits the stored estimator on `S` (the sampled baseline) and runs the requested tests on it
exactly as `refute()` runs them on any fit of `m` units. Every reference a test reads, the
estimate, its standard error, the subset reference size, the bootstrap's resampling frame, the
generated-outcome and plasmode laws and the control's residual check, comes from `S` and its
baseline; nothing from the full fit enters a test. A fit under a `SplitPlan` refits under the
plan its generator records draw on the sampled units.

Under i.i.d. units (the condition the fit's own inference uses) a data-independent uniform
subset of an i.i.d. sample is an i.i.d. sample of size `m`, so the sampled verdict has exactly
the distribution of the full-data verdict at `n = m`, whatever `m / N`. The verdict registry
therefore reads the sampled baseline's configuration, and a verdict prints only where a
registered rule covers a fit of `m` units; the `N`-unit verdict is never inherited. The
statement needs the sampled data to equal a fresh preparation of the sampled rows. The call
compares positive-weight rows on both sides. It raises `DataError` for a missing scalar
treatment level or stratum. At a mixed node it checks categorical combinations among
eligible histories. A lost combination matters only if a policy assigns it with positive
probability on a sampled history. The preview checks the same draw when seeded. A
covariate that is constant or duplicates another only on `S` withholds every verdict, named in
`RefutationSample.departures`. Conditional on the data the verdict is random (another seed
draws another `S`), and its power is the power at `m`, so a defect whose signal grows with `n`
can pass on the sample.

`RefutationResult.sample` records the limit, rule, unit and row counts, inclusion probability,
sample seed, the sampled baseline's estimate and standard error, and the full-data estimate,
which is printed as information only. A limit of at least `N` binds nothing: the call is the
full-data call bit for bit and `sample.applied` is false. `sampling="units"` on a clustered fit,
`sampling="clusters"` on an unclustered fit and an unclustered limit below the ten rows a fit
needs refuse with `INVALID_DECLARATION` before any refit, after every refusal of the full-data
request; refusals that depend on the drawn rows come after the one baseline refit.
`planned_refits` adds a `sampled_baseline` row of one refit and gives the tests upper bounds.
`tests/unit/test_refute_sampled.py` checks that a sampled call equals `refute()` of the estimator
fitted on the sampled rows, bit for bit, for each family, with a mutation control that hands the
tests the full fit.

The [sampled-refutation study](method-evidence/refuter-sampled.md) reads the placebo, subset and
negative-control rules on the point study's T1 fit at `m` of 2,000 and 1,000 subjects and 400
clusters of five, with `m / N` of 1, 0.5 and 0.1, 1,000 trials each. Each sampled rejection rate
lies within 0.05 of the full-data rate at `n = m`, and the nine registered-configuration size
readings reject in 4.4% to 5.8% of null trials. A subset reading that takes the full fit's
standard error and unit count in place of the sampled baseline's rejects in 79% to 88% of null
trials at `m / N = 0.1`, which is why every reference comes from `S`.

#### Generated point outcomes

A point process declares a mean `m(a, W)` and an arm term `c(a)`. The scalar `effect` gives
`c(a) = effect * code(a)`. The mapping `arm_effects` gives each arm label its own term. `f(W)` is
the standardized covariate sum over the square root of the column count, times
`adjustment_scale`.

| process | fit family | mean `m(a, W)` | draw |
| --- | --- | --- | --- |
| `GaussianIndependentOutcome` | Gaussian, `q_bounds=None` | the noise mean | Gaussian |
| `GaussianAdjustmentOutcome` | Gaussian, `q_bounds=None` | `f(W) + c(a)` plus the noise mean | Gaussian |
| `BernoulliAdjustmentOutcome`, `link="logit"` | binomial | `expit(intercept + f(W) + c(a))` | Bernoulli |
| `BernoulliAdjustmentOutcome`, `link="identity"` | binomial | `intercept + adjustment_scale * (expit(s(W)) - 1/2) + c(a)` | Bernoulli |
| `BoundedAdjustmentOutcome` | Gaussian with `q_bounds=(lo, hi)` | `lo + (hi - lo) * u(a, W)`, with `u` the Bernoulli mean, logit-linear in `W` | `lo + (hi - lo) * Beta(u * phi, (1 - u) * phi)` |

`s(W)` is the standardized sum with scale 1, and `phi` is `precision`. The Beta law has mean `u`
exactly. `dummy_outcome` takes the Gaussian independent process, or a Bernoulli or bounded process
with `effect=0` and `adjustment_scale=0`. A declaration whose mean leaves `[0, 1]` on a row is
refused before any refit. A bounded mean must lie strictly inside `q_bounds`.

The truth of each target is a finite sum of `m` over rows. The held design sums over the fit's
rows with the fit's weights. The plasmode sums over the support points, and it weights a row of
the ATT or ATC population by the frozen probability of that population's arm.

| target | truth | held-design readings |
| --- | --- | --- |
| `ate`, for each arm pair | the mean of `m(v, W) - m(r, W)` over every row | three readings when `m(v, W) - m(r, W)` is constant over the rows; else bias only |
| `att`, `atc` | the same mean over the rows of arm `v` (`att`) or arm `r` (`atc`) | the same rule |
| `ey`, `ey1`, `ey0` | the mean of `m(a, W)` | three readings when `m(a, W)` is constant over the rows; else bias only |
| `rr`, `or` | the ratio of the two levels, or of their odds | three readings when both levels are constant over the rows; else bias only. The readings use the log scale |
| `ey_obs` | the mean of `m(A, W)` at each row's own arm | three readings when `m(A, W)` is constant over the rows; else bias only |
| `par` | `ey_obs` minus the level of the reference arm `r` | three readings when `m(A, W) - m(r, W)` is constant over the rows; else bias only |
| `paf` | `par` divided by `ey_obs` | three readings when `m(A, W)` and `m(r, W)` are constant over the rows; else bias only |
| `ey_regime` | the mean of `sum_a q(a \| W) m(a, W)`, with `q` the declared regime | three readings when that sum is constant over the rows; else bias only |
| `ate_regime` | `ey_regime` of the value regime minus that of the reference regime | three readings when the difference of the two sums is constant over the rows; else bias only |
| `ey_ipsi`, `ate_ipsi` | as `ey_regime` and `ate_regime`, with `q` the tilt of the true mechanism | refused. The plasmode reads them |
| `ey_policy`, `ate_policy` | as `ey_regime` and `ate_regime`, with `q` the policy applied to the natural treatment | three readings when the sum, or the difference of the two sums, is constant over the rows; else bias only |
| `msm` | one coefficient of the projection of `m(a, W)` onto the working model | three readings when the coefficient's covariate part is constant over the rows; else bias only |

The code reads the constancy from the generated law. A Gaussian process and an identity link have
a constant arm contrast. A logit link with a nonzero effect does not. The plasmode reads all three
readings for every target.

A ratio reads `log psi` with the fit's log-scale standard error against
`log T`. A refit with a ratio that is not positive is a retained failure. The six exact registry
rows cover every point target, so no study is needed.

The held-design truth of `ey_obs`, `par` and `paf` reads the held arm of each row. The plasmode
truth reads the frozen arm probabilities. A stratum target, such as `ate[S=1]`, sums over the
rows of its stratum only.

The intervention targets need the law `q(a | W)` of the arms at each row. The table gives its
source.

| intervention | `q(a \| W)` | held design | plasmode |
| --- | --- | --- | --- |
| `Static`, `Rule`, known `Stochastic` regime | the declared density, evaluated on the fitted rows | yes | yes, on the support points |
| `Incremental` tilt with factors `f` | `f_a g(a \| W) / sum_b f_b g(b \| W)` (Kennedy 2019) | no, because the held design does not know the true `g` | yes, with the frozen treatment model as `g` |
| modified treatment policy `d` on arms | `sum_s P(A = s \| W) T(s -> a \| W)`, with `T` the probability that `d` moves arm `s` to arm `a` (Díaz et al. 2023, Section 4) | yes, with the held arm of each row as `A` | yes, with the frozen treatment model as `P(A = s \| W)` |
| modified treatment policy `d` on a continuous dose | the branch probability on the dose `d(A, W)` of each branch | yes, with the held dose of each row as `A` | no, because the plasmode has no frozen law of a dose |

An MSM coefficient solves the working-model normal equations of `cleverly.msm` with `m(a, W)` in
place of the outcome regression. `Projection` in `validation/_point_generated.py` solves them by
its own Gauss-Newton iteration for the identity, log and logit links. The covariate part of a
coefficient is `e_j' M^-1 sum_a h m' phi (m(a, W) - m(a, V; beta))`. Under a Gaussian process and
the linear model `MSM.linear()`, the slope's part is 0 at every row, so the slope reads
all three. The intercept's part is `f(W)` minus its mean, so the intercept reads bias only.

A shift `a + delta` under a Gaussian process has the contrast `effect * delta` at every row, so
`ate_policy` against the natural course reads all three. A cap that keeps some rows at their own
dose makes the contrast vary over the rows, so the target reads bias only.
`tests/unit/test_generated_policies.py` checks both cases and a randomized policy.

The refit draws a new outcome, so a policy that reads the outcome law cannot apply. The table
gives the policy requests that are refused, and the roadmap id of each.

| request | refusal | roadmap |
| --- | --- | --- |
| a policy target on a fit with a missing treatment, in the held design | the held design reads the held arm as the natural arm. An unrecorded row has none | [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) |
| a cap that a tuner such as `DoseQuantile` resolves, or a `FittedPolicy` | the truth applies the declared map. A tuned cap or a fitted policy has no map until a fit resolves it | [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) |
| `arm_effects` on a continuous treatment | a dose has no arms. The scalar `effect` gives the term `effect * dose` | none. Declare `effect` |
| a risk-ratio tilt | the tilt reads the true mechanism, so only a plasmode can read it. That plasmode is not built | [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part E (c) |
| a learned rule | no generated truth | [X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) |

The held design keeps every observation indicator and the intermediate `Z`. The draw replaces
the outcome only, so a missing outcome stays missing at random. The table gives the rules for
each structure.

| structure | rule |
| --- | --- |
| controlled direct effect | each process adds `intermediate_effect * z` inside its link, with no arm interaction. The truth sets `z` to the declared value of the effect. A Gaussian contrast is then `c(v) - c(r)` |
| missing treatment | an unrecorded row takes the generated outcome of the first recorded row. A Gaussian fit scales the outcome by its range over every row, so the copy keeps that range a function of the recorded rows |

`TestUnrecordedRows` in `tests/unit/test_generated_observation.py` shows that `tmle`, `drtmle`
and `adaptive_iptw` give a bitwise equal estimate when these rows take other values inside the
range. A value outside the range moves the `tmle` estimate.

A held-design `att` or `atc` on a fit
with a missing treatment is refused. An unrecorded row's arm is unknown, so the population is
unknown. A continuous treatment has no arm target and is refused.
`tests/unit/test_generated_point_families.py` checks each truth against a closed form. It also
holds a mutation for the contrast direction, the population, the weights and the ratio scale.
`tests/unit/test_generated_observation.py` does the same for the natural-course targets, the
intermediate value and the stratum mask. Its mutations drop the stratum mask, set the wrong
intermediate value, and hide the clusters from the refit.

The default tests are `placebo`, `random_common_cause`, and `subset`. Each runs 20 replications by
default, so `refute()` costs about 60 fits. A check that needs more than 20 refits is opt-in.
The generated-outcome tests default to `DEFAULT_OUTCOME_REPLICATES` (400) draws. Pass them in
`tests=` to run them. `run_all(include_refits=True)` runs `refute()` with the default tests.

#### Adaptive-propensity IPTW refutation

`refute()` runs every point test on an `AdaptiveIPTW` fit. The estimator fits no outcome
regression, so three readings differ from a TMLE fit.

| reading | on `AdaptiveIPTW` |
| --- | --- |
| `placebo` with a declared mechanism | the refit takes the constant arm shares as its mechanism. In sample, the targeted and one-step forms then equal the arm-mean contrast of the permuted data |
| `random_common_cause` with a declared mechanism and complete data | no fitted function reads the noise column, so the paired shift is exactly 0 |
| `negative_control_outcome` | the control refits with the same estimator and no outcome bounds, because the estimator scales no outcome |

A fit with an estimated mechanism reports no interval, and takes the status
`estimated_mechanism_plugin`. Its readings use `plugin_std_error`, a diagnostic. The subset
detail names that spread. The generated-outcome tests and the plasmode then print the bias
reading only. This holds for every status that withholds an interval, so a C-TMLE `oat` fit
also reads bias only.

The placebo witness enumerates all 252 assignments of 5 treated among 10 units. In sample, each
refit equals the arm-mean contrast to `1e-12`, and the mean over the assignments is 0 to `1e-12`.
Cross-fitted, the arm labels swap to the complement assignment and negate the ATE. A mutation
that keeps two rows at their observed arm moves the mean. With weights, a refit equals the
weighted arm-mean contrast, and the mean is not exactly 0, because a weighted mean is a ratio.
`tests/unit/test_adaptive_iptw_refute.py` holds these witnesses.

The registry axis `method` reads `AdaptiveIPTW`, or `AdaptiveIPTW[one_step]` for the one-step
form. A row for these fits waits on
the follow-up study SI, so every study-backed reading prints descriptively until then.

#### Longitudinal refutation

A longitudinal result stores an unfitted copy of its estimator in
`result.estimator`, and the learners in it are copies too. A learner that the caller changes after
the fit therefore changes no refit (`tests/unit/test_settings_ownership.py`). The stored copy
fits no bootstrap and no simultaneous band. `refute()` refits it with the original fold labels and
repeat seeds. The `refute` row reads the `rerun_configuration` slot of `replayability()`. That slot needs
the stored copy and the regimen and MSM declarations, and it does not need seeded learners. The
table lists the tests that run on `LTMLE`, `SDR`, `IPSI`, the baselines,
and the survival, competing-risk, repeated-outcome, and MSM fits.

A test prints a verdict only
on a fit inside a calibrated scope. Every other test prints its numbers with `passed=None`. The
[longitudinal refutation study](method-evidence/refuter-calibration-longitudinal.md) calibrates
the placebo, subset and negative-control rules on seven configurations. Its subset rows were
withdrawn, so the subset test on a longitudinal fit is a reading: see
"Verdicts and evidence" under [Refutation operations](#refutation-operations).

| test | longitudinal draw | reference |
| --- | --- | --- |
| `placebo` | a Markov treatment trajectory per unit, masked by the observed at-risk pattern | 0 for a difference, 1 for a ratio, 0 for an MSM coefficient whose operator row vanishes |
| `random_common_cause` | one baseline noise column; with `noise_nodes=True`, also one noise column per node | the paired shift against the original fit |
| `subset` | units drawn without replacement, with their original fold labels | `SE * sqrt((n/m - 1) * n/(n - 1))` |
| `bootstrap_stability` | units drawn with replacement; each copy keeps the unit's fold | no reference |
| `negative_control_outcome` | the control in place of the outcome, with the original folds and seeds | the no-effect value. A level or a policy mean refuses the control |
| `future_treatment` | a point-treatment TMLE of a control on the treatment at node `t + 1` | 0 |
| `dummy_outcome`, `simulated_outcome` | a generated outcome on the held history | the sample-conditional truth |
| `plasmode` | resampled baselines, and a history drawn from frozen node models | the g-formula value of the frozen law |
| `bootstrap_measurement_error` | units drawn with replacement; each copy keeps the unit's fold. Each declared column takes noise at every node where it appears | no reference |

The placebo does not permute trajectories. A permuted trajectory gives a unit at risk the missing
treatment of a unit that left earlier. A permutation within each follow-up pattern makes the
treatment depend on the event process. `refute()` refuses `placebo_mode="permute"` and
`placebo_mode="draw"` on a longitudinal fit for this reason.

The placebo fits a covariate-free first-order kernel `K` to the observed treatments. It draws a
complete trajectory for each unit from `K`, independently of the panel, and then applies the mask.
So the placebo law factorizes as `P(O-) x K`, where `O-` is every non-treatment variable. Every
policy then has the value `E[Q_1(W)]`, and every policy contrast is exactly 0.

| node | draw |
| --- | --- |
| 1 | a node-1 treatment of a unit at risk |
| `t >= 2`, categorical previous node | the node-`t` treatment of a donor with the same previous treatment; the node-`t` marginal when no donor has it |
| `t >= 2`, continuous previous node | the node-`t` treatment of the donor with the nearest previous dose |
| a node whose declared support is a function | the within-band position of one of the 5 donors with the nearest previous value, mapped into the unit's band on the placebo history |
| held decision | the node-1 draw |

The exact null needs a positive kernel probability for each regimen. When `K` gives a static
regimen probability 0, the placebo prints that reason and runs no refit. A treatment that is
constant within each cluster draws one trajectory per cluster. A node that
the fit declares known keeps a known mechanism, which is the law of `K` given the drawn previous
treatment. A vector node with a continuous component has no kernel, and the placebo refuses it.
A parametric g-formula fit refuses `noise_nodes=True`, because the forward simulation would need a
law for the new covariates.

An MSM coefficient has an exact placebo value under the identity link only. The coefficient is 0
when its row of `M^-1 sum_c h_c phi_c` vanishes for each unit and horizon. Any other coefficient
prints its numbers against no reference.

`tests/unit/test_longitudinal_refutation.py` enumerates the placebo law of a two-node survival
panel and finds each contrast equal to 0 within `1e-12`. Its mutation control fits the kernel
within each follow-up pattern, and the contrast moves by more than `1e-3`.

A node whose declared support is a function takes the band-rank placebo of the point section. The
kernel runs on the within-band positions at that node. Each node's band is read on the placebo
policy frame `H'_t`, which holds the placebo doses of the earlier nodes. So a band that reads
`A_{t-1}` stays consistent.

Given the data, the drawn positions are independent of `O-`, and the
placebo dose at node `t` is a function of the history and the drawn positions, so the null holds
by induction. A cluster draws one position. The cluster's band is the intersection of its rows'
bands, read on the placebo frames. `refute()` refuses these cases before any refit.

| case | reason code |
| --- | --- |
| a held node with a callable band | `implementation_gap` |
| a declared atom at a banded node | `implementation_gap` |
| a cluster whose rows' bands share no dose on a placebo history | `implementation_gap` |
| a band that a placebo history makes inverted, `NaN`, or of another form | `invalid_declaration` |

`tests/unit/test_band_placebo.py` enumerates the placebo law of a two-node panel with censoring
and a node-2 band that reads `L_2` and `A_1`. The node-2 regression is free of the placebo
treatment within `1e-12`. Its mutation control maps node 2 on the observed `A_1`. The doses then
leave the band that the refit reads, and the regression moves by more than 0.1.

#### Continuous-time survival refutation

A `ContinuousSurvivalResult` stores a copy of its estimator and hazard learners, with its seed
resolved and the outer fold label of each row recorded, and its data as a `ContinuousSurvivalData`.
`result.estimator.refit(result.data, random_state=result.estimator.random_state)` reproduces the fit
bit for bit in one process. Every learner reads that seed: the folds, the lasso members, an unseeded
user treatment learner or sklearn hazard member (through `seed_unset`), the off-grid draws and the
band. `refute()` refits the stored estimator on a perturbed copy of the data. The
[continuous-time survival refutation study](method-evidence/refuter-calibration-continuous-survival.md)
calibrates the placebo `t` and the subset `rho` on a risk difference, and a fit inside its scope
gets a verdict. The subset rule's measured false-alarm rate there is 0.076 to 0.093, above the
nominal 0.05, inside the study's declared tolerance of 122 rejections in 1,000 trials. Every other
reading is descriptive: `passed` is `None`.

| test | draw | reference |
| --- | --- | --- |
| `placebo` | the treatment column permuted among the units (`"permute"`, the default), or drawn from its empirical marginal (`"draw"`) | 0 for `ate_regimen`, 1 for `rr_regimen`, read on the log scale |
| `random_common_cause` | one standard-normal baseline column; each refit keeps the fit's seed and so its folds | the paired shift against the original fit |
| `subset` | `min(n, max(20, int(fraction * n)))` units drawn without replacement, each with its original outer fold label | `SE * sqrt((n/m - 1) * n/(n - 1))` |

Treat censoring as cause 0. Then $P(\tilde T \ge u \mid a, L) = S(u^- \mid a, L) S_c(u^- \mid
a, L)$ holds for the observed cause-specific hazards with or without censoring at random, so the
identified risk and its efficient influence curve are functions of the observed law. Under the
permutation law the treatment is independent of the covariates and the outcome, so the identified
risk difference is exactly 0 and the ratio exactly 1. Every main-terms Cox model is misspecified on
that law, so double robustness does not carry the null. Symmetry does: at a zero arm coefficient the
risk-set mean of the placebo arm equals its marginal mean, so the Cox score for that coefficient
vanishes for any covariate coefficients, as the logistic score does. The working models' limits are
arm-symmetric, and the limiting difference is 0.

The placebo `t` is `mean / (sd / sqrt R)` over the refits, so it does not lean on the
influence-curve standard error, which need not hold on the misspecified placebo law. It reads the
mean over permutations, which is exactly 0 when both arms have the same size and carries a bias of
order $1/n$ otherwise; the detail names unequal arms. An arm's risk has no fixed placebo null: both
arms equal one functional of the observed hazards, which equals the marginal risk only when
censoring is independent of the event time given the covariates alone. The placebo is refused
there, and the `refute` row defers on `tests`, so `random_common_cause` and `subset` still run.

The subset reference holds for an asymptotically linear estimator whose refits keep the fit's
split, so each drawn unit keeps its outer label, compacted as on a point fit. Every draw is checked
against the engine's two guards before the first subset refit: an event of every cause in every arm
by the first target time, and every arm followed to the last target time. The random common cause
leaves the estimand unchanged, so its shift measures how far the nuisance fits move at this sample
size; with every learner seeded it carries no learner-seed noise.

The negative control, the generated outcomes and the plasmode, the two bootstrap tests,
`future_treatment`, `placebo_mode="markov"` and `noise_nodes=True` are refused before any refit.
`_continuous_survival_refute.py` holds each sentence, and
[X105](../roadmap.md#x105-negative-controls-generated-outcomes-and-resampling-for-continuous-time-fits)
tracks the first three. A refute with the default tests and replicates costs 60 refits of the fit (40 on an arm risk); at
n = 4,000 a cross-fitted default fit takes 60 to 120 s.

`tests/unit/test_continuous_survival_refute.py` checks each test and refusal. Its witnesses are a
placebo copy whose treatment moved, a placebo `t` inside [-3, 3] beside an original `|t| > 5`,
subset refits whose fold labels equal the fit's at the drawn rows, and a noise column that moves
some estimate. Its mutation controls are a refit at another seed, an unseeded SAGA treatment learner
without `seed_unset`, a placebo that keeps 80% of the recorded treatments (`|t| > 5`), and a subset
refit that redraws its split.

#### The longitudinal plasmode

The plasmode resamples the baseline rows of the fit. It draws the rest of each history from models
that it fits on the panel once and then holds fixed. The table gives the model of each node.

| variable | frozen model | design |
| --- | --- | --- |
| a time-varying column with values 0 and 1 | logistic | `W`, the earlier columns, and `A_1` to `A_{t-1}` |
| any other time-varying column | Gaussian linear, with the residual standard deviation | the same |
| `A_t` | logistic, clipped to the fit's `g` bounds | `W`, `L_1` to `L_t`, and `A_1` to `A_{t-1}` |
| censoring after node `t` | logistic | `W`, `L_1` to `L_t`, and `A_1` to `A_t` |
| outcome | `mu + f(W) + effect * (A_1 + ... + A_T) + history_effect * h(L) + e` | `h` is the root-count standardized sum of every time-varying column |
| `Y_t` of a repeated outcome | the outcome row, with `t` in place of `T` and `h` over the columns of nodes 1 to `t` | the drawn `Y_t` is also the copy that opens the block of node `t + 1` |
| event at node `t` of a survival or competing-risk fit | the declared hazard, with `history_effect * h_t` added to each log-odds | `h_t` is the same sum over the columns of nodes 1 to `t` |

Each model fits on the units present at its node. Such a unit is uncensored and has no event
before the node. The draw orders a node as `L_t`, `A_t`, `C_t` and then the event, as the
container does.

The truth is the sequential g-formula of the frozen law under the regimen, with no censoring.
The table gives the two forms of the truth.

| law | truth |
| --- | --- |
| every time-varying column is binary, and at most 4,096 branches per support point | enumerates every branch of every history, so it is exact |
| any other law | averages `N` simulated histories per support point |

A pilot of 64 histories sizes `N` so that the Monte Carlo standard error is at most 2% of the
fit's standard error, with `N` at most 2,048. The report prints `N` and that standard error. The
bias and coverage readings add that standard error to each interval in quadrature. The plasmode
resamples `W`, so every target reads all three readings.

A survival truth at horizon `h` is the mean of `sum_{t <= h} S(t - 1) p_j(t)` over the histories,
where `S` is the probability of no event through a node. The truth carries `S` on each history,
so only `L` and `A` branch.

Only the plasmode reads `history_effect`. The held design keeps `L`, whose law under a regimen
it does not know, so `simulated_outcome` refuses a nonzero `history_effect`. A point fit also
refuses it.

`tests/unit/test_longitudinal_plasmode.py` works the g-formula by hand on a two-node panel with a
binary `L_2` that reads `A_1`. It checks a static regimen, a rule, and a stochastic node against
the enumerated truth to `1e-12`. Its mutation control holds `L_2` at its law under the observed
`A_1`, and that naive truth differs by more than 0.05. A static contrast and a rule pass at
R = 400 on that panel, and a contrast passes on a panel with a Gaussian `L_2`.

Two tests in the same file lower the limits. Past the branch limit, the truth samples. At a draw
cap of 4, the bias interval widens.

`tests/unit/test_repeated_plasmode.py` checks the Monte Carlo truth of `Y_2` against its
closed form within four standard errors. In that panel, `L_2` is Gaussian linear in `W`, `A_1`
and `Y_1`. The naive truth holds `Y_1` at its observed value and differs by more than 0.02. A
repeated contrast passes at R = 400.

`tests/unit/test_survival_plasmode.py` works the same g-formula for a survival hazard that reads
`L_2`. It checks static regimens, a rule, each horizon, and both causes of a competing-risk fit to
`1e-12`. The naive truth differs by more than 0.01. A survival contrast passes at R = 400 with
n = 1,500. The mean of 40 competing-risk refits lies within four standard errors of the truth.

The table gives the panels that the plasmode refuses, with roadmap id
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator).

| panel | reason |
| --- | --- |
| a held baseline decision, or a node with no treatment decision | the draw draws one treatment at each node |
| a declared known mechanism | the frozen model replaces the declared one |
| a clustered or weighted panel | resampled rows do not carry the cluster or weight law |
| a regimen with a tuned cap, a fitted policy or an odds tilt | the truth has no frozen map for the node |
| a treatment node with levels other than 0 and 1 | the outcome adds the effect once per treated node |

#### Generated outcomes on the held history

The draw keeps `W`, `L`, `A` and `C` of each unit and replaces the outcome. The outcome at node
`t` is `f(W) + effect * (A_1 + ... + A_t) + e_t`, with fresh Gaussian noise `e_t`. The sum runs
over the decision nodes, so a held design adds the effect once. `dummy_outcome` sets `f` and
`effect` to 0. An end-of-study outcome is the node-`T` value. A repeated outcome draws every node,
and its copies in the node histories keep the original values.

The outcome reads no `L`, so each static regimen `a` has an exact level. That level is the
weighted sample mean of `f(W)`, plus the noise mean, plus `effect` times the sum of `a` up to the
horizon. A difference contrast is the difference of two levels. The independent process gives
every policy contrast the value 0. The held censoring reads `L`, and the generated outcome does not,
so the censoring stays at random.

| target | `dummy_outcome` | `simulated_outcome` |
| --- | --- | --- |
| a static-regimen difference contrast | bias, standard-error ratio, coverage | bias, standard-error ratio, coverage |
| a static-regimen level | bias, standard-error ratio, coverage | bias |
| a dynamic, MTP, stochastic or incremental policy | bias, standard-error ratio, coverage | refused, `IMPLEMENTATION_GAP` |

A level of `simulated_outcome` has a covariate part `f(W) - mean f(W)` in its influence curve. With
`W` held, that part is fixed, so the standard-error ratio and the coverage have no held-design
reference. A contrast cancels `f(W)`. Coverage also needs a correct censoring
model, so the report prints the uncensored share at each node. A policy that reads `L` or the
natural treatment has an unknown truth when `L` is held.

A survival or competing-risk fit replaces its events, not one outcome. Its declarations are hazards.

| fit | declaration | event probability at node `t` for a unit at risk |
| --- | --- | --- |
| survival | `LogisticHazardOutcome(intercept, effect, adjustment_scale, history_effect)` | `expit(intercept + f(W) + effect * d_t)` |
| competing risks | `MultinomialHazardOutcome(intercepts, effects, adjustment_scale, history_effect)` | `exp(eta_j) / (1 + sum_k exp(eta_k))` for cause `j`, with `eta_j = intercepts[j] + f(W) + effects[j] * d_t` |

`d_t` is the number of treated decision nodes up to `t`. The cause probabilities and the
probability of no event sum to 1, which independent per-cause logistic hazards do not ensure.
`dummy_outcome` needs a hazard with every effect 0 and `adjustment_scale=0`. The default Gaussian
declarations are refused on these fits. The held design refuses a nonzero `history_effect`, which
only the plasmode reads.

The draw recodes the exit before it draws the events.

1. An original event at node `t` becomes censoring at `t`. The generated outcome is not observed
   at that node.
2. Original censoring stays.
3. While a unit is under observation, it has the generated event with the declared probability
   and fresh noise. After an event, its later nodes are missing.

The container orders a node as `L_t`, `A_t`, `C_t`, `Y_t`, and a unit censored at `t + 1` must
hold `L_{t+1}` and `A_{t+1}`. A unit with an original event at `t` holds neither, so the recode
censors it at `t`. The recoded censoring reads the original outcome. The generated event reads
`W`, the treatments and fresh noise, so the censoring stays at random given the recorded history.
The report prints the uncensored share after the recode at each node, because the recode censors
every original event.

The truth of a static regimen `a` at horizon `h` is the weighted sample mean of
`sum_{t <= h} S(t - 1) p_j(t)`, where `S` is the probability of no event through a node. A
hazard that reads `W` gives each risk and contrast a covariate part, so these read bias only. An
independent hazard gives every policy contrast the value 0. A fit that declares a known censoring
mechanism is refused, because the recode changes the censoring law.

`tests/unit/test_longitudinal_generated_events.py` enumerates a two-node law whose original event
reads `L_2`. The g-formula of the recoded and censored law equals the uncensored closed-form risk
within `1e-12`. Its mutation control lets the generated hazard read `L_2`, and the two values
differ by more than `1e-2`.

The registered `generated_outcome` rows cover point fits only. Their bands were measured there,
and sequential regressions, censoring weights and per-node targeting change the variance. So each
longitudinal reading prints its numbers with `passed=None` until a longitudinal study registers a
row.

On an end-of-study or repeated fit, the tests refuse a non-Gaussian outcome, declared `q_bounds`,
and a classifier outcome learner. A cross-fitted Gaussian panel must declare `q_bounds`, so these
tests run on a fit with `n_folds=1`. Every longitudinal fit refuses an MSM coefficient and a node
whose levels are not 0 and 1.
`tests/unit/test_longitudinal_generated_outcomes.py` checks each truth with a nonzero effect, and
checks that the mean of 40 refits lies within four Monte Carlo standard errors of the truth.

#### Negative controls

A negative-control outcome has the shape of the primary outcome. An end-of-study fit takes one
value per unit. A repeated-outcome fit takes one value per unit and node. The copies of the primary
outcome in the node histories do not change, so each adjustment set stays the same. A survival or
competing-risk fit refuses the control, because the event indicators define the risk sets.

A control fit is an auxiliary fit, so `refute()` sets its outcome bounds. A binary control takes
no bounds. A continuous control takes its observed range on a cross-fitted fit, or on a fit that
declares `q_bounds`. This is the usual TMLE choice (Gruber and van der Laan 2010). The report
prints the bounds.

A continuous control on a fit whose outcome learner only classifies (a classifier, a pipeline
ending in one, or a Super Learner of classifiers) needs a regression learner. A longitudinal fit
uses its pseudo-outcome learner, or `negative_control_learner=` when given. A point fit has no
regressor, so the request is refused before any refit unless `negative_control_learner=` declares
one. A classifier that accepts float labels, such as CatBoost's, fits one class per distinct
value, so it cannot stand in. The keyword is ignored, with a warning, where no such control is
regressed (`tests/unit/test_negative_control_learner.py`).

The detail of the negative-control and future-treatment tests names the control fit's outcome
learner and family, and says when the pseudo-outcome learner or the declared control learner
stood in. No refutation reads a simultaneous band, so the future-treatment control fit builds
none, and neither does any refit of a point fit that built one; a fit that built no band refits
unchanged
(`tests/unit/test_refuter_input_reuse.py`).

**A control the adjustment set determines.** If the control is a function of the adjustment set, its
true adjusted contrast is 0 whatever the confounding. When the control fit also reproduces the
control exactly, the test cannot detect bias. A fit that misses part of the function can give an
estimate away from 0. What an exact fit prints depends on the fluctuation:

- With a linear fluctuation, or for a continuous control with no outcome bounds, the estimate and
  its standard error are both rounding error, and the test withholds `z`.
- With a logistic fluctuation, for a binary control or a continuous one with outcome bounds, a small
  residual remains. The estimate is close to 0, but its standard error is as small, so the test
  prints a `z` of ordinary size, which can pass 1.96 and says nothing about bias.

The default kind refuses only exact degeneracy before any refit: a control equal to an adjustment
column, a constant control, or a linear residual share below `1e-8`. A control that the adjustment
set explains almost entirely but whose small residual carries the unmeasured cause still detects the
bias, so the default kind applies no larger floor. The control fit's Wald test then withholds `z`
when its standard error is below `1e-8` times the control's standard deviation (or below `1e-8` on a
unitless scale, such as a log ratio). This covers a control that the fit reproduces to rounding
error, such as a nonlinear function that a flexible learner fits exactly, or a baseline column copied
to every node of a repeated outcome. It does not cover the small residual of a logistic fluctuation.

A standard error at rounding scale shows only that `z` is noise. A control that the treatment and
the adjustment set determine together, such as `2W + 3A` fitted in sample, gives one too, with an
estimate of 3. So the report reads the estimate before it explains the result:

| distance of the estimate from the no-effect value, over the same scale | what the report says |
| --- | --- |
| at most `1e-8` | equal up to rounding, as for a control that the adjustment set determines (on a longitudinal fit, the baseline covariates) and the model fits exactly, so no evidence against bias |
| above `1e-6` | not at the no-effect value: check whether the control was computed from the treatment |
| between the two | only that the test reads nothing |

`tests/unit/test_negative_control_degenerate.py` holds the refusals, the guard, the three readings,
and a control mostly in the adjustment set that must still run and detect the bias.

`negative_control_kind="pre_treatment"` declares a control that precedes the first treatment. The
form applies to point and longitudinal fits. `refute()` refuses the control in two cases.

| refusal | reason |
| --- | --- |
| the control equals an adjustment column | the control fit drops a measured confounder |
| the cross-fitted residual variance share is below `negative_control_floor` | the estimate is 0 because the control has no free variation |

The adjustment set is the covariates of a point fit and the baseline of a longitudinal fit. The
share is the residual variance of a 2-fold cross-fitted linear regression of the control on the
adjustment set, over the control variance. The folds use a fixed seed, so the `refute` row and the
call compute the same share. The default floor is 0.01.

The `future_treatment` test reads a control `C` that the fit does not use. Under no unmeasured
confounding of `A_{t+1}`, the control is independent of `A_{t+1}` given the history `H_{t+1}`. That
history is `W`, the earlier treatments, `L_1` to `L_{t+1}`, and each earlier repeated outcome. The
test fits a point-treatment TMLE of `C` on `A_{t+1}`, adjusted for `H_{t+1}`, on the units at risk at
node `t + 1`. `future_treatment_node=t` selects the node, and the default is 1.

The test uses the outcome and treatment learners and the fold count of the fit, raised to five
where a cross-fitted fit used fewer. The bounds rule
and the learner rule of the negative-control outcome apply to the control. Its p-value is the
control fit's own Wald test of 0, as for the negative-control outcome.

On a `"mover"` or `"skew_t"` interval that test inverts the asymmetric interval, so its z is the
normal-equivalent z of the p-value, `Phi^-1(1 - p/2)`, not the estimate over its standard error.
The p-value stops at the inversion grid's floor of `1e-15`, so this z stops at about 8.03 however
far the estimate lies. The detail of both control tests names that z, says when it sits at the
floor, and prints the estimate's distance from the reference in standard errors beside it
(X174-F2).

The reading is valid only when `C` is measured before `A_{t+1}`, has no effect on `A_{t+1}`, and gets no feedback from `A_{t+1}`. The
code cannot check this condition, so the report states it and stays at `L0`. `refute()` refuses
these requests.

| request | reason |
| --- | --- |
| a point-treatment fit | no later treatment node exists |
| one decision, or a held design | no later treatment exists |
| `future_treatment_node` at the last node | no node `t + 1` exists |
| fewer than five clusters at risk at node `t + 1`, on a cross-fitted fit | the control is one TMLE split, which needs five folds |
| a control equal to a column of `H_{t+1}` | the fit adjusts for it by design |
| a control whose cross-fitted residual share on `H_{t+1}` is below `negative_control_floor` | it is nearly a function of the history, so it is associated with `A_{t+1}` by design |
| a control constant on the units at risk | its estimate is 0 by construction |
| a later node that is not binary | `IMPLEMENTATION_GAP`, roadmap X82 |

`tests/unit/test_longitudinal_negative_controls.py` holds the witnesses. An unmeasured `U` that
moves `A_2` and the control gives `|z| > 6`. The same control without that path gives `|z| < 3`. A
control that `L_2` drives reads 0 with `L_2` in the history. With `L_2` removed, the same
control gives `|z| > 6`.

#### Structural nested mean refutation

A `StructuralNestedMean` result declares the `structural` assessment family. It keeps a copy of
its settings and, in `result.repeats`, each outer split with the seed that drew it. An unseeded fit
draws each seed once and uses it for its split and for every ensemble that inherits a seed. A fit
with `repeats` above 1 reads `folds=k,repeats=R` as its cross-fitting, which no verdict scope
covers.

`refute()` runs the five tests below. The placebo and negative-control rules print a
verdict on a fit inside the SN1 scope of the
[longitudinal refutation study](method-evidence/refuter-calibration-longitudinal.md). That scope
is the regimen contrast, intercept-only blips, five folds of one split, two treatment decisions,
no censoring, unweighted rows, and $n \ge 1000$. The cell ran GLM nuisances, and another learner is covered under the product-rate
condition, which no cell measured. Every other reading prints its numbers with `passed=None`.

| test | structural draw | reference |
| --- | --- | --- |
| `placebo` | a Markov treatment trajectory per unit, as for a longitudinal fit, with no mask | 0 for a blip coefficient and for a regimen contrast. A level has no reference and refuses the placebo |
| `random_common_cause` | one baseline noise column; with `noise_nodes=True`, also one per node. Each refit keeps every original split and its seed | the paired shift against the original fit |
| `subset` | units drawn without replacement, with their original fold labels | `SE * sqrt((n/m - 1) * n/(n - 1))`, with the plug-in SE of a fit that reports no interval |
| `bootstrap_stability` | units drawn with replacement; each copy keeps the unit's fold | no reference |
| `negative_control_outcome` | the control in place of the outcome. The refit keeps every original split and its seed | 0 for a blip coefficient and for a regimen contrast. A level refuses the control |

The placebo law factorizes as `P(O-) x K`. No covariate and not the outcome reads the drawn
treatment, so `E[Y | H_t, A_t]` is free of `A_t`. Every true blip is then 0, and `psi = 0` solves
the population g-estimating equation of each node. A regimen contrast is linear in the blips, so
it is 0 without a positivity condition on the regimen.

`tests/unit/test_structural_refutation.py`
runs the package g-estimation on an enumerated two-node law. The observed law gives the blips 0.74
and 0.6. The placebo law gives 0 within `1e-12`. Its mutation control lets the drawn node-2
treatment read the observed one, and the node-2 blip moves to 0.387.

A subset draw that leaves a fold with fewer than 2 units of a treatment level at some node is
refused before the first subset refit. The g-estimating equation of that node would have no
treatment variation in the fold. Raise `subset_fraction`, or drop `subset`.

The negative-control outcome follows the negative-control rules above, and the
pre-treatment form reads the baseline as its adjustment set. A control outside {0, 1} is a
regression target, which `regression_learner` fits. When that setting is `None` and the outcome
learner only classifies, or is a binomial `GLM`, `refute()` refuses the control before any refit.
The witness test fits a control that `A1` moves beyond its history, and its z exceeds 5. A
control independent of the treatment gives a z below 2.

The other operations of the family do not run. The table gives the reason of each.

| operation | status | reason |
| --- | --- | --- |
| `support`, `nuisance_models` | `unavailable`, `api_redirection` | the fit records its positivity and learner diagnostics in `result.diagnostics` |
| `score_equations`, `corrections`, `truncation_curve` | `not_applicable` | g-estimation solves its equations by a linear solve, uses no correction system, and applies no mechanism bound |
| omitted-variable analyses, `evalue` | `unavailable`, `implementation_gap` | no Riesz representer or risk-ratio scale of a blip is derived. [F16](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) tracks the bound |
| `simulated_confounding` | `unavailable`, `implementation_gap` | [F13](../roadmap.md#f13-longitudinal-simulated-confounding-replay) |
| `missingness`, `tipping_gamma` | `not_applicable` | the estimator refuses missing outcomes and censoring |

The generated outcomes, the future-treatment control, and the measurement-error bootstrap of a
structural fit are refused with the roadmap id
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator).

#### Verdicts and evidence

A rule prints a verdict only when evidence backs it. `VERDICT_EVIDENCE` in
[`validation/_interpretation.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_interpretation.py)
holds that evidence as frozen `VerdictEvidence` rows. Each row names an instrument, a rule, a
rung, the theory behind it, and a `CalibrationScope`. A fit outside the scope of every row gets the
numbers and `passed=None`. `summary(detail="full")` prints the main axes that the nearest row
covers, and every axis on which the fit differs from it. The nearest row differs least on method,
outcome family and treatment kind, and then on all axes. On a tie, the first row in
`VERDICT_EVIDENCE` order wins.

| rung | what backs the reading |
| --- | --- |
| `L0` | a description of what moved, with no reference law |
| `L1` | a stated reference law whose size or power has no measurement |
| `L2` | an exact reference law, or a measured size and power on the configuration of the fit |
| `L3` | an `L2` reading with a comparator or an external truth beside it |

A verdict needs `L2` or above. A `CalibrationScope` has these axes: method, estimand kind, outcome
family, treatment kind, cross-fitting, inference status, known mechanism, arm count, node count,
weights, the declared target, the fit's settings, targeting scheme, density-ratio route, bounds on
n, covariates per row, their square over n, the square of a model's columns over n, minimum event
count, and cluster count.
A longitudinal row also names the number of treatment decisions, the node whose outcome the
estimand reads, the survival model and the kinds of the regimens. Two flags restrict it further: whether
the row covers an in-sample fit with a learner outside the Donsker classes
(`in_sample_adaptive`), and whether it covers missing or censored data (`coarsened`: a missing outcome or treatment, or censoring). An
unset axis covers every value.

The declared target is what a policy, regime, treatment plan or working model does, such as
`band-capped shift +0.5 and natural course`. A row of a point policy or regime also needs the name
that its study gave it, because the estimand kind holds that name. A target that `cleverly` cannot
describe, such as a rule that moves only some rows, is covered by no row.

The settings are
the ones that `FitConfiguration.procedure` lists, on a point fit as well as on a longitudinal one:
a declared `g_bounds=`, one-step targeting, targeting looser than the default, the guard and the
reduced regressions of a `DRTMLE`, and others. A row covers the settings that its study ran. It
therefore refuses a declared bound that no cell ran, even one that clips no fitted value, because
the fit does not record everything the bound touched.

`tests/unit/test_verdict_setting_homes.py`
lists every constructor and `fit` argument of each class that a row names, with the axis that
holds it or a fit which shows that the reading does not depend on it. A seed, a resource, a band
setting and a data column carry a stated reason and no fit. The rows of the E-value,
omitted-variable and marginal-bound limits restrict the confidence level, so a limit at a level
that no cell ran reads as descriptive.

Of the rows that rest on a simulation study, only the four `+weighted` rows of the
[targeted missingness tilt](method-evidence/missingness-tilt.md) cover a weighted fit. Every other
study ran unweighted rows. The known-answer tests `dummy_outcome` and `simulated_outcome` rest on an
exact reference, so they still give a pass or fail on a weighted point fit.

No axis pins a nuisance learner. A cross-fitted fit with another
learner is covered under the product-rate condition, which no cell measured, and each row's
sentence says so. The fit still records its learners' fingerprints.

`passed` has three values. `RefutationResult.passed` is `False` when any test failed. It is `None`
when any test is descriptive and none failed. It is `True` when every test passed. `bool(report)`
raises `TypeError` for `None`, so a descriptive report never reads as a pass.

| test | rule | rung today |
| --- | --- | --- |
| `dummy_outcome`, `simulated_outcome` | bias band | `L2` on a point fit, at 400 draws or more |
| `dummy_outcome`, `simulated_outcome` | standard-error ratio band and coverage band | `L2` on a point fit where the covariate part of the influence curve is zero, and at 400 draws or more. Not printed on a fit whose status withholds an interval |
| `dummy_outcome`, `simulated_outcome` on a longitudinal fit | all three bands | descriptive until a registered study adds a row |
| `placebo` on a longitudinal fit | t | `L2` on the seven configurations of the [longitudinal refutation study](method-evidence/refuter-calibration-longitudinal.md): `LTMLE`, `SDR`, `IPSI`, the three baselines and `StructuralNestedMean`, each with the settings its cell ran, two treatment decisions, static plans that differ at every decision (for `IPSI`, the odds `x2` against `x1`), the contrast at the last node, one split, unweighted rows and $n \ge 1000$; the cells ran GLM nuisances. The survival cell ran the iterated mean, so a hazard fit prints no verdict |
| `subset` on a longitudinal fit | rho | descriptive. The same study registered it on all seven configurations, and the rows were withdrawn: its size there was 0.045 for `SDR`, but on another two-node law inside that configuration (nonlinear outcome regressions, treatment models correct through basis columns, $n = 2500$; a valid pipeline: bias 0.04 SD, SE ratio 0.96, coverage 0.946) it rejected 76 of 600 data sets (0.127) |
| `negative_control_outcome` on a longitudinal fit | z | `L2` on the six end-of-study configurations of the same study, with the same limits, for a Gaussian control |
| `placebo` on a point fit | t | `L2` on the configurations of the [point refutation study](method-evidence/refuter-calibration-point.md): `TMLE` on a Gaussian and a binary outcome, greedy `CTMLE`, and `DRTMLE(reduced_crossfit="pooled")` with a declared and an estimated mechanism. The default `DRTMLE` fits its reduced regressions fold by fold, which no cell ran, so it prints no verdict. Each row covers the ATE of two arms, five folds, unweighted rows, every outcome recorded and $n \ge 2000$. The cells ran GLM nuisances, and on the binary outcome a depth-2 booster too; another learner is covered under the product-rate condition, which no cell measured |
| `negative_control_outcome` on a point fit | z | `L2` on the T1, T2 and D1 configurations of the same study: `TMLE` with GLM nuisances on either outcome, and `DRTMLE(reduced_crossfit="pooled")` with a declared mechanism, with the same limits |
| `subset` on a point fit | rho | descriptive. The same study registered it on T1, T2 and D1, and the rows were withdrawn: its size there was 0.025 to 0.045, but on another law inside T1's configuration (X130's law L1 with GLM nuisances on its basis columns, a valid pipeline: bias 0.008 SD, SE ratio 0.97, coverage 0.94) it rejected 165 of 1,200 data sets (0.14) at $n = 2000$ and 4000. No scope axis separates the two laws |
| `placebo` with the band-rank draw | t | `L2` on the PJ1 and LJ1 configurations of the [band-rank placebo study](method-evidence/refuter-calibration-band.md): `TMLE` of a shift of 0.5 capped at a covariate band, and `LTMLE` of a shift of 0.25 capped at the band of each of three nodes, each against the natural course. Both require five folds, unweighted rows, $n \ge 2000$ and a verified classifier density ratio in the original fit and every placebo refit. The cells ran one classifier, a quadratic logistic regression. Another classifier is covered under the product-rate condition, which no cell measured |
| `placebo`, `subset` on a continuous-time survival fit | t, rho | `L2` on a risk difference of the [continuous-time survival refutation study](method-evidence/refuter-calibration-continuous-survival.md)'s configuration: the default `ContinuousSurvivalTMLE` with two causes, its switched variance, ten folds, unweighted rows, three target times in the fit, $n \ge 1000$, and a target time holding 43% to 79% of the observed events. Its size rule allows 122 rejections in 1,000 trials, a looser tolerance than the other rows, and the subset rule's measured false-alarm rate is 0.076 to 0.093. |
| `placebo`, `subset`, `random_common_cause`, `negative_control_outcome`, `future_treatment` on any other fit | t, rho, paired shift, z | descriptive until a registered study adds a row |

The equivalence bands are `|bias| <= 0.20` standard deviations of the draws, a standard-error ratio
in [0.85, 1.15], and a coverage in [0.88, 0.99]. A reading passes when its 95% interval lies inside
its band. The bias interval is the normal approximation `1.96 sd / sqrt(R)`, which treats the
draws as i.i.d. given the held design; it is close at 400 draws and loose at the small counts that
print without a verdict. The coverage interval is the Clopper-Pearson interval.

A budget below 400 draws still runs, and its readings print at `L1`. So do readings against
bands other than `EquivalenceBands()`'s, at any count, because only the default bands were
calibrated. A budget below 10 draws is refused, because an interval needs a spread. At 400 draws
and no bias, the three readings pass together with probability 0.93; at 100 draws the probability
is 0.003. `tests/unit/test_refutation_gate.py` checks the bands and the gate.

The readings are conditional on the held design: the test keeps `A` and `W` and redraws only `Y`.
The 0.93 holds for a Gaussian process when the outcome model fits the declared mean `m(a, W)`. An
outcome model that misses the mean has a conditional bias of the order of the standard error
within one held design, even where the estimator is consistent across data sets. Its bias reading
can then fail in most runs.

A non-Gaussian process that reads the standard-error ratio can fail somewhat more often by chance,
even with a correct outcome model. A declared level study (X173-F6) measured the false-fail rate of
a correctly specified linear or logistic pipeline on the default bands at 400 draws, over 3,200
runs per configuration at `n = 1000` unless the row says otherwise. Each interval is a Wilson
interval at $z = 2.865$, Bonferroni over the twelve non-Gaussian rows; the Gaussian anchor's is at
95%. A flat process has no covariate part.

| configuration | false-fail rate | interval |
| --- | --- | --- |
| Gaussian `simulated_outcome` (anchor) | 0.063 | 0.055 to 0.072 |
| yes-or-no `dummy_outcome`, flat | 0.069 | 0.058 to 0.083 |
| the same at `n = 4000` | 0.072 | 0.060 to 0.086 |
| the same with outcome prevalence 0.05 | 0.064 | 0.053 to 0.078 |
| the same, cross-fitted | 0.085 | 0.072 to 0.100 |
| the same, risk ratio read on the log scale | 0.075 | 0.062 to 0.089 |
| the same, ATT | 0.067 | 0.055 to 0.081 |
| yes-or-no `simulated_outcome`, flat | 0.065 | 0.054 to 0.079 |
| yes-or-no `plasmode` | 0.072 | 0.060 to 0.086 |
| bounded `simulated_outcome`, flat, cross-fitted | 0.081 | 0.068 to 0.096 |
| the same at `n = 4000` | 0.077 | 0.065 to 0.092 |
| bounded `dummy_outcome`, flat, cross-fitted | 0.086 | 0.072 to 0.101 |
| bounded `plasmode`, flat, cross-fitted | 0.088 | 0.075 to 0.104 |

Every interval except the last two lies at or below 0.10, so those rows meet the 0.90 pass level.
The last two reach above 0.10 and meet it only to within the interval. Most of their excess fails
cross the upper edge of the standard-error ratio band, which is the nearer edge on the log scale.
Relative to the Gaussian anchor, the reported standard error of the cross-fitted fits at
`n = 1000` is about 0.8% larger than the spread of the draws. Cross-fitting goes with this shift on
the yes-or-no law too, while the yes-or-no `dummy_outcome` without cross-fitting shows no shift at
either size.

On one held design the reported interval of the ratio is consistent with the seed-to-seed spread.
The study bounds any between-design standard deviation of the ratio at about 0.01. The shift
roughly halves from `n = 1000` to `n = 4000` on the bounded process. Multi-arm designs, the
identity link with a covariate part, odds ratios and other learners were not measured.

A `placebo` fit that declared a known treatment mechanism keeps one on the placebo law. The
placebo law draws treatment independently of the covariates, so the exact mechanism is the arm
shares of the placebo column, constant in `W`. A refit that re-estimated the mechanism would
refute another configuration of the estimator.

A `subset` refit keeps the original fold label of each drawn row, in the original repeats. The
refit redraws no fold. A subset of whole clusters keeps whole clusters on a clustered fit. The
reference counts sampling units, and the scatter reads the units that the draw kept.

A `random_common_cause` refit reuses the seed of the original fit, so the original fit is the
paired baseline. `seed_spread=True` adds refits that omit the noise column, to measure the spread
across seeds. That option doubles the refit count, so it is opt-in.

`random_common_cause` adds one column of independent noise, and the refit must accept that column.

| estimator | what the refit runs |
| --- | --- |
| `TMLE` | the estimator |
| `CTMLE` with an explicit `ordering=` | a copy whose ordering is the declared ordering, then each added covariate |
| `DRTMLE` with an `evaluation=` companion that lacks the added column | a copy without the companion |

An explicit ordering ranks covariates by their prior relevance. Independent noise has none, so the
noise goes last. `CausalData.with_extra_covariate` also appends the column last. The companion
enters no fit, fold, or score, so the refit reports the same estimate without it.
`tests/unit/test_drtmle_companion.py` checks that bit for bit. Neither copy changes the fitted
estimator. `TestAnAddedCovariateGoesAfterTheDeclaredOrdering` and
`TestARefitDropsACompanionThatLacksACovariate` in `tests/unit/test_capability_row_predicates.py`
check both cases.

`refute_refusal` in `validation/refute.py` holds every refusal of a request before any refit.
`refute()` first checks its argument values with `_validated_tests`. An unknown test name and an
invalid `n_replicates` raise `ValueError`. `result.diagnostics.refute()` runs the same check before
it reads its capability row. The call then raises the first refusal of this table as
`CapabilityError`.

| order | rule | refuses |
| --- | --- | --- |
| 1 | `estimator` | a result with no estimator |
| 2 | `estimand` | an estimand that the fit did not report |
| 3 | `no_effect_null` | `placebo` or `negative_control_outcome` on an outcome or policy mean, or a target with no registered null. `negative_control_outcome` also refuses an MSM coefficient. `placebo` on a point-treatment MSM coefficient refuses only a continuous dose grid |
| 4 | `row_set_under_plan` | `bootstrap_measurement_error` or `bootstrap_stability` on a fit given `split_plan=` |
| 5 | `generated_rule` | a generated-outcome test under bands that are not exactly `EquivalenceBands` |
| 6 | `generated_eligibility` | a generated-outcome test whose fit, estimand, or process has no derivation, such as a direct fit that records no identification |
| 7 | `measurement_declaration` | `bootstrap_measurement_error` without exactly a `BootstrapMeasurementError` declaration |
| 8 | `measurement_rule` | `bootstrap_measurement_error` under a rule that is not exactly `EmpiricalInclusionRule` |
| 9 | `measurement_eligibility` | a measurement-error declaration that the data of the fit cannot carry |
| 10 | `stability_eligibility` | `bootstrap_stability` on data that is not point-treatment `CausalData`, or with fewer than 2 draws |
| 11 | `measurement_budget` | a `bootstrap_measurement_error` draw count below the floor of its rule |
| 12 | `generated_budget` | a generated-outcome draw count below 10 |

On a learned-rule fit, `random_common_cause`, `subset`, `bootstrap_stability` and `bootstrap_measurement_error` hold the realized rule of each original row fixed.
A subset or a resample carries the rule of each kept row, so a duplicated row carries it twice.
The measurement-error draw perturbs the covariates after the resample, so each unit keeps the rule at its recorded covariates.
Each refit then estimates the value of the fit's own rules, as the [learned-rule replay](#simulated-common-cause-stress-surface) does.
The placebo refits as the fit did, because the placebo law gives every rule the value `E[Y]`.
The placebo reads the learned-rule level against the weighted mean of the outcome.

The covariance between the folds that learned the rules is part of the placebo's standard errors, because the placebo learns its rules again.
The `subset` test holds the rules fixed, so its predicted spread reads the curve's standard error.
The noise test measures its shift in units of the reported standard error, so the same shift reads smaller where that covariance is large.

`tests/unit/test_refute_learned_rule.py` recomputes each refit by hand and relearns the rule as a mutation control.

At a level $z$ of the intermediate the placebo permutes the treatment alone, so every rule's value
on the placebo law is $\theta_z = E_W E(Y \mid Z = z, W)$, not $E[Y]$. The reference is then a TMLE of
the arm mean of $Z = z$ on the design $(W, Z, Y)$, under the fit's outcome learner, its intermediate
learner as the mechanism of $Z$, its folds, seeds, report, weights and strata, fitted once on the
original rows (`src/cleverly/validation/_level_placebo.py`). An efficient reference is chosen
because, under the rate conditions of the fit and of the reference, its first-order term cancels
the draws' first-order term; this is a design argument, not a calibration result. The reading is
descriptive: it prints the `t` of the draws against the estimated reference, names no reference
law for it, and reports no p-value. A stratum that holds no positive weight at one level of $Z$
refuses the reference before any permutation, with the stratum's own label.
`tests/unit/test_learned_rule_intermediate.py::TestThePlaceboWithAnIntermediate` checks that the
reference equals the manual fit bit for bit and is consistent at $n = 20{,}000$.

Rules 6, 9 and 10 call the validators that the tests run, so the table copies no check. The argument
check also requires an outcome array for `negative_control_outcome`. It raises `ValueError` before
any refit when that array is absent.

The `refute` capability row reads the same table for each request. An omitted `tests` means the
default tests. When the default tests meet a refusal and a single default test runs, the row reads
`deferred` on `tests`, with the call's sentence. A request that names only tests that run lifts the
deferral. `TestTheRefuteRowResolvesEachRequest` in the same file checks both fits below.

A refutation also runs on a selector-path collaborative fit. The `placebo`, `subset`,
`random_common_cause`, and `negative_control_outcome` statistics scale by a standard error. Each
reads that scale through `plugin_std_error`, so the statistic makes no coverage claim. On a fit
that supplies no inference, each `RefutationTest` carries `inference`. `RefutationTest.to_frame()`
and `RefutationResult.draws_frame()` then name the standard-error column `plugin_std_error` in
place of `std_error`.

A fit that declared `split_plan=` refuses `bootstrap_measurement_error`. A supplied plan labels the
rows it was realized on, by position. A bootstrap draw holds the declared number of rows, so the
labels would land on resampled units. `refute()` raises `CapabilityError` before it refits
anything, and it names both the plan and the test. The `subset` operation runs under a supplied
plan, because each kept row carries its original label. The `placebo` and `random_common_cause`
operations replace a column and leave every row in its position. See
[reusable outer split plans](cv-tmle.md#reusable-outer-split-plans) for the table.

The two no-effect operations read the registered target through the reported parameter key.
Differences and the attributable fraction use zero. Risk ratios and odds ratios use one on their
reported scale. Outcome and policy means have no fixed no-effect value. An arbitrary MSM
coefficient has none either.

Both operations refuse these parameters before any refit. The `subset` and
`random_common_cause` operations keep their descriptive interpretations. All ratio statistics use
log ratios because their standard errors use the log scale. Reports keep the refit ratios on their
reported scale.

A ratio placebo or noise test reports the geometric mean of its refits. Its `values` remain the
individual reported ratios. A ratio subset reports log-scale scatter in `refuted_sd` and its
expectation. Its `values` also remain reported ratios.

The default tests include `placebo`, so `estimand="ey_obs"` defers on `tests`. A request with
`tests=("random_common_cause", "subset")` runs. `TestReportedScaleNoEffectNull` checks the
reported null, refusal, and capability row.

`refute()` draws its randomization from the seed of the fit, unless the caller passes
`random_state`. A fit that carries a seed gives the same refutation on every call. A fit that
carries no seed gives a different refutation on every call.

The report records the seed under `random_state`. Pass that value back to `refute()` to obtain
the report again. The seed governs the perturbations and the refits they feed, so it repeats
the report of a fit that carries no seed of its own. The seed applies to a copy of the
estimator, so a refutation never changes the fit it examines.

Each empirical draw derives a child seed from the recorded root seed. The perturbation and its
full refit use that child seed. `report.draws_frame(name)` reports every child seed, estimate,
standard error, family, and failure. The report stores each draw as an
`EmpiricalRefitRecord`.

Each generated-outcome draw derives a child seed from the recorded root seed. A refit that fails
stays in the report as the shared `ReplicationFailure` record. The readings need every draw, so a
failure leaves the test without a verdict. The operation never reports only the conditional
distribution of successful fits.

The draw budget has two thresholds. `DEFAULT_OUTCOME_REPLICATES` is 400 and sets the default
`n_replicates`. The calibrated minimum is the same 400 (`DEFAULT_BAND_REPLICATES`), and only the
default bands carry a verdict: a test with fewer draws, or with other bands, reports its readings
with no verdict. The operation refuses a budget below 10 before it refits anything.

Bootstrap measurement error reports the empirical probability of the original estimate under
`EmpiricalInclusionRule` and states no verdict. It draws an iid or
whole-cluster sample through the inference bootstrap design. It perturbs numeric variables with
mean-zero Gaussian noise after sampling. The noise scale is the declared multiplier times the
selected variable's bootstrap-sample standard deviation.

Each sampled cluster occurrence receives a distinct code before perturbation. Repeated draws of
one source cluster therefore remain separate during the refit.

A declared strata variable keeps its recorded values, so each reported stratum keeps its rows.
The operation perturbs the other declared variables, and the report names the held strata
variables. A declaration of strata variables only is refused.

A longitudinal result perturbs each declared column at every node where the column appears. A
baseline name moves once. A long-panel name such as `l` moves at each node, where the panel
names it `l@t`. The noise scale of each node is the multiplier times the column's standard
deviation at that node, over the recorded rows. A missing value stays missing. The report names
the nodes of each column.

Gaussian noise would make a 0/1 column real-valued, so the operation refuses a column whose
values are all 0 or 1, which includes the indicators of a text or category covariate. It also refuses an outcome of the panel, a constant column,
and a name that is not a baseline or node covariate. `tests/unit/test_measurement_error_panels.py`
holds the witnesses.

The categorical path recovers original logical levels from `CausalData.encodings`. Each changed
row draws uniformly from the other levels. The operation then rebuilds the complete drop-first
indicator block. Boolean covariates use the same two-level path.

The operation checks every condition in the table below before the first refit. Each row is one
`CapabilityError` branch of `_validate_measurement_error_eligibility` in
[`validation/refute.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/refute.py),
and each message names the variable it rejects.

| what the operation refuses | what it requires instead |
| --- | --- |
| a result whose data is neither `CausalData` nor `LongitudinalData` | a point-treatment or longitudinal result |
| `resampling="cluster"` on data that carries no cluster ids | declared cluster ids, or iid resampling |
| a declaration of strata variables only | at least one adjustment variable outside the strata, because the strata keep their recorded values |
| a generated indicator name | the original categorical variable that the indicator encodes |
| a name that is not an original adjustment variable | one of the original names the message lists |
| a categorical variable whose encoded block lost an indicator to duplicate-column removal | a retained indicator for every level the encoding generated |
| a selected variable whose values are all 0 or 1 and that carries no `CategoricalEncoding` | the same variable declared to `CausalData.from_frame` as a boolean or categorical column, because relative Gaussian noise makes an undeclared indicator real-valued |
| a selected numeric variable that is constant | a variable with nonzero spread, because a relative noise scale of zero leaves every draw unperturbed |

The report records the declaration, requested draw count, resolved mode, rule, estimates,
standard errors, child seeds, and failures.

**Why the bands are equivalence bands.** A significance test of zero bias fails an estimator that
is biased by a trivial amount once the draws are many, and it passes a biased estimator when the
draws are few. An equivalence band asks the question that the user needs answered. Does the
interval of the reading lie inside a stated tolerance? The 95% interval of the bias has a width
of about 0.20 standard deviations at 400 draws, which is why 400 is the calibrated minimum.

The same width makes the band strict. The bias reading passes only when its estimate lies within
about 0.10 standard deviations of zero. An unbiased estimator therefore fails it in about 4% of runs
at 400 draws, whenever its estimate lands more than 2.04 of its own standard errors from zero, and
the three readings together fail by chance in roughly one run in fifteen on a Gaussian process
(other processes fail a little more often, as measured above). A failure just past the
edge is weak evidence of bias. Rerun with another `random_state` or more draws before reading it as
a defect.

`refute()` and its `_validate_generated_eligibility` helper in
[`validation/refute.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/refute.py)
check the conditions in the table before the operation refits a point fit. The bands row and the
budget row are the `generated_rule` and `generated_budget` checks of the request table above,
which `refute()` runs itself. Each row is a `CapabilityError`, and each message names what is
missing. A longitudinal fit takes the rules of
"Generated outcomes on the held history" under [refutation operations](#refutation-operations) instead.

| what the operation refuses | what it requires instead |
| --- | --- |
| bands of any other type | the exact registered `EquivalenceBands` declaration |
| a process declaration of an unregistered type, or a `dummy_outcome` process with an effect or a covariate term | a registered process declaration, independent of `W` and `A` for `dummy_outcome` |
| a plasmode on a weighted fit, or on a fit with two of the three observation processes | an unweighted fit with at most one observation process |
| a fit that carries no identification metadata | identification metadata on the result |
| a functional that is not `BackdoorMeanContrast` | a backdoor-identified effect |
| a longitudinal functional on a point result | a point-treatment functional |
| a provider that is not `ExplicitAdjustmentProvider` | registered backdoor provider provenance |
| a process whose family differs from the fit's outcome family | a Gaussian or bounded process for a continuous outcome, a Bernoulli process for a binary one |
| an estimator configured with a family other than `"auto"` or the process family | a configured family that accepts the declared process |
| a Gaussian process on a fit that declares `q_bounds`, or a `BoundedAdjustmentOutcome` on a fit without them | a `BoundedAdjustmentOutcome` inside the fit's `q_bounds`, or a Gaussian process on a fit with `q_bounds=None` |
| a Gaussian process with an outcome learner that only classifies | a regression-capable outcome learner |
| on a continuous treatment: a target off the `policy` axis, the plasmode, or `arm_effects` | a policy target in the held design, with the scalar `effect` |
| a nonzero `history_effect`, an `intermediate_effect` on a fit with no intermediate, or a `cluster_sd` outside the plasmode of a clustered fit | each at 0 where the fit cannot read it |
| an axis outside `arm`, `regime`, `ipsi`, `policy` and `msm`, such as a risk-ratio tilt or a learned rule | one of those five axes |
| an `ipsi` target in the held design | the plasmode |
| a policy target on a fit with a missing treatment, in the held design | the plasmode, or a fit with recorded treatments |
| a parameter key that is not a structured `ParameterKey` | a structured key for the selected estimand |
| an estimand with no generated truth | an arm contrast, arm level, ratio, natural-course target, regime, incremental, policy or MSM target |
| `att` or `atc` on a fit with a missing treatment | a fit with recorded treatments |
| disagreement between the functional target, the identified estimand, and the parameter key | one estimand named by all three |
| a missing registered identification artifact | the artifact `TARGETS` records for that target |
| an intermediate on the data and none on the functional | a functional that names the intermediate |
| a draw budget below 10 | `n_replicates` of at least 10 |

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_linear_ate
from cleverly.validation import GaussianAdjustmentOutcome, GaussianNoise

frame, _ = make_linear_ate(n=200, seed=21)
study = CausalStudy(
    frame,
    design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
)
result = study.estimate(
    ATE(),
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    cross_fit=False,
    random_state=21,
)
process = GaussianAdjustmentOutcome(effect=0.5, noise=GaussianNoise())
report = result.diagnostics.refute(
    tests=("simulated_outcome",),
    simulated_outcome=process,
    random_state=21,
)
print(report.summary())
```

Sharma and Kiciman (2020) define the refutation framework. The maintained DoWhy dummy refuter,
pinned at
[`2116d5c`](https://github.com/py-why/dowhy/blob/2116d5cbace5a057937e03b2efba95c13140cc4c/dowhy/causal_refuters/dummy_outcome_refuter.py),
supplies secondary evidence for independent noise and `f(W) + h(A)`. That implementation uses a
normal rule below 100 draws, which `perform_normal_distribution_test` in
`dowhy/causal_refuter.py` applies. It declares no failure policy at all. The pinned file contains
no `try` block, and its refits run under `joblib.Parallel`, so one failed refit aborts the whole
refutation. `cleverly` keeps each failed refit as a `ReplicationFailure` record and withholds the
verdict.

The maintained DoWhy bootstrap refuter at the same revision supplies secondary control-flow
evidence for measurement-error sampling and refitting. `cleverly` does not copy three defects in
that source. It uses logical metadata for numeric and categorical variables. It does not reuse a
Boolean probability array for another categorical variable. It derives a distinct child seed for
each draw.

A negative-control outcome must have no causal path from treatment. It must also share the relevant
confounding structure with the primary outcome. A non-null result flags residual bias or a bad
control, and the refuter cannot tell you which. A null result does not establish that unmeasured
confounding is absent. See [negative controls](../references.md#negative-controls).

### Interval check

`result.check_interval()` estimates coverage of `.ci` under up to five explicit laws.
For each sample of size $n$, draw covariate rows uniformly with replacement, draw treatment
from $g(a\mid W)$ and a Bernoulli outcome with risk $m(a,W)$. Use declared treatment
probabilities when available, otherwise predictions before truncation. Start with the initial
outcome regression, before targeting. Use the first split for both regressions and average
predictions within identical covariate cells, including declared probabilities in the cell key.
Otherwise the fold can act as an unobserved common cause of treatment and outcome.

The true arm mean is the average of $m(a,W)$ over the original rows. Form differences,
risk ratios and odds ratios from those means. For ATT and ATC average the risk difference
with weights proportional to the probability of the conditioning arm. The as-fitted truth
can differ from the reported estimate.

This fitted-law simulation follows Petersen et al.
(2012), section 4.1 ([references](../references.md)). The additional scenarios vary risks
using the following rule.

**Choosing a group.** For each arm in the estimate, consider every distinct threshold on its
treatment probability. Include all people at or below that threshold, keeping ties together.
Among recipients of that arm in the group, compute the 95% Clopper-Pearson limits $L,U$ for
the event fraction, using $[0,1]$ with no recipients. Let $q$ be the average fitted risk in
the group weighted by the arm probability, or the simple average at zero mass.

- If $U>q$, increase each risk $m$ by $(1-m)(U-q)/(1-q)$.
- If $L<q$, reduce each risk by $m(q-L)/q$. Leave a direction unchanged if its inequality fails.
- Score the group by the larger absolute change in the arm mean with the target weights,
  divided by $\sqrt{1+r}$. Here $r$ is the smaller of the expected event and non-event
  counts among recipients, computed by summing $gm$ and $g(1-m)$ in the group.
  Choose the highest score, breaking ties toward the smaller group.

The lowest scenario lowers the comparison arm and raises the reference arm in their
respective groups. The highest reverses those moves. A mean moves only its own arm.
The halfway scenarios take half each change in risk. Omit a direction that changes nothing
and any scenario with an undefined ratio.

The displayed group risks are simple averages.
Selection uses the data, so the limits have no confidence interpretation for the selected
group. Even the fitted and halfway risks can fall outside them.

**Reading coverage.** Each scenario uses the same random streams for sampling and refitting.
Refits redraw fold membership, keeping the fold count, repeats and evaluation method.
They omit bootstrap intervals and bands. Of 400 draws by default, some refits can fail
or withhold the interval.

Coverage divides the number containing the truth by the number
shown. With none shown it is undefined. The additional all-draw fraction uses every requested
draw.

The 95% Clopper-Pearson range describes simulation error among intervals shown,
whatever the fit's nominal level. At 95% coverage with 400 shown the standard error is
about 1.1 percentage points. The ranges apply separately to each row.

**What it cannot show.** The simulation assumes independent rows and no missing confounder.
It cannot resolve a gap in the method's theory, detect a group the treatment model misses,
or correct a wrong risk model for people outside the group. All members move in one direction,
so differences within a group can escape the check.

If the outcome regression uses treatment
alone and truncation binds, a real risk difference between the group and everyone else can
go unseen even when it is visible in the data. The outsiders keep their fitted risk.
Copies of one person can also occur in both training and evaluation folds, changing the
performance of learners that remember individuals.

**Evidence.** `tests/unit/test_interval_check.py` checks the group, the moves and the truths
against finite sums, and coverage against exact binomial sums. The screen
(`tests/studies/interval_screen.py`) has three parts. Its results are in
`tests/canonical/interval-screen.csv`, one line per data set and scenario.

The first part compares three checks at 4,000 draws per row with a separate program. Groups and
truths agreed, and no count differed in two-sided Fisher tests at 0.0005, or in an exact
binomial test at the same level on the discrete grid.

The second part asks whether the check shows a known failure. A low row is one below 90% coverage
among the intervals shown, at 400 draws. Each of seven laws needed one in at least 48 of 60 data
sets, and all seven passed. The first six have a small group with a low chance of treatment, whose
risk differs from that of other treated people. The estimate is an arm mean in
all seven. The as-fitted row alone was low in 3 of these 420 data sets.

| Law with a failing interval | Coverage of the interval | Median lowest row | Data sets with a low row |
| --- | ---: | ---: | ---: |
| 8% of 1,200 people, chance 0.01, declared | 0.631 | 0.61 | 60 of 60 |
| 4% of 6,000, chance 0.01 truncated at 0.05, risk 0.65 | 0.361 | 0.12 | 60 of 60 |
| the same, risk 0.35 | 0.727 | 0.13 | 60 of 60 |
| 2.1% of 4,000, chance 0.015, declared | 0.704 | 0.73 | 60 of 60 |
| 0.4% of 6,000, chance 0.003 truncated at 0.05 | 0.765 | 0.74 | 55 of 60 |
| 1% of 4,000, chance 0.02, declared | 0.845 | 0.81 | 60 of 60 |
| opposite errors in two cells, truncated at 0.1 | 0.624 | 0.85 | 60 of 60 |

The third part asks whether the check raises false alarms on ordinary laws. At most six of 60 data sets
could have a low row, or a row showing fewer than 90% of the requested intervals. No data set had either.

| Ordinary law | Coverage of the interval | Median lowest row | Data sets with a low row |
| --- | ---: | ---: | ---: |
| arm mean, 200 rows | 0.959 | 0.95 | 0 of 60 |
| arm mean, 1,000 rows | 0.951 | 0.95 | 0 of 60 |
| ATE, 1,000 rows | 0.957 | 0.94 | 0 of 60 |
| ATT, 1,000 rows | 0.950 | 0.95 | 0 of 60 |
| risk ratio, 1,000 rows | 0.951 | 0.95 | 0 of 60 |
| ATE, 1,000 rows, ten folds | 0.949 | 0.95 | 0 of 60 |
| difference between two of three arms, 1,000 rows | 0.951 | 0.94 | 0 of 60 |

Eight more laws carry no criterion.

| Described law | Coverage of the interval | Median lowest row | Data sets with a low row |
| --- | ---: | ---: | ---: |
| 5% of 2,000 people, chance 0.03, declared | 0.870 | 0.87 | 58 of 60 |
| difference, opposite groups, 10,000 rows | 0.663 | 0.83 | 20 of 20 |
| risk outside the group differs, 30,000 rows | 0.693 | 0.90 | 3 of 10 |
| risk outside the group differs, 40,000 rows | 0.772 | 0.91 | 4 of 10 |
| arm mean, poor overlap, 1,000 rows | 0.980 | 0.94 | 6 of 60 |
| ATE, poor overlap, 1,000 rows | 0.975 | 0.96 | 0 of 60 |
| 4% of 20,000, chance 0.00125, equal risks | 0.945 | 0.55 | 60 of 60 |
| DR-TMLE, ATE, 400 rows, five folds | 0.935 | 0.95 | 0 of 10 |

- **A sound interval can show a low row.** With equal risks and hardly any recipients in the group,
  the interval covers 0.945 and every data set shows a low row. The row asks what would
  happen if that group had another risk.
- **The blind spot is real.** On the two laws whose outcome regression leaves out a difference outside
  the group, the interval covers 0.69 and 0.77. The lowest row of any data set read 0.895,
  and most data sets showed no low row.

The coverage column comes from fresh data sets, 2,000 per law and 200 for DR-TMLE
(`tests/canonical/interval-coverage.csv`). Its simulation standard error is at most 0.011, and
about 0.017 for DR-TMLE. The screen covers TMLE with logistic or constant outcome models and one
DR-TMLE law. See [interval check refusals](scope-and-refusals.md#interval-check-refusals) for other designs.

### Coverage studies

**Why.** Coverage, bias, and standard-error calibration are claims about repeated sampling. One fit
contains no information about any of them.

For each replicate, check the codes in `cautions`, the records in `caution_counts` and the
sentences in `assumptions`. For ordinary binary-treatment
point TMLE, an arm estimate can depend on a [population outcome assumption](inference.md#rare-outcomes-in-point-tmle), and every
clustered interval depends on its [population of clusters](inference.md#a-population-of-clusters).
The study measures coverage on the specified law. Its result does not change that assumption.

**What it tells you.** Three numbers, from
[`validation/simulation.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/simulation.py).

| number | how it is computed | how to read it |
| --- | --- | --- |
| coverage | the share of replications whose interval contains the truth | sustained undercoverage beyond Monte Carlo uncertainty indicates invalid intervals on that law |
| root-n bias | $\sqrt{n}$ times the mean error | bounded values support a negligible first-order bias claim. They do not establish efficiency |
| SE ratio | mean reported standard error over the empirical standard deviation of the estimates | one means the reported uncertainty matches the real spread |

**How.** `CoverageStudy` draws from a generator with a known truth, runs the complete estimator on
each draw, and summarises through `summarize_replications`. A failed draw is retained as a
`ReplicationFailure` record carrying its index, its seed, and its exception. A study that silently
replaced failed draws would report the distribution of the draws that happened to work.

A study of a selector-path collaborative estimator measures the plug-in diagnostic. Each
replication reads `plugin_interval`, `plugin_std_error`, and the same p-value arithmetic that
`pvalue` refuses on that fit. The records carry the inference status, and the table changes as
follows.

| output | ordinary estimator | selector-path collaborative estimator |
| --- | --- | --- |
| `to_frame()` columns | `mean_std_error` | `inference` and `mean_plugin_std_error` |
| `summary()` | the table and the verdict | a line above the table that says the columns describe the plug-in diagnostic |
| `verdict()` with no finding | coverage and bias are consistent with a correctly working estimator | bias is consistent, and the coverage column certifies no confidence interval |

A clustered status depends on the draw, so the replicates of one study can take different
statuses. A cluster count that straddles 10 gives that mix. Every record measures the plug-in
numbers, and on an inferential fit those numbers equal `ci` and `std_error`. So
`summarize_replications` summarizes a mix under the status that `precedent_status` gives. The
table gives what the summary adds.

| output | a study whose replicates took more than one status |
| --- | --- |
| `EstimandSummary.status_counts` | each status with its replicate count. It is empty when every replicate took one status |
| `to_dict()` and `to_frame()` | a `mixed_statuses` column, for example `influence_curve in 8` |
| `summary()` | the line above the table says that the estimator "supplies no interval on some replicates". One more line per mixed estimand names its statuses and counts |

`tests/unit/test_simulation_summary.py` runs a study whose cluster count straddles 10. It holds
the mixed witness, a mutation that labels the mix `influence_curve`, and a uniform control.

The generators live in
[`datasets/`](https://github.com/esbraun/cleverly-tmle/tree/main/src/cleverly/datasets) and each
one carries an exact `truth`.

**A simulated law is an instrument, and it can be wrong.** A coverage study is evidence only if the
number it calls the truth is the number an adjusted fit estimates. Two shipped clustered generators
once failed that test, and
[evidence.md](evidence.md#a-simulated-law-is-an-instrument-too-and-it-can-be-wrong-the-same-way)
records what went wrong and what each generator now asserts about itself.

### Exposure ranking

`rank_exposures` gives each candidate covariate the treatment role in its own fit, and
reports the target-relevant change with multiplicity-adjusted p-values
([`exposure_ranking.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/exposure_ranking.py)).
It is an assessment of the fitted causal workflow. It is not a predictive feature-importance score,
and it introduces no new influence function.

Each candidate is prepared as a discrete treatment (`treatment_kind="discrete"`), so a candidate
with more than two levels gives one contrast per non-reference level, each a row, and the
multiplicity adjustment counts rows. Before any fit, a `protocol=` that is not a
`StudyProtocol` or `None` is refused (`TypeError`). `_checked_candidates` then refuses an unknown
`adjustment=` (`ValueError`), a `multiplier_draws` or `multiplier_seed` that is not an integer
(`TypeError`), fewer than `MINIMUM_MULTIPLIER_DRAWS = 1,000` draws and a negative
`multiplier_seed`, under either adjustment (`ValueError`), data that
is not a dataframe (`TypeError`), empty or repeated candidates (`ValueError`), and the outcome named
as a candidate (`DataError`); a bare string names one candidate, or one covariate. The
estimator's fold-policy and declaration refusals then run once. Every candidate is then checked
for presence in the frame and for missing values, a polars `NaN` included, before the first
preparation reads the other candidates as covariates, so the refusal names the candidate role
(`DataError`). Each candidate in turn then meets the empty-adjustment refusal (`DataError`;
`tests/unit/test_rank_exposures.py`), the discrete preparation's limit of 20 levels, which
refuses a continuous candidate, the outcome-scale refusal, so a cross-fitted fit of a continuous
outcome needs a declared `q_bounds`, and the inference-status refusal below. Under
`adjustment="max_t"` two refusals follow the candidate loop and still precede the first fit
(`CapabilityError`, `INFERENCE_GAP`): `weights_estimated=True`, whose curves omit the
weight-estimation term, and clustered data with fewer than `FEW_CLUSTER_THRESHOLD = 40` clusters,
where each row's test reads a Student $t$ reference that the normal max-T does not
(`tests/unit/test_rank_exposures_max_t.py`).

After the fits, `adjustment="max_t"` also refuses a row whose test reads such a
reference for another reason, such as a [coefficient that few rows
decide](inference.md#leverage-of-a-projection-coefficient).

An estimator whose status withholds its interval is refused with `CapabilityError` before the
first fit. That includes a selector-path or generated-design collaborative estimator, and a
clustered `TMLE` or `DRTMLE` under `"no_cluster_variance_plugin"`. A status that shows its
interval, including one with a cluster or fixed-weight caution, runs under
`adjustment="bh"`. Either adjustment reads one p-value per row, and a withheld status reports no
p-value. The check prepares each candidate's data
and asks the estimator's own `_inference_status()`, which is the status its estimates carry.

**The step-down max-T** (`adjustment="max_t"`, the default) controls the family-wise error rate
(FWER) of the $m$ rows. Let $p_j$ be row $j$'s two-sided p-value and $t_j = \Phi^{-1}(1 - p_j/2)$,
computed as `norm.isf(p_j / 2)` so that a p-value below about $10^{-16}$ keeps a finite, ordered
statistic; for an ordinary Wald row $t_j = |\hat\psi_j - \psi_{0j}| / \widehat{\mathrm{SE}}_j$.
$\hat R$ is the correlation of the rows' estimates from `estimate_covariance` on their influence
curves, centred and cluster-aware, which every fit computes on the same $n$ rows. $B$ =
`multiplier_draws` (default 10,000) draws $|Z^{(b)}|$, $Z^{(b)} \sim N(0, \hat R)$, by Cholesky
from `default_rng(multiplier_seed)` on the rows sorted by their `"candidate: parameter"` labels,
digit runs compared as numbers (`X2` before `X10`), give, for the rows ranked $t_{(1)} \ge \dots \ge t_{(m)}$,
$\tilde p_{(k)} = \max_{i \le k} B^{-1} \sum_b 1\{\max_{l \ge i} |Z^{(b)}_{(l)}| \ge t_{(i)}\}$,
then $\min(1, \max(\tilde p_{(k)}, p_{(k)}))$. The floor at the row's own p-value changes a value
only by Monte Carlo error. Drawing in label order, with ties in $t$ broken in that order too,
leaves the adjusted p-values unchanged by any reordering of the rows; a draw in fit order
would hand the same normal vectors to other rows and move them by Monte Carlo error.

**The listing order.** With seeded learners and a `random_state` on the estimator, which fixes
its folds, the order of `candidates=` moves no number of the table. A learner can read the position of a column, so under `adjust_for_other_candidates=True`
the other candidates join each design after `covariates=`, in the same sorted order of their names
that the draws use. The order of `covariates=` is the caller's and is kept, so changing it can
move the fit of such a learner. Entries are sorted by adjusted p-value, then by the row's own
p-value, then by candidate name (`tests/unit/test_rank_exposures_max_t.py`).

The draws are the exact conditional law of the Gaussian-multiplier
bootstrap of the studentized curves (Chernozhukov, Chetverikov and Kato 2013, Theorem 5.1).
van der Laan, Dudoit and Pollard (2004, Theorems 1, 3 and 6) give asymptotic FWER control at
fixed $m$ for a step-down on a consistent estimate of the null law of the statistics. Each
$\widehat{\mathrm{SE}}_j$ is consistent, so the studentized vector has the same limit by
Slutsky's lemma. $t_j$ read from $p_j$ equals the Wald statistic except where the test carries a
residual margin, which changes it by $o_P(1)$. Because the false discovery proportion is at most
$1\{V \ge 1\}$, the false discovery rate is at most the FWER.

After the fits, the step-down max-T refuses (`CapabilityError`) a row whose test reads a $t$
reference, a row whose curve has zero variance, and a correlation whose smallest eigenvalue is
below `CORRELATION_TOLERANCE = 1e-8`, naming the rows that load on it (duplicate candidates are
one such case). The result records `method`, `error_rate`, `correlation` (in entry order,
read-only), `multiplier_draws` and `multiplier_seed`. The Monte Carlo error of an adjusted
p-value near 0.05 is about 0.002 at 10,000 draws and 0.007 at the minimum of 1,000, and another
seed moves a value by that error. A fit widened by a stopping rule (`rule_widened`) is not keyed
separately: its margin-reduced statistic $\max(0, |t| - \text{margin}/\widehat{\mathrm{SE}})$
is at most the Wald statistic, so the joint maximum stays conservative.

**Benjamini-Hochberg** (`adjustment="bh"`) aims at the false discovery rate and records no
correlation or draws. Its claim is experimental in every configuration. Benjamini and Yekutieli
(2001, Theorem 1.2) cover independent or positively regression-dependent (PRDS) statistics.
Two-sided statistics of correlated estimates are PRDS only under special structures, such as
$|Z|$ multivariate totally positive of order 2, and nothing in the fits guarantees one, so no
theorem covers Benjamini-Hochberg at the arbitrary correlation `rank_exposures` faces.
Correlated two-sided Gaussian tests can exceed its rate (Dobriban 2026).

**How to read the adjustment.** `result.error_rate` is `"fwer"` for `"max_t"` and
`"fdr"` for `"bh"`. The Benjamini-Hochberg adjusted p-value carries †. Below 4,000 rows
the Max-T note says “In a study with 2,000 rows, these adjusted p-values gave a family-wise
error of 0.08 in place of 0.05.”
Read `adjusted_cautions`, `adjusted_caution_counts` and `adjusted_assumptions` separately
from the estimate.

The study used `TMLE` for the ATE on a
binary outcome with `adjust_for_other_candidates=True`, no clusters, weights or missingness
indicator, `LogisticRegression` for both learners, in sample or cross-fitted with 5 folds,
$n \ge$ `MEASURED_N = 4,000`, at most `MEASURED_ROWS = 12` rows, and every row's own estimate
matching a measured per-estimate row (`T01.binary` or `T08` in sample, `T02.binary`
cross-fitted). `T02.binary` covers
[five folds or more](cv-tmle.md#the-fold-count-in-the-support-label), and the ranking study ran
five. The [`variable-importance` study](method-evidence/variable-importance.md) measures
those configurations on six laws of twelve rows at $n = 4{,}000$: the complete-null FWER inside
$[\alpha/2, 1.5\alpha]$, the FWER with signals present at or below $1.5\alpha$, and the power of
the strong rows, with controls that fail as they must.

By default the result keeps every candidate's fit, each without its covariate design. The run
stores one read-only copy of each covariate column that a candidate's prepared data holds,
shared by every candidate that names it, and checks each later candidate's column against the
stored one byte for byte, `-0.0` and NaN payloads included; a column that differs raises
`RuntimeError` before the result is returned. `result.fits[name]` rebuilds that candidate's
design from the store, together with a DR-TMLE fit's `evaluation=` companion rows, and returns a
new fit object on each read. The rebuilt fit is the fit of the candidate's prepared data, its
design equal byte for byte in dtype, shape and memory order and every array of the fit equal to
the bit (`tests/unit/test_rank_exposures_retention.py`); the estimates, p-values and frame equal
those of a run that held every design. Every read of one candidate shares that candidate's
assessment cache, so a diagnostic computed on one read is answered from the cache on the next.
The result holds $8n$ bytes for each stored column, plus a fixed number of length-$n$ arrays per
candidate; the same test bounds how memory grows with the number of candidates, and fails when a
design is kept with each fit.

With `keep_fits=False` the result keeps only the entries and what the summary reads, and releases
each candidate's fit before the next candidate starts. Each entry's estimate keeps its
length-$n$ influence curve, which the step-down max-T reads, so memory grows by one curve per row
instead of one fit per candidate; under the default `adjust_for_other_candidates=True` each
candidate's data also carries the other candidates as covariates. The estimates, p-values and frame
are the same under both settings, and so is the summary, except that a fit warning is written out
in the summary because `result.fits[name].summary()` is not available. Without kept fits the
checks hold no candidate's data, so each candidate's data is prepared a second time for its fit
and the run's peak memory is one candidate's fit at a time; `result.fits` refuses with
`CapabilityError`.

A `protocol=` record is the study's scientific protocol for the whole ranking. It changes no fit.
The result keeps it as `result.protocol`, `summary(detail="full")` prints its fields as the study
description (or that none was recorded), and each candidate's fit stores its fingerprint in
`provenance.protocol_fingerprint`, as a fit from a `CausalStudy` does. Each candidate's own
summary still reports no protocol, because the fit has no identified effect to carry one
(`tests/unit/test_rank_exposures.py`).

`result.diagnostics`, `result.sensitivity`, `result.validate()` and `result.assess()` run each
operation on every candidate's own fit, through that fit's facade, and return a
`CandidateReports`: one report per candidate. A bound, a benchmark or a refutation of one
candidate reads that candidate's own estimate and unadjusted interval, never the
multiplicity-adjusted test. A row is available when every candidate's row is, deferred when
none refuses and some defers, and otherwise carries the first refusing candidate's refusal, named
after it. A combined report reads each candidate's report with its own interpreter and takes the
first status of failed, warning, passed and completed that any candidate reached, naming each
candidate that needs attention.

A composed call rebuilds one candidate's fit at a time: it visits
each candidate once to ask every gate the request meets, then once to run every operation, so a
refusal from a gate is raised before any operation runs, and the first refusal in declared order
is the one raised. `assess()` with an arguments block visits each candidate once more to check
it. A `diagnostics` or `sensitivity` call files its `CandidateReports` in the run's assessment
cache under the request, as a point fit files its report, so the same request again rebuilds no
candidate. `tests/unit/test_rank_exposures_retention.py` bounds the rebuilds of each composed
call, checks that a repeated call rebuilds nothing, and checks that its rows equal those of
running each operation over every candidate in turn.

`diagnostics.influence()` redirects to
`result.fits[candidate].diagnostics.influence()`. A `keep_fits=False` run keeps no fit, so every
row refuses with `KEEP_FITS_REFUSAL`, the record `result.fits` raises
(`tests/unit/test_rank_exposures.py`).

`rank_exposures_plan` takes the same arguments without `keep_fits` and returns the
`PlannedFits` record of the run without fitting a learner. It runs the same refusal checks in the
same order, prices each candidate's fit with the estimator's own preview on that candidate's
prepared data, and suffixes each row's scope with the candidate. A multiplier whose value differs
between candidates, such as the number of arms, is left out of the record's multipliers and named
in a note (`tests/unit/test_rank_exposures_plan.py`).

## How the library certifies itself

The three layers above review *your fit*. This layer reviews *the implementation*. It is the
evidence that the equation `score_check` solved is the right equation.

The instruments go blind in different places, and the differences are the reason there are six of
them. [evidence.md](evidence.md) records which instrument covers which registered estimand, in both
directions, and it is a test rather than a note.

| instrument | why it exists | what it tells you | how it tells you | what it cannot see |
| --- | --- | --- | --- | --- |
| **exact oracle law** | an estimator has to recover a parameter that was computed rather than estimated | the reported number is the parameter, exactly | a finite-support law whose every cell probability is a multiple of $1/N$, so an $N$-row frame **is** the law. Handed oracle nuisances, the fit is exactly right and $\epsilon$ is zero | nothing about a term that is zero at the truth |
| **Gateaux comparison** | the influence curve is what every interval is built from | the reported curve is the pathwise derivative of the parameter | complex-step differentiation of an independently written functional, compared at about `1e-14` absolute with `rtol=0` | a sign on any block that vanishes at correct nuisances, and any counterfactual block, because $\epsilon$ is zero there |
| **second-order remainder** | double robustness *is* the remainder carrying both nuisance errors | one wrong nuisance still leaves the remainder second order | the von Mises expansion evaluated at nuisances that are wrong on purpose, against a longhand form of the exact remainder | a first-order error that cancels inside the remainder |
| **exact identity** | some mistakes are algebraic and cheap to catch | a relation that holds by definition holds bit for bit | relabelling the arms, a null outcome model giving zero, weights scaling out, the one-step and iterative solvers agreeing | anything symmetric in whatever the identity is symmetric in |
| **theorem check** | the anchor the others need | the implementation agrees with the source's own theorem | evaluation at values where the quantity does **not** vanish | nothing the theorem does not state |
| **deliberate mutation** | a passing test proves nothing unless a wrong version fails it | each plausible way of building the thing wrong is shown to fail | the component is broken on purpose and the suite is required to go red | a mistake nobody thought to make |

Three supporting rules make the table mean what it says.

- **The oracle laws share no code with the library.** `tests/unit/test_oracle_independence.py`
  asserts that the oracle modules never import `cleverly`. A shared helper would move both sides of
  the comparison equally.
- **A heading is not enough.** `tests/unit/test_registry.py::TestEvidenceManifest` checks the
  evidence table against the target registry in both directions, checks that every module named
  there exists, and checks that the oracle-law column names the law whose functional really has the
  branch.
- **Cross-fitting is checked without a tolerance.**
  `tests/unit/test_crossfit_leakage.py` rigs a law in which one covariate is constant within a
  cluster and the outcome *is* that covariate with no noise. A nearest-neighbour learner then
  reproduces a held-out row bit for bit if and only if a same-cluster row was in its training set.
  The assertions are array equality, so leakage is not a matter of degree.

### The oracle-law gate

Registering a target whose reported parameters have no branch in an oracle law's `functional` is a
test failure rather than an oversight caught in review. The evidence this package offers that an
influence curve is correct is that it agrees with one obtained by complex-step differentiation of
an independently written functional on an exactly representable law. An estimand without that has
no such evidence.

The gate walks the *parameter* names a target reports rather than the target name, so a per-arm
target needs an oracle for each arm. A target intended for more than two arms needs one on the
three-armed law, because two arms cannot distinguish code that keys by arm from code that has two
columns and calls them 0 and 1. The gate runs in both directions. An oracle branch that no target
reports is dead code, so a law and the registry must cover each other exactly.

### Registered repeated-sampling studies

The instruments above ask whether each parameter is implemented correctly. A registered study asks
the complementary question. Apply a complete estimator to samples from a known law, and does its
bias and its uncertainty behave as its source theory predicts?

The design rules are in
[method benchmarking strategy](../development/method-benchmarking.md). The grid is in
[the technical reference index](method-evidence/validation-grid.md). The test-by-test results
are in [the implementation validation studies](method-evidence/index.md).

Three properties of the harness are worth stating here, because they are what make a green study
mean something.

- **A verdict is bounded by a margin declared before the run.** No rule tests whether a discrepancy
  is exactly zero.
  [The verdict rules](method-evidence/how-to-read.md#the-verdict-rules) give the argument and list
  every rule with its own control.
- **Every positive claim carries a control that must fail.** Double robustness carries a
  both-wrong-nuisance control. A type-I error cell carries a power cell, so an inert test cannot
  pass by never firing. An interval-calibration cell carries deliberately invalid inference.
- **A replication is a fixed sample.** Seeds spawn on the study's own record and on the replication
  index, so replication *k* is the same draw whatever the study's budget. A two-replication probe
  redraws exactly the published first two.

Matching a canonical R implementation is a separate and weaker claim. Two implementations
descended from one source share transcription errors, so agreement localises a discrepancy and does
not certify either one. Every study therefore tests each implementation against known truth first,
and separately.
