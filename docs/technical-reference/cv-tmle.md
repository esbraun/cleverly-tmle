# CV-TMLE and cross-fitting

## What this solves

You want to fit the nuisances with a flexible learner. A gradient-boosted outcome regression and a
random-forest propensity fit the data well, and an ordinary TMLE built on them can report an
interval that is too narrow. The reason is not overfitting in the usual sense. Classical theory
controls an empirical-process term with complexity conditions such as a Donsker condition. Rich,
adaptively tuned learners need not satisfy those conditions.

Cross-fitting avoids that empirical-process reliance under its remaining conditions. Every initial
nuisance prediction used for an observation comes from a model that never saw the observation.

| your situation | what this method buys | what it costs |
| --- | --- | --- |
| flexible learners for either nuisance | cross-fitting can avoid a Donsker restriction under its remaining conditions | one nuisance fit per outer fold; a Super Learner also fits its candidates on inner folds |
| you want the package default | cross-fitting is on by default, at ten outer folds | a Super Learner uses five additional inner folds unless configured otherwise. Ten by five is fifty model fits per library candidate |
| the fold draw itself worries you | `repeats=` runs a complete estimator per draw and aggregates | linear cost in the repeat count |
| clustered data | clusters stay intact in every split | a cluster-robust interval, because clusters, not rows, are the independent units. With fewer clusters than folds, the fold count drops to the cluster count, and a warning names both. Below 40 clusters the interval uses a $t$ reference, a fold-evaluated report uses one at every count, and below 3 clusters the fit withholds it, as [clusters](inference.md#clusters) states. `cv_evaluation=True` refuses clusters of unequal mass ([clusters of unequal mass](#clusters-of-unequal-mass)) |

**Cross-fitting does not buy the rest of efficiency.** Four conditions stand behind a valid
interval, and folds address one of them.

| condition | what supplies it |
| --- | --- |
| the empirical-process term is negligible | cross-fitting |
| the inverse mechanism stays controlled | support in the study design. The `g_bounds` truncation only regularises the fitted denominator |
| the estimated influence curve converges in $L_2$ | your learners |
| the second-order remainder is $o_P(n^{-1/2})$ by a **product rate** on both nuisances | your learners, and nothing the fluctuation can do |

The last condition is the one a *variant* of the estimator can weaken. That variant is
[DR-TMLE](dr-tmle/index.md).

You choose the outcome and treatment learners and are responsible for validating them on
your data. A support label does not certify either learner. Use the
[learner checks](nuisance-learners.md#checks-of-one-fits-learners) in
`result.diagnostics.learners()` to assess calibration and compare training and held-out
performance. These checks cannot establish the product rate.

A worked applied analysis is in the [CV-TMLE tutorial](../examples/cross-fitting.ipynb). It
measures what an in-sample interval costs under a flexible learner, declares shared teams with
grouped folds and a team-level standard error, and checks that interval with a team bootstrap.

## The algorithm as implemented

Outer folds isolate nuisance training from prediction. Learner folds tune a model inside its outer
training data. The two layers are separate, and neither borrows the other's count.

`cleverly` ships targeting and evaluation choices over those folds. Their combinations are
different estimators.

**Stacked CV-TMLE is the default.** It stacks all out-of-fold predictions and fits one targeting
regression over the validation rows. It then evaluates the plug-in parameter on the whole sample.
The [outcome floor](point-treatment-tmle.md#the-outcome-floor) of a stacked fit reads the stacked out-of-fold
predictions, and a fold-specific fluctuation reads its own fold's rows.
Zheng and van der Laan (2011) supplies the original cross-validated TMLE framework. Levy (2018)
identifies this stacked construction. The pinned `tmle3` `cvtmle=TRUE` source and its `sl3`
fold-and-full prediction dependency corroborate the engineering semantics.

Conditional on the training-fold fits, each fold's outcome regression is fixed, and the fluctuated
family is indexed only by a fixed finite-dimensional coefficient over a compact set. The validation
outcomes do fit that coefficient. Sample splitting makes the *initial nuisances* out of fold, not
the targeted predictions.

**Fold evaluation is the original construction.** It averages the fold plug-ins with weight $1/V$.
Its validation risks and observation weights are normalised inside the fold to match that
aggregation. The variance is

$$
V^{-2} \sum_v n_v^{-2} \sum_{i \in v} D_{v,i}^2 ,
$$

and not a fold-averaged second moment divided by the total $n$. The two coincide only for exactly
equal folds.

With `id=`, the fit replaces each fold term by the centered variance of the fold's cluster totals,
$J_v\,\widehat{\mathrm{var}}(S_{vj})/n_v^2$ with divisor $J_v-1$. Here $S_{vj}$ sums $D_{v,i}$
over the rows of cluster $j$ in fold $v$, and $J_v$ counts the clusters of the fold. Each fold curve
is centered at its own plug-in, so its plug-in part sums to zero inside the fold. An uncentered sum
of squares over $J_v$ cluster totals keeps only $(J_v-1)/J_v$ of that part's variance. The centered
rule restores the share. Rows keep the uncentered rule, because there the loss is $1/n_v$.

The [cluster mass check](#clusters-of-unequal-mass) applies to both conditional forms.
Unequal masses can still occur inside a fold on a learned-rule fit or in the fold-evaluated
diagnostic of a stacked fit with `targeting_scheme="fold"`. Each fold term is then the leveraged variance on the estimate's own mass
([covariance rules](inference.md#covariance-rules)). When one cluster holds all of an arm's mass in a
fold, the ATT or ATC of that report has no variance, and it reads `nan`.

The centered rule estimates one mean per fold, so its variance has $J-V$ degrees of freedom. A
fold-evaluated estimate therefore takes a $t$ reference with $J-V$ degrees of freedom at every
cluster count, 40 or more included ([few clusters](inference.md#few-clusters)). With $V$ fixed,
$t_{J-V}$ tends to the normal as $J$ grows, so the rule needs no cutoff. When the effective
cluster counts of [unequal cluster sizes](inference.md#the-effective-number-of-clusters) round
below 40, the reference takes $\max(K_{df}-2,1)$ instead when that is smaller, the stacked rule's
df on concentrated cluster masses (`fold_evaluated_reference_df`). At equal masses $K_{df}=J$ and
$J-V\le J-2$ for $V\ge2$, so the fold count sets the df of the reference. An estimate of
inverse-propensity arms also reads the
[degrees of freedom of its arms](inference.md#clustered-arm-estimates), and takes the smaller.

A fold-evaluated fit with `id=` therefore needs at least 2 clusters in every validation fold, and
so does a fit with `targeting_scheme="fold"`, which builds each fold's estimate with a clustered
variance. `TMLE` raises `CapabilityError` before any learner when a realized or supplied fold
holds 1.
`tests/unit/test_fold_evaluated_cluster_variance.py` checks the rule, the refusal, and the
calibration at 40 clusters in 10 folds. A clustered fit without a learned rule also needs every
cluster to carry the same denominator mass for each requested estimand; otherwise it refuses
([clusters of unequal mass](#clusters-of-unequal-mass)).

**Fold evaluation with baseline strata** averages each stratum's fold plug-ins: with
`strata=`, stratum $s$ reports $\hat\psi_s = V^{-1}\sum_v \psi_{s,v}$. Here $\psi_{s,v}$ is the plug-in of the targeted
regression over the rows of fold $v$ in stratum $s$, each weighted by $w_i/W_{v,s}$ with
$W_{v,s}=\sum_{j\in v,\,S_j=s} w_j$. Fold $v$'s stratum curve is
$I(S=s)\,D_{s,v}/P_{n,v}(S=s)$, with the fold's own share $P_{n,v}(S=s)=W_{v,s}/W_v$ and with
$D_{s,v}$ carrying the fold-normalised weight $w_i/\bar w_v$, so that on row $i$ the curve is
$w_i n_v D_i/W_{v,s}$. Its variance is the display above with that curve.

The pooled update fits one coefficient per stratum block and weights row $i$ of fold $v$ and
stratum $s$ by $w_i\,n P_n(S=s)/(V W_{v,s})$. Inside a stratum that weight is $w_i/(V W_{v,s})$
times the constant $nP_n(S=s)$, which moves no root, so the update solves each reported stratum
score exactly. The constant is $nP_n(S=s)$ and not 1 because the weights then sum to $n$ and, at
one stratum, equal the unstratified fold weights $w_i n/(VW_v)$. The declared stopping thresholds,
the one-step walk and a step bound then read the same scale as in the unstratified fit.

The marginal estimate is $\hat\psi = \sum_s P_n(S=s)\hat\psi_s$, with the delta-method curve
$\phi_i = \sum_s P_n(S=s)\,\phi_{s,i} + (w_i/\bar w)(\hat\psi_{S_i}-\hat\psi)$, where $\phi_s$ is
the stored stratum curve. The share term sums to zero exactly, and each stratum part to the
solver's tolerance, because each stratum score is solved. Its variance is $n^{-2}\sum_i\phi_i^2$.
On each stratum part this equals the cross-validated display above, since $\phi_s$ is stored as
$n/(Vn_v)$ times the fold curve. The marginal score itself is not solved under the fold-local
stratum weights, so the report does not use the fold average of the marginal plug-ins, which
differs from the mixture whenever the folds' stratum shares differ.

With `repeats > 1` each estimate, marginal and stratum, is the median over draws of its own value,
so the reported marginal is the median of the draws' mixtures and need not equal the mixture of
the reported stratum medians. Each draw's marginal is that draw's mixture. The learned-rule
value is the exception: it takes the mean over draws, so its marginal is the mixture of the
stratum means and its band reads the mean curves.

The construction covers the arm means and their linear contrasts (`ey`, `ate`), the regime
means and their contrasts (`ey_regime`, `ate_regime`), and the learned-rule value
(`ey_learned_rule`, with each fold's one-hot rule as the regime,
[baseline strata of a learned rule](point-treatment-tmle.md#learned-rules)),
on complete data with rows as the unit. It
inherits the conditions of the fold-evaluated estimate inside each stratum, positivity inside each
stratum, and a fixed number of strata. `tests/unit/test_fold_evaluated_strata_exact.py` checks it
on an exact discrete law. Each stratum estimate is the fold average of its plug-ins, each fold's
stratum curve is the Gateaux derivative of the stratum functional at the fold's law, and each
reported stratum score is solved. `tests/unit/test_learned_rule_strata.py` checks the same
identities for the learned-rule value, at fold rules that differ. The share term of the marginal curve is the Gateaux
derivative of the share mixture with the stratum estimates held fixed. Its controls normalise by
the global share, which leaves a nonzero curve mean, drop the share, and use the unstratified
fold weights.

The registered [stratified fold-evaluated study](method-evidence/fold-evaluated-strata.md)
calibrates the interval of the arm means and the ATE at n = 1,000 with five folds and three strata,
on a bounded and a binary outcome, rows only and with a known weight. Such a fit with `repeats=1`
and pointwise intervals reads supported. A regime mean or contrast, `repeats` above 1 and the
simultaneous band read experimental, because no cell measures them
([X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata)). The key holds the five folds
and not the stratum shares, so the row's limits state the measured size: about 17 treated rows per
stratum-fold. With more folds or smaller strata a validation fold can lose a stratum-arm, and the
fit then refuses with a `DataError`. On a binary outcome with few events in one stratum-arm the Wald
interval of that stratum under-covers, and the stacked stratified fit does alike.

The registered [learned-rule strata study](method-evidence/learned-rule-strata.md) calibrates the
learned-rule value inside each stratum and marginally under the same construction, with the
plug-in rule, at n = 1,000 with five folds and three strata, rows only and with a known weight.
Such a fit with `repeats=1` and pointwise intervals reads supported. The study's laws put a
margin at the rule boundary, where the five fold rules disagreed on about 8% (bounded) and 14%
(binary) of the boundary stratum's rows. With a weaker margin the interval under-covers in every
stratum, as the unstratified learned-rule fit does on the same draws
([F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions)). A rule
learner, `repeats` above 1 and the band with strata read experimental.

The omitted-variable bound of a marginal target reads the fit's mixture estimate and curve under
the feature `fold_evaluated_strata`, which no `ovb_limit` row covers, so its limits print as
descriptive and its plug-in limits refuse. `tests/unit/test_fold_evaluated_strata_refusals.py` runs that bound,
the robustness value, the truncation curve and the default simultaneous band on such a fit.

The interval's shape follows the estimate: [small-sample scale](inference.md#small-sample-scale)
explains when shared rows or correlation above 0.3 lead to the skew-widened
$t$, and the `interval_scale` column of `to_frame()` names the one each estimate used.
A median over repeated splits carries no [variance supplement](inference.md#the-flag-for-several-treatment-decisions)
for hidden outcomes. Its interval can be too short even with one treatment decision.

Implementation:
[`estimators/tmle.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/estimators/tmle.py),
[`learners/crossfit.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/learners/crossfit.py),
and
[`learners/_fitting.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/learners/_fitting.py).

For a continuous treatment, every outer training set needs a row with positive weight
at each declared atom. This applies separately to each dose in a vector. The classifier
also uses only training rows with positive weight when it infers an edge of the dose range.

## Variations

| option | what it changes | is it a different estimator? |
| --- | --- | --- |
| `cross_fit=False` | one fold, no splitting. This is ordinary TMLE | **yes**. See [point-treatment TMLE](point-treatment-tmle.md) |
| `n_folds=` | the outer split count. Default 10. The support key holds the count the split realizes, not this request. See [the fold count in the support label](#the-fold-count-in-the-support-label). For the value of the optimal rule, the [allowance for regret](point-treatment-tmle.md#learned-rules) is unreliable with fewer than 5 folds | no |
| `split_plan=` | replaces generated outer assignments with a realized plan. See [reusable outer split plans](#reusable-outer-split-plans) for the counts it must match and the rows it is bound to | no |
| `learner_folds=` | model-selection folds inside an outer training set. Default 5. It reaches the Super Learner `cleverly` builds when you pass no learner. An explicitly supplied `SuperLearner` keeps its own `n_folds` | no |
| `repeats=` | repeats the outer split, runs a complete estimator per draw, and reports the median over draws with split-adjusted variance. A learned-rule fit reports the mean over draws instead. The value must be at least 1, and a value above 1 requires `cross_fit=True`. The engine raises `ValueError` and `CrossFitting` raises `MethodConfigurationError`, both at construction | no. It is the same estimator over several draws |
| `stratify_folds="none"` | draws an unstratified, near-balanced outer partition from the seed alone. This is the default, and it is the only policy a fit that draws a split accepts | no |
| `stratify_folds="treatment"` or `"treatment+outcome"` | nothing. Every fit that draws a split refuses them, including selector-based C-TMLE at every setting. See [fold and outcome-scale rules](#fold-and-outcome-scale-rules) | no |
| `targeting_scheme="pooled"` | one targeting regression over the stacked validation rows. The default | this is stacked CV-TMLE |
| `targeting_scheme="fold"` | one fluctuation fit inside each validation fold. For a stacked estimate, a fold with no positive weight keeps its initial predictions and the fit omits the fold-evaluated report with a warning. With `msm=` or `effect_modification=`, a fold without a rare feature [has no coefficients of its own](msm-projections.md#a-validation-fold-without-the-feature), and the estimate stays | **yes**. It removes cross-fold coupling through the fluctuation fit. Python `zEpid` 0.9.1 corroborates this construction at two folds. Its interval is too narrow when a fold holds [few rows of an arm](#fold-targeting-with-few-rows-in-a-fold) |
| `cv_evaluation=True` | fold plug-in evaluation with cross-validated variance | **yes**. This is fold-evaluated CV-TMLE |
| `treatment_probabilities=` | the declared design mechanism replaces every fold's treatment model. Each fold reads the declaration at its own rows, and only the outcome regression is cross-fitted. See [known treatment mechanism](point-treatment-tmle.md#known-treatment-mechanism) | no. Every CV-TMLE shape above admits it |

**Two refusals under `cv_evaluation=True`.** A nonlinear fold aggregate has a fold-varying
gradient. Until a common targeting score for it is implemented, `rr`, `or`, and MSM coefficients
are refused rather than given an interval whose reported curve has a nonzero score.

**The repeat rule is median-only.** For draw-specific points $\hat\psi_r$ and variances
$\hat\sigma_r^2$, `cleverly` reports

$$
\widetilde\psi = \operatorname{median}_r(\hat\psi_r), \qquad
\widetilde\sigma^2 = \operatorname{median}_r\left\{
\hat\sigma_r^2 + (\hat\psi_r - \widetilde\psi)^2
\right\}.
$$

Risk ratios and odds ratios apply both operations on the log scale. This is the median rule in
Chernozhukov et al. (2018), equation (3.14), and the same calculation used by zEpid's repeated
cross-fit TMLE aggregator. zEpid corroborates this reporting layer, but it is not a full-estimator
comparator. It trains each nuisance on one partition and targets separately inside validation
partitions. `cleverly` retains its validated complement-trained, stacked pooled update. There is no
mean option, with one exception.

The learned-rule value of
[learned rules](point-treatment-tmle.md#learned-rules) reports the mean of the split
estimates, with the variance $n^{-2}\sum_i \bar\phi_i^2$ of the mean of the split curves. Under the
stacked report each split curve is centred at its own pooled estimate, and the variance is the
centred rule $\{n(n-1)\}^{-1}\sum_i (\bar\phi_i - \bar\phi)^2$ of the mean curve. Each variance
adds the clipped mean of the splits' covariances between the folds that learned the rules
([learned rules](point-treatment-tmle.md#learned-rules)). Each
split of that fit learns its own rules and so defines its own target, and the median of the
split estimates estimates no defined parameter. The mean is linear, so that fit's
`covariance()`, `contrast()` and `ratio()` read the mean curve as on one split.

Coordinatewise medians do not preserve identities among several estimands. A repeated
point-treatment fit with the median therefore keeps each draw's estimates and their curves, and
forms `covariance()`, `contrast()`, `ratio()` and the working-model means of an MSM fit from the
draws, by the rules below; each level's working-model mean is the median rule on its per-draw
linear predictor. It builds no simultaneous band, except on a `ConditionalContrast` fit and a
learned-rule fit, because a multiplier construction would use the retained central-draw curve:
with `simultaneous` unset it reports pointwise intervals and `summary()` says why, and an explicit
`simultaneous=True` refuses before any learner.
That curve supports marginal diagnostics. The split-adjusted variance above supplies the pointwise
interval. On a `ConditionalContrast` fit each draw stores its coefficients, covariance and curves,
and `covariance()`, the heterogeneity test, the effect curve and its band combine the draws
([repeated splits](conditional-effects.md#repeated-splits)).

**Repeated fits combine each derived quantity per draw.** `TMLE`, `LTMLE`, `SDR` and `IPSI`
accept `repeats`. With several draws, `result.repeats[r]` gives descriptive points only,
even at five or more folds. Each draw is a complete fit at its own split and seed. The fit
forms each derived quantity inside every draw and then applies the median rule to it. So it does
not need an identity among medians. The table compares the two engines.

| quantity | point treatment, `repeats` above 1 | longitudinal, `repeats` above 1 |
| --- | --- | --- |
| reported estimate | median rule above | median rule above, on each estimate's inference scale |
| in-fit contrast | median rule on the per-draw contrast | median rule on the per-draw contrast |
| `contrast()`, `ratio()` | computed per draw, then the median rule, with no bootstrap summary. A `transform=` sets the scale of the rule | computed per draw, then the median rule. A `transform=` sets the scale of the rule |
| `covariance(names)` | the matrix rule of equation (3.14) for the selected names | the matrix rule of equation (3.14) for the selected names |
| simultaneous band | none by default and refused when asked for, except on a learned-rule fit, whose band reads the mean curves, and on a `ConditionalContrast` fit, as on a longitudinal fit | the median of the per-draw critical values around the split-adjusted estimates |
| bootstrap | runs as a diagnostic | refused |

Chernozhukov et al. (2018, pp. C29-C30) state equation (3.14) as a variance-form matrix rule. The
candidate of draw $r$ is $C_r = \hat\Sigma_r + d_r d_r^\top$, where $d_r$ is the draw's
displacement from the coordinatewise median. The rule takes the candidate with the median operator
norm. The per-name variance above is its scalar case.

At an even draw count the package takes the
mean of the two candidates with the central operator norms. That is a convention, and the mean can
have a smaller norm than either candidate.

The justification is the per-draw expansion of each shipped single-draw estimator. It holds under
the conditions that the single-draw row of the estimator states, such as the product rate of the
nuisance errors or a known mechanism. Under those conditions each draw is asymptotically linear
with the same efficient curve. For a fixed draw count the median lies between the smallest and the
largest draw, so its remainder is at most the largest per-draw remainder. That remainder is then
$o_P(n^{-1/2})$, and the displacement term is $o_P(n^{-1})$, a finite-sample adjustment. A draw
whose status supplies no inference gives the median no inference either, because each name takes
the precedent status of its draws.

Corollary 3.3 of the same paper states the analogue for the DML
estimators. It is not the licence here. The
[longitudinal reference](longitudinal-tmle.md#repeated-fold-draws) gives the complete rule.

The point engine keeps its refusals because each one needs a change on the point route that no
row has made. The longitudinal engine refuses `n_bootstrap` with `repeats` above 1, because no
registered study measures a bootstrap of the median, and each replicate refits every draw. The
point engine runs that bootstrap as a diagnostic.

### Fold targeting with few rows in a fold

With `targeting_scheme="fold"` the interval of an arm mean, or of a difference or ratio of arm means, is
too narrow when the validation folds hold few rows of an arm. Use `targeting_scheme="pooled"`, the
default, or fewer folds. These fits read `experimental` where no study covers
fold targeting, but no status names thin folds.

Each fold solves its own update on its own rows, so the variance of an arm's residuals shrinks by
about one over the number of the arm's rows in the fold. The [arm leverage
correction](inference.md#arm-leverage-correction) reads the arm over all folds together and corrects
only for one update. Chance differences in the number of rows of an arm between folds also add
variance that the influence curve leaves out. A fold-evaluated fit falls further short than a stacked one,
whose curve recovers part of the lost variance as spread between the folds.

A simulation gives the size: equal arms, one covariate, a linear outcome regression, normal errors and
random folds, with 1,000 fits a cell. The entries are the coverage of the 95% interval of the average effect, with a
simulation error of at most 0.015. An arm mean or a ratio follows from the same argument and is not in the table.

| rows | folds | average rows of an arm in a fold | pooled targeting, stacked | fold targeting, stacked | fold targeting, `cv_evaluation=True` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 10 | 5 | 0.960 | 0.929 | 0.912 |
| 60 | 15 | 2 | 0.962 | 0.908 | 0.808 |
| 40 | 20 | 1 | 0.970 | 0.889 | 0.680 |

The
[script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x402_thin_folds/run.py)
and its
[readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x402_thin_folds/reading.csv)
are in the repository. The correction of a working model reads each fold, but its interval can be too
narrow as well when the folds hold [few rows for each
term](msm-projections.md#fold-targeting-with-few-rows-for-each-term).

### Missing-outcome natural-course mean

The binary missing-outcome `NaturalCourseMean` supports one stacked CV-TMLE configuration. It
uses one generated V-fold partition, pooled targeting, and whole-sample evaluation. Set
`stratify_folds="none"`, `repeats=1`, `targeting_scheme="pooled"`, `cv_evaluation=False`, and
`n_folds` of 2 or more. One fold is the in-sample estimator, so the fit refuses it. The refusal
stops that estimate from being reported under the stacked contract and its second-moment covariance
rule.

[Missing-outcome natural-course contracts](scope-and-refusals.md#missing-outcome-natural-course-contracts)
lists every refused composition. The paragraphs below give the reasons for the fold refusals.

The audited sources draw the partition externally. They do not support outcome-adaptive or
treatment-stratified partitions for this target, and no fit draws one. A supplied plan also
remains refused until its balance and weighting rules receive a separate audit.

Each nuisance fit uses a training complement and predicts its held-out rows. The outcome learner
fits respondents only. The response learner fits the response indicator. The targeting step then
uses one coefficient across all stacked held-out rows. The point and influence curve use those same
rows. No treatment mechanism is fitted or read.

Package-generated folds can differ in size by one row. Levy's exact finite-sample equality with the
original fold-evaluated estimator applies to equal-size folds. For fixed $V$ and bounded fold
estimates, the weighting difference is $O(1/n)$. It is first-order negligible, but it is not zero.

The original pooled, fold-evaluated construction has published support. It remains a separate
estimator because its fold plug-in and variance law differ. The fold-evaluated arm-indexed fit and
the stacked natural-course fit of a continuous outcome run under the
[experimental label](scope-and-refusals.md#experimental-compositions), because no study covers
their scale transform or their fold law. The
[X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (e) tracks both follow-ups.

The package refuses fold-specific targeting on the stacked fits. It reports the median over
repeated splits under the experimental label.

Montoya, van der Laan, Skeem and Petersen (2023), Section 3.2, Step 2(c), fit the fold-specific
update on the validation rows. Zheng and van der Laan (2011), Working Paper 273, choose one pooled
fluctuation instead. The median over splits keeps the asymptotic expansion of each draw. The
package does not implement the fold-specific update with missing outcomes.
[X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) parts (a) and (b) track both.

The registered
[stacked missing-outcome natural-course CV-TMLE study](method-evidence/stacked-missing-outcome-natural-course-cvtmle.md)
records the repeated-sampling evidence. It also compares the pooled target against the R `tmle`
2.1.1 population-mean path with the same stitched out-of-fold nuisance predictions.

A stacked fit can report `ey_obs`, PAR or PAF beside the arm means and contrasts. It solves the
natural-course fluctuation and the arm-mean fluctuation of this section and the next, on the same
folds and the same stacked rows. It meets both contracts, so the outcome is binary and the request
names no ATT or ATC. Every estimate of that fit declares the centered covariance rule, so a
covariance, a contrast and the default band read one rule.

The same `ey_obs` therefore reports a second-moment variance alone and a centered variance in a
joint fit. The point and the curve are the same to the last bit. The two variances satisfy
$v_{\mathrm{centered}}=v_{\mathrm{second}}\,n/(n-1)-\bar D^2/(n-1)$, so their standard errors
differ by the factor $\sqrt{n/(n-1)}$ to targeting tolerance.
`tests/unit/test_attributable_mar_stack.py::TestTheStackedCovarianceRule` checks the relation to a
relative tolerance of $10^{-12}$.

### Missing-outcome arm-indexed means and contrasts

Arm-indexed means and contrasts with missing outcomes support one stacked CV-TMLE configuration.
It uses one generated unstratified V-fold partition, one pooled logistic fluctuation with one
coefficient for each arm, and whole-sample evaluation. The treatment can have two or more arms.
A continuous outcome needs a fixed `q_bounds` equal to its known support.

| setting | required value |
| --- | --- |
| `stratify_folds` | `"none"`, which is the default |
| `n_folds` | 2 or more |
| `repeats` | 1 |
| `targeting_scheme` | `"pooled"` |
| `cv_evaluation` | `False` |
| `split_plan` | `None` |
| `estimands` | from `ey`, `ey0`, `ey1`, `ate`, `rr`, and `or`. The default list of a two-arm fit includes `att` and `atc`, so name the estimands |

The fit refuses every other value before fold generation. The reasons follow the natural-course
section above. The audited sources draw the partition externally. The
[fold and outcome-scale rules](#fold-and-outcome-scale-rules) found no result for
treatment-stratified folds, and none for an outcome scale from held-out rows. Those two rules now
govern every cross-fitted fit, so this contract restates them rather than owning them. The
fold-evaluated construction, supplied plans, fold targeting, and repeated splits each need their
own result.

Unlike the natural-course mean, each arm-indexed estimate declares the centered covariance rule.
A simultaneous band over the reported estimands is therefore available.
[Stacked CV-TMLE for arm-indexed targets](point-treatment-tmle.md#stacked-cv-tmle-for-arm-indexed-targets)
gives the construction, the preflight, and the sources.
[Missing-outcome arm-indexed contract](scope-and-refusals.md#missing-outcome-arm-indexed-contract)
lists every refusal in its order. The registered
[stacked arm-indexed missing-outcome CV-TMLE study](method-evidence/stacked-arm-indexed-missing-outcome-cvtmle.md)
records the evidence.

## Fold and outcome-scale rules

A cross-fitted fit makes two choices before it fits a nuisance. It chooses how to split the rows.
For a continuous outcome it also chooses the scale the outcome regression works on.

A source audit begun on 2026-09-18 compared the shipped estimators with published results. Rafi
(2023) and Lu et al. (2025) give results with treatment-stratified folds under randomized designs.
Neither result establishes inference with treatment- or outcome-stratified folds for the shipped
observational TMLE/LTMLE fits. The audit found no reviewed result for a scale taken from the
observed sample.
This section records the sources and states the rules the package ships because of them.

The audit establishes no bias and no invalid coverage. It records what the sources do not cover.

### What the sources cover

Each row names a source, the passage this project read, and what that passage settles. The line
locators in the *verdict* column refer to the audit commit `4811661`.

| source | locator | verdict |
| --- | --- | --- |
| Zheng and van der Laan (2011), Working Paper 273 | Theorem 1, page 7, and Theorem 2, pages 14-15: "Bn is uniformly distributed over a finite support" | no stratification wording, and no split that depends on treatment or outcome values |
| Levy (2018) | Section 1, page 2: a "random split of 1, .., n" | no stratification wording |
| Chernozhukov et al. (2018), arXiv:1608.00060v7 | Definitions 3.1 and 3.2, pages 23-24: "Take a K-fold random partition" with folds of size $N/K$ | no stratification wording. A result for DML scores, and not for TMLE |
| Rafi (2023), arXiv:2305.08340v1 | Assumption 4.2, page 20, splits each treatment-by-covariate-stratum cell; Theorem 4.1, page 21, uses those folds | covers cross-fitted AIPW under covariate-adaptive randomization, with target proportions set by design. It does not establish the shipped observational TMLE/LTMLE fits or outcome-stratified folds |
| Lu, Shi, Liu and Ding (2025), arXiv:2508.15664v1 | Section 3.1, Examples 5-6 and Propositions 2-3; Section 5.4, Proposition 8 | splits observed treatment groups into two folds under complete randomization, and treatment-by-stratum cells under stratified randomization. Proposition 8 gives a design-based variance result for the adjusted finite-population ATE. It does not establish the shipped observational TMLE/LTMLE fits, outcome-stratified folds, or ordinary EIF variance |
| Gruber and van der Laan (2010), Working Paper 265 | Section 3, PDF page 9; Section 4, PDF pages 13-14 | data-derived bounds as a practice, with no derivation and no cross-fitting split |
| Gruber and van der Laan (2012) | Section 3.2, page 16 | warns about observed-range bounds under missing outcomes. No cross-fitting split |
| Smith et al. (2025) | Sections 2.1 and 6 | describes sample-range scaling. It studies binary outcomes only, and it calls for continuous-outcome research |
| Polley (2010) | Section 1.1.2, PDF page 16 (printed page 4), and Section 2.2, Theorem 1, PDF pages 24-25 (printed pages 12-13) | the Super Learner oracle result uses folds independent of its learning sample |
| Ju et al. (2019), read in the 2017 author preprint | Algorithm 1, PDF page 6; Section 5.5, PDF pages 10-11 | selects by cross-validated loss. It defines no treatment or outcome strata, and it does not describe the shipped inner selection-training folds |
| Benkeser, Cai and van der Laan (2020) | Section 3.1 and Appendix D | uses random near-balanced folds for variance estimation, and sketches CV-C-TMLE. Neither passage covers the shipped nested selection split, which the package draws inside each selection fold's training rows |
| Díaz, Williams, Hoffman and Schenck (2023) | Section 5.2, journal pages 852 and 853, and Theorem 3, page 853 | defines a random near-balanced row partition for a longitudinal TMLE, and one pooled all-row fluctuation per node after untargeted fold regressions. The shipped cross-fitted longitudinal fit follows both. The authors' `lmtp` 1.5.4 fits a training-fold fluctuation instead |

Rafi (2023) splits treatment-by-covariate-stratum cells for randomized AIPW. Lu et al. (2025) split
observed treatment groups under complete randomization and treatment-by-stratum cells under
stratified randomization. Lu et al. use design-based variance, not the package's ordinary EIF
variance. No reviewed result covers treatment- or outcome-stratified folds for the shipped
observational TMLE/LTMLE fits.
[References](../references.md) gives each entry in full.

### What the probes measured

Three probes measured the two rules. Each fits a complete-outcome ATE with ten folds and a
logistic treatment learner. They measure sensitivity. They do not measure coverage.

The fold-strata probe ran at commit `1cf6628`. The first two probes ran again after the
`make_nonlinear_ate` propensity was bounded to [0.05, 0.95]. The script
`reviews/notebook-review/probes/cv-tmle-scale/probe.py` gives their setup, with fold seed 0. It
bypasses the two refusals that this section states, so that it can fit what they refuse.

| probe | setup | result |
| --- | --- | --- |
| held-out scale | `make_nonlinear_ate(n=400, seed=11)`, `LinearRegression`, treatment strata; one outcome raised by five times the range | the scale moves from (-3.37, 10.39) to (-9.11, 73.49). In one validation fold, a `LinearRegression` trained with that row removed by hand moves its mean scaled validation prediction from 0.433 to 0.142 |
| scale only | the unmodified draw and the same folds; the scale fixed at the moved-row range against `q_bounds=None` | the ATE moves by -3.0e-4 (0.0017 SE) with `LinearRegression`, and by +4.0e-4 (0.0026 SE) with a random forest of 50 trees and `min_samples_leaf=5` |
| fold strata | one `make_linear_ate(n, seed=5)` draw at each size, 25 fold seeds, treatment strata against unstratified folds through a probe subclass | the standard deviation of the paired difference is 0.114 SE at n = 300 and 0.077 SE at n = 1200. The mean differences are -0.0035 and 0.0003 in outcome units, against Monte Carlo standard errors of 0.0027 and 0.0009, so both lie within two Monte Carlo standard errors of zero |

The first probe shows that a held-out outcome reaches a training fit through the scale. The second
shows that the effect on one point estimate is small at this law. The third finds no fold-policy
difference this design can resolve.

The registered stacked study now carries the same comparison at a declared budget. Its
[fold-policy diagnostics](method-evidence/stacked-point-treatment-cv-tmle.md) run three outer-split
policies on one binary law and one set of draws. Coverage is 0.9450 unstratified, 0.9500 under
treatment strata and 0.9475 under treatment-by-outcome strata. Each paired difference from the
unstratified arm straddles zero. The three cells report and gate nothing, because a difference
inside its own interval is equally consistent with both policies being right and with both being
wrong in the same direction.

### The rules the package ships

| surface | rule | where the fit applies it |
| --- | --- | --- |
| point-treatment and DR-TMLE outer folds | `random_partition` draws them from the row count, the cluster labels and a seed. The draw reads no treatment, outcome or covariate | `random_partition`, reached through `make_folds` from `TMLE._folds` |
| declared fold strata | `"none"` is the default, and it is the only policy a fit draws a split under. `"treatment"` and `"treatment+outcome"` are refused whenever the fit draws a split | `fold_strata_refusal`, called by `CrossFitting`, `TMLEMethod`, and the engine, and again at fit time by `TMLE._cross_fit_policy_reason` |
| selector-based C-TMLE selection and nested folds | the same unstratified draw, from the repeat's own seed. The strata refusal applies at every `cross_fit` setting, because these strategies draw the folds without cross-fitting. OAT draws none of them | `CTMLE._selection_partition`, `CTMLE._nested_partition`, `CollaborativeTMLEMethod` |
| longitudinal folds | `random_partition` draws them, and `Folds.origin` records the draw. There are no first-node treatment strata | `LTMLE._folds` |
| Super Learner inner folds | retained, and stratified on the learner's classification target inside the outer training rows | `SuperLearner` |
| outcome scale under cross-fitting | a declared `q_bounds`. A cross-fitted continuous outcome with `q_bounds=None` is refused before nuisance fitting | `TMLE._refuse_unbounded_cross_fitted_scale`, `LTMLE._refuse_unbounded_cross_fitted_scale` |
| `q_bounds` itself | the caller's known support, declared in advance. The package checks only that the interval holds the observed outcomes. No package or study code derives it from a realized sample | `cleverly.utils.bounds` |
| supplied outer plans | accepted only with a package generator record. The fit draws each repeat again and compares the labels | `SplitPlan.verify` |
| one fold with cross-fitting | refused at construction, and again at fit time | `_cross_fit_policy_refusal` |
| clusters | a grouped whole-cluster draw for point-treatment TMLE, DR-TMLE and longitudinal TMLE. `LTMLE.fit` checks the drawn split before any learner. C-TMLE refuses `id=`, except `strategy="derivative"` | `random_partition(cluster=...)`, `check_integrity` in `LTMLE.fit`, `CTMLE._resolve_estimands_for_data` |
| arm and class support | checked on the realized draw, before the first learner | `TMLE._preflight_training_support`, `CTMLE._preflight_selection_folds`, `preflight_mechanism_support` |

Stratification used to buy arm support, and `resolve_n_folds` capped the fold count to keep it. A
split that must not read the treatment cannot buy it. The package therefore checks the property on
the realized draw instead. No refusal raised after a draw names a redraw, a new seed or a different
fold count. A fold count that happens to fit was chosen by reading the values the split must not
read.

### The refusals a caller can meet

Each row gives the shipped remedy in the message's own words.

| what you declare | exception | the remedy the message names |
| --- | --- | --- |
| `stratify_by="treatment"` or `"treatment+outcome"` with cross-fitting | `MethodConfigurationError` from `CrossFitting` and `TMLEMethod`, `ValueError` from the engine | "Set stratify_folds='none' (CrossFitting(stratify_by='none')), which is the default. Otherwise fit in sample with cross_fit=False on the engine (CrossFitting(enabled=False)), which draws no split for a policy to apply to." `CrossFitting` and `TMLEMethod` add the learned-rule clause below. On a learned-rule fit, the engine's second sentence reads "Otherwise fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value; it draws no split for a policy to apply to." |
| the same policy on selector-based C-TMLE, at any `cross_fit` setting | `MethodConfigurationError`, or `ValueError` from the engine | the same first sentence, then "A collaborative fit draws those folds whether or not cross_fit is set, so cross_fit=False does not make this policy available." |
| a copied or modified estimator carrying a refused policy | `CapabilityError`, a subclass of `ValueError`, before any learner of a fit or a refit. A result that holds such an estimator reads `refit_nuisances` false, with the code `point_replay_refit_configuration` | the reason above, then "This fit was configured under a fold policy this version refuses, which a copied or modified estimator can still carry" |
| cross-fitting with fewer than two folds | `MethodConfigurationError`, or `ValueError` from the engine | "Set n_folds to at least 5, or fit in sample with CrossFitting(enabled=False)". `CrossFitting` and `TMLEMethod` add the learned-rule clause below. On a learned-rule fit the engine reads "Set n_folds to at least 5, or fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value" |
| a cross-fitted continuous outcome with `q_bounds=None` | `CapabilityError` before any learner of a fit or a refit. A copied or modified `TMLE` or `DRTMLE` estimator on that scale meets the same refusal at its refit | "Declare the known outcome support (Targeting(q_bounds=(lower, upper))). Without a known finite support, fit in sample with cross_fit=False on the engine (CrossFitting(enabled=False))" |
| a cross-fitted shift, incremental, regime, MSM, or controlled-direct-effect fit with `delta=` | `CapabilityError` before the first learner | "To estimate them, fit in sample with cross_fit=False on the engine (CrossFitting(enabled=False))". The message names the target family and X53, which holds the missing result. See [X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (d). `TMLE` refuses a continuous-dose MSM with `delta=` before this refusal, at every `cross_fit` setting. That message cites [X10](../roadmap.md#x10-continuous-dose-msm-with-a-second-mechanism) and names no in-sample fit |
| a cross-fitted longitudinal continuous outcome with `q_bounds=None` | `LongitudinalError` | "Declare the known outcome support (Targeting(q_bounds=(lower, upper))), or fit in sample (CrossFitting(enabled=False), or n_folds=1 on the engine)." |
| `id=` on a collaborative fit with a strategy other than `"derivative"` | `CapabilityError` | Where ordinary TMLE can fit, the message says "Keep the clusters. Use ordinary TMLE (method='tmle') with settings that fit this design." Otherwise it gives the target restriction, such as a binary outcome requirement. Where the derivative strategy can fit, the message also names `method=CollaborativeTMLEMethod(strategy='derivative')` |
| `cv_evaluation=True` or a cross-fitted learned rule, and a validation fold with no positive weight | `DataError` before any learner | "Drop the rows of weight 0 before the fit, or use fewer folds (n_folds=), so that every fold keeps several rows." Each fold contributes one estimate. A learned rule records every fold's value even under the stacked report. A stacked `retarget` builds no such record. With `cv_evaluation=True`, `retarget` checks the new weights in each fold, including the cluster count and every arm in every baseline stratum |
| ATT or ATC under `cv_evaluation=True` or `targeting_scheme="fold"`, and a fold with positive weight where any arm's share falls outside $(0,1)$ | `DataError` before any learner | For ATT, "Use fewer folds (n_folds=), leave out att, or use the pooled update and the stacked report (targeting_scheme="pooled", cv_evaluation=False)." The update needs every arm share, including when a share rounds to one |
| `cv_evaluation=True` or `targeting_scheme="fold"` with `id=`, and a validation fold that holds 1 cluster | `CapabilityError` before any learner | "Request at most {J // 2} folds (CrossFitting(n_folds=...)), or use the stacked report (cv_evaluation=False, CrossFitting(fold_evaluation=False))." Under fold targeting the second remedy reads "one pooled fluctuation (targeting_scheme="pooled")". A learned-rule fit reads the same remedies, because its stacked report runs. The message names the setting, the cluster count, the fold count and the fold. Each fold's variance compares cluster totals inside the fold |
| `cv_evaluation=True` with `id=` and no learned rule, when the clusters differ in a requested estimand's denominator mass | `CapabilityError` with code `api_redirection` before any learner | "Use the default, cv_evaluation=False (CrossFitting(fold_evaluation=False) on a method). It estimates the same effect from all folds at once, avoids this amplification, and its interval still accounts for the clustering." For a binary fit with `conditional_form="arm_mean"` and equal total masses it can add "Or leave out att: estimands=("ate", "ey1", "ey0") can use cv_evaluation=True with these clusters.", naming `att and atc` when both differ. A `"known_score"` fit gets only the stacked alternative. The message names the estimand, the range of the mass and the cluster count ([clusters of unequal mass](#clusters-of-unequal-mass)) |
| `cv_evaluation=True` with `strata=` and a target outside the arm and regime means and their contrasts and the learned-rule value, a missing outcome, an intermediate variable, or `id=` | `CapabilityError` before any learner | for a target, "Request the arm or regime means and their contrasts (estimands=('ate', 'ey') on the arm axis), or use the stacked report (cv_evaluation=False, CrossFitting(fold_evaluation=False))." For the others, "Use the stacked report (cv_evaluation=False, CrossFitting(fold_evaluation=False))." The message names [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata). A cross-fitted missing treatment meets the composite refusal of X53 first, and a ratio or an MSM coefficient meets the `cv_evaluation=True` refusal of X61 first |
| `cv_evaluation=True` with `strata=` and a drawn split whose validation fold holds no row of a stratum, or no row of an arm inside a stratum | `DataError` before the first learner | "Either use the stacked report (cv_evaluation=False, CrossFitting(fold_evaluation=False)), declare fewer baseline strata, or collect more observations at the rare level." A learned-rule fit reads the same remedy, because its stacked report runs. The message names the fold, the stratum and the arm |
| `msm=` or `effect_modification=` under `targeting_scheme="fold"`, and a validation fold whose rows do not [identify its update](msm-projections.md#rows-that-identify-a-point-treatment-model) | `DataError` before the first learner | "Use one pooled fluctuation (targeting_scheme='pooled'), merge the rare level of the modifier into another, or drop the term." The message names the fold, the arm and the terms. A fold with no positive weight instead gives a warning that the fold gives "no usable estimate". The stacked coefficients stand and their interval stays withheld, because the variance check [cannot assess that fold](msm-projections.md#a-validation-fold-without-the-feature) |
| `learned_rule=` with `strata=` and `id=` | `CapabilityError` before any learner | "Fit the clustered learned-rule value without strata=, or the stratified learned-rule value without id=." The message names [X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata) |
| a `split_plan=` with no generator record | `MethodConfigurationError` at construction, `DataError` at fit time | "Pass result.split_plan from a fit with unstratified folds (stratify_by='none'), or build the plan with SplitPlan.from_folds over random_partition draws" |
| a `split_plan=` whose labels the record does not draw | `DataError` before the first learner | "A fit accepts only the labels the recorded fold count and seed draw, because other labels could have been chosen by reading the outcome". The message names the repeat and the number of differing rows |
| a treatment arm held by fewer than two independent units | `DataError` before the first learner | "A split moves whole rows, so every partition leaves some training complement without that arm and no fold count or seed can fit the treatment mechanism; fit in sample with cross_fit=False on the engine (CrossFitting(enabled=False))". Under `id=` the message says "clusters" in place of "rows" |
| an outcome class held by fewer than two independent units, for `CTMLE`, `DRTMLE`, `AdaptiveIPTW`, a learned rule and a continuous dose | `DataError` before the first learner | "A split moves whole rows, so every partition leaves some training complement without that class and no fold count or seed can fit the outcome regression; collect more observations with outcome 1". Under `id=` the message says "clusters" in place of "rows" |
| an outcome class held by no independent unit, for a plain `TMLE` of a discrete treatment | `DataError` before the first learner | "Every training complement would hold one value, so there is no outcome regression to fit; collect observations with outcome 1." One unit is enough: a complement without the class takes the [one-value rule](point-treatment-tmle.md#a-binary-outcome-regression-with-one-value) |
| a drawn split whose training complement lacks an arm, a row with an observed outcome, an observed outcome class (not for a plain `TMLE` of a discrete treatment), or two rows of a Super Learner class | `DataError` before the first learner | "The split is drawn from the seed alone and reads no treatment or outcome, so trying fold counts or seeds until one fits would choose the partition by the values it must not read. Either fit in sample with cross_fit=False on the engine (CrossFitting(enabled=False)), or collect more observations at the rare level." |
| a drawn longitudinal split that leaves a node level or a regimen unsupported | `LongitudinalError` before the first learner | "The split reads no treatment, outcome or covariate, so trying fold counts or seeds until one fits would choose the partition by the values it must not read. Fit in sample (CrossFitting(enabled=False), or n_folds=1 on the engine), or collect more observations at the rare level." The tail changes with the shortfall |
| a generated-outcome refutation with a `GaussianAdjustmentOutcome` on a fit that declares `q_bounds` | `CapabilityError` before any refit | "Declare a BoundedAdjustmentOutcome, which draws inside the fit's q_bounds, or refute a fit with q_bounds=None (Targeting(q_bounds=None)) and cross_fit=False (CrossFitting(enabled=False))" |
| `learned_rule=` with `n_bootstrap` above 0 | `CapabilityError` before any learner | cross-fitted: "Keep this fit and set n_bootstrap=0 (Inference(n_bootstrap=0) on the method). It reports the influence-curve interval under either report: the default stacked report (cv_evaluation=False) or the fold-evaluated one (cv_evaluation=True)." The condition names the caller's `n_bootstrap`. In sample: "Fit the value of the full-sample rule with n_bootstrap=0 (Inference(n_bootstrap=0) on the method), which reports its influence-curve interval." The message names [F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions). A data declaration that no setting repairs refuses first. `cross_fit=False` alone fits the value of the full-sample rule ([one rule fitted on all rows](point-treatment-tmle.md#learned-rules)) |
| `learned_rule=` with `repeats` above 1 and `id=` | `CapabilityError` before any learner | "Fit the clustered learned-rule value with repeats=1 (CrossFitting(repeats=1) on the method)." The message names X11 part (i2). Without `id=`, the fit reports the mean over the splits |
| `TMLE(learned_rule=...)` with `repeats` above 1 and `cross_fit=False` | `MethodConfigurationError` at construction | the shared sentence, with its in-sample offer worded for the target: "Enable cross-fitting for the cross-fitted learned-rule value, or set repeats=1 and fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value" |
| `CrossFitting(n_folds=1)`, `CrossFitting(enabled=False, repeats=2)`, or a stratified `CrossFitting`, for any estimand | `MethodConfigurationError` at construction, before the estimand is known | the shared sentence, which offers an in-sample fit to other estimands, and then the learned-rule clause: "For LearnedRuleValue, CrossFitting(enabled=False) fits the value of the full-sample rule, a different target from the cross-fitted learned-rule value, which needs CrossFitting(enabled=True) with n_folds of at least 5; CrossFitting(fold_evaluation=True) gives the fold-evaluated report that the registered studies cover." |
| a learned-rule fit whose treatment arm is held by fewer than two units, or whose drawn split leaves a training complement short | `DataError` before the first learner | "collect more observations at the rare arm, or fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value". After a drawn split, the message reads "Either fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value, or collect more observations at the rare level." |
| a cross-fitted learned-rule fit of a continuous outcome with `q_bounds=None` | `CapabilityError` before any learner | "Declare the known outcome support (Targeting(q_bounds=(lower, upper))). Without a known finite support, fit the value of the full-sample rule with cross_fit=False, a different target from the cross-fitted learned-rule value." |
| `LearnedRule(loss=...)` with a learner that does not suit the loss: a learner beside `loss="plug_in"`, none beside another loss, a classifier for `"blip"`, a regressor for `"weighted_classification"`, a `SuperLearner` that clips the blip, or a classifier (or a `SuperLearner` member) whose `fit` takes no `sample_weight` | `CapabilityError` with code `invalid_declaration` when `LearnedRule` is built | the remedy of each: "Drop learner=, or pass loss='blip' or loss='weighted_classification' to learn the rule with it.", "Pass learner=, such as LinearRegression() for loss='blip' or LogisticRegression() for loss='weighted_classification'.", "Pass a regressor, or loss='weighted_classification' for a classifier.", "Pass a classifier, or loss='blip' for a regressor.", "Pass a SuperLearner with clip=None.", "Pass a classifier whose fit takes sample_weight, such as LogisticRegression(), and for a SuperLearner a library whose every member's fit takes it." |
| `loss="blip"` with `weights=` and a regressor (or a `SuperLearner` member) whose `fit` takes no `sample_weight`, row 10 of the refusal table of [learned rules](point-treatment-tmle.md#learned-rules) | `CapabilityError` with code `invalid_declaration` before any learner | "Pass a regressor whose fit takes sample_weight, such as LinearRegression(), and for a SuperLearner a library whose every member's fit takes it." |
| a rule-learner fit whose inner cross-fit of an outer training fold leaves an inner training complement without an arm, or for a binary outcome without an outcome class | `DataError` before that inner fold's first learner | "Fit the learned-rule value on a larger sample, with fewer outer folds, or with loss='plug_in'." The message names the inner fold, the outer fold and the missing arm or class |

`CrossFitting(n_folds=1)` is not the in-sample spelling. That declaration keeps `enabled=True`, so
it is refused at construction. Write `CrossFitting(enabled=False)`, which the engine receives as
`n_folds=1`.

Four refusals name this page in the message, as
`docs/technical-reference/cv-tmle.md, fold and outcome-scale rules`. They are the fold-policy
refusal, the general point-treatment outcome-scale refusal, the arm-indexed contract's own
outcome-scale refusal, and the longitudinal outcome-scale refusal. A reader who meets one in a
traceback can find the reason from the message alone.

### Grouped folds

A declared `id=` makes the cluster the independent unit. `random_partition` then permutes the
distinct cluster labels and cuts the permutation into near-equal parts, so every row of a cluster
lands in one fold. The number of clusters in two folds differs by at most one. The draw reads the
cluster labels and the seed, and it reads nothing else. This is the split
`GroupKFold(shuffle=True)` makes in scikit-learn 1.6 and later. The package owns the generator, so
the assignment does not change with the installed scikit-learn.

A second audit read the cluster-level sources against that composition. The table gives each
source, the passage read, and what it settles. Each row names the version whose section numbers
the audit used.

| source | locator | verdict |
| --- | --- | --- |
| Wang, Park, Small and Li (2024) | Section 4.2 and Theorem 4(b), read in the NIHMS author manuscript of the published article | a random, roughly equal partition of the clusters, with a cross-fitted result under it. The estimator is AIPW-type with a cluster-level treatment, and not a TMLE with a row-level treatment. Remark 5 defers treatment-balanced folds to Rafi (2023) |
| Chiang, Kato, Ma and Sasaki (2022) | Sections 3.1.2 and 3.2, Algorithm 1, Assumptions 1 and 3(i), and Theorem 1, read in the Taylor and Francis online-first PDF | a random, equal, data-independent partition of the cluster indices, for two-way clustering and linear Neyman-orthogonal DML scores. No stratification, no TMLE, and no one-way theorem. The online-first pages do not match the issue pages, so this project cites the sections and not the pages |
| Park and Kang, arXiv:2110.07740 | Section 3.3 and Supplement A.1, Theorem A.1 with condition (M1)', read in v3 | an AIPW or DML estimator under a random two-fold cluster split, with independent clusters of bounded size. It weights cluster averages, which equals row weighting only at equal cluster sizes. Not a TMLE, and unrefereed |
| Karim (2026), arXiv:2606.30918 | Section 3.3, condition (C2), and Theorems 1 and 2, read in the v2 main text | the closest estimator: a row-level TMLE with a pooled fluctuation. Its design has sampling strata rather than treatment strata, and (C2) excludes treatment strata. Unrefereed, and this project did not read the web appendix that holds the proofs |
| Benitez et al. (2023) | Section 3.2.1, read in the NIHMS author manuscript | supports the cluster-sum aggregation for a row-weighted estimand, and states that sample splitting "must respect the cluster as the independent unit". It gives no fold law and no theorem. Its Section 3.1.2 aggregates to the cluster level first, for a cluster-level estimand |
| Balzer, Zheng, van der Laan and Petersen (2019) | Section 3.1, Equation (9), and Section 4.2, Equations (20) and (21), read in the NIHMS author manuscript | a cluster-level exposure and a cluster-level estimand. No cross-fitting, and no split law |
| Balzer, van der Laan and Petersen (2016) | Sections 3.1, 4.1, 5.1 and 6, read in the NIHMS author manuscript | selection by cross-validation over independent units, where a row is a cluster, in a randomized trial with a fixed GLM library. No post-selection theorem, and no row-level C-TMLE |
| Balzer et al. (2023) | Sections 3.2 and 3.3 | a two-stage cluster-level estimator. No cross-fitting |
| Nugent et al. (2024) | Sections 2.1.3, 2.2 and 3 | no cross-fitting. Section 2.2 gives a $t$ reference below 40 clusters |
| Schnitzer, van der Laan, Moodie and Platt (2014) | Section 3.4.1, read in the arXiv reprint | a clustered longitudinal TMLE with a sandwich variance and no splitting. No theorem, and no cross-fitting |

No source covers treatment-stratified grouped folds for an observational estimator, and the
package refuses them. Cross-fitted longitudinal TMLE with whole-cluster folds qualifies as a
natural extension of Díaz, Williams, Hoffman and Schenck (2023), Theorem 3, with the cluster as
the iid unit. The package ships it, and
[longitudinal clusters](longitudinal-tmle.md#clusters) states the step.

**What supports the grouped split, and what does not.** One reviewed source covers the *partition*
and nothing more. Wang, Park, Small and Li (2024) partition the clusters at random into parts of
roughly equal size, and they prove a cross-fitted result under that partition. Their estimator is
AIPW-type with a cluster-level treatment. The source supports the split law. It does not prove this
package's estimator.

The rest is this package's own estimating-equation argument. It treats clusters as the independent
units, and it needs four conditions.

| condition | what it asks |
| --- | --- |
| independent clusters | one cluster's rows carry no information about another cluster's rows |
| a bounded random cluster size | the cluster size is a random attribute of the cluster with bounded support, as Assumption 1(b) of Wang, Park, Small and Li (2024) states. Sizes and weight masses may differ |
| no interference | one cluster's treatment does not change another cluster's outcome |
| remainder rates | the product rate on the two nuisances holds at the cluster level, as it does at the row level for iid data |

With clusters in place of rows, the argument is Zheng and van der Laan (2011), Theorem 2. The
point estimate is a row mean, a ratio of the mean cluster total to the mean cluster size. Its
curve, summed within each cluster, is the delta-method curve of that ratio
([unequal cluster sizes](inference.md#unequal-cluster-sizes)).

Wang et al. (2024), Section 4.2 and Theorem 4(b), prove a cross-fitted result under a random partition of the clusters, for an
AIPW-type estimator. The registered
[clustered point-treatment CV-TMLE study](method-evidence/clustered-point-treatment-cv-tmle.md)
covers equal sizes. No source read here proves this package's TMLE under clustering.

A fold-evaluated fit, `cv_evaluation=True`, needs 2 clusters in every validation fold. Its
variance takes the centered variance of the cluster totals inside each fold
([the algorithm as implemented](#the-algorithm-as-implemented)), and its intervals take $t_{J-V}$
at every cluster count. Without a learned rule it also needs clusters of equal denominator mass
([clusters of unequal mass](#clusters-of-unequal-mass)).

The training complement of a validation fold is every cluster outside it, so it holds the clusters
that fit that fold's models. The
[few-cluster fold variance study](method-evidence/few-cluster-fold-variance.md) measures the
fold-evaluated interval at 2 to 24 training clusters, with the propensity estimated or declared
known. A cell passes when the exact 99% interval of its shown coverage lies inside [0.92, 0.98],
the exact 99% lower end of its coverage over every draw is at least 0.90, and the 99% lower end of
its variance ratio is at least 0.8649. Every cell passes from 4 training clusters. That holds
under the study's conditions: equal cluster sizes, equal folds of 2 to 6 clusters at $V = 2$ and
5, unpenalized logistic learners, and its two binary-outcome laws.

At 2 training clusters three of the four cells fail. 5.5% of the `equal10` draws withhold their
interval, which leaves all-draw coverage below 0.90. On the covariate law a propensity fitted on 2
clusters adds variance that the standard error does not read, and the interval covers 0.921. The ratio
of the mean squared SE to the variance of the estimates reads 0.90 to 1.39 at 2 training clusters,
0.98 to 1.07 at 4, and 0.98 to 1.02 at 24.

`MINIMUM_FOLD_TRAINING_CLUSTERS` keys the floor by mechanism (4 estimated, 4 known), and a fit
whose smallest training complement holds fewer positive-mass clusters takes
`"few_cluster_plugin"`. The whole-fit floor still applies. For the ATE it is 8 effective
clusters, the larger of the counts from which
[`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md) (7) and
[`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md) (8) pass a
fold-evaluated fit, and a fit below it keeps `"few_cluster_plugin"` even when every complement holds 4 or more. The arm
means share that floor of 8
([`few-cluster-arm-means`](method-evidence/few-cluster-arm-means.md)).

The ATT and the ATC share that floor of 8 too
([`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md)).

Below 40 clusters with positive weight mass, intervals use a Student $t$ reference. The table gives
what each source recommends. $J$ is the cluster count, which Nugent et al. write as $N$.

| source | locator | recommendation |
| --- | --- | --- |
| Nugent et al. (2024) | Section 2.2, last paragraph, citing Hayes and Moulton (2009) | a $t$ reference with $J - 2$ degrees of freedom below 40 clusters |
| Benitez et al. (2023) | Section 3.1.2, paragraph on inference, and Section 3.2.1, last paragraph | a $t$ reference with $J - 2$ degrees of freedom at every cluster count, as a finite-sample approximation |
| Wang et al. (2024) | Remark 3, Section 4.2, after Theorem 4 | parsimonious parametric nuisance models at about 20 clusters, and machine learning at about 100 |

The package follows Nugent et al., on the effective number of clusters $K$
([unequal cluster sizes](inference.md#the-effective-number-of-clusters)). Below 40 effective
clusters, in the fit or in the stratum an estimate reads, each estimate uses $t$ with
$\max(K_{df}-2,1)$ degrees of freedom ($J-2$ at equal masses), and a fold-evaluated estimate uses
$J-V$ at every count, or the stacked df when it is smaller. An estimate of inverse-propensity arms
takes the smaller of that and the [degrees of freedom of its arms](inference.md#clustered-arm-estimates),
at every count. Below the fit's interval floor the fit takes the
`"few_cluster_plugin"` status. For the ATE the floor is 9 in sample, 9 stacked and 8
fold-evaluated, the counts from which
[`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md),
[`few-cluster-floor-stacked`](method-evidence/few-cluster-floor-stacked.md) and
[`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md) pass each fit.

The stacked floor holds for an estimated mechanism at `g_bounds="auto"` or at fixed bounds at least
as wide as `(0.01, 0.99)`; a narrower fixed bound keeps 10 ([few clusters](inference.md#few-clusters)).

Every other estimate takes the floor of its kind that
[`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md) measures: the arm
means 15 in sample and stacked and 8 fold-evaluated, the ATT 15 in sample and stacked, and up to
40 for the learned-rule and incremental-propensity means. Below its floor an estimate takes
`"few_cluster_estimand_plugin"`, and an estimate of a kind for which no study sets a floor takes
`"unmeasured_estimand_plugin"` below 40. The floor studies use parametric nuisance learners;
[`few-cluster-adaptive-learners`](method-evidence/few-cluster-adaptive-learners.md) measures
stacked `TMLE` with the default learner library at 10, 20 and 40 clusters. A fold-evaluated fit
with a data-adaptive learner below 40 clusters is not measured and reads experimental.
[Clusters](inference.md#clusters) gives the rules,
[F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) records the measured limits
and keeps fits below 4, and
[X54](../roadmap.md#x54-small-sample-evidence-for-clustered-intervals-and-boundary-nodes) holds the
studies.

### Clusters of unequal mass

`cv_evaluation=True` (`CrossFitting(fold_evaluation=True)` on a method) refuses a clustered fit
without a learned rule, before any learner, when the clusters differ in the denominator mass of a
requested estimand. Write $A_{vj}$ for the weighted sum of cluster $j$'s targeted contribution in
fold $v$ and $M_{vj}$ for its denominator mass, so that the fold plug-in is
$\hat\psi_v = A_v/M_v$ with $A_v=\sum_j A_{vj}$ and $M_v=\sum_j M_{vj}$.

| requested estimand | denominator mass $M_j$ of cluster $j$ |
| --- | --- |
| the arm means, `ate`, `ey_obs`, `par`, `paf`, and the regime, `ipsi`, policy and `rr_tilt` levels and contrasts | the total weight $\sum_i w_{ij}$, the row count when unweighted |
| `att` | $\sum_i w_{ij} h_{ij}(a)$ for each non-reference arm $a$, checked separately |
| `atc` | $\sum_i w_{ij} h_{ij}(a)$ for the reference arm $a$ |

With `conditional_form="arm_mean"` (the default), $h_{ij}(a)=1\{A_{ij}=a\}$ even when
the treatment probabilities are known. With `conditional_form="known_score"`,
$h_{ij}(a)=g_0(a\mid W_{ij})$, the declared probability of arm $a$ for that row.
For example, in a cluster-randomized trial with $m$ rows per cluster and equal assignment
probabilities of $1/2$, the observed treated masses are 0 and $m$ without weights.
The default `att` fails the check. The declared treatment probabilities sum to $m/2$
in every cluster, so the known-score `att` passes this check.

The check includes every cluster with positive total weight, even one with zero mass
for the requested arm. It refuses when the range of $M_j$ exceeds `WEIGHT_MASS_RTOL`
($10^{-9}$) times the largest mass (`unequal_positive_cluster_mass` in
`cleverly.inference.cluster`). Equal sums can pass with different row counts.
The message names the first failing target in report order, the quantity that differs,
its range on the supplied weight scale and the number of clusters.

The `api_redirection` refusal recommends `cv_evaluation=False`
(`CrossFitting(fold_evaluation=False)` on a method). This stacked report pools the folds
for the same target and accounts for clustering in its interval. With the default arm
form and equal total masses, the message also suggests leaving out the offending targets.
Dropping both `att` and `atc` would leave `"known_score"` without a target, so that form
offers only the stacked report.

`estimands="all"` drops each failing conditional target and checks the remaining request.
If those checks pass but neither conditional target remains under `"known_score"`, the fit
raises the first conditional mass refusal. A sweep that changes weights or estimands
faces the same check. `tests/unit/test_fold_evaluated_cluster_refusal.py` checks both
forms and the alternatives.

Unequal cluster masses allow the fold denominator to vary. A balanced partition can
still hold the fold totals fixed. To isolate the ratio bias, suppose the cluster
contributions $(U,M)$ are iid, bounded and have mass bounded away from zero. Write
$\psi_0=E[U]/E[M]$. For a random fold of $m$ clusters with positive total mass,
a second-order expansion of the ratio of sums about the population means gives

$$
E\Bigl[\frac{A_v}{M_v}\Bigr] - \psi_0 \approx
\frac{\psi_0\,\mathrm{Var}(M) - \mathrm{Cov}(U, M)}{m\,E[M]^2}.
$$

For similarly sized random folds with $m\approx J/V$, a nonzero leading term in the
equal average is about $V$ times its counterpart in the pooled ratio. Pooling avoids
this amplification and can leave bias of order $1/J$. A $t$ reference does not change
the point estimate. If $U=\theta M$ for a constant effect $\theta$, every ratio with
positive denominator equals $\theta$, even if both potential outcome levels vary with
mass. The guard checks mass alone and therefore refuses this case too.

On the informative size law of the few-cluster study, before the refusal, the
fold-evaluated point read biases of 0.61, 0.43 and 0.32 empirical SDs at 10, 20 and 30 clusters in
5 folds, against 0.14, 0.10 and 0.06 for the stacked point, and 0.13 against 0.02 at 200 clusters
in the unequal-size study. `tests/unit/test_fold_evaluated_ratio_bias.py` rebuilds the
few-cluster biases from the law with no fit, finds none at equal sizes, and shows the same factor
for the ATT through an unequal treated count.

Any fold aggregation $\sum_v c_v\hat\psi_v$ with $c_v = M_v/M$, $M=\sum_v M_v$, equals
$\sum_v A_v/M$, the plug-in over all validation rows. Under the stacked fluctuation, which uses the
unnormalised weights, that is exactly the stacked point. The refusal redirects to this
estimate of the same parameter, with one pooled fluctuation and the cluster-sum variance.

The same weights at the fold-normalised fluctuation give the `pooled` plug-in that
`result.cv_targeting` reports, which
leaves $\sum_v (W_v/W - 1/V)\,P_{n,v}D_v$ of its score unsolved. That term is $o_P(J^{-1/2})$,
but the point is neither the original construction nor a TMLE of its own aggregate. The identity
is algebra on the same predictions, so it names the redirect and is not evidence of the bias;
`tests/unit/test_fold_evaluated_cluster_refusal.py` checks it on a frame where the fold plug-ins
differ.

A weighted unclustered fit or an unclustered `att` or `atc` can also have a random fold
denominator. Under the same expansion for iid rows with about $n/V$ rows per fold,
the leading bias is of order $V/n$ when nonzero. The package keeps the equal average
for independent rows and applies the mass check only to clusters.

A learned-rule fit also learns the rule without each pair of folds, $V(V-1)/2$ more fits, because its
folds are correlated through the rules they learn from each other's rows. Its variance adds that
covariance ([learned rules](point-treatment-tmle.md#learned-rules)). Two folds leave no rows outside a pair, so a
2-fold fit reports the curve's variance. `LearnedRule(fold_covariance=False)`
does the same at any number of folds. Every learned-rule value reads experimental ([the label](point-treatment-tmle.md#the-label-of-a-learned-rules-value)), and in
these two cases the reason names the missing covariance.

A [learned regimen](longitudinal-tmle.md#learned-regimens) weights by fold size.
Each pair refits the rules, the outcome recursion under those rules and the treatment and
retention models on the same complement. `LearnedRegimen(fold_covariance=False)` skips them.

A learned-rule fit keeps the equal average even when ratio bias is possible.
Its target, $V^{-1}\sum_v \Psi_{d_{nv}}(P_0)$, weights the
values of $V$ different fold rules equally, and the pooled ratio would weight them by fold mass,
which can change the target. The known-regime value
(`ey_known_regime`) is reported on the same folds, so that its contrast with the learned rule
(`ate_learned_rule`) differences two estimates of one fold set. All three keep the
`unequal_clusters` qualifier and the experimental label at unequal sizes. A regime fit without
`learned_rule=` and with `cv_evaluation=False` estimates the known-regime value with a pooled
ratio.

The `fold_evaluated` diagnostic of
`result.cv_targeting` on a fold-targeted fit with `cv_evaluation=False` also keeps the equal
average and takes $t_{J-V}$; that fit's headline is the pooled value.

`result.cv_targeting` holds two estimators, and the evidence label belongs to the one that the
result reports, which its `headline` field names. The estimates of the other report read
`experimental` on every fit. The estimates of the named report have the points of the result. They
lack the
[arm leverage correction](inference.md#arm-leverage-correction), so their intervals can be narrower than
the interval of the result. None of them reads `supported` where the result's estimate is
experimental. `cv_targeting.to_frame()` shows both labels, and
`tests/unit/test_fold_targeted_support.py` checks them.

### The Super Learner inner split

The Super Learner keeps its inner split, and that split stratifies on the learner's classification
target. The inner folds see only the rows of one outer training complement. With an outer split
that reads no outcome, the inner assignment reads no outer-held-out outcome. The C-TMLE selection
folds cross the outer split, which [F18](../roadmap.md#f18-selector-path-c-tmle-inference) records.
Polley (2010) proves the Super Learner oracle result for folds drawn independently of the learning
sample, and not for these strata. The package therefore keeps the inner split as part of the
training algorithm, and it makes no oracle claim for it.

### Witnesses

`tests/unit/test_fold_policy_rules.py` holds the rules' witnesses. Each one has a mutation control
that patches a plausible wrong implementation into production and requires the witness to fail.

| claim | test class |
| --- | --- |
| generated outer folds do not move when the arms and the outcomes move | `TestTheOuterSplitReadsNeitherArmNorOutcome` |
| a refused policy reaches no learner, at construction and on a modified estimator | `TestAPolicyThisVersionRefusesNeverReachesALearner` |
| a split that strands an arm reaches no learner, and the refusal names no redraw | `TestAStrandedArmIsRefusedBeforeAnyLearner` |
| an arm held by one cluster is refused, and counting rows instead misses it | `TestAnArmInsideOneClusterIsRefused` |
| a declared `q_bounds` keeps a held-out outcome out of its own fold's predictions | `TestADeclaredSupportKeepsTheScaleOutOfTheFolds` |
| flipping a held-out outcome moves no inner Super Learner split | `TestTheInnerSplitDoesNotReadHeldOutRows` |
| the C-TMLE selection split reads no arm, and records its scheme without cross-fitting | `TestTheSelectionSplitReadsNoArm` |
| the collaborative strata and cluster refusals fire, and the method catalog reports them | `TestTheCollaborativeRefusals` |
| the longitudinal split does not move when the first-node arms move | `TestTheLongitudinalSplitReadsNoTreatment` |
| the longitudinal support and cluster refusals fire, and the same data fit in sample | `TestTheLongitudinalRefusals` |
| a bootstrap replicate the preflight refuses is dropped, and fits no learner | `TestTheBootstrapDropsWhatThePreflightRefuses` |

Three further witnesses live with the surfaces they check.

| claim | test |
| --- | --- |
| `random_partition` reproduces `KFold(shuffle=True)` and `GroupKFold(shuffle=True)`, and the grouped draw reads only the labels and the seed | `tests/unit/test_learners.py::TestTheOuterFoldGenerator` |
| only a recorded draw is accepted as a supplied plan, and a forged label is refused before any learner | `tests/unit/test_split_plan.py::TestOnlyARecordedDrawIsAccepted` |
| every registered study seed stays inside the generator's range | `tests/unit/test_fold_policy_rules.py::test_every_registered_fold_seed_stays_inside_the_generators_range` |

Eleven point-treatment and five longitudinal registered studies were regenerated under these rules.
The [validation grid](method-evidence/validation-grid.md) carries their verdicts.

## The fold count in the support label

A registered study measures its cells at one fold count. A cross-fitted fit reads that study's
support row only where the measurement transfers to its own fold count. The support key therefore
holds the realized fold count (`split_options` in `src/cleverly/_support.py`), and each
cross-fitted row holds the count its study ran (`src/cleverly/_support_folds.py`).

| fit | option in the key | a row covers |
| --- | --- | --- |
| one split, pooled targeting: stacked CV-TMLE, a longitudinal fit, a blip projection, a single-split structural nested mean fit | `single_split_folds` | its count and every larger one |
| one split whose folds also target or evaluate the estimate: `cv_evaluation=True` or `targeting_scheme="fold"` | `evaluation_folds` | its count alone |
| `repeats=` above 1, median over the splits | `outer_folds` and `repeats` | the same `outer_folds`, and at least its `repeats` when that number is odd |
| `repeats=` above 1, mean over the splits (a learned-rule value) | `outer_folds` and `mean_repeats` | none: every learned-rule value reads `experimental` |
| in sample, `cross_fit=False` or one fold | none | not compared |

With pooled targeting each nuisance trains on $n(V-1)/V$ units, so more folds train on more units.
A measurement at $V$ folds is taken to carry to more under three conditions, which the label does not
check:

- the product of the nuisance errors meets the rate condition;
- no learner's error rises with the size of its training set;
- when $V$ grows faster than $\sqrt n$, up to leaving one unit out, the learners are stable: replacing
  one training unit changes an out-of-fold prediction by less than order $n^{-1/2}$ in mean square root.

Velez (2026, [arXiv:2411.01864v2](https://arxiv.org/abs/2411.01864v2)) proves this for the
debiased-learning estimator that solves one pooled moment equation:

- Theorem 3 and Corollary 1 give a normal limit and valid intervals at any count from 2 to $n$ under
  stability, and Theorem 1 needs no stability up to order $\sqrt n$ folds;
- Theorem 5 gives a second-order bias that falls as the count grows, for a scalar estimand and first
  steps with a linear expansion.

The paper does not know whether deep networks are stable, and it notes that the ordering can fail in
small samples. It treats no TMLE: the library takes pooled targeting to behave the same way.

So the rule is an asymptotic argument and not a finite-sample guarantee. No support row was measured
above ten folds. In the study below, four estimators passed every gate at five folds against ten.
On one coefficient of `BlipProjection`, two folds covered slightly more often than five (0.925
against 0.920), while five and ten agreed. Its rows were measured at five and ten folds.

Fewer folds can fail: one two-fold split lost coverage for three longitudinal estimators
([one split of two folds](#one-split-of-two-folds)), and for `StructuralNestedMean` on thin cells
([its support label](structural-dynamic-effects.md#support-label)). Fold evaluation and fold
targeting also run a step on $n/V$ units, and that number falls as $V$ grows, so neither direction
is licensed. An even number of splits has no central split, and the median then averages two
influence curves.

The realized count can be below `n_folds`. The number of units, the number of clusters and the PSUs
of the smallest design stratum each cap it. The key reads the capped count, a frozen refit reads the
count of its frozen folds, and `TMLE._realized_n_folds` gives it before the draw.

The default point-treatment fit covers five folds or more, from the
[five-fold study](method-evidence/five-fold-cvtmle.md). Many other shipped studies ran 10 folds, the
default, so a five-fold fit of their configuration reads `experimental`. The reason names both counts: "The fit's split has 5 folds; the nearest row's
study measured no fewer than 10." The label says that no registered cell measured the fit's fold
count. It does not say that the interval under-covers.

Five labels come from their own functions and not from a support row, and each has its own floor. A
cross-fitted fit below the floor reads `experimental`, and the reason names both counts. The same
argument covers more folds, because each of these fits pools its rows.

| label | fewest folds | constant |
| --- | --- | --- |
| [a mediation fit](mediation.md) | 10 | `MEDIATION_MEASURED_FOLDS` |
| [a dose-response fit](dose-response.md) | 5 | `DOSE_RESPONSE_MEASURED_FOLDS` |
| [an assessment of an external score](conditional-effects.md) | 10 | `SCORE_MEASURED_FOLDS` |
| [a targeting curve](conditional-effects.md) | 10 | `TARGETING_MEASURED_FOLDS` |
| [an EP curve](conditional-effects.md) | 5 | `EP_MEASURED_FOLDS` |

The [continuous-time survival labels](continuous-time-survival.md) cover the default `n_folds=10`
alone, and [`rank_exposures`](validation-methods.md) covers exactly 5 folds.

A row whose cells ran at more than one count takes, for each claim the label makes, the smallest
count of a passing cell that carries the claim, and then the largest of these over the claims.

The number of splits a frozen refit combines is the number of distinct partitions among its frozen
folds, so copies of one split read as one split. Copies beside other splits, and frozen splits of
different fold counts, match no row.

`tests/unit/test_support_fold_axis.py` checks the comparisons, their mutations and the realized
counts, and `tests/unit/test_support_rows.py` checks that a fit of each row's own study realizes the
row's count.

## Reusable outer split plans

Every point-treatment result exposes its realized outer assignments as `result.split_plan`. Pass
them to `CrossFitting(split_plan=...)` to reuse them instead of generating new ones. A fit accepts
a plan only when the plan records the draw that made it.

A `SplitPlan` stores one tuple of row-level fold labels per repeat. Its `n`, `n_folds`, and
`n_repeats` properties describe those assignments. Its `provenance` holds one `FoldOrigin` per
repeat, which records the generator, the scheme, the requested fold count, and the seed of that
repeat's draw.

**A fit accepts only labels the recorded generator draws.** `SplitPlan.verify` draws each repeat
again from its record and compares the labels one by one. It runs before the first learner. Labels
that no recorded draw produces could have been chosen by reading the outcome, the treatment, or a
covariate, and a fit refuses them. The refusal names the repeat.

The check has one limit, and the limit is the caller's declaration. The record holds the fold count
and the seed that the caller gave, so `verify` accepts any labels that pair draws. It rules out a
hand-built assignment, a stratified one, and one edited after the draw. It does not rule out a seed
the caller chose after reading the data, because the package has nothing local to audit a
declaration against. Pass `result.split_plan` from an earlier fit, which is the source this
contract is written for.

| the plan | what it records | a fit |
| --- | --- | --- |
| `SplitPlan.from_folds(...)` over `random_partition` draws | one `FoldOrigin` per draw | accepts it |
| `result.split_plan` of a fit whose folds `random_partition` drew | one `FoldOrigin` per repeat | accepts it |
| `result.split_plan` of an in-sample fit | nothing | refuses it |
| `SplitPlan(labels)` built from labels alone | nothing | refuses it |

The record also fixes the scheme. A draw is `"grouped"` when the data declare clusters, and
`"vfold"` when they do not. A fit refuses the other scheme, because a row-level draw cuts across
clusters and a grouped draw needs the cluster labels it split. The draw reads the row count, the
cluster labels, and the seed, and it reads no other column.

**A fold label is a row position.** It is not a pandas index label, and it is not Polars row
metadata. A plan is therefore meaningful only for the rows it was realized on. Reordering can change
which unit occupies a position even when the row count agrees.

A plan read off a result carries the data fingerprint of the fit that produced it, under
`source_fingerprint`. Validation compares that value with the fingerprint of the data in hand. It
refuses a plan whose fingerprint differs. A plan you build by hand carries `None` and binds to no
data. Call `plan.unbound()` only after verifying that the same units occupy the same positions. The method drops the
binding and keeps the generator record, so `verify` still draws the labels again.

A clustered design applies one further rule. Every row from one cluster must receive the same fold
label within each repeat.

**A cap makes the declared fold count and the realized fold count differ.** The resolver caps the
count at the rarest stratum, and again at the cluster count. The declaration is therefore an upper
bound on the plan, and it is the only rule that reads a fold count.

| when | what it checks | what it refuses |
| --- | --- | --- |
| you construct `CrossFitting` | that the plan records a generator, and the plan's fold count against the declared `n_folds` | a plan with no record, and a plan holding more folds than the declaration. No cap produces that direction |
| before nuisance fitting, first | each repeat against the split its record draws again | a plan whose labels, scheme, or row count the record does not produce |
| before nuisance fitting, then | the plan's labels against the data in hand | a plan whose folds cannot serve these rows |

So `n_folds=10` on data carrying four clusters realizes a four-fold plan, and `n_folds=10` accepts
that plan back. The fit still records the declared 10, under `config.crossfit.n_folds`. The fit
resolves no fold count for a supplied plan, because it generates no split. A rare stratum must
reach every training complement, and it need not appear once in every fold. The `repeats` count
must equal the plan's repeat count exactly.

The plan controls only the outer nuisance split. Inner Super Learner folds still follow
`learner_folds`. Collaborative TMLE selection folds still follow their repeat-specific seeds.

Verification and validation both happen before nuisance fitting. Verification checks the record.
Validation checks row count, repeat count, label contiguity, required training arms, requested
stratification, and whole-cluster assignment. The implementation
rejects a supplied plan rather than repairing an invalid one. The `SplitPlan.validate` method names
the balancing vector `stratify=`, as `make_folds` does, because `strata` is the survey design role.

A fit records `scheme="supplied"` for the fact that nothing was generated. It records
`config.crossfit.stratify_by` empty, because this version holds the folds to no balancing vector.

[Scope and refusals](scope-and-refusals.md) indexes what a supplied plan refuses. The refutation
battery is the entry worth reading here. A refutation refits, and a supplied plan labels rows by
position. `subset` refits on the original labels of the rows it keeps.
`bootstrap_measurement_error` would place resampled units at positions the plan labelled for other
units. `bootstrap_stability` keeps each unit's fold for its copies, but carrying the plan into
that refit is not implemented, so it refuses too.

| refutation | what its refit does to the rows | under a supplied plan |
| --- | --- | --- |
| `subset` | drops rows, and refits on the original fold labels of the rows it keeps | runs |
| `bootstrap_measurement_error`, `bootstrap_stability` | draw rows with replacement | refused |
| `placebo` | replaces the treatment column | runs |
| `random_common_cause` | adds a covariate column | runs |

`refute()` raises `CapabilityError` for the two refused operations before it refits anything.
The refusal reads the requested operation rather than the row count, because a bootstrap draw
holds the declared number of rows. The default tests (`placebo`, `random_common_cause` and
`subset`) all run, so the `refute` capability row reads `available` for an estimand that admits
`placebo` (`_PLAN_REFUSING_TESTS` in `src/cleverly/validation/refute.py`).

A result from `cross_fit=False` still records a one-fold plan. Passing that plan back through
`split_plan=` is refused. `random_partition` draws two folds at least, so a one-fold plan records
no draw.

Point-treatment bootstrap samples do not preserve the original positional unit sequence. Targeted
bootstrap inference therefore refuses a supplied plan. Longitudinal estimation also refuses it
because its sequential fold contract is separate.

Result serialization preserves the plan. The `SplitPlan.fingerprint` property and the result
provenance read one shared fold digest, so a reused plan and its fit compare directly.
Generated-versus-reused acceptance tests require exact fold, nuisance-prediction, point-estimate,
and influence-curve identity.

Those checks establish deterministic reuse. They do not supply a new estimator or a statistical
guarantee. The registered studies below remain the applicable estimator evidence. Reusing a plan
adds no validation-grid row because it changes neither the estimator nor its statistical
assumptions.

## Validation issues special to this method

**Leakage is checked without a tolerance.** `tests/unit/test_crossfit_leakage.py` rigs a law in
which one covariate is constant inside a cluster and the outcome *is* that covariate with no noise.
A nearest-neighbour learner then reproduces a held-out row bit for bit if and only if a same-cluster
row was in its training set. The assertions are array equality and array inequality. There is no
tolerance and no seed sensitivity, so leakage is not a matter of degree.

**Fold integrity is refused rather than repaired.** An externally supplied fold assignment that
splits a declared cluster is rejected. Buying more folds that way shrinks the standard error in
exactly the direction the cluster role was declared to prevent.

**Serial and parallel runs must agree exactly.**
`tests/unit/test_parallel_invariance.py` pins that, because a fold-parallel implementation that
reseeds per worker would give a different answer at a different `n_jobs`.

**Eight registered studies, and no study's result stands in for another's.** Ordinary TMLE, stacked
CV-TMLE, clustered CV-TMLE, pooled-targeted fold-evaluated CV-TMLE, fold-targeted CV-TMLE,
repeated stacked CV-TMLE, stacked missing-outcome natural-course CV-TMLE, and stacked arm-indexed
missing-outcome CV-TMLE can share a limit while differing in finite samples. Each has its own row.

| where to read the evidence | what is there |
| --- | --- |
| [stacked point-treatment CV-TMLE](method-evidence/stacked-point-treatment-cv-tmle.md) | comparator-backed, paired against R `tmle3` CV-TMLE on **identical realized folds**, plus flexible-learner cross-fit versus in-sample controls |
| [stacked point-treatment CV-TMLE at five folds](method-evidence/five-fold-cvtmle.md) | no comparator. Repeats the row above at one five-fold split against known truth, with the default simultaneous band; every gate passes |
| [clustered point-treatment CV-TMLE](method-evidence/clustered-point-treatment-cv-tmle.md) | comparator-backed, paired against pinned R `lmtp` and `ife` on identical grouped folds, with cluster-calibration evidence and an IID variance control |
| [fold-evaluated point-treatment CV-TMLE](method-evidence/fold-evaluated-point-treatment-cv-tmle.md) | no comparator pairs a pooled update with fold evaluation, so the study records a zero-row equivalence artifact and rests on accuracy against known truth and on the theory properties |
| [fold-targeted point-treatment CV-TMLE](method-evidence/fold-targeted-point-treatment-cv-tmle.md) | comparator-backed, paired against Python `zEpid` on identical equal two-fold assignments, where `cleverly`'s equal $1/V$ aggregation equals zEpid's size weighting; all property cells pass, and the report discloses zEpid's `ddof=1` fold variance. It scored the ATE alone, at two folds, so the arm means of such a fit read `experimental` |
| [repeated point-treatment CV-TMLE](method-evidence/repeated-cross-fitting.md) | exact-truth and repeated-sampling evidence for the median report |
| [stacked missing-outcome natural-course CV-TMLE](method-evidence/stacked-missing-outcome-natural-course-cvtmle.md) | comparator-backed, paired against the R `tmle` 2.1.1 population-mean path with the same stitched out-of-fold nuisance predictions, plus flexible-learner cross-fit versus in-sample controls |
| [stacked arm-indexed missing-outcome CV-TMLE](method-evidence/stacked-arm-indexed-missing-outcome-cvtmle.md) | two-arm and three-arm means and contrasts, binary and bounded continuous, comparator-backed and paired against R `tmle` 2.1.1 with the same stitched out-of-fold nuisance predictions, plus calibration, band, union-model, and overfitting cells |
| [the implementation validation grid](method-evidence/validation-grid.md) | all rows, with their declared limits |

The fold-evaluated row is worth reading for what it is *not*. It is not parity evidence for stacked
R CV-TMLE. No maintained package pairs a pooled update with fold evaluation. Python `zEpid`
targets and evaluates inside each fold. The separate fold-targeted row compares that estimator at
two folds, where zEpid nuisance training is the complete validation-fold complement. zEpid's mean
over stacked targeted rows size-weights folds; it equals `cleverly`'s $1/V$ fold average here only
because those folds are equal.

## One split of two folds

A two-fold split trains each nuisance on half the rows. An influence-curve standard error reads one
realized split, so it cannot see how far the estimate would move with another one (Chernozhukov et
al. 2018, Remark 3.1). The two-fold study (`tests/studies/two_fold.py`) measured what that costs at
$n = 500$. It fits `TMLE`, `LTMLE`, `SequentialDR`, `LongitudinalIPSI` and `BlipProjection` at two,
five and ten folds on the same draws.

**Result.** On one split of two folds, each of the first four loses coverage against ten folds in one of
its two cells, and `BlipProjection` is undetermined. On one split of five folds, all five pass every gate
against ten folds.

| estimator | one split of two folds | one split of five folds |
| --- | --- | --- |
| `TMLE` | loses coverage in the adaptive cell | passes |
| `LTMLE` | loses coverage in the parametric cell | passes |
| `SequentialDR` | loses coverage in the parametric cell | passes |
| `LongitudinalIPSI` | loses coverage in the parametric cell | passes |
| `BlipProjection` | undetermined in the parametric cell, passes in the adaptive cell | passes |

**What is refused.** One split that realizes two to four folds raises `MethodConfigurationError` in the first four
estimators, in a fit and in a refit on frozen splits. The message names `n_folds >= 5` or an in-sample fit.

`TMLE.retarget` takes the nuisances of one split from the estimator that fitted them.
It reports that split's estimate, [corrected interval](inference.md#arm-leverage-correction)
and support label. It refuses a split of two to four folds. A sweep such as
`truncation_curve()` combines all splits before applying the correction, so it can run
on a repeated fit even when a call on one split would fail.

Pass `conditions=result.config.support_conditions` to retain the fit's preflight findings.
The default assumes none. If targeting reaches the iteration limit before convergence,
the call reports `experimental` even when the fit's score check would pass. Check the
returned fluctuations for other solver failures, which leave the label unchanged.

This study did not measure three and four folds. They are refused because they lie between a count that failed and one that
passed. The refusal also covers the three-fold `TMLE` fit of the
[learned-density shift study](method-evidence/point-shift-learned-density.md), which passed at $n = 3{,}000$.

The check reads the realized count, so ten folds over three clusters are refused too. These fits still run:

- a fit that combines two or more distinct splits (`repeats=`);
- `TMLE` with `targeting_scheme="fold"` and `cv_evaluation=True` together, which
  [its own study](method-evidence/fold-targeted-point-treatment-cv-tmle.md) measured at two folds;
- a `TMLE` fit whose declared five or more folds the design strata of replicate weights cap at fewer, which the
  [replicate-weight study](method-evidence/replicate-weight-tmle.md) measured. The three longitudinal estimators are
  refused there, because no study measured them;
- the subclasses with another correction, such as `CTMLE`, `DRTMLE`, `SurvivalCTMLE`, `SurvivalDRTMLE` and
  the Riesz estimators. This study did not measure them. A fit below the count that their own studies measured reads
  `experimental`, and `SurvivalCTMLE` and `SurvivalDRTMLE` take the same split as `LTMLE`;
- the nuisance fits inside an EP curve, a dose-response curve and a blip projection;
- the refits inside a curve check on part of the clusters, which supply predictions and no interval.

Lost is relative to ten folds. In the parametric cell the two-fold intervals of `LTMLE` still covered
0.955 and 0.951, because its ten-fold intervals covered 0.967 and 0.965. The lowest two-fold coverage was 0.931, for
`LongitudinalIPSI`.

**`BlipProjection` is not refused, and its support does not reach two folds.** In `blip:cs` the largest
two-fold excess over its five coefficients is 0.041, with an upper bound of 0.051 against the margin of
0.04. The declared draws are used up, so the reading stays *undetermined*, which is no evidence of a loss and none of a
pass. Two-fold coverage there is 0.925 to 0.942, against 0.919 to 0.947 at ten folds. With the adaptive
learners of `blip:ad` two folds pass every gate. The fits that its
[support rows](blip-projections.md#status) cover keep the fold counts of their own studies.

**Design.** Each estimator has two deciding cells. A `cs` cell has correctly specified parametric
nuisances: main-terms logistic models for `TMLE`, and saturated models on a finite two-node law for
the others. An `ad` cell has a Super Learner of a main-terms GLM, two penalized expansions and a
boosted tree. Each draw is fitted once at ten folds, once at five, and five times at two. With
$z = (\hat\psi - \psi)/\widehat{\mathrm{SE}}$, three gates compare $K$ folds with ten:

- *excess*, $\operatorname{Var}(z_K)/\operatorname{Var}(z_{10}) - 1$, with margin 0.04. At 0.04 a Wald
  interval calibrated at ten folds covers about 0.945 if its error is centered and normal;
- *shift*, the mean of $\hat\psi_K - \hat\psi_{10}$ in standard deviations of the ten-fold error,
  with margin 0.1;
- *blow-up*, the share of $|z| > 5$ less that at ten folds, with margin 0.005.

A gate passes when its upper bound is inside the margin and is a defect when its lower bound is
outside. Beside a two-fold defect, a coverage clause asks whether coverage stays within 0.01 of the
ten-fold coverage and at or above 0.93. A cell has one or two looks at 4,000 to 48,000 draws, at one-sided
levels 0.002 and 0.008. Eighteen controls with a known answer all returned it.
The next two tables are the first round, which holds all five estimators. A second round read `TMLE` again
(below).

Where a cell has two
estimands, the tables give both. For `LTMLE` and `SequentialDR` they are the mean under always
treating and its difference from never treating. For `LongitudinalIPSI` they are the mean under the tilt and
its difference from the natural course. For `BlipProjection` the five values are the intercept and the
coefficient of `W` at the first visit, then the intercept and the coefficients of `L2` and `A1` at the second.

<!-- two-fold:gates:start -->
| cell | excess, two folds | shift, two folds | gate, two folds | coverage lost | excess, five folds | gate, five folds |
| --- | --- | --- | --- | --- | --- | --- |
| `tmle:cs` | 0.03 | 0.00 | pass | not due | 0.01 | pass |
| `tmle:ad` | 0.07 | -0.09 | **defect** | undetermined | 0.01 | pass |
| `ltmle:cs` | 0.22, 0.23 | -0.05, -0.04 | **defect** | **lost** | 0.02, 0.02 | pass |
| `ltmle:ad` | 0.05, 0.05 | -0.02, -0.03 | undetermined | not due | 0.01, 0.01 | pass |
| `sdr:cs` | 0.29, 0.30 | -0.02, -0.02 | **defect** | **lost** | 0.03, 0.02 | pass |
| `sdr:ad` | 0.08, 0.11 | -0.02, -0.06 | **defect** | undetermined | 0.00, 0.00 | pass |
| `ipsi:cs` | 0.09, 0.17 | 0.01, 0.02 | **defect** | **lost** | 0.01, 0.01 | pass |
| `ipsi:ad` | 0.02, 0.07 | 0.02, 0.06 | **defect** | undetermined | 0.00, 0.01 | pass |
| `blip:cs` | -0.03, 0.02, 0.01, 0.04, 0.04 | -0.04, -0.01, -0.07, 0.03, 0.04 | undetermined | not due | 0.00, 0.01, 0.01, 0.02, 0.02 | pass |
| `blip:ad` | 0.03, 0.00, 0.00, -0.01, 0.00 | -0.01, 0.00, 0.02, 0.00, 0.00 | pass | not due | 0.01, 0.00, -0.01, -0.01, -0.01 | pass |
<!-- two-fold:gates:stop -->

**Calibration of the shipped interval.** The SE ratio is the mean standard error over the standard deviation
of the error. It is a separate reading and decides no gate. *Calibrated* means that its 99% interval lies in
[0.93, 1.07] and that the coverage interval's lower end is at least 0.92. *Over-conservative* means that the
coverage condition holds and the ratio's interval passes 1.07. A *fold effect* is any other failure at
two or five folds, on an estimand that does not under-cover at ten.

<!-- two-fold:calibration:start -->
| cell | folds | SE ratio | coverage | reading |
| --- | ---: | --- | --- | --- |
| `tmle:cs` | 10 | 1.03 | 0.958 | calibrated |
| `tmle:cs` | 5 | 1.03 | 0.957 | calibrated |
| `tmle:cs` | 2 | 1.02 | 0.955 | calibrated |
| `tmle:ad` | 10 | 1.06 | 0.966 | calibrated |
| `tmle:ad` | 5 | 1.05 | 0.964 | calibrated |
| `tmle:ad` | 2 | 1.02 | 0.955 | calibrated |
| `ltmle:cs` | 10 | 1.07, 1.06 | 0.967, 0.965 | **over-conservative** |
| `ltmle:cs` | 5 | 1.05, 1.05 | 0.966, 0.964 | calibrated |
| `ltmle:cs` | 2 | 0.88, 0.90 | 0.955, 0.951 | **fold effect** |
| `ltmle:ad` | 10 | 1.02, 1.04 | 0.950, 0.956 | calibrated |
| `ltmle:ad` | 5 | 1.01, 1.03 | 0.952, 0.954 | calibrated |
| `ltmle:ad` | 2 | 0.99, 1.01 | 0.948, 0.950 | calibrated |
| `sdr:cs` | 10 | 1.07, 1.07 | 0.968, 0.965 | **over-conservative** |
| `sdr:cs` | 5 | 1.05, 1.05 | 0.967, 0.964 | calibrated |
| `sdr:cs` | 2 | 0.85, 0.88 | 0.954, 0.945 | **fold effect** |
| `sdr:ad` | 10 | 1.02, 1.04 | 0.952, 0.956 | **over-conservative** |
| `sdr:ad` | 5 | 1.02, 1.04 | 0.954, 0.955 | **over-conservative** |
| `sdr:ad` | 2 | 0.95, 0.97 | 0.948, 0.947 | calibrated |
| `ipsi:cs` | 10 | 1.02, 1.01 | 0.956, 0.947 | calibrated |
| `ipsi:cs` | 5 | 1.01, 0.98 | 0.956, 0.948 | **fold effect** |
| `ipsi:cs` | 2 | 0.93, 0.87 | 0.947, 0.931 | **fold effect** |
| `ipsi:ad` | 10 | 1.01, 1.01 | 0.949, 0.950 | calibrated |
| `ipsi:ad` | 5 | 1.01, 1.00 | 0.950, 0.947 | calibrated |
| `ipsi:ad` | 2 | 1.00, 0.97 | 0.948, 0.940 | calibrated |
| `blip:cs` | 10 | 1.00, 1.02, 0.98, 1.00, 1.00 | 0.919, 0.940, 0.932, 0.946, 0.947 | **under-covers** |
| `blip:cs` | 5 | 1.00, 1.01, 0.98, 0.99, 0.99 | 0.920, 0.939, 0.933, 0.942, 0.945 | **under-covers** |
| `blip:cs` | 2 | 1.01, 1.01, 0.97, 0.98, 0.98 | 0.925, 0.939, 0.932, 0.941, 0.942 | calibrated |
| `blip:ad` | 10 | 1.01, 1.01, 1.01, 1.01, 1.02 | 0.941, 0.946, 0.943, 0.950, 0.951 | calibrated |
| `blip:ad` | 5 | 1.00, 1.01, 1.02, 1.02, 1.03 | 0.940, 0.947, 0.942, 0.950, 0.952 | calibrated |
| `blip:ad` | 2 | 0.99, 1.02, 1.01, 1.02, 1.02 | 0.939, 0.946, 0.942, 0.952, 0.952 | calibrated |
<!-- two-fold:calibration:stop -->

- In `ltmle:cs` and `sdr:cs` the ten-fold interval is too wide, with an SE ratio up to 1.07. In a
  smaller probe at $n$ = 2,000 the ratio was 1.00 to 1.02, and no defect was found.
- In `sdr:ad` the second estimand reads over-conservative at ten and five folds. With the
  exact influence curve as a control variate the ratio is 1.036 (99% interval 1.023 to 1.049) at ten
  folds, inside the band. The declared reading stays.
- In `ipsi:cs` one draw of 12,000 widens the 99% interval of the second estimand's five-fold ratio to
  0.906 to 1.018, so the row reads *fold effect*. Without the three largest errors the ratio is 1.005.
  The coverage is 0.948, and every five-fold gate passes.
- In `blip:cs` the intercept of the first visit covers 0.919 at ten folds, 0.920 at five and 0.925 at two, so its
  interval is too short at $n = 500$ whatever the fold count. The study reads this as a defect of the sample size
  and not of the folds. 26 of the 24,000 draws of `blip:ad` cannot be split into two folds, and they count as failed.

**The `TMLE` rows above describe an earlier standard error.** They are the first round of the study, drawn
before `TMLE` read its influence curve at the
[calibrated variance propensity](inference.md#calibrated-variance-propensity). The standard errors of
`LTMLE`, `SequentialDR` and `LongitudinalIPSI` did not change. All 12,000 first-round draws of `tmle:cs` were fitted again with
the present standard error. Every estimate is the same, and the standard error is
smaller by 2.6% on average at two folds, 1.0% at five and 0.7% at ten. The two-fold excess is then 0.07, a
**defect** where the table above reads pass, and coverage is 0.949 against 0.956 at ten folds. Five folds
still pass, with an excess of 0.01 and coverage of 0.955.

**The `BlipProjection` rows describe an earlier standard error too.** They were drawn before the
[leverage correction](inference.md#leverage-of-a-projection-coefficient) of projection coefficients and its bound. The first 3,000
draws of `blip:cs` were fitted again. The median standard error is larger by 3.9% at two folds, 3.2% at five and
3.0% at ten. The excess changes by -0.027 to -0.014 at two folds and by -0.011 to 0.000 at five, so five folds still pass:
three coefficients can rise, by at most 0.008 on one-sided 95% bounds, and none of them then reaches the margin.
Two folds would do better and not worse, but this refit is no declared reading, so the outcome stays
*undetermined*. None of the 21,000 refitted splits has a standard error over ten times its median, and no stored
fit had one.

**Round 2: `TMLE` at its present standard error.** This is the reading that holds for the shipped
interval. It was declared after that refit was read, and it uses new draws, the same fits, gates and margins, and never
pools the two rounds. It holds 12,000 draws of `tmle:cs` and 40,000 of `tmle:ad`, and its seven controls
all returned their known answer.

<!-- two-fold-2:gates:start -->
| cell | excess, two folds | shift, two folds | gate, two folds | coverage lost | excess, five folds | gate, five folds |
| --- | --- | --- | --- | --- | --- | --- |
| `tmle:cs` | 0.07 | 0.00 | **defect** | within the margin | 0.01 | pass |
| `tmle:ad` | 0.13 | -0.09 | **defect** | **lost** | 0.01 | pass |
<!-- two-fold-2:gates:stop -->

<!-- two-fold-2:calibration:start -->
| cell | folds | SE ratio | coverage | reading |
| --- | ---: | --- | --- | --- |
| `tmle:cs` | 10 | 1.02 | 0.955 | calibrated |
| `tmle:cs` | 5 | 1.02 | 0.954 | calibrated |
| `tmle:cs` | 2 | 0.98 | 0.948 | calibrated |
| `tmle:ad` | 10 | 1.04 | 0.963 | calibrated |
| `tmle:ad` | 5 | 1.04 | 0.961 | calibrated |
| `tmle:ad` | 2 | 0.98 | 0.947 | calibrated |
<!-- two-fold-2:calibration:stop -->

- **Two folds lose coverage against ten.** The excess is a defect in both cells. In `tmle:ad` coverage is 0.017
  below that of ten folds, outside the margin of 0.01. The loss is relative: the two-fold interval there covers
  0.947, just under 0.95, and the ten-fold interval covers 0.963.
- **Five folds pass every gate in both cells.** In `tmle:ad` the excess is 0.014, with an upper bound of 0.021
  against the margin of 0.04.
- Every interval of both cells reads *calibrated*.

**The seed moves a two-fold estimate.** The variance between splits of one data set, over the mean squared standard error, is
0.5 to 0.9 in `ltmle:cs` and `sdr:cs`, 1.4 to 2.0 in `ipsi:cs`, 0.03 to 0.3 in the adaptive longitudinal cells and
0.07 to 0.15 for `TMLE` in the first round. The variance of the two-fold estimate, over that of the ten-fold one, is:

| cell | first estimand | second estimand |
| --- | ---: | ---: |
| `tmle:cs`, `tmle:ad` | 1.08, 1.14 | |
| `ltmle:cs` | 1.86 | 1.73 |
| `sdr:cs` | 2.36 | 2.10 |
| `ipsi:cs` | 3.09 | 4.73 |

**Repeating the split.** One fit on two folds with `repeats=11` was read against one ten-fold fit, in the first round.
It covers the four estimators that are refused at two folds.
No repeated fit of the four shows excess variance or lost coverage. The repeated fit meets every declared
condition in both cells for `LongitudinalIPSI` only:

| estimator | condition missed | SE ratio of the repeated fits |
| --- | --- | --- |
| `TMLE` | in `tmle:ad` the shift of -0.10 stayed undetermined | 1.08 to 1.18 |
| `LTMLE` | 3.1% of the `ltmle:cs` fits report no standard error, against a bound of 1% | 1.10 to 1.24 |
| `SequentialDR` | 5.8% of the `sdr:cs` fits report no standard error | 1.11 to 1.26 |
| `LongitudinalIPSI` | none | 1.02 to 1.09 |

Eleven splits give eleven chances of a split whose standard error cannot be reported. Three limits apply:

- Two to ten splits were never measured, although such fits run.
- Most repeated intervals are wider than they need to be.
- The excess, coverage and SE ratio of the repeated `TMLE` fits describe its earlier standard error. The shift does not
  depend on the standard error.

Five folds pass for all four, so the refusal names five folds and not a repeated split.

**What the study does not say.**

- It measured $n = 500$ only, and no weights, clusters, missing point-treatment outcomes or survival outcomes.
- On a finite law with near-violations of positivity, reported without a gate, `LTMLE` and `SequentialDR` withhold the standard
  error of 18% of fits at ten folds, 26% at five, and 52% to 54% at two.
- A training half can leave a learner's own cross-validation with one member of a class. One of 20,000 two-fold
  `ltmle:ad` fits (a censoring model) and one of 25,000 `sdr:ad` fits (an outcome regression) stopped with that error.
- It is a decision study: it decided that a fit on one split of two to four folds is refused. No support row cites it, and a five-fold pass here does
  not move a row whose own study ran ten folds.

Keep the default of ten folds.
