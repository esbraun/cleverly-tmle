# What each estimand's correctness rests on

`tests/unit/test_registry.py`'s `test_every_target_has_an_oracle` answers one question:
*does this target have a branch in an oracle law?* The answer is yes or no. That gate is
what stops an estimand shipping "on the strength of its author's arithmetic alone", and it
is not what this page is for.

**This page is the other half: which instruments a target actually has, and which it does
not.** The distinction matters because the instruments go blind in different places, and
[*How to read a
refusal*](scope-and-refusals.md#how-to-read-a-refusal) is not the only information to record.
How to read a *pass* is also important. The trap that survives a green suite is:

> an exact-law instrument goes blind wherever a quantity vanishes at the truth, which is
> where a parity check is blind too. At correct nuisances `Q_r` and `g_{r,2}` are zero row
> by row, so every `test_influence_gateaux*` module passes against a flipped sign.

A row whose only evidence is a Gateaux comparison is therefore *not* the same claim as a row
that also carries a remainder rate and an exact identity. A reader deciding how far to trust a
number should be able to see which row they are looking at, without opening five test modules.
That is the whole of what this table is.

**It is a gate, not a note.** `tests/unit/test_registry.py::TestEvidenceManifest` checks it
in both directions against `TARGETS`, and checks that every module named here exists. The part
that makes it more than a document is the third check: the *oracle law* column must agree with
the law whose `functional` really has the branch, read through the same `oracle_for` the coverage
gate uses. A row cannot claim an oracle the laws do not provide.

Even an exact identity at the true nuisance functions leaves open how well you estimate them
in your population. You choose the learners and [validate them on your data](nuisance-learners.md#checks-of-one-fits-learners).
A study measures bias, error or coverage on its own laws and sample sizes. It licenses
nothing about a new fit. A passing study cannot clear a [caution](../user-guide/reading-output.md#cautions).

Even a silent [overlap check](validation-methods.md#what-can-make-an-interval-miss) can miss
a group absent from both models (coverage 0.01 in one simulation), rare clusters absent
from the draw (0.87 to 0.89 at 26 unequal clusters), or an unseen group whose continuous
mean is off by more than two standard deviations. With a binding limit and a wrong outcome
model, coverage without a caution was 0.93 overall but 0.88 in a subgroup selected after
the run with at most 12 affected followers. Try a smaller bound.

```{toctree}
:hidden:

method-evidence/caution-counts
method-evidence/level-means
```

The [study of the overlap caution](method-evidence/caution-counts.md) measures how well intervals
without it cover on 36 laws, and how seldom it marks a sound fit.

The gated [binary rule mean study](method-evidence/level-means.md) covers the mean in 0.985 to
1.000 of the samples where one final treatment level shows one outcome. Independent checks in
`tests/unit/test_level_mean.py` cover the score allowance, retention, plan mass and drift.

## The instruments

| kind | what it is | what it cannot see |
| --- | --- | --- |
| **oracle law** | the parameter written down longhand on an exactly representable discrete law, sharing no code with `src/` | nothing about a term that is zero at the truth |
| **Gateaux** | the reported influence curve against a complex-step derivative of that functional, to ~1e-14 absolute with `rtol=0` | a sign on any block that vanishes at correct nuisances; a counterfactual block, at `epsilon = 0` |
| **remainder** | the von Mises expansion's second-order term, measured as a rate under one wrong nuisance | a first-order error that cancels inside the remainder |
| **exact identity** | an algebraic relation that holds by definition and so must hold bit-for-bit | anything symmetric in whatever the identity is symmetric in |
| **theorem** | a check against the source's own theorem, *at values where the quantity does not vanish* | this is the anchor the other checks need |
| **bounded implementation witness** | a frozen comparison with an independently maintained implementation, scoped to a named finite-sample choice that the scientific oracles cannot exercise | the estimand's derivation; any behavior outside the deliberately matched nuisance, bound, and targeting settings |

## The table

One row per registered target. `none` in a cell means there is no such instrument for this
target, which is a statement rather than an omission; the **not covered** column says what
follows from it.

| target | oracle law | Gateaux | remainder | exact identity | not covered |
| --- | --- | --- | --- | --- | --- |
| `ate` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py`, `tests/unit/test_influence_gateaux_multi.py`, `tests/unit/test_influence_gateaux_multi_collaborative.py` | `tests/unit/test_remainder.py`, `tests/unit/test_remainder_multi.py` | `IC_ate == IC_ey1 - IC_ey0`, and a null outcome model gives zero in every population (`tests/unit/test_invariants.py`) | no theorem anchor; the derivation is checked only where the oracle law can represent it |
| `att` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py`, `tests/unit/test_influence_gateaux_multi.py` | `tests/unit/test_remainder.py` | relabelling the arms gives `ATT' == -ATC` (`tests/unit/test_invariants.py`) | swapping the two conditioning populations outright is symmetric in the arms, so the symmetry test cannot see it; the closed-form comparison catches it |
| `atc` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py`, `tests/unit/test_influence_gateaux_multi.py` | `tests/unit/test_remainder.py` | relabelling the arms gives `ATC' == -ATT` (`tests/unit/test_invariants.py`) | as `att`, and for the same reason |
| `ey` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux_multi.py`, `tests/unit/test_influence_gateaux_multi_collaborative.py` | `tests/unit/test_remainder.py`, `tests/unit/test_remainder_multi.py` | none | no identity of its own; it is the per-arm level the contrasts are built from, so its errors surface in them |
| `ey1` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py` | `tests/unit/test_remainder.py` | `IC_ate == IC_ey1 - IC_ey0` (`tests/unit/test_influence_gateaux.py`) | binary-only by declaration; the multi-arm path reports `ey` instead |
| `ey0` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py` | `tests/unit/test_remainder.py` | `IC_ate == IC_ey1 - IC_ey0` (`tests/unit/test_influence_gateaux.py`) | binary-only by declaration, as `ey1`; and the identity it shares with `ey1` is symmetric in the two arms, so a defect that swaps them survives it |
| `ey_obs` | `tests/discrete_law.py`, `tests/discrete_law_mar.py` | `tests/unit/test_influence_gateaux.py`, `tests/unit/test_influence_gateaux_natural_course_mar.py`, `tests/unit/test_natural_course_crossfit.py` | `tests/unit/test_remainder_natural_course_mar.py` for ordinary missing outcomes; `tests/unit/test_natural_course_crossfit.py` for the signed fold-specific remainder | the complete-data curve is `w(Y - E_w[Y])`; at `pi == 1` the natural-course construction itself returns that estimate and curve. Respondent-mask, all-row plug-in, response-score, fold-rotation, removed-response, independent leakage, and fail-if-fit treatment-learner controls distinguish the MAR paths | the MAR intervals cover the ordinary-TMLE fit, with fixed weights and clusters, and one binary, one-repeat stacked CV-TMLE configuration on unweighted iid rows. `intermediate=` and bootstrap remain refused. The in-sample fit admits strata (`tests/unit/test_stratified_natural_course_exact.py`). The stacked fit also refuses strata, bounded-continuous outcomes, supplied folds, fold targeting, fold evaluation, and repeated splits. A joint fit's `ey_obs` equals the scalar fit bit for bit (`tests/unit/test_attributable_mar_stack.py`), so the scalar evidence covers it |
| `par` | `tests/discrete_law.py`, `tests/discrete_law_mar.py` (`par` in its functional; this law is outside the registry walk) | `tests/unit/test_influence_gateaux.py`, `tests/unit/test_influence_gateaux_attributable_mar.py` (all 18 MAR support points, also under two fixed weight functions) | `tests/unit/test_remainder_attributable_mar.py`: the remainder is $R_{\mathrm{nc}}-R_{a_0}$ to $10^{-12}$, including the product-only case | `IC_par == IC_ey_obs - IC_ey0`; nonzero response-score witnesses on both paths; the variance reads the cross-covariance (dropping it moves the SE by 1.951); the cross-covariance witness `test_dropping_the_cross_covariance_moves_the_standard_error`, the response-score witnesses `test_w1_...` and `test_w2_...`, and the path, reference and no-copy witnesses in `tests/unit/test_attributable_mar_stack.py` | controlled intermediates and stacked missing-outcome strata are refused. The pointwise curve check sees each residual term at the truth, but the point and remainder checks at the truth do not, so the mutations run away from the truth |
| `paf` | `tests/discrete_law.py`, `tests/discrete_law_mar.py` | `tests/unit/test_influence_gateaux.py`, `tests/unit/test_influence_gateaux_attributable_mar.py` | the delta-method identity in `tests/unit/test_remainder_attributable_mar.py`, exact to $10^{-12}$ | its curve is the delta-method transform of `ey_obs` and the reference-arm mean; dropping the cross-covariance moves the SE by 1.715 | defined only for a binary outcome with positive observed risk; small-sample coverage near zero risk is not established |
| `rr` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py` | `tests/unit/test_remainder.py` | the ratio's curve is the delta-method transform of the levels' (`tests/unit/test_influence_gateaux.py`) | `tests/unit/test_static_rr_interval.py` checks the log limits and inversion on four atoms and fitted samples. Small-sample coverage needs separate simulation evidence |
| `or` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux.py` | `tests/unit/test_remainder.py` | the odds ratio's curve is the delta-method transform of the levels' (`tests/unit/test_influence_gateaux.py`) | as with `rr`, the log-scale interval's small-sample coverage is a simulation claim rather than an identity; and nothing here pins the odds ratio apart from the risk ratio at values where the two are close |
| `ey_regime` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux_regime.py` | `tests/unit/test_remainder_regime.py` | a degenerate regime equals the static arm it puts all its mass on (`tests/unit/test_regimes.py`); `tests/unit/test_stochastic_regime_densities.py` fits the odds tilt of the sample mechanism declared `"known"`. Its curve is the fixed-density curve, and its standard error at `delta = 2` is 0.623 of the estimated-density one. That gap is why `density_kind="estimated"` is refused. `tests/unit/test_rule_and_intervention_declarations.py` repeats that witness on a user-written class declared `"known"`. It also fits a `Rule` with a threshold at the sample mean of a continuous covariate, declared `"known"`. Its standard error is 0.728 of the exact one, which is why `rule_kind="estimated"` is refused | a rule that is not deterministic; the density is evaluated once at fit time and the fit answers for that evaluation. No check detects a density, a rule, or a user-written class that reads the sample and is declared `"known"` |
| `ate_regime` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux_regime.py` | `tests/unit/test_remainder_regime.py` | the contrast is the difference of the means (`tests/unit/test_regimes.py`) | a rule that is not deterministic, as for `ey_regime`; and the contrast's identity is a relation between two reported numbers, so a defect common to both means survives it |
| `ey_learned_rule` | `tests/discrete_law.py`, at one fixed rule, conditional on training | `tests/unit/test_influence_gateaux_learned_rule.py`, fold by fold, at each fold's own law and a nonzero pooled fluctuation | none | the rule of each row comes from a fit that never saw the row (`tests/unit/test_learned_rule_fold_locality.py`); the weighted pooled score is zero and the estimate is the `1/V` fold average (`tests/unit/test_learned_rule_targeting.py`); the curve is the fold-centred longhand curve (`tests/unit/test_learned_rule_influence.py`); the variance is the cross-validated form at unequal folds (`tests/unit/test_learned_rule_variance.py`); under the stacked report the point is the fold-mass-weighted average, and the variance matches the identity with its cross term, whose omission fails (`tests/unit/test_learned_rule_stacked.py`); a rule learner's fold rule ignores its fold's validation outcomes, its pseudo-outcome at a row moves by exactly $(2A - 1)\Delta Y / g$ with that row's outcome, and its two losses agree on a saturated discrete law (`tests/unit/test_learned_rule_learners.py`) | the learning step: the oracle and the Gateaux check hold each fold's rule fixed, so they cannot see how the rule was learned. The limiting-rule condition C3, the exceptional laws where it fails, the remainder along the fold rules and the quality of the rule are not covered here. The [gated study](method-evidence/learned-rule-cvtmle.md) measures coverage at two laws that meet C3. The interval under-covers at the exceptional and weak-blip laws that the [boundary study](method-evidence/learned-rule-cvtmle-boundary.md) reads. The [rule-learner study](method-evidence/learned-rule-learners.md) measures a blip and a classification rule learner, calibrated at n = 4,000 and about 3.5% to 5% narrow at n = 1,000 and 2,000. The [EP rule-learner study](method-evidence/learned-rule-ep.md) measures the sign of the EP curve on the default sieve at two laws and the value of the optimal rule with $g_0$ known, calibrated at n = 16,000; it under-covers at the exceptional law (coverage 0.901 at n = 2,000). The [three-arm study](method-evidence/learned-rule-arms.md) measures the argmax rule over three arms at one law whose learners' limits meet the no-tie form of C3 |
| `ey_known_regime` | `tests/discrete_law.py`, the static arm mean of `Static(1)` and `Static(0)` | `tests/unit/test_influence_gateaux_learned_rule_contrast.py`, fold by fold beside the learned rule, at each fold's own law and a nonzero coefficient for every column | none | each value equals the shipped regime fit of the same regime on the same folds bit for bit when every fold rule is known (W-c2), each column's fold-average score is solved, and targeting the learned column alone leaves the known score unsolved (`tests/unit/test_learned_rule_contrast.py`) | a fixed regime with a fixed target, so the Gateaux check sees its whole curve; what it cannot see is the joint step it shares with `ate_learned_rule`. The [contrast study](method-evidence/learned-rule-contrast.md) measures coverage beside the learned rule under both reports at n = 2,000 |
| `ey_natural_course` | `tests/discrete_law.py`, the observed outcome mean $E[Y]$ summed over the joint cells, the estimand of `ey_obs` | `tests/unit/test_influence_gateaux_learned_rule_contrast.py`, fold by fold beside the learned rule, `Static(1)` and `Static(0)`, at each fold's own law, with a control that drops the natural course's term from its contrast | none | the fold-evaluated point is $\sum_v V^{-1}\bar Y_v$ at unequal folds and differs from $\bar Y$, its curve is $Y - \bar Y_{v(i)}$, and the stacked point is $\bar Y$; the learned and regime columns of a fit with the natural course equal those of the same fit without it bit for bit at a nonzero coefficient (`tests/unit/test_learned_rule_natural_course.py`) | a conservative variance of its contrast under a misspecified outcome model with a fitted mechanism, which no result gives: the reported variance of $D_L - D_N$ can be small or large by $\operatorname{Var}(P) - 2\operatorname{Cov}(D_N, P)$. The [comparators study](method-evidence/learned-rule-contrast-comparators.md) measures coverage of the contrast at or above 0.92 on RM30's `misspecified_limit` law (0.946 to 0.947), not a conservative variance |
| `ate_learned_rule` | `tests/discrete_law.py`, the learned rule's value at one fixed rule minus a static arm mean, conditional on training | `tests/unit/test_influence_gateaux_learned_rule_contrast.py`, fold by fold, with a control that drops the known regime's term | none | the point and variance are the difference of the two columns rebuilt longhand at unequal folds under either report (W-c1); the joint SE sits more than 5 times $\lvert se_L - se_K\rvert$ and below 0.7 times $\sqrt{se_L^2 + se_K^2}$, and misaligning the curves by one row moves it (W-c4, `tests/unit/test_learned_rule_contrast.py`) | the learning step, as for `ey_learned_rule`, and the joint-normality step, which no source states. A conservative variance under a misspecified outcome model rests on Corollary 2 and the paper's analogy. The [contrast study](method-evidence/learned-rule-contrast.md) measures coverage at n = 2,000 with ten folds; its misspecified law cannot separate that route from exact calibration |
| `ey_optimal_rule` | `tests/discrete_law.py`, the best arm of each cell, away from a tie | `tests/unit/test_learned_rule_optimal.py`, fold by fold at oracle nuisances that learn the optimal rule in every fold, at a nonzero pooled fluctuation; the min over arms fails. At a tie the two one-sided slopes differ, so no curve exists there | none | the point, variance, curve and record equal the `ey_learned_rule` fit's bit for bit, and the interval does once its allowance for regret is removed, under both reports, `repeats=3`, fold targeting, a blip learner, clusters and known $g$, and under weights, strata, known regimes, the in-sample fit and each level of an intermediate (`tests/unit/test_learned_rule_optimal_compositions.py`); the even-blip law's limit rule treats nobody and its value gap by quadrature is more than 3 standard errors at n = 2,500, with no gap at a correct learner; under known $g$ the score is solved at the supplied probabilities, and an estimated $g$ moves the point (`tests/unit/test_learned_rule_optimal.py`) | the regret: whether the fold rules converge to $d_0$ (C3f), the non-exceptional law (C7) and the margin and rate conditions of Lemma 1 (C8), which no exact law can confirm, and coverage of $\Psi_{d_0}$, which the gated `learned-rule-optimal-value` study measures at one law with known $g$ and a correct outcome model, and the gated `learned-rule-optimal-compositions` study under fixed weights, strata, the in-sample fit and an intermediate at each level, each with known $g$, both without the allowance for regret (`tests/unit/test_optimal_rule_regret.py`), which no registered study measures |
| `ate_optimal_rule` | `tests/discrete_law.py`, the best arm of each cell minus a static arm mean, away from a tie | `tests/unit/test_learned_rule_optimal_compositions.py`, fold by fold at oracle nuisances that learn the optimal rule in every fold beside `Static(1)` and `Static(0)`, with a control that drops the known regime's term | none | the point, variance and curve equal the `ate_learned_rule` fit's bit for bit, and the interval does once its allowance for regret is removed, under both reports, with strata and with `reference=` naming the learned rule, whose sign flips; the oracle is the optimal value minus the known value, and differs from the learned-rule contrast's oracle (`tests/unit/test_learned_rule_optimal_compositions.py`) | the regret, as in the `ey_optimal_rule` row, and the joint-normality step, as in the `ate_learned_rule` row; the gated `learned-rule-optimal-compositions` study measures coverage of $\Psi_{d_0} - \Psi_{d_k}$ beside `Static(1)` and `Static(0)` under the fold-evaluated report with known $g$, without the allowance for regret; the interval for every contrast of the optimal value is experimental |
| `ey_ipsi` | `tests/discrete_law.py`, `tests/discrete_law_mar.py`, and for three or more levels `tests/discrete_law_categorical_incremental.py` | `tests/unit/test_influence_gateaux_ipsi.py`, `tests/unit/test_influence_gateaux_ipsi_mar.py`, and `tests/unit/test_categorical_incremental_exact.py` (C1, Python property evidence) | `tests/unit/test_remainder_ipsi.py`, `tests/unit/test_remainder_ipsi_mar.py`, and `tests/unit/test_categorical_incremental_exact.py` with `tests/unit/test_categorical_incremental_targeting.py` for three or more levels | `psi(delta=1)` equals `mean(Y)` row by row whatever the nuisances are (`tests/unit/test_ipsi_fit.py`); this detects an alternation that exits with one equation open | this is the one estimand that is **not** doubly robust: every remainder term carries `(ghat - g0)`, so a consistent `Qbar` cannot substitute for a consistent mechanism. The alternation's linear rate is measured, not bounded. With three or more levels the registered study [categorical incremental policies](method-evidence/categorical-incremental.md) covers the rows `T35`. `tests/unit/test_categorical_incremental_mutations.py` holds the mutation controls |
| `ate_ipsi` | `tests/discrete_law.py`, `tests/discrete_law_mar.py`, and for three or more levels `tests/discrete_law_categorical_incremental.py` | `tests/unit/test_influence_gateaux_ipsi.py`, `tests/unit/test_influence_gateaux_ipsi_mar.py`, and `tests/unit/test_categorical_incremental_exact.py` (C1, Python property evidence) | `tests/unit/test_remainder_ipsi.py`, `tests/unit/test_remainder_ipsi_mar.py`, and `tests/unit/test_categorical_incremental_exact.py` with `tests/unit/test_categorical_incremental_targeting.py` for three or more levels | `psi(delta=1)` equals `mean(Y)`, and the contrast of two tilts at `delta=1` is zero (`tests/unit/test_ipsi_fit.py`) | not doubly robust, as for `ey_ipsi`; with `delta=` present the `psi(1)` check changes meaning. It is then the MAR-identified `E[Y]` and the complete-case mean is the wrong answer, so the check must not be read across that case. With three or more levels the registered study [categorical incremental policies](method-evidence/categorical-incremental.md) covers the rows `T35`. `tests/unit/test_categorical_incremental_mutations.py` holds the mutation controls |
| `ey_policy` | `tests/discrete_law_shift.py`, `tests/discrete_law_policy_point.py`, `tests/discrete_law_longitudinal_mtp.py`, `tests/discrete_law_vector_density.py` | `tests/unit/test_influence_gateaux_shift.py`, `tests/unit/test_influence_gateaux_shift_cde.py`, `tests/unit/test_policy_point_exact.py`, `tests/unit/test_influence_gateaux_longitudinal_mtp.py`, `tests/unit/test_point_vector_treatment.py`, `tests/unit/test_point_vector_coarsened.py`, `tests/unit/test_vector_density_route.py`, `tests/unit/test_longitudinal_mixed_node.py`, `tests/unit/test_longitudinal_mtp_censored.py` | `tests/unit/test_remainder_shift_cde.py` | the negative control: a shift's mean equals the induced stochastic regime's, and its **curve does not** (`tests/unit/test_influence_gateaux_shift.py`). On a vector treatment, the mutation controls of `tests/unit/test_point_vector_mutations.py`, `tests/unit/test_vector_density_mutations.py` and `tests/unit/test_longitudinal_mixed_node_mutations.py` each move a witness by more than 1e-4 when a component drops out of the classifier design, the outcome prediction, the history, the censoring design or the preimage sum, or when a map reads the assigned flag instead of the natural one. The plans are built so that each dropped term is nonzero at the truth | there is no plain-shift remainder module. The rate is measured only with a third nuisance (`_shift_cde`). A Gateaux check on an exact law cannot see a counterfactual block, so `tests/unit/test_shift_submodel.py` and `tests/unit/test_shift_fit.py` pin those structurally and at `epsilon != 0` instead. On a vector treatment with a dose, the registered study [`vector-mtp`](method-evidence/vector-modified-treatment-policies.md) declares exact-law efficiency bounds, interval calibration with shrunken-SE and noise controls on both ratio routes, double robustness in four nuisance configurations, and three necessity pairs (the preimage sum cut to the value's own cell, the Jacobian dropped, the flag map read at the observed dose). Its 40 truth tests (20 for each implementation), 36 property cells and 20 paired `lmtp` 1.5.4 rows pass, and its label is "comparator-backed". The study does not see a density or a map of the second dose that reads the shifted first dose, and the fast-tier mutation witnesses carry that term. The ratio error combines the errors of one factor for each dose and one for the categorical components, so the rate of the density route degrades with the number of doses. On a single dose, the registered study [`mtp-density-tails`](method-evidence/mtp-density-tails.md) checks the binned density route's interval calibration, influence-curve gap and double robustness on six dose laws with thin, capped and bounded tails; no canonical implementation reads the binned density |
| `ate_policy` | `tests/discrete_law_shift.py`, `tests/discrete_law_policy_point.py`, `tests/discrete_law_longitudinal_mtp.py`, `tests/discrete_law_vector_density.py` | `tests/unit/test_influence_gateaux_shift.py`, `tests/unit/test_influence_gateaux_shift_cde.py`, `tests/unit/test_policy_point_exact.py`, `tests/unit/test_point_vector_treatment.py`, `tests/unit/test_vector_density_route.py`, `tests/unit/test_longitudinal_mixed_node.py`, `tests/unit/test_longitudinal_mtp_censored.py` | `tests/unit/test_remainder_shift_cde.py` | the same negative control as `ey_policy`, taken on the contrast (`tests/unit/test_influence_gateaux_shift.py`) | no plain-shift remainder module, as for `ey_policy`; and the MNAR tilt is refused on this axis by name, so nothing here measures sensitivity to it. On a vector treatment with a dose, the contrasts inherit the evidence of `ey_policy`: each plan's mean is checked against the exact law, and the contrast is their difference. The registered study `vector-mtp` carries the repeated-sampling evidence, comparator-backed by 20 paired `lmtp` rows |
| `ey_rr_tilt` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux_rr_tilt.py`, `tests/unit/test_policy_point_exact.py` | none | the curve carries a mechanism term: freezing `g` in the functional moves the Gateaux derivative by more than 1e-3 (`tests/unit/test_influence_gateaux_rr_tilt.py`) | no remainder module and no registered study. The tilt is refused by `simulated_confounding` |
| `ate_rr_tilt` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux_rr_tilt.py`, `tests/unit/test_policy_point_exact.py` | none | the contrasts are checked on each side of one, where the tilt takes different branches (`tests/unit/test_influence_gateaux_rr_tilt.py`) | no remainder module and no registered study, as for `ey_rr_tilt`. An exact law cannot see a contrast error that cancels between the two tilts |
| `msm` | `tests/discrete_law.py` | `tests/unit/test_influence_gateaux_msm.py` | `tests/unit/test_remainder_msm.py` | a **saturated** working model reproduces the per-arm report exactly, at the covariate and at the estimate (`tests/unit/test_msm_submodel.py`, `tests/e2e/test_msm.py`); continuous-dose quadrature and its nonzero density-ratio score are pinned in `tests/unit/test_msm.py` and `tests/unit/test_continuous_msm.py`, and its weighted fluctuation in `tests/unit/test_continuous_msm_weighted_fluctuation.py`; the registered point study adds an unsaturated, nonuniform projection and uniform-weight mutation; `tests/unit/test_msm_projection_weights.py` fits an arm-share weight declared `"known"`. Its curve is the fixed-weight curve, and its `msm[W]` standard error is 0.742 of the estimated-weight one. That gap is why `weights_kind="estimated"` is refused. `tests/unit/test_msm_design_declaration.py` fits a design centred at the sample mean of `W` and declared `"known"`. Its curve is the fixed-centre curve, and its intercept standard error is 0.893 of the estimated-centre one. That gap is why `design_kind="estimated"` is refused | the registered point row is identity-link, ordinary, fixed-weight, two-arm evidence; the stratified incremental MSM study adds logit-link and continuous-dose rows. A weight or a design computed from the sample and declared `"known"` is not detected. The saturated identity remains blind to the link's projection loss and the loss of exact double robustness; `tests/unit/test_msm_quasi_likelihood.py` pins the quasi-likelihood projection on a law where least squares on the mean scale has a stationary point that is not its minimum. The continuous test uses a linear truth; a nonlinear continuous-dose Gateaux oracle remains absent |
| `cate_projection` | `tests/discrete_law.py`, with the same projection solved on `tests/discrete_law_mar.py` and `tests/discrete_law_multi.py`; a missing treatment on a composite law and a two-stratum law in `tests/unit/test_projection_compositions.py`; the projection of a controlled direct effect at both levels on `tests/discrete_law_cde_projection.py`, whose $\tau_z$ is not linear in $W$ (`tests/unit/test_cde_projection.py`) | `tests/unit/test_effect_modification_exact.py` (binary, missing outcomes, the pair `("high", "low")` of three arms, and a weight that moves the arm regressions) | none | a `Constant()` basis gives the ATE point and curve; the effect block of the identity MSM `[1, a, W, a W]` gives the same coefficients; a wrong outcome regression with the exact propensity gives the exact projection, with and without missing outcomes; a continuous outcome on `q_bounds=(-2, 5)` reports 7 times the binary projection. Dropping the residual term $\varphi(\tau - \varphi^\top\beta)$ moves the curve off the derivative, and an unsigned or third-arm-loaded covariate fails double robustness. For the controlled direct effect, averaging over the $Z = z$ rows and predicting at the observed $Z$ each miss the exact projection, and so do a covariate without $1\{Z = z\}$, without $q_z$ or without $1/\Pi$, each at a wrong outcome regression where the full covariate recovers it (`tests/unit/test_cde_projection.py`) | the oracle basis is `Linear(["W"])` on three cells; no remainder module measures the product rate, and repeated-sampling coverage is the claim of the `conditional-projection` study and, for the compositions, of `projection-compositions`; for the projection of a controlled direct effect, the pooled outcome regression and the band, of `projection-evidence` |
| `log_crr_projection` | `tests/discrete_law.py`, with the same projection solved on `tests/discrete_law_mar.py` and `tests/discrete_law_multi.py`; a missing treatment on a composite law and a two-stratum law in `tests/unit/test_projection_compositions.py` | `tests/unit/test_effect_modification_exact.py`, through a fixed-step Newton solve on each side | none | a `Constant()` basis gives the log risk ratio; a wrong outcome regression with the exact propensity gives the exact projection after the alternation; a continuous outcome on `q_bounds=(0, 5)` reports the binary projection, and a lower bound other than 0 is refused before any learner. A covariate without $\operatorname{expit}(\eta)$ fails double robustness | as `cate_projection`; the alternation's convergence on a hard law is not pinned |

## Where the repeated-sampling evidence lives

For [binary risks with missing outcomes](inference.md#binary-risks-with-missing-outcomes),
`tests/unit/test_policy_ratio_interval.py` enumerates risk replacements and
checks the change in the gradients against the component curves.
A [coverage study](policy-ratio-interval.md#coverage-study) with 16,000 samples in each of 16 settings
passes every check. Ratios and differences cover 94.4% to 100% in the settings with a correct
response model. The risk of one arm covered 89.6% in one setting, where a group of 0.6% has a
high risk and almost nobody in it responds. With a wrong response model
coverage is 76.6% to 83.3%, apart from 95.8% for the untreated risk.
Those figures predate the revised arm interval. A [second study](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x441.md)
covers the treated risk in 94.0% to 96.9% of 16,000 samples in each of five settings, including grouped rows
and stacked folds, and [its results](policy-ratio-interval.md#risk-of-one-arm-with-no-responses-in-a-group) give the
price in width.

The [policy ratio study](policy-ratio-interval.md) predates the change to binary PAF
intervals. A [second study](policy-ratio-interval.md#what-changed-for-the-population-attributable-fraction)
measured 95.2% to 99.7% coverage in five laws, before the allowance for empty groups below. Its three
controls failed the coverage condition, as they should. These are averages. Among samples without any outcome in the
small group coverage was 90.1% with five folds (100% with the allowance), and with exactly one success and one
failure there nearly every interval missed. Direct enumeration in `tests/unit/test_policy_ratio_interval.py`
checks both fitted risks.

For [tilted PAR and PAF](validation-methods.md#targeted-missingness-tilt),
`tests/unit/test_tilted_attributable.py` enumerates whole prefixes with odds
arithmetic and checks both fitted means. A
[coverage study](validation-methods.md#targeted-missingness-tilt) at tilt 2 separates
restored intervals from those already shown. In four laws both cover at least 95.6%
on average, and the declared requirements hold. With two small groups and five folds
the PAR covers 91.9% with logistic regression and 89.8% with an outcome tree, which
the study reports without a requirement. Coverage is lower when the few responders
show both outcomes, and an interval that is shown again can miss every time when the
only responder had the outcome.

For independent rows, the [additional allowance](inference.md#independent-attributable-intervals)
can widen binary PAR and PAF limits with no change in the fitted risks.
`tests/unit/test_independent_attributable.py` checks the weighted derivatives,
signed fold changes and paired sampling error. The
[registered study](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x433.md)
draws 4,800 samples of 2,000 rows for each setting. All 18 checks pass.

In `small12` and `small8` the covariate marks 1.2% and 0.8% of people. Only the treated half of them,
0.6% and 0.4%, has a risk of .9, and 2% of that half respond.

| Setting | PAR | PAR, nobody in the small group responds | PAF | PAF, nobody responds |
| --- | ---: | ---: | ---: | ---: |
| `extrap`, five stacked folds | 99.9% | 100.0% | 99.4% | 100.0% |
| `extrap`, in sample | 99.4% | 100.0% | 99.3% | 100.0% |
| `small12`, five stacked folds, tilt −1 | 97.2% | 96.8% | 95.9% | 95.7% |
| `small12`, in sample | 95.2% | 95.6% | 94.4% | 94.4% |
| `small8`, in sample, no check | 94.4% | 94.3% | 93.7% | 93.4% |

Without the allowance, 91.4% of the `extrap` samples without a responder cover the PAF with stacked folds.
With it all do, but the median PAF interval of such samples is 2.7 wide, too wide to tell benefit from harm.
In `small12` in sample the coverage of such samples rises from 83.8% to 95.6% for the PAR and from 87.0% to 94.4% for
the PAF, and the median PAF width from 0.41 to 0.49. Of all PAF misses in that setting, 235 of 269 lie
below the truth.

When the small group of `extrap` shows both outcomes the allowance rarely helps. The PAF covers 10 of 29 such samples
with stacked folds and 5 of 28 in sample, and the PAR 29 of 29 and 11 of 28. The run did not record cautions.
Averages can hide poor coverage among mixed responses. Validate both
tails and subgroup widths for the learners and sample size you use.

### Clustered attributable effects

When responding clusters show both outcomes, a small group can still cause a
miss even though no cut triggers the extra variance. Check `poor_overlap` even
if `few_events` is absent. Neither caution guarantees detection, so also check
response counts by treatment and covariate group.

The [registered study](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x428.md) draws
4,000 samples of 2,000 rows for each setting. The one exception is `small12`, with 12,000 for the
interval itself and 4,000 for its comparison without sampling noise. All 31 checks pass. Rows come in
clusters of four, except under the jackknife, which has 40 groups of 50, and with poor overlap,
which has 200 clusters of ten.

| Setting | PAR | PAF |
| --- | ---: | ---: |
| `ordinary`: 65% of the small group responds | 94.6% | 94.4% |
| `few`: about two treated responders | 99.2% | 96.6% |
| `reference`: about two untreated responders | 100.0% | 99.6% |
| `few`, four identical rows in a cluster | 99.9% | 99.4% |
| `few`, jackknife variance | 99.0% | 97.0% |
| `extrap`, five stacked folds | 99.6% | 99.1% |
| `small12`: 0.6% of people, 2% of them respond | 95.2% | 93.7% |

Without the allowance the same settings cover 28% to 81%, apart from `ordinary` and `small12`.

One more setting shares treatment, covariate and response within each cluster, but not the outcome. Over all
4,000 samples the PAR covers 91.4% (99% interval 90.2% to 92.5%) and the PAF 91.5% (90.3% to 92.6%).
Without the allowance they cover 21.5% (19.8% to 23.2%) and 28.4% (26.6% to 30.2%). The average hides
two cases:

| Outcomes seen in the small group | Samples | PAR | PAF |
| --- | ---: | ---: | ---: |
| none, or all the same | 2,939 | 100.0% | 100.0% |
| both | 1,061 | 67.7% (63.9% to 71.3%) | 68.0% (64.2% to 71.7%) |

Only the first line decides the check. A small group that shows both outcomes almost never gets extra width.
Without the allowance 71.0% (67.3% to 74.4%) and 70.2% (66.6% to 73.7%) of 1,112 such samples are covered.
The PAF also covers 89.8% of such samples in `few`. In `extrap` the PAR covers 17 of 24 and the PAF 4.

The PAF in `small12` is the closest to its line: 11,245 of 12,000 samples, with a 99% interval of 93.1% to
94.3%. Of its misses 666 lie below the truth and 89 above. The run did not record cautions, so it
cannot say how often a miss carries one.

With poor overlap in 200 clusters of ten, 89% of the PAR and 84% of the PAF intervals widen. Their
median width is 1.35 and 1.32 times the earlier one.

### Implementation studies

The table above asks whether each parameter is implemented correctly. The registered studies ask
the complementary question. Apply a complete estimator to samples from a known law, and does its
bias and uncertainty behave as its source theory predicts?

Those studies are summarised in the
[implementation validation grid](method-evidence/validation-grid.md). Their test-by-test
results are the [implementation validation studies](method-evidence/index.md). The two halves are
different instruments and neither one substitutes for the other.

Fixed observation weights are an estimator variant over the same registered point-treatment
targets. Their registered [weighted point-treatment study](method-evidence/weighted-point-treatment-tmle.md)
tests the tilted population target, exact weighted influence-curve efficiency, and the consequence
of omitting the weights on identical selected samples. The separate
[learned-nuisance weighted study](method-evidence/learned-weighted-point-treatment-tmle.md) sends
the weights through both regressions. Its learner-only control moves the untargeted plug-in to the
selected target, while a correct treatment mechanism repairs the targeted estimate.

Two-phase and case-control samples are estimator variants over the same targets too
([two-phase and case-control samples](point-treatment-tmle.md#two-phase-and-case-control-samples)).
Their instruments are not rows of the table, because the design changes the observed-data curve
and not the target.

`tests/unit/test_two_phase.py` checks the augmented two-phase curve against a
Gateaux derivative on an exact law. A mutated augmentation, and under user weights a $G$ that
regresses the curve divided by the whole pass weight, are controls that must fail. It also checks that every sampling and targeting equation is
solved, and that a constant probability with an empty $V$ reduces to the complete-case fit and an
all-certain cohort to the ordinary fit. The gated
[two-phase study](method-evidence/two-phase-tmle.md) passes every primary and gated property
check for `T-two-phase-tmle`.

`tests/unit/test_case_control.py` checks the design weights,
the stratified variance in expectation, and the prevalence term against a Monte Carlo over the
prevalence, with an uncentred direction and a dropped $a_0$ as controls. The gated
[two-phase study](method-evidence/two-phase-tmle.md) passes every primary row and 25 of its 28 gated
property cells. The other three read slightly too wide (an accepted limit under X315). The
[case-control study](method-evidence/case-control-known-prevalence.md)
reports 12 of 12 primary checks and 49 of 52 gated property cells passing for the arm means,
ATE and risk ratio. In design I the untreated mean at one and three controls per case and the
risk ratio at one failed calibration on the high side (an accepted limit under X315). Neither case-control design measured the odds ratio.

The registered [ordinary weighted longitudinal
study](method-evidence/ordinary-weighted-end-of-study-longitudinal-tmle.md) and [cross-fitted
weighted longitudinal
study](method-evidence/cross-fitted-weighted-end-of-study-longitudinal-tmle.md) extend that
instrument to two treatment nodes, censoring, static and dynamic plans, and correlated contrasts.
Both use exact-size selected samples and fixed inverse-selection weights. Their independent
property laws include separate controls for omitting weights from the full estimator and from the
nuisance learners alone. These are reporting rows: their committed red cells remain limitations,
not hidden successes.

Survey replicate weights change only the variance of a fit, not its target. The
gated [replicate-weight study](method-evidence/replicate-weight-tmle.md) measures the arm means
and the ATE under BRR, Fay, JKn, JK1 and bootstrap replicate weights, by the linearized and the
refit routes, in sample and cross-fitted, at 15, 31 and 63 design degrees of freedom, with no
comparator. Its controls are an IID variance that ignores the design, Fay and JKn variances with
the wrong constants, replicate weights not recalibrated, the linearized variance where a
misspecified model needs the refit, and an unweighted fit that must be biased.
`tests/unit/test_replicate_weights.py` holds the exact
replicate-variance identities and refusals, and [replicate weights](replicate-weights.md#validation)
states which compositions the study supports. Over time, the gated
[LTMLE replicate-weight study](method-evidence/replicate-weight-ltmle.md) measures in-sample
`LTMLE` regimen means and their difference under BRR and JKn, by both routes, at 31 design
degrees of freedom, with an IID control, a cluster witness and the JKn mutation, and
`tests/unit/test_replicate_weights_longitudinal.py` holds the longitudinal identities, the
centring bound and the refusals.

## Estimator variants over registered targets

`CTMLE` and `DRTMLE` estimate the same registered `ey` and `ate` targets as `TMLE`, so they
do not add target-registry rows. Their multi-arm estimator constructions now have separate
registered repeated-sampling records for [ordinary TMLE](method-evidence/ordinary-multi-arm-tmle.md),
[DR-TMLE](method-evidence/multi-arm-dr-tmle.md),
[outcome-adaptive C-TMLE](method-evidence/outcome-adaptive-multi-arm-c-tmle.md), and
[selector C-TMLE](method-evidence/selector-based-multi-arm-c-tmle.md).

The per-arm outcome-adaptive design has its own record,
[outcome-adaptive per-arm C-TMLE](method-evidence/outcome-adaptive-per-arm-c-tmle.md), for the
point estimate only. Its fits with strata and missing data have a second record,
[per-arm C-TMLE with strata and missing data](method-evidence/outcome-adaptive-per-arm-c-tmle-strata-missing.md).
The per-arm design with `ParametricOutcome` and `ParametricMechanism` has a third record,
[per-arm C-TMLE with a parametric outcome](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric.md),
which measures its interval in sample. The cross-fitted and repeated forms of that interval have a
fourth record,
[per-arm C-TMLE with a parametric outcome, cross-fitted](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric-crossfit.md).

Three arms, known observation weights, the targets `ey_obs`, `par` and `paf`, and the simultaneous
band of that fit have a fifth record,
[per-arm C-TMLE with a parametric outcome, extensions](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric-extensions.md).

The C-TMLE0 strategy has its own record,
[C-TMLE0 derivative covariate](method-evidence/ctmle-derivative.md), with R `ctmle` type 3 as its
comparator. Binary compatibility
remains covered by the existing C-TMLE and DR-TMLE rows, which continue down their original
branches.

A complete-data or randomized missing-outcome `DRTMLE` fit with one inconsistent nuisance
estimates the same targets. The [case table](dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error)
states when its interval holds. The table gives its instruments and what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_conditioning_remainder_drtmle.py` | on an exact law, a tie-splitting mechanism estimate gives a nonzero conditioning term that is linear in the split. Controls make it vanish | the size of the term at a fitted nuisance |
| the registered [one-inconsistent-nuisance study](method-evidence/dr-tmle-one-inconsistent-nuisance.md) | valid intervals on a declared mechanism, conservative intervals with a correctly specified parametric mechanism, and a bias of the predicted sign that grows with n for a slow nuisance error, on law L, and a bias of the predicted sign on law M. Neither term vanishes on either law | a flexible learner, the bivariate reduction, strata, clusters, weights and more arms |

`AdaptiveIPTW` estimates the arm means and the targets built from them with a Horvitz-Thompson mean.
The [contract page](adaptive-iptw.md#validation) lists its instruments. Its registered
[adaptive IPTW study](method-evidence/adaptive-iptw.md) is Python property evidence, with the
comparator runs against R `drtmle` pending. The study measures the known-mechanism intervals, the
bias of the estimated-mechanism point estimates, and the need for targeting. The table gives the
unit-test instruments and what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_adaptive_iptw_exact.py` | on exact finite laws, the shipped value, tilt steps and score equal values that the test computes from the law tables. A GLM reduced regression makes the refit and the one-step form differ from the targeted value | the truth at a fitted learner |
| `tests/unit/test_adaptive_iptw_composite.py`, `_regimes.py` | the composite, regime and natural-course keys, with strata and clusters, equal test-side values, in sample and cross-fitted, also a cross-fitted regime with missing data | the $\epsilon$-path condition of S5 |
| `tests/unit/test_adaptive_iptw_status.py` | the status of each construction, the withheld accessors, and the validity identity with a nonzero term | the size of the validity term at a fitted nuisance |
| `tests/unit/test_adaptive_iptw_repeats.py` | each draw of a repeated cross-fitted fit equals its single-draw fit at the draw's seed, and the report is the median over draws with the displacement term, on the log scale for a ratio. A mean of the draws or a rule without displacement fails | coverage of the median interval, and the $\epsilon$-path condition of S5 |
| the registered [repeated-splits study](method-evidence/adaptive-iptw-repeats.md) | the coverage and SE ratio of the twenty known-mechanism cells at `repeats=5`, the bias with an estimated mechanism, a level-set-breaking control that must fail, and the spread of the five-draw report across fold seeds. It has no comparator | another repeat count, an interval with an estimated mechanism, and weights, clusters, strata or missing data with repeats |
| the registered [cross-fitted regime study](method-evidence/adaptive-iptw-regime-missing-crossfit.md) | the bias of the cross-fitted point estimates of the rule and the stochastic regime with a missing outcome, and of the rule with a missing treatment, on finite laws with estimated factors, and a targeting-necessity control under a rule-aligned mechanism perturbation. It has no comparator | an interval, the $\epsilon$-path condition of S5, a learner of continuous covariates, and a stochastic regime with a missing treatment |

`AdaptiveTMLE` estimates the trial's effect from a trial pooled with external rows and has no row
in the target registry, because the registry is the point engine's compute table. The [contract
page](adaptive-tmle.md#unit-tests) lists its instruments. Its gated [trial study](method-evidence/adaptive-tmle-trial.md)
has a committed result: 16 of 16 gated scenario tests pass at n = 4,000 and every control behaves as
declared. Its [selective-enrollment study](method-evidence/adaptive-tmle-selective.md) is accepted by a named exception for the bias of its cross-validated form. The table gives the
exact-law instruments and what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_atmle_exact.py` | on finite laws with the true effect and bias outside the dictionary's span, Lemma 2, the influence function as a Gateaux derivative, and that each of its components is needed. Remainder slopes confirm the product form, and two mutations (a trial treatment mechanism in the clever covariate, an inverse-weighted residual with missing outcomes) leave a first-order remainder | the truth at a fitted learner, and the oracle-approximation condition |
| `tests/unit/test_atmle_engine.py` | the lasso against its optimality conditions and an independent solver, the score equations of the refit and the fluctuation, the support screen, and, on one sampled draw, a nonzero witness that a penalized arm column keeps the standard error below the trial-only bound, and a mutation control showing that a selected arm product keeps the arm column. The exact-law values (0.48 of the trial-only standard deviation, 1.00 with the arm column forced) come from `tests/unit/test_adaptive_tmle_trial_design.py`, not from this test | coverage |

A `discrete` C-TMLE fit with one declared candidate, equal to the full adjustment set, is the
ordinary TMLE. The `TMLE` studies are its evidence, and
`tests/unit/test_ctmle.py::TestEquivalenceWithPlainTmle` pins the identity to `1e-12`.

Complete-outcome cross-validated DR-TMLE is a construction over the same targets, not a registry
addition. Its source audit maps the pinned R `cvFolds` path to
`cross_fit=True, reduced_crossfit="pooled", targeting_scheme="pooled", cv_evaluation=False`.
Primary and reduced predictions are out of fold. One global alternation follows, then a
whole-sample plug-in mean, then `cov(IC) / n` from the rowwise corrected curve.

A stratum-conditional parameter of `strata=` is the registered marginal parameter of the law
inside one baseline stratum. `stratum_alias` names it, so it adds no registry stem. The table gives
its instruments and what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_stratified_influence_exact.py` | each stratum curve equals $I(V=s) D_s / P_n(V=s)$ at targeted predictions that moved, with within-stratum arm shares for the ATT and the ATC. Two mutations fail it: the marginal arm share, and a stratum mass of 1 | the truth, because it checks an identity at fitted values |
| `tests/unit/test_stratified_targets.py` | the joint score blocks, the weighted stratum masses, and the refusals of a stratum parameter in a sensitivity analysis other than the E-value | coverage |
| the [baseline-strata study](method-evidence/stratified-point-treatment-tmle.md) | bias, coverage, SE calibration and efficiency of each stratum parameter against an exact law, the band across strata, double robustness, and a stratum-targeting control. It pairs the arm means and the ATE with R `tmle3` `tmle_stratified` | ATT, ATC and PAR against a comparator, weights, clusters, missing outcomes, multi-arm treatment, and flexible learners |
| the [stratified incremental MSM study](method-evidence/stratified-incremental-msm.md) | bias, coverage and SE calibration of the stratified incremental, logit-MSM, stacked natural-course and dose-MSM targets against exact laws (the dose MSM interval at n = 8,000), the incremental band, both targeting-necessity pairs, the robustness of the stratum MSM and of the dose slopes under a wrong outcome model, and agreement with R `npcausal` on each stratum subset | cross-fitted incremental and MSM fits, and a dose MSM interval below n = 8,000 |
| the [stratified identity-link MSM study](method-evidence/stratified-msm-identity.md) | bias, coverage, SE calibration and efficiency of each stratum coefficient against an exact bounded-outcome law, and agreement with R `tmle3` `Param_MSM` on each stratum subset | cross-fitted fits and linked MSMs |
| the [stratified DR-TMLE study](method-evidence/stratified-dr-tmle.md) | bias, coverage, SE calibration and efficiency of the marginal and stratum ATEs against exact quadrature truths, double robustness under four nuisance configurations, and agreement with R `drtmle` on each stratum subset | other guards, reductions and missing-data routes, which the exact-law tests cover. |
| `tests/unit/test_stratified_incremental_exact.py` | each stratum's outcome and mechanism blocks are zero, and each stratum curve is Kennedy's Theorem 2 curve at the targeted pair; the pooled fit equals the subset fits. Four replacement mutations fail it: a marginal mechanism column, a marginal outcome column, no mass in the un-scaling, and no mass in the embedding | the truth; a stratum curve away from the targeted pair |
| `tests/unit/test_stratified_msm_exact.py` | linked stratum coefficients and curves equal the expanded-design MSM, the curve equals a complex-step Gateaux derivative of $\beta_s$, the marginal record equals the unstratified fit bit for bit, and the stratum rank rule refuses before any learner. Two mutations fail it: blocks at the marginal coefficients, and the marginal fluctuation's regression in the stratum estimates | coverage; a nonuniform projection weight with strata |
| `tests/unit/test_stratified_continuous_msm_exact.py` | identity and logit dose coefficients equal the expanded-design dose MSM; a marginal column fails it | the dose truth, because the oracle is the shipped path |
| `tests/unit/test_stratified_natural_course_exact.py` | the in-sample and stacked natural-course blocks are zero, each curve is the analytic one, each stratum equals its subset fit, each stacked standard error is the raw second moment of its curve, and the joint route's PAR is the difference of its stratum curves | the stacked arm-indexed targets, which refuse strata |
| `tests/unit/test_stratified_drtmle_exact.py` | on every route and guard, each stratum estimate and curve equal a subset fit, and the marginal is the mixture. Reductions pooled across strata fail it | the truth; more than one alternation round, whose global stop rule ends the strata together |
| `tests/unit/test_fold_evaluated_strata_exact.py` | under `cv_evaluation=True`, on an exact discrete law with a wrong outcome oracle and unequal fold stratum shares: each stratum estimate is the fold average of the stratum plug-ins, each fold's stratum curve equals a complex-step Gateaux derivative of the stratum functional at the fold's law (arm means, the ATE, three regimes, and a covariate weight), each reported stratum score is solved while each fold's own score is not, and the marginal is the share mixture with the delta-method curve. Three controls fail it: the global share in place of the fold's (a nonzero curve mean), no share, and the unstratified fold weights in the update | coverage, which the [stratified fold-evaluated study](method-evidence/fold-evaluated-strata.md) measures for the arm means and the ATE at n = 1,000 with five folds, and not for the regime means ([X28](../roadmap.md#x28-fold-evaluated-cv-tmle-with-baseline-strata)); the truth, because it checks identities at fitted values |
| `tests/unit/test_fold_evaluated_strata_refusals.py` | the targets and data the fold-evaluated stratified fit refuses before any learner, the split refusal of a fold without a stratum or an arm inside it, the fold-targeting (X61 (b)) refusal, the result of an arm-mean fit on rows, and the result of a fit with repeats or regime means | estimates |
| `tests/unit/test_learned_rule_strata.py` | the learned-rule value inside baseline strata, on an exact discrete law whose folds learn different rules: each stored fold rule is the sign of its training cell means, each stratum estimate is the fold average of the plug-ins at the fold rules, each fold's stratum curve equals a complex-step Gateaux derivative of the stratum value of the fold rule at the fold's law (unweighted and under a covariate weight), each reported stratum score is solved while each fold's own is not, and the marginal is the share mixture. A mutation of the fit fails it, the full-sample rule in every fold, and three perturbations of the reported curve show the checks have power: the global share (a nonzero curve mean), another fold's rule, and no share. On the support law it checks the mean over splits stratum by stratum, the band, the refusals of clusters and fold targeting, the omitted-variable bound of every name, persistence, the frozen-rule replay, simulated confounding at zero strength, and the placebo of each stratum against its stratum's outcome mean, whose marginal-mean mutation fails | coverage, which the [learned-rule strata study](method-evidence/learned-rule-strata.md) measures; the truth, because it checks identities at fitted values; the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_stacked.py` | the stacked report of the learned-rule value (`cv_evaluation=False`). On the exact discrete law of the strata module, with three unequal folds whose rules differ, $Z_i = H_i(Y_i - \bar Q^*_i) + \bar Q^*_i(d_i)$ is rebuilt from the oracle mechanism, and the stored variance matches $\sum_i D_i^2 + 2\sum_v n_v(\psi_v - \hat\psi)s_v + \sum_v n_v(\psi_v - \hat\psi)^2$. The cross term is negative and larger than the between-fold term, a variance without it misses the stored value, and under fold targeting it is 0. At equal folds the fold-evaluated fit at the same split stores the first term. On an unequal cluster plan, unweighted and weighted, the point is $\sum_v (W_v/W)\psi^*_{nv}$ with each fold value rebuilt from the targeted fit, and the $1/V$ and $n_v/n$ weightings fail it by declared amounts. `repeats=4` reports the mean of four single-split fits with the centred variance of the mean curve, and the median fails it. Each stratum estimate weights its folds by $W_{v,s}/W_s$, and each stratum's pooled score is solved while each fold's own is not. The omitted-variable point bound runs. `tests/unit/test_datasets_treatment_rules.py` checks that `learned_rule_truth` weights the refitted fold rules by $n_v/n$ on an unequal plan, where $1/V$ fails it | coverage and the cluster ratio bias, which the [stacked study](method-evidence/learned-rule-stacked.md) measures; the truth, because it checks identities at fitted values; the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_in_sample.py` | the in-sample learned-rule fit (`cross_fit=False`), whose target is the value of the one rule learned on every row. A stub outcome regression whose blip has the sign of $W_1$ gives the point, the curve and the standard error of the known rule $\mathbb 1\{W_1 > 0\}$ fitted in sample, at $\lvert\varepsilon\rvert > 0.01$, and the same omitted-variable bound with its limits, while a fold-evaluated bound keeps withholding them. Each row's rule is the sign of the blip refitted on every row, and the rule of cross-fitted predictions fails it on at least 1% of the rows; a rule learner's rule is reproduced from the whole sample, and the rule of a training half fails it. On a study-law draw a fold rule of a 10-fold split disagrees with the full-sample rule on at least 2% of the grid, and the fold-rule harness of the learned-rule studies refuses the fit by rule L4. With `treatment_probabilities=` the score is solved at the supplied probabilities; $H$ rebuilt at an estimated $g$ leaves it unsolved by more than 1e-3, and a fit with an estimated $g$ moves the point by more than 0.01. It also checks the record, `learned_rule_truth`, clusters, strata and weights, and learner classes. the in-sample key reads the learner families, an adaptive outcome, treatment or rule learner each warns on its own with `InSampleLearnerWarning`, known treatment probabilities beside an adaptive treatment learner do not, and a fold-evaluated fit keeps its key. The study harness reads the one rule of an in-sample fit on every row | coverage, which the [in-sample study](method-evidence/learned-rule-in-sample.md) measures for parametric learners at n = 2,000; the Donsker condition C5a, which no data check confirms; the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_contrast.py` | the learned rule beside known regimes (`interventions=`), and its contrasts `ate_learned_rule`. At five unequal folds with a misspecified outcome regression, the contrast point is the learned point minus the known point, and the contrast variance is $V^{-2}\sum_v n_v^{-2}\sum_{i\in v}(D_{L,i}-D_{K,i})^2$ with both curves rebuilt longhand from the targeted fit; under the stacked report it is the centred rule of the difference. A stub outcome regression whose blip has the sign of $W_1$ gives every value, contrast, curve and value bound of the shipped regime fit of `Rule(1{W1 > 0})` and `Static(1)` on the same folds, bit for bit, at a nonzero $\varepsilon$, and the point bound of a contrast equals the regime contrast's. `repeats=4` reports the mean of four single-split fits for every name, while the known regime fitted alone reports the median, and the two differ. The joint standard error is more than 5 times $\lvert se_L - se_K\rvert$ and below 0.7 times $\sqrt{se_L^2 + se_K^2}$, and curves misaligned by one row raise it by more than half. Each column's fold-average score is solved, and the fluctuation of the learned column alone leaves the known score unsolved. It also checks the key qualifier `known_regimes`; the skipped default band, its summary line and the refusal of `simultaneous_bands()`; the point, curve and variance of each stratum and weighted contrast; the frozen-rule replay; and the placebo null of a contrast and of a known-regime stratum, on strata whose outcome means differ by more than 0.2 | coverage of the contrast, which the [contrast study](method-evidence/learned-rule-contrast.md) measures at n = 2,000 with ten folds; the joint step itself, which no source states; a conservative variance under a misspecified outcome model, which rests on Corollary 2 and the paper's analogy and which that study's law cannot separate from exact calibration; the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_contrast_study.py` | the typed contrasts `LearnedRuleContrast` and `OptimalRuleContrast`. The typed route equals the engine fit with the same comparators bit for bit for a fixed plan, a random plan, a random plan with the natural course, the natural course alone, and the optimal contrast against a level. A one-hot `Stochastic` equals the known `Rule` of the same plan bit for bit at a nonzero coefficient. The offer $0.5\,\mathbb 1\{W_1 > 0\}$ at unequal folds with a misspecified outcome regression has the longhand point, curve and variance of $D_L - D_K$ under each report; its score is solved under the joint fluctuation and not under the learned column's alone, and rounding it to one-hot moves the point. A level, a `Static` and a known `Rule` key `known_regimes` alone; a `Stochastic`, its subclass, a subclass of `Static` and a user-written density also key `known_stochastic_regimes`, and a whitelist by class name lets a user class called `Static` through, which the test catches. It also checks the optimal contrast's names and arithmetic and each refusal of the typed route before any learner | coverage of a stochastic contrast, which the declared `T58` study measures once it runs; the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_natural_course.py` | the natural course beside a learned rule. The fold-evaluated point is $\sum_v V^{-1}\bar Y_v$ at unequal folds and differs from $\bar Y$, the stacked point is $\bar Y$, and the curve is $Y - \bar Y_{v(i)}$, with the weighted and stratum forms. With a stub regression whose fold rules are $\mathbb 1\{W_1 > 0\}$, the contrast equals the regime fit of that rule minus the fold means, longhand. The learned and regime columns of a fit with the natural course equal those of the fit without it bit for bit at a nonzero coefficient, and the regime densities and value bounds are unchanged. The contrast's SE is the report's rule on $D_L - D_N$; the curves misaligned by one row raise it by more than a quarter, and the independent SE exceeds it by more than a tenth. It also checks the labels, the omitted-variable refusal of `ey_natural_course`, and the refusals of a natural course alone, in a regime target, in a longitudinal regimen, twice, under an intermediate, and of `ey_natural_course` without one | coverage of the contrast, and any conservativeness of its variance under a misspecified outcome model with a fitted mechanism, which no result gives |
| `tests/unit/test_learned_rule_arms.py` | the plug-in rule over more than two arms, $\arg\max_a \bar Q_{nv}(a, w)$ with a tie to the lowest arm code, stored as `int8` arm codes. At two arms six configurations (pooled and per-arm regression, the stacked report, the in-sample fit, the blip learner and a contrast) reproduce the pinned estimates, stored fold rules and omitted-variable bound of the two-arm implementation bit for bit (the record's `gap_quantiles` now holds the absolute blip), string-coded levels give the numeric fit, and ten two-arm configurations keep their support key and row. Each stored column is its fold's argmax, refitted by hand for the pooled regression and for the per-arm regression at three and four arms. A stub regression with a known argmax gives the shipped fit of `Rule(..., rule_kind="known")` on three arms, alone and beside `Static(2)`, under either report, at a nonzero $\varepsilon$. Exact two- and three-arm ties assign the lowest code, and the last-code mutation moves the tied rows or breaks the stored diagonal. The record's arm shares are the rule's on each fold and match the stub's population shares, which an arm-index shift fails; its gap quantiles are the top-two gap. It also checks the data layer's level cap against the int8 store, the arm-range and diagonal guards, the refusal of the rule learners (X11 (d2)) with remedies that run, the omitted-variable bound, the frozen rule's arm codes and levels, its replay, a subset refutation, simulated confounding at zero strength, a round trip, and an experimental caution for a fold-evaluated three-arm fit on rows, whose row `T45` was withdrawn, for eight other three-arm configurations and for a four-arm fit | coverage over three arms, which the [three-arm study](method-evidence/learned-rule-arms.md) measures at n = 2,000 with ten folds on one law; the no-tie form of C3 for the argmax, which no source states; the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_optimal.py` | the value of the optimal rule, `ey_optimal_rule` (`OptimalRuleValue`). Under seven admitted compositions its point, variance, curve and record equal the learned-rule fit's bit for bit at a nonzero $\varepsilon$, its interval differs by the allowance for regret alone, and so does the study path. At oracle nuisances on the discrete law each fold learns the optimal rule, and each fold's curve is the Gateaux derivative of the best-arm value, which the worst-arm value fails; at a tie the two one-sided slopes of that value differ. On the even-blip law $3(W_1^2 - 0.5)$ the population limit of the declared main-terms learner, solved by weighted quadrature, treats nobody, the fit's fold rules at n = 2,000 treat nobody either, and $\Psi_{d_0} - \Psi_{d_1}$ is 0.045, above the floor 0.04 and 3 standard errors at n = 2,500; the `non_exceptional` law gives no gap, and the amplitude 1 needs more than 5,000 rows. Under known $g$ the score is solved at the supplied probabilities, and an estimated $g$ moves the point by more than 0.01. It also checks the declaration refusals before any learner with remedies that run, the family `P12`, the experimental caution of every fit, and an unchanged learned-rule key and row, the record's target and `rule_disagreement` against a longhand read of the fold rules, the omitted-variable point bound with its benchmark row available, and the relearning replay of simulated confounding | coverage of $\Psi_{d_0}$ and the size of the regret, which the gated `learned-rule-optimal-value` study measures at one law, one n and with known $g$ |
| `tests/unit/test_learned_rule_optimal_compositions.py` | the value of the optimal rule with weights (known or estimated), strata, known regimes beside it (`ate_optimal_rule`), the in-sample fit and an intermediate at each level, on the engine and, for the intermediate, on the method layer. Under each composition every estimate, its curve and the record equal the learned-rule fit's with the same setting bit for bit at a nonzero $\varepsilon$, and only the names, the family `P12` of the key and the allowance for regret change. By quadrature on the `non_exceptional` law the weighted optimal value exceeds $\Psi_{d_0}$ by 0.0537 under $1 + 1.5\cdot 1\{W_1 > 0\}$, while the weight $1 + AY$ moves the optimum on a share of 0.347 with a value gap of 0.028 under $P_w$, and the fit's fold rules follow the weighted optimum; weights in $A$ alone or in $(W, Y)$ keep the rule. The two strata's optimal values differ by 0.067 and mix to the marginal value. On the intermediate law the level optimum beats the total-effect rule by 0.0068 and 0.0043. At oracle nuisances each fold's contrast curve is the Gateaux derivative of the optimal value minus the known regime's. It also checks the band skip and the refusal of `simultaneous_bands()`, the declaration refusals of a name of the other target, the in-sample warning of an adaptive learner, the identified records and the summary lines, and the omitted-variable point bound under every composition, where the benchmark admits a covariate | coverage, which no study measures for these compositions yet; the regret conditions, as in the `ey_optimal_rule` row |
| `tests/unit/test_learned_rule_intermediate.py` | the plug-in rule with a binary intermediate held at each level (`intermediate=`), whose fold rules at level $z$ are the argmax of the outcome regression at $(a, z)$. A stub regression whose blip has the sign of $W_1$ at both levels gives, at each level, the controlled-direct-effect fit of `Rule(1{W1 > 0}, known)` bit for bit at a nonzero $\varepsilon$, under either report, in sample, with fold targeting, beside `Static(1)` and with strata under the stacked report. With the blip $W_1 - 0.5Z$ the two levels' rules differ on a quarter of the rows, and the level-0 rule held at level 1 misses the level-1 value. The fit solves the score of $1\{A = d^z\}1\{Z = z\}/(g\,q)$, and the covariate without $1\{Z = z\}/q$ leaves a score above 0.015, and over three arms above 0.005. A longhand refit of each fold's regression gives the stored rules at each level, pooled, per arm and over three arms. At oracle nuisances on the complete-outcome rows of `tests/discrete_law_cde.py`, each level's in-sample curve is the Gateaux derivative of the value of its rule, which the functional that lets $Z$ follow $A$ fails. On a law where $Z$ moves $Y$ given $W$, the placebo value $E_W E(Y \mid Z = z, W)$ is more than 0.1 from $E[Y]$ at each level; the placebo of a level reads against a TMLE with $Z$ as the treatment, which equals the manual fit on $(W, Z, Y)$ bit for bit under either report, with weights, by stratum code and with a labelled or three-arm treatment, lies within 3 standard errors of the law's value at $n = 20{,}000$ while the outcome mean, the unadjusted mean, the other level, the unweighted and the marginal references miss it, and gives a descriptive `t` with no p-value; the placebo of a contrast runs against 0. A fit at a level refuses, before any learner and per level, an empty (arm, $Z = z$) cell of the sample or of a stratum (with an observed outcome under `delta=`), reads only the arms a known regime or `ey1` assigns in the sample, equals that level of the two-level fit when the study fits one level, and drops a bootstrap replicate that empties a cell. It also checks the mean over splits at each level, the optimal value at each level, the omitted-variable point bound at each level and beside known regimes, the refusals of the rule learners (X11 (j2)), missing outcomes, fold-evaluated strata (X28), the method layer (X11 (j3)) and the placebo reference of a stratum without a level of $Z$ (X11 (j4)), each with its remedy, the frozen rule's level, the record, a round trip, retargeting, and the result of each admitted composition | the per-level target, which no source names; coverage at each level, which the gated `learned-rule-intermediate` study measures at one law with correct parametric models, under the fold-evaluated report on rows only (row `T48` for the known rule); the learning step, as in the `ey_learned_rule` row |
| `tests/unit/test_learned_rule_fold_covariance.py` | the covariance between folds that a learned-rule estimate adds to its variance. $T_{vu}$ is recomputed with loops from the fitted nuisances, sharing no code with the package. On an enumerated law of 3 folds the identity $E[F_uF_v] = E[\bar T_{uv}\bar T_{vu}]$ holds exactly with the outcome model of the pair and fails by a known amount with the kept one. A negative covariance adds nothing, a contrast, a ratio, a stratum mixture and a mean over splits are linear in the matrices, and a contrast whose rule copies the comparator has no term |
| `tests/unit/test_learned_rule_fold_pairs.py` | the rules learned without each pair of folds. Each stored matrix equals direct fits on the rows outside both folds, for the plug-in rule, one regression per arm, three arms, an intermediate and every rule learner. A pair whose rows cannot teach a rule keeps the fit, drops the term and warns |
| `tests/unit/test_learned_rule_fold_covariance_sites.py` | the source scan: every place in the library that builds an estimate passes on the term and the optimal rule's regret allowance, or names why neither reaches it |
| `tests/unit/test_learned_rule_fold_covariance_readers.py` | every place that reads an estimate with the term: intervals, bands, bounds, refits, notes and plots. Every learned value and contrast carries the experimental caution |
| `tests/unit/test_learned_rule_contrast_truth.py` | the truth helpers of the `learned-rule-contrast` study, `tests/studies/_learned_rule_contrast_law.py`. The value of `Static(a)` on the RM30 grid equals the logistic closed form to $10^{-8}$ on the `non_exceptional` law and Monte Carlo draws of $Y^a$ on both declared laws; the contrast truth is the harness truth of the fold rules minus that value, and it matches Monte Carlo draws of the refitted fold rules | coverage, which the [contrast study](method-evidence/learned-rule-contrast.md) measures with these helpers as its truth |
| `tests/unit/test_simulated_confounding_strata.py` | the replay of a stratum alias for each new composition | interval validity of the replay |

A fit on data with a declared treatment mechanism estimates the registered targets. The
declaration replaces the fitted mechanism, so the fit adds no registry stem. The table gives its
instruments and what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_known_treatment_mechanism.py`, exact laws | on a finite law whose empirical law is the law, a wrong outcome regression with the declared mechanism returns the truth for the arm means, ATE, RR, OR, ATT and ATC at two and three arms, in every declaration form, under each CV-TMLE shape on replica folds, with population weights, and for complete-data `DRTMLE` at each guard and reduction | the `"Q"` guards of `DRTMLE`, whose correction is zero at the exact law before any fluctuation |
| `tests/unit/test_known_treatment_mechanism.py`, witnesses | the declaration and a learner that returns it give the same fit, also nested, bootstrapped, at three arms and for a discrete modified treatment policy; the curve is $D^*(\bar Q^*, g_0)$ written out; the incremental fit is the known stochastic regime; the declared values move the curve; the `"Q"` guard moves `g*` off $g_0$ on a finite sample; the bound rule fires; `subset` carries and `with_treatment` drops the declaration; each simulated-confounding cell declares the flipped mechanism and fits no treatment learner | coverage |
| `tests/unit/test_known_node_mechanisms.py` | a two-node SMART exact law returns the truth with every factor declared, with and without declared censoring, in both forms; a perturbed node moves the clever covariate from that node on; a dropped censoring declaration moves the estimate; a declared factor and a learner that returns it give one fit for a modified treatment policy, a held survival design, competing risks and a time-to-event container; a regimen that a declared zero leaves unidentified and the other refusals fire before any learner | coverage |
| the registered [TMLE](method-evidence/known-treatment-mechanism.md), [DR-TMLE](method-evidence/known-mechanism-dr-tmle.md) and [LTMLE](method-evidence/known-node-mechanisms-ltmle.md) studies on declared mechanisms, and the [known-score ATT study](method-evidence/known-score-att.md) for `conditional_form="known_score"`. Every gate passes | accuracy, coverage and calibration at a wrong outcome regression, an estimated-mechanism control, the bootstrap, the variance direction and the rate, paired with R `tmle`, R `drtmle` and R `ltmle` on the same samples | flexible learners; the ATT and ATC against R `tmle` at a wrong outcome regression, where R `tmle` runs a different construction |
| `tests/unit/test_known_mechanism_weights.py` and `tests/unit/test_known_mechanism_weights_longitudinal.py` | a declaration beside weights that tilt it: under `mechanism_law="sample"` the fit returns the tilted-law truth on finite laws for point `TMLE`, `LTMLE`, `SDR`, `IPSI` and the g-formula, with mutation controls for the offset, the training rows and weights, the plan history of a retention and the declared factor; the refusals of the readings that cannot apply fire before any learner | coverage |
| the registered [study of a declaration beside sample-reading weights](method-evidence/known-mechanism-sample-weights.md). Every gate passes | interval calibration of `"sample"` point `TMLE` at three sizes and of `LTMLE` at one, bias at a wrong outcome regression and at a wrong tilt classifier, and the `"target"` reading and a both-wrong fit as controls that must be biased; no comparator | flexible learners, a weight that reads the outcome, a tilt at a later node, more than two arms, missing data and clusters |

A cross-fitted clustered `LTMLE` fit estimates the registered longitudinal targets with the
cluster as the unit, so it adds no registry stem.
[Longitudinal clusters](longitudinal-tmle.md#clusters) states the step. The table gives its
instruments and what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_clustered_cross_fitted_ltmle.py` | whole-cluster folds, grouped inner folds, a held-out cluster unseen by a site-memorizing learner, the cluster-summed variance of every reported and derived estimate, the size term, the $t$ reference, the band and the bootstrap kind. Each check has a mutation control that fails it | coverage, and clustering of a competing-risk fit beyond the exact variance identity |
| `tests/unit/test_clustered_longitudinal_laws.py` | the study law keeps the unclustered truths exactly and carries a within-cluster correlation | an informative cluster size, which the law does not carry |
| the `clustered-cross-fitted-ltmle` and `few-cluster-cross-fitted-ltmle` studies | coverage, SE calibration and an IID control at 100 clusters, paired with R `lmtp`, and the $t$ reference at 20 and 30 clusters | an informative cluster size. `few-cluster-floor-cross-fitted-ltmle` measures always against never at 4 to 19 clusters, and `few-cluster-longitudinal-designs` measures the plan means, the other contrasts and the competing-risks curves of 30 designs at 4 to 39. `few-cluster-longitudinal-msm` measures the working-model coefficients on the same designs |

Repeated stacked point-treatment CV-TMLE likewise has a separate registered
[reporting-policy study](method-evidence/repeated-cross-fitting.md). It reuses the shared CV-TMLE
laws and structural checks under the median report. The point estimate is the median over complete
fold draws. Its variance is the median of each draw's variance plus squared displacement from that
point. zEpid independently implements the same aggregation formula. Its fold training and targeting
construct a different estimator, so the registered full-method equivalence artifact remains empty.

`tests/unit/test_drtmle_crossfit.py::TestTheCanonicalSourceCVContract` pins the last three choices
on 101 rows over folds of sizes 34, 34, and 33; both the equal-fold plug-in and cross-validated
variance are nonzero mutations there. The same module's training-row and longhand cell-mean tests
pin the first choice for both pooled and foldwise reduced fits. This is structural implementation
provenance rather than R numerical parity. It does not establish a published cross-fitted theorem,
and it supplies no corrected fold-aggregation result for `targeting_scheme="fold"` or
`cv_evaluation=True`; both refusals remain pinned in `tests/unit/test_drtmle_fit.py`.

For [difference projections](conditional-effects.md#the-dr-tmle-projection), the
[projection-methods study](method-evidence/projection-methods.md) measured the present fit: the
interval with declared probabilities on a binary and a continuous outcome, and the point with
estimated ones.

The complete-outcome arm-mean alternation defaults to `update_order="drtmle"`, the canonical R-package
sequence; `"benkeser"` names the published six-step recursion. The canonical round refits only
`gr1`/`gr2` after equation (9) and only `qr` after equation (8). The fit-count mutation in
`tests/unit/test_reduction_alternation.py` requires six reduced-column fits per two-arm univariate
round rather than the former twelve, while the theorem, Gateaux, remainder, score, and correction
gates establish that the returned collection still satisfies the estimator identities. The same
module pins both source-specific solve orders. `tests/unit/test_drtmle_fit.py` separately requires
`validate()` to warn, and to preserve that warning through serialization, when equation (10)'s
historical `ill_conditioned` counter is positive despite a passing final score check.

The bivariate alternative is also a construction over these targets. Its acceptance chain
starts at the bivariate remainder representation of Benkeser, Carone, van der Laan and Gilbert
(2017), Appendix A, for the construction that their Section 3.1 cites as Theorem 3 of van der
Laan (2014), and then separately pins the
pinned R source's two-column reduced probability and `(gr-g)/(g*gr)` outcome direction.
Three modules carry it. `tests/unit/test_reduced_regressions.py` uses a finite-support
joint-conditioning tie that fails if either generated design column is replaced by `W`.
`tests/unit/test_reduced_submodel.py` keeps a nonzero deliberate mutation omitting `1/g`.
`tests/unit/test_oracle_reductions.py` injects the exact bivariate conditional expectations with
both primary nuisances wrong, recovers `ey1`, `ey0`, and `ate`, and requires every score and
correction identity to pass. The production cross-fitted fit
and serialization round trip are pinned in `tests/unit/test_drtmle_fit.py`. `gr2` is `NaN` on this
path by design, so accidental use of the absent univariate-only regression cannot silently return
zero. For multiple treatment levels, the pinned R source applies those same branches once per
requested arm. `tests/unit/test_reduced_regressions.py` checks the three arm-specific joint
conditional probabilities against an exact finite-support law, and
`tests/unit/test_multi_arm_collaborative.py` carries a misspecified, nonzero end-to-end witness:
all armwise corrections are present and the score and correction gates pass. This is evidence for
the source's armwise extension; it does not rewrite van der Laan's binary theorem as a multi-arm
one.

Controlled direct effects now add registered repeated-sampling evidence to their exact-law,
Gateaux, remainder, and mutation chain. The
[controlled direct-effect study](method-evidence/controlled-direct-effect-tmle.md) fits both
intermediate levels, distinguishes the outcome-regression half of robustness from the joint
treatment-intermediate-observation mechanism half, and includes one nonzero control for each
mechanism. Its pinned R comparison recodes each requested level to `tmle`'s first result; a frozen
fixture separately records why the native second result is not a valid exact-nuisance comparator.

The stacked CV-TMLE of arm-indexed means and contrasts with missing outcomes is also an estimator
variant over registered targets. `tests/unit/test_arm_indexed_stacked_mar.py` holds its nonzero
witnesses. Each witness builds its value by hand, and a deliberate mutation makes it fail. The
mutations cover the clever covariate, the respondent mask, both inverse factors, the contrast
pairing, the same-row covariance, the band, and the held-out scale. The registered
[stacked arm-indexed missing-outcome study](method-evidence/stacked-arm-indexed-missing-outcome-cvtmle.md)
adds repeated-sampling evidence. It also compares R `tmle` 2.1.1 with the same stitched nuisance
predictions.

The randomized missing-outcome DR-TMLE surface is likewise an estimator variant over those
registered targets. Its acceptance evidence is Díaz & van der Laan (2017), §2.1, equation (6),
Theorems 1–2, and equations (11)–(13), plus `tests/unit/test_drtmle_missing.py`. That module keeps
all five reduced regressions and the separate `D_A`, `D_Delta`, and `D_Y` corrections, with a
nonzero finite-array witness that fails if the treatment correction is silently absorbed into
the observation correction. End-to-end fits require all three correction rows to agree with the
scores actually solved, exercise learned and known-randomization paths, refuse partial guards,
and round-trip the five reductions plus the targeted observation mechanism. A rowwise clever-
covariate identity verifies that treatment and observation are bounded separately before their
product is formed.

The registered
[randomized missing-outcome DR-TMLE study](method-evidence/randomized-missing-outcome-dr-tmle.md)
keeps the outcome-wrong cell as repeated-sampling evidence beyond score identities. Its
observation mechanism is the exact law table, so the conditioning term is zero by construction.
The cell measures the targeting, not one-wrong inference with an estimated mechanism.

The study
also contrasts the empirical correction scores before and after the five-reduction cycle. Its R `drtmle` comparison is limited
to the shared both-correct limit because the package exposes one joint treatment-response
mechanism; numeric agreement is not an acceptance gate for the separate reductions.
Above two arms, the same construction runs once per arm indicator, and the arm estimators are
stacked. The instruments are in the table. The column at the right says what each one cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| exact three-arm law, `tests/discrete_law_mar_multi.py` | the oracle estimate equals the truth and the curve equals the EIF, to `1e-12` | the three correction blocks, which vanish at the truth |
| outcome and observation drifts on that law | each block is nonzero at every arm, the estimate stays exact, and the stored scores equal the reported corrections | a mutation on the treatment side, because the oracle `g` solves every `W`-measurable treatment equation |
| mutation controls on a finite-sample fit | a rolled arm mechanism, a swapped response, and rolled observation and outcome-drift columns each fail the correction check | a sign error in the curve, because a solved block has mean zero either way |
| independent one-indicator reference | each arm's estimate and curve equal a test-local implementation of Steps 1 to 5, under live drift | the two-arm route, which takes one shared tilt |
| [multi-arm missing-outcome study](method-evidence/randomized-multi-arm-missing-outcome-dr-tmle.md) | repeated-sampling coverage, size, power and the simultaneous band at three arms | the five-reduction construction in the R pairing, which uses the composite mechanism of Díaz and van der Laan's page 25; and the estimated-mechanism route `randomized=True`, because every study fit passes known probabilities. The unit tests cover that route |

All of these are in `tests/unit/test_drtmle_missing_multi_arm.py` except the study. The R pairing
covers the both-correct limit only.

**The composite indicator.** An observational missing outcome and a declared missing treatment take
the [composite construction](dr-tmle/theorem.md#observational-missing-data-the-composite-indicator),
for the DR-TMLE variants and for the ordinary TMLE. It is an estimator variant over the
registered arm means and contrasts, and adds no target. The instruments are in the table.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| two exact laws, `tests/discrete_law_composite.py`, at two and three arms | at the oracle factors the estimate equals the truth and the curve equals the EIF to `1e-12`, at every guard, both reductions, and with a `W`-dependent weight. Each witness limit is computed and checked at import | the corrections, which vanish at the truth |
| outcome and mechanism drifts on those laws | the estimate stays exact, `D*_g` is live under the outcome drift and `D*_Q` under the mechanism drift, and the stored scores equal the reported corrections; both drifts together miss | a defect that is exact on a saturated law |
| nonzero witnesses and mutation controls (E5 to E12, E19) | an omitted treatment or outcome observation factor, a renormalized or rolled composite, the two-arm complement form, a treatment factor fitted on every row, a view that masks by `Delta` alone, and a reader of the raw treatment each move the estimate to its computed limit or fail an identity | a defect the mutation list does not name |
| exact reductions (E13, E14) | on complete data at three arms the composite route is the shipped DR-TMLE bit for bit; with `delta=` alone its covariate and its whole TMLE are the shipped missing-outcome ones bit for bit | the two-arm composite, which is armwise where the complete-data route is not; the per-arm reference covers it |
| independent per-arm reference (E18) | each arm's estimate and curve equal a test-local implementation of Benkeser et al.'s steps on `(W, C_a, C_a Y)` under live drift, and a sign mutation in the curve fails it | each arm under both guards together under the outcome drift, where equation (10) has a near-zero covariate and its fixed point is not numerically identified |
| the [observational missing-data study](method-evidence/observational-missing-data-dr-tmle.md), `composite-missing-drtmle` | repeated-sampling coverage, drift robustness, the rate, calibration, size, power, the simultaneous band, the correction cycle, and a complete-case control, at two and three arms; a regime mean and an arm MSM slope on the composite TMLE; R `drtmle` 1.1.2 runs the same construction. The three-arm `low` contrast's both-wrong control uses a drift of its own | partial guards, the bivariate reduction, weights and clusters, which have no coverage cell; the exact laws and the parent studies cover them |
| the [arm-functional study](method-evidence/composite-tmle-targets.md), `composite-tmle-targets` | calibration and bias of every arm mean, difference and ratio of the composite TMLE at two and three arms, with exact nuisances, a wrong outcome regression, and fitted nuisances; the difference and the ratios of arms `low` and `mid` of the guarded DR-TMLE, with one or both nuisances wrong | flexible learners, other sample sizes, and an external implementation of the means or the ratios |

No instrument can detect a violation of the treatment condition, `Y(a)` independent of `Delta_A`
given `(A, W)`. No observed-data check can, because the data hold no outcome of a row whose
treatment is unrecorded under the other arm.

Cross-validated DR-TMLE missing-data compositions are not covered. The data carry a declared
known mechanism, so the bootstrap reads the declared values of each replicate's own rows.
`tests/unit/test_drtmle_missing.py` checks that no replicate fits the treatment learner. An
unguarded `delta=` fit with known probabilities and `cross_fit=False` is a plain TMLE and is
accepted as one. `_FailIfFit` is the witness that the declaration reaches the fit. With
`cross_fit=True`, the same fit is refused at every `guard=`, including `guard=()`.

**Bounding the two mechanisms separately is what the scope label had to learn.** `contract`
measured its truncation witnesses on the treatment mechanism alone. That is blind in exactly the
regime this construction is for. A randomized trial's `g` is flat by design and cannot clip, so a
fit whose `P(Delta=1|A,W)` was pinned on a fifth of its rows was certified `"theorem"`.
`TestTheContractSeesTheObservationTruncations` is now a pair of fits.

One is well-behaved. The second has its observation mechanism pinched while its treatment
mechanism demonstrably is not. It is asserted to leave every pre-existing column inactive, so a
bound-active verdict there can come only from the two new witnesses. The same fixture carries the positivity
report's derived `P(A=a,Delta=1|W)` row, which counted its truncation against a product of floors
the estimator never applies: 1.1% reported against 20.1% actual, with the old rule kept beside it
as the control.

**The exact law alone is not evidence for either construction, and this is worth writing
down rather than leaving to be rediscovered.** Handed the oracle nuisances,
`tests/discrete_law_multi.py` makes every new term vanish: `max|Qr| = 1.9e-17`, `gr2 = 0`
exactly, the mechanism's `epsilon` is `[0, 0, 0]` and the targeted mechanism equals the
initial one to `2.8e-17`. A fit that recovers all five parameters to `2e-15` there has
therefore said nothing about equation (9), the corrections, or the outcome-adaptive design.
Reversing the columns of the targeted mechanism leaves the exact-law assertions,
`score_check()` and `correction_check()` all passing. So each construction carries its own
nonzero instrument:

| construction | instrument | what fails without it |
| --- | --- | --- |
| armwise equation (9) | `test_armwise_mechanism_matches_an_independent_glm_solve`; `brentq` solves `drtmle`'s own `fluctuateG` score equation, arm by arm, sharing no code with the solver | any change to the response, offset, covariate or arm alignment; agreement is to `1e-13` |
| the reported corrections | `test_drtmle_corrections_are_nonzero_and_solved_under_misspecification`; glm nuisances give `max|Qr| ≈ 4e-2`, and the mechanism leaves the simplex | a targeted mechanism that does not move, or an identity that holds only because both sides are zero |
| arm alignment of the exit state | `test_multi_arm_exit_state_solves_each_arms_equation`; it recomputes equation (9) and asserts that a column permutation does **not** solve it | a per-arm quantity read at the wrong arm, which is invisible to any symmetric check |
| `reduced_mechanism_covariate` at `K` arms | `test_multi_arm_reduced_mechanism_covariate_has_the_r_formula` on a nonzero `Qr` | the binary sign convention carried over, which the exact law cannot see |
| the shared `oat` design | `test_oat_fits_the_treatment_model_on_the_arm_specific_qbar_matrix` and `test_oat_recovers_a_mechanism_generated_by_qbar`; a saturated learner on a law where `Qbar(·, W)` is a bijection of `W`, so the fitted `g` must equal `g_0` exactly | zeroing, permuting or substituting the design, none of which any exact-law or field-name assertion detects |
| the per-arm `oat` design | `tests/unit/test_outcome_adaptive_per_arm.py` on `tests/discrete_law_oat.py`, where the per-arm design of arm 0 ties two covariate values that the shared design separates. The tied rows take the pooled projection, the curve equals Theorem 1's row by row and differs from the efficient influence function by more than `1e-3` there. A longhand of the in-sample construction and one of the cross-fitted construction with fixed weights agree to `1e-8` | a design column fed to the wrong arm, a complement taken off the simplex, the observed-arm prediction as the design, one shared coefficient, a block-diagonal covariance, the efficient curve reported in place of Theorem 1's, dropped weights, and in each fold the wrong column, the first column, dropped weights or a stitched out-of-fold design. `TestEachMutationFailsItsCheck` applies each of these 13 mutations by `monkeypatch` and requires its check to fail |
| the per-arm `oat` design with strata and missing data | `tests/unit/test_outcome_adaptive_per_arm_extensions.py`. In-sample and cross-fitted longhands of the factors and the targeting agree to `1e-8`, and so does a longhand of `target_weights=True`. Each stratum point equals a fit on the stratum's rows. The marginal point is the stratum mixture, and its curve is the mixture of the stratum curves plus the mass term. Every arm-and-stratum score is below `1e-8` under the iterative, linear, one-step and weighted fluctuations. On an exact law, the factor product is the cell share of $C_a = 1$ given $q_a$ to `1e-12`. The oracle outcome regression gives the truth and the paper's curve for the arm means and the natural course. The missing-outcome route's covariate equals the composite construction's to `rtol=1e-12` | factors pooled over strata, a dropped observation factor, an observation factor fitted on every recorded row, the full-covariate $\pi(a, W)$ as the observation factor, observation factors fitted on the stitched out-of-fold $\bar Q$, a treatment factor fitted on every row, the recording broadcast from arm 0, arm 0's observation factor broadcast to every arm (which the natural course then reads), a marginal curve without the mass term, a learner fitted on a constant target, dropped weights, the tilt read from the design factor, the shared design treated as per-arm, and a status key that admits these fits. `TestEachMutationFailsItsCheck` applies each of these 14 mutations by `monkeypatch` and requires an assertion of its check to fail |
| selector joint target | `tests/unit/test_ctmle_multi_arm_selector.py`; categorical paths for every selector, explicit component names, and the trace-plus-vector-bias identity | scoring only the first contrast: the nonzero mutation changes the penalty by more than 100 |

The selector uses one shared categorical path. `ey` contributes all `K` arm curves; `ate`,
`rr`, and `or` contribute all `K - 1` reference contrasts. Its pooled cross-validation array
therefore has shape `(candidate, row, component)`, and the penalty sums every component's
variance and squared mean. The finite-support armwise remainder identities in
`test_remainder_multi.py` cover the underlying mean vector and its reference-contrast map;
the ratio targets use the same independently tested delta-method curves as the final report.

The nonzero scientific instruments are now completed by
`tests/unit/test_remainder_multi.py` and
`tests/unit/test_influence_gateaux_multi_collaborative.py`.

The former evaluates every arm's remainder at nuisances that are wrong on purpose,
and takes both DR-TMLE projections from the shipped `reduced_correction_parts` rather than
rebuilding them, against an exactly saturated `ReducedSet` this finite law admits. Its
longhand derivation is kept beside them as an independent oracle, and
`test_the_library_corrections_are_the_longhand_ones` is the assertion that reaches the
library: flipping the sign of either `d_g` or `d_q`, or zeroing one of them, fails the
module. Its OAT entry is a *design-level* boundary. It uses a coarsened `Qbar` whose generated
mechanism cannot be repaired independently of `W`. It is not a check on the shipped OAT
code, which is pinned by `test_oat_fits_the_treatment_model_on_the_arm_specific_qbar_matrix`
in the table above and by the OAT curve check named next.

The latter checks both multi-arm DR-TMLE union-model cells against the complex-step
derivative through real `DRTMLE` fits, and exercises `CTMLE(strategy="oat")` on the regular
exact law where its generated design identifies `W`.

The four registered rows publish replication accounting, truth and comparison verdicts, and
nuisance-regime properties. They also cover root-n ladders and each selector path against one
forced empty path. The reporting-policy rows keep red cells where the evidence does not
support a stronger claim. Registration does not turn an observed limitation into an inherited
binary theorem.

`RieszTMLE` and `RieszLTMLE` (`method="riesz_tmle"`) estimate the registered targets through a
Riesz-representer stage. An analytic fit whose twin is a shipped construction takes that
construction's row, as [the support paragraph](riesz-tmle.md#catalog-refusals-and-evidence) says.
Its four repeated-sampling studies are registered and passed every gated cell. Study rows
`RZ01` to `RZ03` cite `riesz-point`, `riesz-direct` and `riesz-weak-overlap` for a cross-fitted
point fit with the direct representer on the default dictionary and tuning. `RZ04` and `RZ05`
cite `riesz-regimen` for a cross-fitted censored two-node regimen fit with the analytic or the
direct representer under the covariate submodel; a longitudinal Riesz key names the
representer, its dictionary and tuning, the submodel and the fluctuation. The table gives each instrument and what it cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_riesz_exact.py` | on exact finite laws at the oracle nuisances, each stored curve equals the Gateaux derivative of its estimand, for two and three arms and the shift members. The stored stage arrays satisfy the product remainder per arm, and one right nuisance removes the bias. A flipped residual sign, a flipped arm representer and an observed-state plug-in each fail | the truth at a fitted learner, and coverage |
| `tests/unit/test_riesz_parity.py`, `test_riesz_longitudinal.py` | an analytic point fit equals the shipped `TMLE` fit (the covariate submodel, `target_weights=True` for the weighted one, the joint MTP fit for shifts), and an analytic weighted regimen fit equals `LTMLE`, estimate and curve. A constant arm cell breaks parity by design | a direct representer, which has no shipped twin |
| `tests/unit/test_riesz_persistence.py` | a loaded result's stage records rebuild every stored estimate and curve, and a tampered stage array, estimate or curve is refused | whether the stored arrays came from a good fit |
| the registered [point union-model study](method-evidence/riesz-point.md) | the bias of the arm means, ATE, RR and OR when either the outcome GLM or the representer is wrong, analytic and direct, with both-wrong controls; the coverage floor with a wrong outcome GLM; control-variate calibration of both representers with a plug-in-only control; and the direct fit's separation from a dictionary that misses the representer. It has no comparator | other laws and dimensions, a learner other than the GLMs it fitted, the direct interval under a wrong outcome GLM, and weights, clusters, repeats or missing data |
| the registered [regimen study](method-evidence/riesz-regimen.md) | the bias of two static regimen means, a dynamic regimen mean and the static contrast over two nodes with censoring, analytic and direct, with both-wrong controls, and control-variate calibration of both representers with a plug-in-only control. It has no comparator | longer horizons, survival or repeated outcomes, the direct arm under a wrong outcome GLM, and weights, clusters or repeats |
| the registered [weak-overlap study](method-evidence/riesz-weak-overlap.md) | that `Tails.extreme` fires under severe overlap and stays quiet under moderate overlap for both representers, and the moderate-overlap coverage floor of the ATE. It has no comparator | coverage under weak or severe overlap, which it reports with no verdict, and other laws and sizes |
| the registered [direct-representer study](method-evidence/riesz-direct.md) | the bias of the ATE on three laws and of a smooth policy mean at n = 1,000 to 4,000 beside the `FLEX` sieve outcome fit, control-variate calibration at n = 4,000 with a plug-in-only control, root-n contraction of the spread and the reported SE, and the learned representer's error level against an additive dictionary that misses it. It has no comparator | more than two continuous covariates, a capped or piecewise policy (reported), weights, clusters and repeats; and at these sizes its control-variate SE ratio sits below 1, from 0.949 to 0.987 |

## Targeting and fitting options

The options `step_bound=`, `step_search=` and `iterate=` have no registered study.
`patience=` has the registered study
[patience on the cross-validated C-TMLE path](method-evidence/option-patience.md), which backs
row `C12.greedy` and shows why a pre-ordered path falls outside the comparison. `isotonic=True` on
`LTMLE` has the registered study
[binding isotonic projection of a survival curve](method-evidence/isotonic-binding.md), which
measures the interval at a level the projection moved and adds that evidence to row
`G31.isotonic`.

For `treatment_adjustment=`, the
[restricted treatment study](method-evidence/option-treatment-adjustment.md) checks ATE
interval calibration on a binary law under the restriction, in sample and stacked.
Both fits request the arm means, but only the in-sample primary analysis reports their
coverage.

The [per-arm study](method-evidence/option-outcome-by-arm.md) checks ATE calibration
with `outcome_by_arm=True`. Its primary checks also measure coverage for both arm means on
the binary law in sample. Neither study measures ratio intervals or stacked mean intervals.

The stopping rules `stopping="scaled_var"` and `"sample_size"` have the registered studies
[stopping rules on point TMLE](method-evidence/option-stopping-point.md) and
[stopping rules on LTMLE](method-evidence/option-stopping-ltmle.md), which measured rows `T52` and
`G55`. On point TMLE the continuous in-sample rows of `T52` and `T53` lack declared bounds,
so [unseen extremes can affect coverage](inference.md#rare-outcomes-in-point-tmle).
A fluctuation coefficient is
zero at the truth, so an exact-law check cannot see a stopping rule or a step. Each option
therefore rests on a hand computation, a nonzero witness and a deliberate-mutation control. The
Python tests below gate the change.

| part | exact test | witness | mutation controls |
| --- | --- | --- | --- |
| `iterate=` | `tests/unit/test_best_iterate.py` replays $k^*$ steps of an oscillating fixed-step walk on raw columns. `best_iterate` equals $k^*$, and ties take the first iterate, or the last on the one-step path | $k^*$ differs from the last iterate, and the estimates differ by more than $10^{-6}$ | report $k^*+1$, rank by the relative statistic, include iterate 0, `<=` for `<` |
| `stopping=` thresholds | `tests/unit/test_stopping_rule.py` computes $n_u$, the span, $\mathrm{sd}_j$ with `ddof=1`, the arm curve and the per-unit sum by hand, on a clustered continuous fixture | the one-step estimate under `sample_size` differs from the full walk by more than $10^{-6}$ | rows for $n_u$, no span, uncapped $\log n$ at $n_u = 30{,}000$, a score column on an arm column, `ddof=0` |
| `stopping=` report | `tests/unit/test_stopping_rule_report.py` checks the pinned lines, the coverage floor against `scipy.stats.norm` and the dependence that attains it, `residual_se` and `rule_bound_se` by hand | a fit that met its rule passes above the default bar. A fit that missed it fails below the bar | `rule_bound_se` as $\sqrt{2}\,c$, a dropped second-arm weight, a verdict read at the `relative` bar, a floor printed for a contrast |
| `stopping=` interval | `tests/unit/test_rule_widened_interval.py` checks $\hat\psi \pm (z\,\mathrm{se} + \lvert r_n\rvert)$ on the inference scale for an arm mean, a difference, a ratio, a t reference, `DRTMLE` and two longitudinal parameters, and the p-value that inverts it. On a bounded binary mean the logit-scale half-width is $(z\,\mathrm{se} + \lvert r_n\rvert)/(\hat\psi(1-\hat\psi))$ | a one-step `scaled_var` walk leaves a residual above $10^{-3}$ SE, and the interval is wider than the plain one by exactly $2\lvert r_n\rvert$. Under `sample_size` with the outcome in small units the residual exceeds one SE | a margin of zero, the margin added on the reported scale, the margin added unscaled on the logit scale, every fit widened, a derived contrast that drops the flag |
| `stopping=` alternating exits | `tests/unit/test_stopping_rule_engines.py` recomputes the outcome ratio by hand at every round of `DRTMLE` (both orders), the missing-outcome loop and point IPSI | the reported relative score exceeds `tol`, so the shipped exit could not fire. The restated and the solver's ratio differ by 0.78 under `benkeser` | an exit that reads the relative score or the solver's ratio, an outcome entry that drops the ratio, a restatement that keeps old thresholds |
| `stopping=` per node | `tests/unit/test_stopping_rule_longitudinal.py` computes each node's threshold and ratio by hand | a crafted node where the shipped test takes 3 iterations and the rule takes 1 | no cluster code, no span, no MSM tile |
| `step_bound=` | `tests/unit/test_step_bound.py` compares each step and the whole path with an exact walk written from `tmle3` (bisection on the analytic slope), at $10^{-10}$, and every longitudinal node. `tests/unit/test_hazard_step_slope.py` compares the hazard walk's slope with differences of the walk loss | the first bounded step is below the Newton step. A fit unconverged at `max_iter` moves the estimate | un-normalised $Hs$, reversed direction, the bounded loss search, a loose root tolerance, upper bound $2\delta$, Newton direction, unweighted loss; for the hazard slope, an ignored clip, a shift without the top rate, a left-sided tangent, a bounded node without its scale, unit weights, a dropped full cell, a lost empty-cell hold |
| `one_step`, `stopping=`, `step_bound=` and `iterate=` on [columns the user codes](point-treatment-tmle.md#columns-the-user-codes) | `tests/unit/test_projection_basis.py` and `test_projection_basis_longitudinal.py` compare the first steps, the ratios and the thresholds with a `numpy` reference, and the fits at several codings within $10^{-6}$ of a standard error. The solved one-step fit equals the Newton fit. For bounded projections, `"best"` keeps the passing step or, if none passes, the first minimum of the information norm | a two-step MSM passes `scaled_var` only at step 2 although step 1 has the smaller information norm. On arrays with a 2% feature the raw relative score ends the walk at another fit for each coding. A `scaled_var` walk on a hazard whose risk varies with the modifier ends at another ratio when the curves are centred by cell | restoring step 1, always taking the last step, the identity or a diagonal for the metric, no $q(1-q)$, the raw norm or the raw sum of the score, a rule or an exit that reads `tol`, the information in `sample_size`, no column scaling under `target_weights`, a flag lost in a fold, a dose model or a node, a hazard matrix rebuilt at the current state, a ridge on the raw columns |
| `outcome_by_arm=` | `tests/unit/test_outcome_by_arm.py` compares per-arm predictions with a hand fit at $10^{-12}$ at four sites. `tests/unit/test_option_outcome_by_arm_witness.py` returns the truth at $10^{-10}$ on an exact finite law with a wrong mechanism. The [study](method-evidence/option-outcome-by-arm.md) checks interval performance. Only the training tests and exact witness can detect a fit that ignores the option | an $A \times W$ interaction law, where per-arm and pooled predictions differ by more than $10^{-3}$, and the pooled fit's error on the exact law exceeds $10^{-3}$ | swapped arm models, a mask without the arm, the observed arm read for a shifted arm, the option ignored in the nuisance fit |
| `patience=` | `tests/unit/test_patience.py` compares the counter with a transcription of the R loop, and the lazy path with the eager path. `tests/unit/test_option_patience_witness.py` fits samples of the laws of the registered study [`option-patience`](method-evidence/option-patience.md), and checks that a greedy fit with patience lands on `C12.greedy` | a law whose global minimum lies past the stop changes `selected`. A stopped greedy path returns the whole path's estimate, and an ordered path stopped before a confounder misses the truth by more than three SDs | `>=` for `>`, no reset on a tie, a counter that never stops, the last scored candidate selected |
| `treatment_adjustment=` | `tests/unit/test_treatment_covariates.py` and `test_treatment_covariates_collaborative.py`. Exact-law witnesses reproduce $-1/75$ and $-0.0138815$ at $10^{-10}$, and a spy learner sees $W_g$ at every site. `tests/unit/test_option_adjustment_witness.py` checks the exact-law limit of the registered study [treatment-mechanism covariates](method-evidence/option-treatment-adjustment.md) against fits with its learners at $10^{-10}$ | the arm-1 error exceeds $10^{-3}$ when the restriction fails | fit $g$ on the full set, and in C-TMLE the pool, the preorder, the lasso design and the learners names |
| `hazard` rules | `tests/unit/test_hazard_targeting_rules.py` computes each threshold by hand from the reported influence curves. A rule stops at its first iterate that meets it, and a per-horizon `best_iterate` equals the fit capped at that iterate | the one-step walk under a rule stops before the shipped walk and moves an estimate by more than $10^{-8}$ | a walk capped one step short misses the rule |
| `node_bounds=` on hazards | `tests/unit/test_hazard_node_bounds.py`. On the exact laws, bounds that hold the truth return it, and a mixed competing-risk fit solves every score | on `make_point_survival(n=300, seed=3)`, the bound $(0.02, 0.2)$ at node 2 clips 32% of the initial hazards and moves an estimate by more than $10^{-4}$ | the step without its scale, a scale of $u_j$ in place of $u_j - l_j$, a reversed bounded step, and softmax initial logits at a bounded node. In the per-horizon fallback fit, an information without its scale or its variance, a bounded node in the free block, and an outcome not rescaled to $[0, 1]$ |
| `node_bounds=` on the iterated mean | `tests/unit/test_longitudinal_node_bounds.py`. On the exact laws, bounds that hold the truth return it to $10^{-10}$. Bounds that bind keep $Q^*$ inside them with a score below $10^{-9}$ | on a finite sample with estimated mechanisms, the unbounded regression leaves the bounds, and the estimates differ by more than $10^{-4}$ | an inverted map, the bounds of node $t$ applied at node $t - 1$, a skipped root check |
| `ratio_trim=` | `tests/unit/test_longitudinal_ratio_trim.py` computes every entry, the threshold, the trimmed product and every clever covariate by hand on the two-node SMART law. `tests/unit/test_option_ratio_trim_witness.py` fits the quadrature form of the study law at the law's quantile: with correct outcome regressions the trimmed fits return the truth at $10^{-8}$. The registered study [ratio trimming](method-evidence/option-ratio-trim.md) measures the point estimate | with every factor known, the untrimmed fit returns the truth, and the trimmed fit moves away from it. With a W-blind outcome regression the trimmed LTMLE limit misses by the trim remainder at $10^{-8}$, more than 0.01, and the untrimmed limit returns the truth | a trim of the cumulative ratio, a quantile without the zeros, a per-fold trim, a dropped censoring factor, a zero entry by "followed through $t$", a clever covariate without the trim, a node-1 trim not carried to node 2 |
| `ratio_trim=` on hazards | `tests/unit/test_longitudinal_ratio_trim_hazard.py` computes the held weights, the level and path slot weights and every engine's trimmed records by hand, at a threshold below one so every node's factor is capped; a fit whose trim binds for no regimen returns the untrimmed fit bit for bit. `tests/unit/test_option_ratio_trim_hazard_witness.py` fits the quadrature form of law LH: with correct hazards the trimmed fits return the truth, and each regimen reaches its declared limit alone or beside the others. The registered study [ratio trimming on the hazard LTMLE](method-evidence/option-ratio-trim-hazard.md) measures the point estimate | with W-blind hazards the trimmed limit misses by the hazard remainder at $10^{-8}$ and the untrimmed limit returns the truth; the trim moves a counterfactual arm's weight | a cumulative trim, a node-1 trim not carried to later nodes, a cap at node 1 alone (both algorithms), a cap at the observed arm alone, a dropped future policy mass on a path slot, a shared walk across regimens, a trim dropped from the engine |
| `markov_order=` | `tests/unit/test_longitudinal_markov_order.py` checks the columns of each design for $T = 4$ and $k \in \{0, 1, 2\}$. `tests/unit/test_option_markov_order_witness.py` returns the truth at $10^{-8}$ from weighted fits on the quadrature form of the study law. The registered study [Markov-order windows](method-evidence/option-markov-order.md) measures the interval | on a three-node law whose nuisances read the order-1 window, order 1 returns the truth and order 0 does not. On the four-node study law the order-0 fit misses the ATE by more than $10^{-3}$. On a three-node held law whose retention and outcome read the held treatment, order 0 returns the truth at $10^{-10}$ for `LTMLE` and `SDR` with either family right, `SequentialGComputation` and `SequentialIPW`, under a static plan, a rule and a policy | a window one node short, a dropped rule block, an outcome arm window that starts at $t-k$, a mechanism arm window that starts at $t-k$, a window that drops the held treatment |
| `hazard_pooling="pooled"` | `tests/unit/test_longitudinal_pooled_censoring.py` and `tests/unit/test_hazard_pooled.py` compare the stacked rows and the predictions with a hand-fit pooled regression | a time-trend law on which the pooled and per-node hazards differ, and the pooled fit solves its score | a dropped time column, the rows after the event kept in the stack |

The [node-bounds study](method-evidence/survival-node-bounds.md) adds repeated-sampling evidence for
`node_bounds=` with `hazard_pooling="pooled"` on a held survival design. Its 15 gated cells pass,
for the iterated-mean fit and the hazard fit. On the hazard fit the bounds rarely bind. The
estimate moved on 10% of the draws, so the study reports that witness and does not gate it. Its
12 paired cells against `survtmle` 1.1.1 pass. The registered study
[ratio trimming on LTMLE and SDR](method-evidence/option-ratio-trim.md) measures the point
estimate of `ratio_trim=` (study rows `G56`), and
[ratio trimming on the hazard LTMLE](method-evidence/option-ratio-trim-hazard.md) the point
estimate on the hazard path (study rows `G65`, each plan's risk at the last visit), and
[Markov-order windows on LTMLE](method-evidence/option-markov-order.md) the interval under
`markov_order=` (study row `G57`).

The R comparators of the seven options named first have scripts, a registry and a self-test in
`tests/canonical/option_fixtures/`.
The local Study queue ran the four scripts in the pinned images. Each JSON file records the
checksum of its script. `tests/unit/test_option_fixtures.py` compares each file and ties the label
in the table to the registry.

| fixture | comparator | parts | status |
| --- | --- | --- | --- |
| `tmle3_updater.json` | `tmle3` `tmle_TSM_all()` with `sample_size`, `scaled_var`, `constrain_step` and `use_best` updaters | `stopping=`, `step_bound=`, `step_search=`, `iterate=` | exact tests and R parity |
| `drtmle_stratify.json` | `drtmle(stratify = TRUE)` and `stratify = FALSE` | `outcome_by_arm=` | exact tests and R parity |
| `ctmle_patience.json` | `ctmleDiscrete(preOrder = TRUE, patience = 2)` and `patience = FALSE` | `patience=` | exact tests and R parity of the option |
| `ctmle_wg.json` | `ctmleDiscrete(Wg = W[, c(1, 3)], preOrder = TRUE)` | `treatment_adjustment=` | exact tests and R parity of the option |

The two `ctmle` rows compare the option, not the whole fit. A transcription of `ctmleDiscrete`,
`tests/canonical/option_fixtures/r_ctmle_discrete.py`, must reproduce every R number in the two
files. The package must then stop where R's counter stops on the package's own scores, and keep
R's candidate pool. R's discrete path differs from the package in two ways that the options do not
touch. [Candidate sequences](collaborative-tmle.md#candidate-sequences) lists them.

The declared differences from the comparators are D4, D7 and D7b.
[Stopping rules](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate) and
[patience](collaborative-tmle.md#patience) state them.

`ratio_trim=`, `markov_order=` and `hazard_pooling="pooled"` have R parity fixtures in
`tests/canonical/longitudinal_option_fixtures/`, printed in the pinned images by the local Study
queue and compared in `tests/unit/test_longitudinal_option_fixtures.py`.

| fixture | comparator | option | compared |
| --- | --- | --- | --- |
| `lmtp_trim.json` | `lmtp` 1.5.4 `trim()` on a fixed matrix, and a two-fold `lmtp_tmle(mtp = FALSE)` at `.trim = 1` and `.trim = 0.9` | `ratio_trim=` | threshold and trimmed matrix to $10^{-15}$; the zero pattern of the per-node ratios exactly |
| `lmtp_history.json` | `lmtp` 1.5.4 `LmtpVars$history()` for $T = 4$ and $k \in \{0, 1, 2, \infty\}$ | `markov_order=` | the mechanism and outcome-regression column sets |
| `survtmle_pooled.json` | `survtmle` 1.1.1 `glm.ctime` per visit and as `trt + W1 + W2 + t` | `hazard_pooling=` | retention at every at-risk row to $10^{-6}$ |

Two conventions are declared, not matched. The outcome regression's arm blocks under
`markov_order=k` start at $t-k-1$, as the mechanism's do, and `lmtp`'s outcome history starts
them at $t-k$, so the package's design holds one more arm. The survival comparison declares node
1's retention known, as `survtmle` sets $G_{dC} = 1$ at the first visit, and a declared-known
node stays out of the pooled censoring fit.

## Longitudinal estimands outside the target registry

`LTMLE` parameters are indexed by regimen, horizon, and sometimes cause rather than by a
`Target`, so they do not belong in the registry-gated table above. They have their own
bidirectional oracle gates in the named Gateaux modules; this table makes the parallel
evidence structure explicit.

| longitudinal variant | parameter and EIF oracle | nonzero or mutation witness | canonical implementation witness | not covered |
| --- | --- | --- | --- | --- |
| end-of-study, static and dynamic regimens | `tests/discrete_law_longitudinal.py`, `tests/unit/test_influence_gateaux_longitudinal.py` | dynamic-rule arm evaluation and dropped-censoring mutations in the Gateaux module; exact-fold and held-out-prediction checks; the pooled cross-fitted targeting longhand and its four mutations in `tests/unit/test_pooled_longitudinal_targeting.py`; loss/design decomposition in `tests/unit/test_longitudinal_msm_submodel.py`; the node-threshold witness in `tests/unit/test_regimen_rule_declarations.py`, where a threshold at the sample mean of a continuous covariate reports 0.775 of the exact standard error | registered ordinary R `ltmle` 1.3-0 study, and a separate registered cross-fitted study against pinned R `lmtp` 1.5.4 with the mechanism supplied to both. That version fits a training-fold fluctuation, so the cross-fitted paired verdicts compare two constructions | no observation weights or time-respecting splits, and `variance.method="ic"`; cleverly's IC-only standard errors do not implement R's default robust truncation-aware variance; a learned rule, which the `LearnedRegimen` row covers |
| categorical treatment nodes, static and dynamic regimens | `tests/discrete_law_longitudinal_multivalue.py`, `tests/unit/test_influence_gateaux_longitudinal_multivalue.py` | nonzero quadratic remainder, third-arm probability and dynamic-rule mutations, exact-fold support checks, and the arm-encoding witness in `tests/unit/test_sequential_design.py`; exact-mechanism, design-column, and comparator-transcription gates in `tests/unit/test_categorical_ltmle_method_study.py`; string-label end outcome, censoring, MSM, survival, and competing-risk fits in `tests/e2e/test_ltmle_multivalue.py`; the pooled-targeting longhand on a categorical dynamic-rule fit in `tests/unit/test_pooled_longitudinal_targeting.py` | registered ordinary and five-fold studies against pinned R `lmtp` 1.5.4; both receive exact assigned-arm probabilities, and the cross-fitted row receives identical rowwise folds | deterministic categorical regimens only; no censoring, missingness, continuous dose, weights, clusters, fold repeats, survival, or competing risks. The default band of each registered fit is red in the [default-band study](method-evidence/default-simultaneous-bands.md) |
| known stochastic categorical policies | `tests/discrete_law_longitudinal_policy.py`, `tests/unit/test_influence_gateaux_longitudinal_policy.py`, on mixed plans, a partial-support policy, and the survival, competing-risk and weighted laws | the policy witnesses and mutations M1 to M9 in the Gateaux module, including the targeting witness under a misspecified initial fit, the one-hot bit identity and the recorded-randomizer projection; the pooled cross-fitted longhand in `tests/unit/test_pooled_longitudinal_policy_targeting.py`, with a per-fold fluctuation, an observed-arm fold carry and moved per-level blocks as its mutations; refusals and replay in `tests/unit/test_longitudinal_policy_plumbing.py` | the registered study `stochastic-categorical-ltmle` pairs the in-sample fit with pinned R `lmtp` 1.5.4 through `tests/canonical/lmtp_policy_adapter.R`, which replicates each unit four times. [The study](method-evidence/stochastic-categorical-longitudinal-tmle.md) passes 10/10 truth tests, 5/5 paired tests and 30/30 cells. Its power cell runs at n = 10,000, where its exact power is 0.9004, and rejects at 0.9113 | a false `"known"` declaration, which no code can see; a policy that reads the natural value $A_t$ or depends on $P$; no repeated-sampling cell for weights, clusters, competing risks or a continuous outcome |
| absorbing survival curve | `tests/discrete_law_survival.py`, `tests/unit/test_influence_gateaux_survival.py` | the `t-1` risk-set mutation and end-of-study reduction in `tests/e2e/test_ltmle.py`; exact-fold, held-out-prediction, and registered survivor-only controls; the pooled-targeting longhand on a survival fit in `tests/unit/test_pooled_longitudinal_targeting.py` | registered ordinary R `ltmle` 1.3-0 study across both horizons, and a separate registered cross-fitted study against pinned R `lmtp` 1.5.4 | no time-respecting splits, active truncation, observation weights, or competing events. The one-plan curve band and the band over all ten parameters pass |
| repeated outcome means over horizons | `tests/discrete_law_repeated.py` (a binary law and a three-value law), `tests/unit/test_influence_gateaux_repeated.py`. For `SDR`, E1 compares the g-formula and its complex-step Gateaux derivative with the fit. E2 and E3 use `W`-only regressions with declared mechanisms. E2b uses a mixed pattern. For `IPSI`, E5 compares the tilt functional and its complex-step Gateaux derivative with the fit | the reduction to the end-of-study fit of the truncated panel over the compositions in `tests/unit/test_repeated_outcome.py` for `LTMLE`, `SDR` and `IPSI`. An `IPSI` composition that the end-of-study fit refuses raises the same message. A plan with an odds tilt refuses in `SDR` with the end-of-study message. Ten mutations fail these tests, among them the absorbing seed, a history without $Y_s$ and one seed at $Y_T$. `tests/unit/test_repeated_outcome_container.py` and `tests/unit/test_repeated_outcome_subclasses.py` hold the saturated and trend working models, the pooled scale and the subclass refusal. For `SDR`, E2 shows that the correction carries the whole gap of the `W`-only plug-in. E2b checks sequential double robustness (Lemma 4). Eleven mutation controls in `tests/unit/test_repeated_outcome_sdr_mutations.py` include the dropped correction, a correction scaled by 0.9 and the dropped censoring factor. For `IPSI`, E6 checks single robustness and E7 the missing double robustness. Eleven mutation controls in `tests/unit/test_repeated_outcome_ipsi_mutations.py` include the dropped mechanism term, the dropped dropout factor and weights through the last node. E8 checks the joint band | the registered study `longitudinal-repeated-outcome` checks each horizon against exact truths. It pairs with R `ltmle` 1.3-0 on the prefix through $Y_h$ on the same draws ([agreement](method-evidence/repeated-outcome-longitudinal-tmle.md#agreement-with-the-canonical-implementation)). The study adds targeting, full-history and exact-limit controls. The registered study `longitudinal-repeated-ipsi` checks the `IPSI` curve against exact truths, with no comparator, and adds single-robustness, absorbing-reading and history-free controls. The registered study `longitudinal-repeated-sdr` checks the `SDR` curve against exact truths and passes all 123 property rows. Its pairing with R `lmtp` is pending | recurrent-event counts; a full-refit bootstrap with coverage |
| competing-risks cumulative incidence | `tests/discrete_law_competing.py`, `tests/unit/test_influence_gateaux_competing.py` | mutation from all-cause to cause-specific survival in the Gateaux module; a separate finite-sample all-cause risk-set control; one-cause reduction in `tests/e2e/test_ltmle.py`; the pooled-targeting longhand on a competing-risk fit in `tests/unit/test_pooled_longitudinal_targeting.py` | registered ordinary and five-fold studies against pinned R `lmtp` 1.5.4; both use misspecified outcome regressions, exact mechanisms, and a nonzero targeting witness | two causes, two nodes, and one fixed split; no active truncation, learned-mechanism parity, weights, clustering, or eliminated competing event |
| risk under eliminated competing events ([eliminated competing events](longitudinal-tmle.md#eliminated-competing-events)) | `tests/discrete_law_point_survival.py` with `eliminate=`, read by `tests/unit/test_eliminated_competing_law.py`: Young et al.'s g-formula (23) and its Gateaux derivative on iterated-mean and hazard `LTMLE`, `SDR`, both `SequentialIPW` normalizations, `SequentialGComputation` and `ParametricGFormula`, with and without `L2`, and on `tests/discrete_law_competing.py` with a treatment at each node for iterated-mean `LTMLE` and `IPSI` | the eliminated risk differs from the total-effect incidence by more than 0.01; dropping the competing factor, counting the prevented cause twice, dropping the IPW block and the other within-node order each move the curve or the estimate; a competing learner that reads no covariate moves the curve; the no-death and hand-built-composite reductions | R `lmtp` 1.5.4 with a composite censoring column (censoring or death) on the one-fold time-varying scenario, every estimate and standard error within $10^{-6}$; its saturated fluctuations are inert, so the pairing reads the recursion and influence curve. The registered study [eliminated competing events](method-evidence/eliminated-competing-events.md) measures repeated sampling | weights, clusters, flexible learners, and more than one prevented or remaining cause |
| separable effects on competing events | `tests/discrete_law_point_survival.py` (`PointLaw.separable`), read by `tests/unit/test_separable_effects_law.py`: Stensrud et al.'s identification (8) with censoring (10) and its complex-step Gateaux derivative, against the factor-wise hazard `LTMLE` estimate and curve | each separable risk differs from both static risks; equal levels give the static incidence; the other within-node order moves the estimate; one coefficient shared by both factors loses the robustness; a wrong death hazard or a wrong relapse hazard is corrected by the targeting, through each of its walk, iterative and Newton phases, and both wrong miss the truth | none located. The registered study [separable effects](method-evidence/separable-effects.md) measures repeated sampling in sample and with two folds | covariates after baseline (refused: no influence curve), more than two causes, weights, flexible learners, and a theorem with rate conditions |
| collaborative selection of a risk curve (`SurvivalCTMLE`, [time-to-event outcomes](collaborative-tmle.md#time-to-event-outcomes)) | the hazard `LTMLE` curve at the selected candidate: `tests/unit/test_survival_ctmle.py` check 1 equals the full candidate to `_run_hazard` at `rtol=0`, check 10 equals the reported curve to `hazard.influence` at the selected state, and check 7 recovers the truth of a finite law laid out with probability weights by the one-step value | the censoring model at the observed treatment, the untargeted loss, the dropped penalty, four penalty mutations, the loss's last node off by one, the missing clip, the order $G_{k-1}$, and permuted validation events (checks 1 and 3 to 8); a scripted greedy table with a tie, a restart and a forced move | none; no implementation was released. The reporting study [collaborative TMLE of a risk curve](method-evidence/survival-ctmle.md) measures the points in repeated sampling at the paper's laws | repeated sampling, intervals (points only under F18), weights, cross-fitting |
| drift-corrected survival risk (`SurvivalDRTMLE`, [time-to-event outcomes](dr-tmle/theorem.md#time-to-event-outcomes)) | finite laws in `tests/unit/test_survival_drtmle.py`: on the exact law every drift term is zero; with the hazard wrong the remainder minus the mechanism drift terms is second order when the mechanism keeps its index's level sets, and with the mechanisms wrong the remainder minus the hazard drift term likewise; an independent plain-loop implementation matches the engine to $10^{-10}$ | the sign of $D_R$, the sign of the $e_R$ sum, the index of the $e_A$ term and the $e_A$ regression each turn the identity first order; a level-set-breaking error leaves a first-order term; `guard=()` equals hazard `LTMLE` at `rtol=0`; declared factors are held and their residual regressions zeroed; the product floor binds with its mutation | none located. The registered study [drift-corrected survival TMLE](method-evidence/survival-dr-tmle.md) measures repeated sampling at ten folds | competing risks, time-varying treatment, flexible learners beyond descriptive cells, weights and a comparator |
| continuous-time competing risks (`ContinuousSurvivalTMLE`, [continuous-time survival](continuous-time-survival.md)) | the two-cause `PointLaw` of `tests/discrete_law_point_survival.py` with arms 0 and 1, read by `tests/unit/test_continuous_survival.py`: the saturated fit equals the g-formula and takes no step; the engine's influence curve equals the complex-step Gateaux derivative of the law's risk; targeting a wrong hazard reaches the truth; the incidences and the survival add to one along the walk; the restricted mean time lost equals its Gateaux derivative, a weighted sum of the risks', in `tests/unit/test_continuous_survival_functionals.py`; the predictable-variation covariance of the switched variance equals the influence curve's second moment, in `tests/unit/test_continuous_survival_variance.py`; with one cause and with three, on an exact law of any number of causes, the influence curve equals its Gateaux derivative, the predictable variation equals the curve's second moment, the walk reaches the truth, and the log-likelihood's path derivative equals the score norm, in `tests/unit/test_continuous_survival_causes.py` | each censoring mutation and an exponential survival break the curve; tilting only the received arm, as `concrete` 1.0.5 does, and freezing the other cause each keep the bias of a wrong hazard; pairs that reach the survival floor are held for one step and the walk converges; dropping $W(u) F_j(u)$ moves the weighted direction off its sum over grid points, and a restricted mean left out of the direction keeps its score and its bias; dropping the multinomial square, the left limit of the survival, one arm's martingale block or the off-diagonal entries breaks the variance identity; with three causes, freezing the third cause's tilt keeps the bias, a survival or cross term without it breaks the sum or the variance identity, and a shared term of the direction without it misses the score norm | none located. The registered studies [continuous-time survival TMLE](method-evidence/continuous-time-survival.md) and [continuous-time survival restricted means and risk ratios](method-evidence/continuous-survival-functionals.md) measure repeated sampling at ten folds, the second with one restricted horizon at the last target time; [continuous-time survival switched variance](method-evidence/continuous-survival-variance.md) gates the default switched standard error on five further laws and sets its study thresholds; [continuous-time survival with one and three causes](method-evidence/continuous-survival-causes.md) gates the default fit with one cause and with three | four or more causes, one or three causes below 1,000 units or with a restricted horizon, fewer than 500 units, a `variance_rel_sd` above 0.246, times by which fewer than 40% of the events have happened, restricted means at a restriction time by which fewer than 67% have happened, several restricted horizons or one past the last target time, the risk ratio of a fit without restricted means, flexible learners, positivity failures and a comparator. |
| continuous-time longitudinal risks (`ContinuousLongitudinalTMLE`, [continuous-time longitudinal TMLE](continuous-time-longitudinal.md)) | laws PL and PL2 of `tests/discrete_law_continuous_longitudinal.py`, passed by weight, read by `tests/unit/test_continuous_longitudinal_exact.py`: saturated fits equal the g-formula and the Gateaux derivative for static regimes and a rule, the fit at the cap equals the capped risk and its derivative, and the share past the cap equals its g-formula; against the discrete-time hazard `LTMLE` on its law (M), estimates and influence curves agree | each score term, the guard, the order rule, the treatment factor at every visit, the censoring weight, the slot, the continuation at counterfactual visit times, the soft-outcome chain, the floor, the rule at decision visits, the non-followers and the slot-weight tilt each have a mutation that breaks the exact check; a pooled treatment model misses the efficient influence curve on a law whose baseline and visit mechanisms differ | none located. The registered study [continuous-time longitudinal TMLE](method-evidence/continuous-time-longitudinal.md) measures repeated sampling at ten folds, with double robustness and two calibration rows | one law; one or three or more causes, fewer than 1,000 units, an in-sample fit, flexible learners, a `variance_rel_sd` above 0.224, event shares outside the study range of 9.2% to 24.4% (the caution uses [fewer than 10 events](continuous-time-longitudinal.md#event-counts-and-study-conditions)), fewer than 49 followers, a share past the cap above 0.189, risk ratios, the band, policies other than static levels and declared rules, and a comparator. |
| one baseline treatment held over survival nodes | `tests/discrete_law_point_survival.py`, `tests/unit/test_point_survival_law.py`, on one cause, two causes and an `L2` node, with three arms | the held = copied-column identity at one fold, and a penalized learner whose copied factor is not one, in `tests/unit/test_point_survival_mutations.py`; per-node rule re-evaluation, a swapped cause map and a shrunk third arm as mutations; the time-to-event converter against the wide held fit, with floor binning and the censor-first map as mutations, in `tests/unit/test_time_to_event_input.py` | the registered study `point-treatment-survival` pairs the fit with pinned R `survtmle` 1.1.1 on a survival and a competing-risk law; `point-treatment-survival-crossfit` measures the five-fold fit with no comparator. Both publish under `reporting`, each with one calibration cell red under `X13-finite-sample` | a continuous time model, hazard-based or monotone targeting ([hazard-based survival targeting](longitudinal-tmle.md#hazard-based-survival-targeting)), and `survtmle`'s `bounds=` |
| held end-of-study outcome after several censoring nodes | `tests/unit/test_point_end_of_study_law.py` on the end-of-study law of `tests/discrete_law_point_survival.py`, with and without `L2` | the held = copied-column identity; the identity with point TMLE with `delta=` and $\Delta = C_1 C_2$ to $10^{-12}$ in estimate and curve; and an event only at the last node reproduces the held mean | the identities above carry the shipped end-of-study evidence; the `end_of_study` calibration cell of `point-treatment-survival` adds repeated sampling | `msm=` on a held design has the saturated identity of `tests/unit/test_point_survival_law.py` and no repeated-sampling cell |
| a known stochastic policy or a modified treatment policy at a held node 1 | `tests/unit/test_point_policy_mtp.py` on `tests/discrete_law_point_survival.py` with censoring | the one-hot policy equals its rule bit for bit; the MTP equals identity policies on copied columns; a mutation that makes the identity nodes policy nodes fails the Gateaux check | the registered study `point-treatment-survival-policies` pairs both with pinned R `lmtp` 1.5.4, through copied treatment columns with identity policies after node 1. Every gate passes | a continuous dose at a held node has fast-tier evidence only. `tests/unit/test_point_policy_mtp.py` equates a held `Shift` with `Shift(0)` at copied nodes, and `tests/unit/test_time_to_event_input.py` equates the long and wide continuous fits |
| hazard targeting with covariates after baseline beside a categorical treatment at several nodes ([covariates after baseline on the hazard path](longitudinal-tmle.md#a-treatment-at-several-nodes-with-covariates-after-baseline)) | law (M) of `tests/discrete_law_hazard_time_varying.py` (`MultiNodeLaw`), read by `tests/unit/test_hazard_time_varying_multinode.py`: the enumerated truth by backward recursion, and the influence curve against the exact EIF and the iterated-mean curve | the held slot at later nodes, the level-plan predictions, the policy read at the level path and the observed slot at every policy node, each detected with saturated hazard and continuation and a mechanism without $L_k$, with a control; the key count and keys of held cells; the window start | none; the in-package iterated-mean TMLE is the reference fit | a modified treatment policy or a tilt at any node (H27) |
| the sequentially doubly robust estimator (`SDR`) | every exact longitudinal law through the sibling LTMLE fit helpers, with the engine swapped, in `tests/unit/test_sdr_exact_laws.py` and `tests/unit/test_sdr_known_mechanisms.py` | patterns P_A to P_D and the node-2 control on the exact two-node law in `tests/unit/test_sdr_double_robustness.py`; the numpy longhand recursion to 1e-12, with the stitched Step 2 (M7a) and the out-of-fold training mechanism (M7b) as mutations, in `tests/unit/test_sdr_construction.py`; the unclipped transform (M8) and the bound on partial path probabilities (M10) in `tests/unit/test_sdr_bounds_and_clipping.py`; refusals and compositions in `tests/unit/test_sdr_e2e.py` | the registered study `longitudinal-sdr` pairs the fit with pinned R `lmtp` 1.5.4 `cf_sdr`. [The study](method-evidence/sequentially-doubly-robust-estimation.md) passes 60/60 truth tests, 30/30 paired tests and 61/62 cells. The one red cell, `both_correct` at n = 2,000, is a reporting cell below its tail size under `X39-below-tail-size`; its twin at n = 4,800 passes | no multiply robust interval; a one-correct pattern reports its coverage only, because Theorem 4 needs the rate product |
| long-horizon `LTMLE` and `SDR` at three to five decisions, binary and three-level nodes | `tests/discrete_law_longitudinal_horizon.py`, whose exact truths and tail sizes `tests/long_horizon_design.py` reads | the exact-law criterion, the gated lists and the declared controls in `tests/unit/test_long_horizon_design.py`; one nonzero witness for each licensed kind of the rows `G46` in `tests/unit/test_long_horizon_support.py` | R `ltmle` 1.3-0 and R `lmtp` 1.5.5 at commit `9996b04`, refitted on the first 100 replications of each paired scenario. The exact gates pass: the targeted and untargeted `ltmle` estimates on 21 binary cells within $5 \times 10^{-9}$, `lmtp` TMLE on the four three-level `mix` cells within $2 \times 10^{-10}$, and `lmtp` SDR on all 72 cells within $3 \times 10^{-15}$. The registered studies [`long-horizon-ltmle`](method-evidence/long-horizon-longitudinal-tmle.md), [`long-horizon-categorical-ltmle`](method-evidence/long-horizon-categorical-longitudinal-tmle.md) and [`long-horizon-sdr`](method-evidence/long-horizon-sequentially-doubly-robust-estimation.md) pass 54/54, 108/108 and 135/136 `cleverly` truth tests, and 82/82, 88/88 and 124/124 cells. The one red row is a reporting row under `X39-below-tail-size` | one law family with a known mechanism; the paired margins rows are descriptive, and six three-level plans, the three-level cross-fitted scenario and the binary stochastic plans have no comparator; a learned mechanism, support loss and the cross-fitted bootstrap are reported and not gated; a Wald interval gates only at $n \ge 2 n_\kappa$, and a BCa interval gates only below it |
| incremental interventions over time (`IPSI`), with and without dropout | `tests/discrete_law_longitudinal_ipsi.py` and `tests/discrete_law_longitudinal_incremental.py`, read by `tests/unit/test_ipsi_exact_laws.py`, on a censored two-node law, a three-node law with a tilt at every node, survival, competing risks and a no-positivity law. For a node with three levels: `tests/discrete_law_longitudinal_categorical_incremental.py`, read by `tests/unit/test_categorical_ipsi_exact.py`, on a censored law, the same law without dropout, a survival law and a competing-risk law | `tests/unit/test_ipsi_exact_laws.py` compares each estimate with the g-formula to $10^{-12}$ and each curve with the complex-step Gateaux derivative to $10^{-10}$. On two laws the mechanism term holds at least a tenth of the curve variance. A constant mechanism with exact regressions misses each tilt plan by more than $10^{-3}$. `tests/unit/test_ipsi_construction.py` matches the curve to transcriptions of `npcausal` `ipsi.R` and of Kim et al. (2021), Algorithm 1, to $10^{-12}$. `tests/unit/test_categorical_ipsi_exact.py` makes the same comparison on three levels. The module asserts that each level's mechanism score coefficient, each node's mechanism term, and the complete-case gap are nonzero. `tests/unit/test_categorical_ipsi_longhand.py` matches the cross-fitted engine to a numpy longhand to $10^{-12}$. `tests/unit/test_categorical_ipsi_mutations.py` holds the mutation controls M1 to M4 and M7 to M11. `tests/unit/test_ipsi_binary_surface.py` replays the first five replicates of both committed studies | the registered study `longitudinal-incremental` declares R `npcausal` 0.1.0 at `56a5ac11`. Its runs are pending, and the [study page](method-evidence/longitudinal-incremental-interventions.md) carries Python property evidence. The [dropout study](method-evidence/longitudinal-incremental-interventions-dropout.md) has no comparator | not doubly robust, so the mechanism must be consistent at every tilt node. No band over a continuum of $\delta$, no no-effect test and no TMLE for the tilt. See [IPSI limitations](longitudinal-tmle.md#ipsi-limitations). The registered study [categorical incremental policies](method-evidence/categorical-incremental.md) covers the rows `G43` and has no comparator |
| sequential g-computation and IPW (`SequentialGComputation`, `SequentialIPW`) | exact binary, survival, competing-risk, three-arm and policy laws in `tests/unit/test_sequential_baselines.py` (W1 to W7) | the weight-derivative and mutation checks of the stacked curve (W5, W6, W7) in the same module | Python property evidence, study `sequential-baselines`; R comparator parity: ltmle (W9, `tests/unit/test_sequential_baselines_ltmle_r.py`) and stremr (`tests/unit/test_sequential_baselines_stremr.py`) | registered study `sequential-baselines`: [27/27 primary tests and 159/162 property cells pass, and the three red cells are a declared negative control](method-evidence/sequential-baselines.md). A data-adaptive learner reports the point estimate only; see [sequential g-computation and IPW](sequential-baselines.md#status) |
| structural nested mean model (`StructuralNestedMean`) | exact finite laws S2, S3, K, C, H, P and M of `tests/discrete_law_structural.py` with an independent g-formula, in `tests/unit/test_structural_nested_mean.py` (W1, W4, W5) | nonzero witnesses for the feature term and the level term on law H (M5, M6), the vector Jacobian on law K (M4), the later-blip adjustment, the reference level, the period-state nuisance and the product nuisance (M1 to M3, M7); finite differences of each curve in the observation weights (W3); a shared cluster effect for the cluster-summed variance, with a control that drops `cluster=` (W8); the closed-form gap of the model check on law L (W9) | EconML 0.17.0 `DynamicDML` parity fixture (W2, `tests/unit/test_structural_econml_parity.py`) | comparator-backed against EconML 0.17.0 `DynamicDML`: the reporting [structural nested mean study](method-evidence/structural-nested-mean.md) gives the repeated-sampling evidence and 21 paired tests, and the reporting [repeated two-fold study](method-evidence/structural-nested-mean-repeated.md) the evidence for two folds with 11 splits (no comparator for repeated splits: `DynamicDML` has no repeat option). The gated [near-floor study](method-evidence/snmm-near-floor.md) covers intervals that rest on a few rows, with the first-order variance as its failing control on three laws. The gated [study of few deciding rows](method-evidence/snmm-few-rows.md) covers the shipped interval on those laws, on binary outcomes and under unequal weights, and, at equal weights, the rule that withholds an estimate whose deciding rows hold one outcome value. Its failing controls are the interval without the leverage correction on those laws, and the earlier interval on four laws of rare events and one heavily weighted law. The gated [study of few deciding clusters](method-evidence/snmm-clustered-thin.md) covers clustered intervals that about four to six clusters decide, with the reference of all the clusters as its failing control. See [structural dynamic effects](structural-dynamic-effects.md#validation) |
| blip projection (`BlipProjection`) | laws P, P0, P2, K and S of `tests/discrete_law_blip.py`, which enumerate the projection and take its complex-step Gateaux derivative, in `tests/unit/test_blip_projection_exact.py` (B1, B2) | a nonzero witness per history feature (B3); mutations of the history encoding, the later-node and node-$t$ curve terms, the Appendix B index, the cell weight, the continuation and the reference (M1 to M8c); the stack, split and fold-purity controls of `tests/unit/test_blip_projection_stack.py` | node 1 equals the shipped `LTMLE(msm=)` fit (B9); on a law whose blips are linear every node equals `StructuralNestedMean` (B10). Laws Q, V, R, El and Ec cover censoring before the node and the curve outcomes in `tests/unit/test_blip_projection_prefix.py` and `tests/unit/test_blip_projection_curve.py`. The registered, gated [blip projection study](method-evidence/blip-projection.md) passes all 75 gated cells (`G66`) | competing risks, repeated outcomes, `eliminate=`, clusters and observation weights have exact-law evidence only; the in-sample fit is reported, not gated. See [blip projections](blip-projections.md#status) |
| parametric g-formula (`ParametricGFormula`) | exact binary, categorical, Gaussian, survival, competing-risk, tilt, policy, fixed-dose and rule-set-dose laws in `tests/unit/test_parametric_gformula.py` (W1 to W10) | the weight-derivative check of the stacked curve with the exact simulation terms (W3a), the production derivative against the exact one per draw kind (W3b), the simulation variance against the exact curve variance (W4) and against the variance across seeds, and the mutation controls listed on the [technical page](parametric-gformula.md#validation) | Python property evidence, study `parametric-gformula`. `pygformula` 1.2.0 agrees on four fixtures where pooled and node-specific models are equal | registered study `parametric-gformula` (page `docs/technical-reference/method-evidence/parametric-gformula.md`). No published analytic variance exists for the simulation form, so the interval is a natural extension; see [parametric g-formula](parametric-gformula.md#why-the-argument-holds) |
| working model over regimen/horizon cells | `tests/discrete_law_longitudinal.py`, `tests/unit/test_influence_gateaux_longitudinal_msm.py` | non-saturated, nonuniform projection law plus exact pooled-design/loss-weight checks in `tests/unit/test_longitudinal_msm_submodel.py`; a projection over policy cells, the policy-cell carry, and logit and survival reductions at one and five folds in `tests/unit/test_longitudinal_policy_msm.py`; the registered study adds untargeted and uniform-weight controls; at five folds, the saturated reductions, the stacked delta-method curve and eight mutations, including a fold-local fluctuation, in `tests/unit/test_cross_fitted_longitudinal_msm.py` | registered ordinary study against a fixed projection of four correlated R `ltmle` 1.3-0 regimen fits. The registered [cross-fitted study](method-evidence/cross-fitted-longitudinal-msm-projection.md) pairs the five-fold fit with a fixed projection of four cross-fitted R `lmtp` 1.5.4 regimen fits, which compares two constructions | survival, competing-risk, weighted and clustered projections have fast-tier exact identities only. R `ltmleMSM` uses a quasibinomial projection, so raw coefficient parity would compare different estimands |
| a learned regimen (`LearnedRegimen`) at two or more nodes, the stacked value $\sum_v (n_v/n)\Psi_{d_{nv}}$ | none of its own. With each fold's rules held fixed the fit is the known `DynamicRegimen` fit bit for bit, so the dynamic-rule oracle of `tests/unit/test_influence_gateaux_longitudinal.py` covers it fold by fold at two nodes. That oracle is a two-node law; at three nodes `tests/unit/test_longitudinal_learned_regimen_k.py` ties the fit to the known fit bit for bit and to a longhand of the pooled fluctuations, and the long-horizon studies cover known dynamic rules at three to five decisions | in `tests/unit/test_longitudinal_learned_regimen.py`: a node-1 rule under treat-all at node 2 that differs from the learned one on more than 15% of the rows in each fold; a node-2 rule fitted on every row of its stratum, which moves more than 2% of fold 0's rules under a validation-outcome perturbation; a clever covariate at fold 0's rule, which leaves each pooled score above $10^{-3}$; a per-fold intercept and fold 0's initial values, each of which moves the longhand targeted values; a binding node bound, which the unbounded blips exceed; the other branch's node-2 blip and the node-2 disagreement over every row, which the record fails; and the fold-centred variance, which differs from the stored one. Scratch mutations of the carried value, the node-2 strata, the node-2 fit rows, the fold assignments, the mechanism plan and the record each fail at least one test. In `tests/unit/test_longitudinal_learned_regimen_k.py`, at three nodes: the node-3 rule under each earlier prefix, which changes when either earlier arm changes; each earlier rule under a replaced later rule; and scratch mutations of the prefix index, the last-node strata, an intermediate node's strata, the carried value, the record's at-risk rows and the targeting horizon, each of which fails a test | stubs that learn $(1\{W_1 > 0.2\}, 1\{L_2 > -0.1\})$ give the known `DynamicRegimen` fit bit for bit; with a different known pair in each fold, a longhand of the two pooled fluctuations gives the targeted values, the estimate and the curve to $10^{-8}$; each fold's stored pair is a longhand scikit-learn Q-learning refit on its training rows; each held-out row's initial value is its own fold's untargeted recursion under its own pair; each pooled score is below $10^{-8}$; and the curve variance is $\frac{1}{n(n-1)}\sum_i (Z_i - \hat\psi)^2$ with $Z$ rebuilt from the node steps. At three and four nodes each fold's stored sequence and every branch blip equal a scikit-learn-only longhand Q-learning on its training rows, and at two nodes the rules equal those of the two-node code array for array | `tests/unit/test_learned_regimen_fold_covariance.py` checks the pair term at two to four nodes. The [covariance study](method-evidence/learned-regimen-fold-covariance.md) measures the interval that ships. The other studies measured the curve interval. The learning step: the limit-rule condition of Theorem 6 and the nonregularity at ties, which the covariance study measures where no effect or a small one leaves the rules unsettled, and no theorem covers. Coverage at one two-node law is measured by the gated [`learned-regimen-ltmle` study](method-evidence/learned-regimen-ltmle.md); the gated [`learned-regimen-ltmle-three-node` study](method-evidence/learned-regimen-ltmle-three-node.md) measures it at one three-node law, the gated [`learned-regimen-ltmle-three-node-adaptive` study](method-evidence/learned-regimen-ltmle-three-node-adaptive.md) at the same law with every nuisance a data-adaptive sieve, and no cell measures four or more nodes. No comparator. The refused compositions are X11 (b2) |
| the Deep LTMLE joint initial and its stack (`LTMLE(joint_learner=..., joint_initial=...)`, [the Deep LTMLE joint learner](longitudinal-tmle.md#the-deep-ltmle-joint-learner)) | the target of each regimen and horizon row above, unchanged: a stub network that returns the shipped recursion's fold fits reproduces the shipped fit in `tests/unit/test_joint_seam.py`, so the shipped oracles cover the targeting | the seam's mutations in `tests/unit/test_joint_seam.py`; in `tests/unit/test_joint_stack.py`, a witness on candidates that differ for each part of the stack that vanishes when they agree: the weight's direction, the common target, a fold constant and the clip | none; no maintained package fits a Deep LTMLE network. The registered [stacked Deep LTMLE study](method-evidence/deep-ltmle-stack.md) is Python property evidence on one survival law | a rate for the network, which no theorem gives; the plain network initial, whose study measured a conservative interval and registered no row; laws, sizes and learners other than the study's; competing risks and a visit process, which the joint path refuses |
| the median over repeated fold draws (`repeats` above 1 on `LTMLE`, `SDR` and `IPSI`) | the target of each single-draw row above, unchanged | a nonzero witness for each combination rule in `tests/unit/test_longitudinal_repeats.py`: the paired contrast, the log-scale ratio and the logit-scale contrast at an even draw count, the displacement term, the matrix rule of `covariance()`, the status precedence, the median band and the per-draw truncation replay | `repeats=1` equals a record captured before the change, and each draw of every design in `tests/unit/_longitudinal_repeats_support.py` equals a single-draw fit, in the same file. The designs include a repeated outcome. The single-draw rows above carry the canonical comparisons | no registered study measures the coverage of the median over draws. The displacement share of the variance is not gated, and `covariance()` has unit witnesses only |

### Descriptive longitudinal truncation replay

The truncation grid adds no new parameter or influence-curve claim, so it has no registry row or
coverage study. `tests/unit/test_longitudinal_truncation_refit.py` is its fast implementation
instrument. It checks exact fitted-bound replay, active-bound movement, complete backward
recursion, the out-of-fold mechanism count, parameter-specific counts, replay omissions, persistence,
parallelism, dataframe backends, and combined-report gates. Separate active witnesses cover
end-of-study, survival, competing-risk, and MSM results. The composition cases include dynamic
categorical plans, weights, clusters, and an audit of the random state inside a nested Super
Learner.

Those tests do not establish interval coverage, a preferred bound, positivity clearance, or
external implementation parity under active truncation. The registered rows above remain evidence
for their fixed-bound point estimates and stated inference regimes only.

### Descriptive `AdaptiveIPTW` truncation curve

The `AdaptiveIPTW` truncation curve adds no new parameter or influence-curve claim, so it has no
registry row or coverage study. Each point is the fit at that bound, and its only intervals are
those of a known complete-data mechanism at the pairs the grid admits, which leave the declared
mechanism unclipped. `tests/unit/test_adaptive_iptw_truncation.py` is its fast implementation
instrument. It checks each point against a fresh fit at its pair on eleven configurations,
including cross-fitted and repeated fits, and the exact fitted-bound replay. An active bound on a
law where 0.2 clips the mechanism carries three mutation controls: ignoring the bound, reusing the
fitted reduced regression, and reporting the one-step value. A pair that touches a declared
mechanism checks the bounded solver, its score and a longhand of the standard error. The
[contract page](adaptive-iptw.md#truncation-curve) gives the reading of a point at a bound that
clips the mechanism.

Those tests do not establish interval coverage, a preferred bound, positivity clearance, or
external implementation parity under active truncation. The registered `AdaptiveIPTW` rows remain
evidence for their fixed-bound points only.

## Mediation estimands outside the target registry

`MediationTMLE` reports the blocks $\theta(a', a^*)$, named `ey_med[a=<a'>,m=<a*>]`, and the
effects built from them. They are indexed by a pair of treatment levels and by a functional, not by
a `Target`, and `TARGETS` is the registry of outcome-regression submodels, so mediation does not
belong in the registry-gated table above. The finite law of `tests/discrete_law_mediation.py`
states each functional longhand: `theta` for the interventional blocks with a confounder $Z$ of the
mediator and the outcome, `no_z_formula` for the natural blocks without one, and `ipsi_truth` for
the incremental blocks, whose names carry each intervention's label `<L>`.
`tests/unit/test_mediation_registry.py` checks this table against the names the engine reports and
against those three branches of the law.

| mediation parameter | parameter and EIF oracle | nonzero or mutation witness | repeated-sampling evidence | not covered |
| --- | --- | --- | --- | --- |
| interventional blocks `ey_med[a=1,m=1]`, `ey_med[a=1,m=0]`, `ey_med[a=0,m=0]` with a binary $Z$, or without $Z$, where they are the natural blocks below | `theta` of `tests/discrete_law_mediation.py`, differentiated by a complex step in `tests/unit/test_influence_gateaux_mediation.py`, on the law with $Z$, with three arms and with $p(m \mid a, w) = p(m \mid w)$ | M1 (term (13) dropped), M16 and M17 in the Gateaux module; M4 to M8 and M11 in `tests/unit/test_mediation_exact.py`; the corrected remainder, its robustness table and M1 to M3, M19 and M20 in `tests/unit/test_remainder_mediation.py`; M9 and M10 in `tests/unit/test_mediation_crossfit.py` | the gated [`mediation-static`](method-evidence/mediation-effects.md) study, laws S, Sv and S-cont, and law S0 without $Z$ | a $Z$ with more than two values (refused, F43); three or more arms and in-sample fits lack calibration, and so does a continuous outcome without $Z$ |
| interventional effects `ide`, `iie`, `ite`, and `ide_rr`, `iie_rr`, `ite_rr` on the log scale | differences and log ratios of the blocks, with the blocks' joint influence curve | as for the blocks, through the contrast; `tests/unit/test_mediation_result.py` checks the joint covariance, contrast and ratio | `mediation-static`: calibration of all six on law S, robustness, root-n, type-I error and power of `ide` and `iie`; without $Z$, the differences on law S0 | as for the blocks; without $Z$ the ratios have no calibration row |
| natural blocks without $Z$, the same three names | `no_z_formula` of the finite law, the same Gateaux module on the law without $Z$ | M1, and the exact-law witnesses of `tests/unit/test_mediation_exact.py` on the law without $Z$ | `mediation-static`, law S0 | a continuous outcome has no study cell |
| natural effects `nde`, `nie`, `nte`, and `nde_rr`, `nie_rr`, `nte_rr` on the log scale | differences and log ratios of the natural blocks | as for the natural blocks | `mediation-static`: calibration, robustness, power and targeting necessity of `nde` and `nie` on law S0 | the natural ratios have no calibration row |
| incremental blocks `ey_med_ipsi[natural]`, `ey_med_ipsi[<L>]`, `ey_med_ipsi[<L>\|natural mediator]`, with or without $Z$ | `ipsi_truth` of the finite law; `ipsi_gateaux` differentiates it by a complex step in `tests/unit/test_mediation_incremental.py`, on the laws with and without $Z$ | the covered and uncovered errors and M15 in `tests/unit/test_mediation_incremental.py`; the incremental robustness table, the second-order $g$ bias and M12 to M14 and M18 in `tests/unit/test_remainder_mediation.py`; M21, the pooled $b$ tilt, in `tests/studies/mediation_incremental_btilt.py` | the gated [`mediation-incremental`](method-evidence/incremental-mediation-effects.md) study, laws S and S0; the reporting [slow-g study](method-evidence/incremental-mediation-effects-slow-g.md) | a continuous outcome has no study cell; a treatment with more than two levels and the ratio scale are refused |
| incremental effects `de_ipsi[<L>]`, `ie_ipsi[<L>]`, `te_ipsi[<L>]` | differences of the incremental blocks, with their joint influence curve | as for the incremental blocks; M15 pins the intervention-minus-natural sign | `mediation-incremental`: calibration, robustness, type-I error and power on laws S and S0, and the necessity of the $g$ tilt and of targeting | as for the incremental blocks |
## Post-fit functionals of reported estimates

These outputs are computed from the influence curves of a fitted result. None is a `Target`, so
none enters the registry-gated table. Each is an exact delta-method or linear-functional
computation, and each row names the instruments that check it.

| functional | built from | instruments | nonzero or mutation witness | not covered |
| --- | --- | --- | --- | --- |
| ratio contrasts, point treatment: `ratio`, and `contrast(scale="ratio")` | two level estimates of a `TMLEResult` | `tests/unit/test_contrast_conveniences.py`: bit identity with the registered `rr` and `or` on the exact binary and three-arm laws | swapped arms give $1/\psi$ and $-IC$; an odds ratio built with the risk-ratio derivative fails; dropping the $1/v$ factor of the ratio-scale contrast fails | a ratio of two contrasts, and a numeric reference |
| ratio contrasts, longitudinal: `LongitudinalResult.ratio` | two `ey_regimen`, `risk_regimen` or `cif_regimen` levels | `tests/unit/test_contrast_conveniences.py` on the end-of-study, survival and competing exact laws; the ratio cells of the [full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md) | a survival view that forgot the complement; a cause swap; the survival odds ratio as the reciprocal of the risk odds ratio | a ratio as a fit-time estimand, and bands over derived ratios |
| Wald test at a declared null: `wald_test` | one estimate and its standard error | `tests/unit/test_contrast_conveniences.py` against the longhand statistic on every scale; `wald_test().pvalue == pvalue` on every estimate | a ratio-scale test that does not log the null | one-sided tests, and a joint chi-square test |
| transformed contrast: `contrast(transform=)` | a smooth function of estimates and a monotone map | `tests/unit/test_contrast_conveniences.py` against the `drtmle` 1.1.2 list-contrast arithmetic, and bit identity of `Transform.log()` with `scale="ratio"` | a dropped slope; an interval mapped back with the forward map; a decreasing map without the sort; a band without the inverse map | the coverage of a user transform. The user's transform defines that estimand |
| RMST and RMTL: `rmst`, `rmtl`, and the stored restricted means of `restricted_horizons=` on `RegimeMean` and `RegimeContrast` | the risks or cause-specific incidences below the horizon | the enumeration truth of `tests/studies/survival_grid_law.py` on its weighted support, and the two-node survival and competing laws, in `tests/unit/test_contrast_conveniences.py`; at restriction 5 on the unit grid, the [full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md) measured Wald intervals for always 1 and always 1 minus always 0 on `G11.nodes4` and `G12.nodes4`, and the percentile interval for always 1 on `G11.nodes4`. The [point-treatment survival study](method-evidence/point-treatment-survival.md) measured the Wald difference alone (`rmst_5`, static arm 1 minus arm 0 on `G14.survival`); `tests/unit/test_restricted_mean_estimand.py` for the study route: the exact law, stored equals computed, study and engine parity, the truncation replay and each refusal | off-by-one horizon ranges; a dropped cause in the competing RMST; unit spacing on an unequal grid, in `tests/unit/test_time_to_event_input.py`; a shifted spacing, a reversed `versus`, a swapped cause, a stored $\tau$ in place of the node index, a skipped replay rebuild and a removed support kind, in `tests/unit/test_restricted_mean_estimand.py` | the RMST of a continuous event time on a grid, which is the RMST of its grid ceiling |
| E-value configurations of X82 part G: `evalue` on a controlled direct effect, a stratum contrast, a standardized contrast with a response mechanism, a derived `CTMLE` or `DRTMLE` ratio, and a `TimeToEvent` pair | a reported, retargeted or converted risk ratio | `tests/unit/test_evalue_part_g.py`: two finite laws for the per-arm product; equality of each derived ratio with the requested `rr` of the same fit; the stratum's own rows; the sample moments when every outcome is observed; equality with `ratio` on a `TimeToEvent` fit | one per-arm factor, the treated factor squared, an inversion without the square root, one root on an odds ratio, the whole-sample scale in a stratum, the respondents' scale, the method gate before part G, and a registry row for another configuration | the coverage of each confidence limit, which prints as descriptive until a registered study covers it |
| step-down max-T adjustment of `rank_exposures` (`adjustment="max_t"`, the default) | the rows' p-values and the correlation of their influence curves, one fit per candidate | `tests/unit/test_rank_exposures_max_t.py`: a brute-force step-down on the same draws, the bivariate normal against scipy, and the identity correlation against the Šidák step-down; the identity gate of `tests/studies/variable_importance.py`, which on every study replicate recomputes the step-down by its own loop and the Benjamini-Hochberg values by a rank loop; the registered [`variable-importance` study](method-evidence/variable-importance.md), which measures the family-wise error rate (CCK 2013, Theorem 5.1; van der Laan, Dudoit and Pollard 2004, Theorems 1, 3 and 6, with the studentization and the p-to-quantile step as derivations) | a hand-built witness on which the step-down without the running maximum, without the floor and as a single step each fail; an identity correlation fails on a correlated frame; a clustered fit fails without the cluster-sum correlation | Benjamini-Hochberg adjusted p-values are experimental because no theorem guarantees false discovery rate control here; configurations outside the study's |
| C-TMLE logistic plug-in diagnostic: `logistic_plugin` | a selector `CTMLE` fit | `tests/unit/test_ctmle_logistic_plugin.py`: a numpy transcription of `calc_varIC`, and R `ctmle`'s own `calc_varIC` on one fit's inputs in `tests/canonical/ctmle_logistic_plugin` | the term at a constant-outcome fit against the complex-step derivative; a flipped sign, a dropped inverse and a dropped intercept | a coverage claim. The status stays `working_mechanism_plugin` |
| `LTMLE` full-refit bootstrap: `n_bootstrap=` | a full refit of the estimator per resample | `tests/unit/test_ltmle_bootstrap.py`: the subset round trip by field name, a replicate as a plain fit on its resample, a committed `canonical-ltmle` row refitted at `n_bootstrap=0` and 2, the per-kind licence, and the replicate draws of `ratio`, `rmst` and `contrast`; the bootstrap cells of the [full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md). The BCa rows and the sup-t band of the three [long-horizon studies](method-evidence/index.md) cover three to five decisions | a refit-count witness that fails when a replicate reuses the fit's mechanism; a shrunken percentile interval that the study's control must fail | a data-adaptive nuisance, and any law or size the study does not run |

## Targeting curves of a priority score

`targeting_curve` estimates the TOC, the cumulative gain, the AUTOC and the Qini of a score
([targeting curves](conditional-effects.md#targeting-curves)). None is a `Target`, so none
enters the registry-gated table.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_targeting_curves.py`, exact law | on a 400-row frame whose empirical law is the law, with saturated nuisances, every quantity equals its hand-computed truth; ascending ranks, the `S >= cut` tie rule, $H_k$ for $H_{k-1}$ and an uncentred Qini weight each fail it; the weights equal the double sums of (2.9) and the average over all 720 orderings of a six-row block | the fixed-$q$ limit theory, which an exact law cannot test |
| `tests/unit/test_targeting_curves.py`, targeting | each substitution estimate equals its targeted-score form on a misspecified law, where the one-step differs; dropping the AUTOC column or using an untruncated $g$ fails it; skipping the span reduction raises `singular_hessian`; a binary top-fraction mean stays in $[-1, 1]$ where the one-step leaves it; integer weights equal a duplicated frame | the solver tolerance in production, which bounds the identity gap |
| `tests/unit/test_targeting_curves.py`, inference | all 70 half-samples of eight rows, whole clusters, seeded draws, the fast draw path against the general one; a fixed full-sample cut changes the SE; the band's critical value equals `studentized_critical_value`; unpaired draws change a difference's SE | coverage |
| the oracle design computation (`tests/studies/targeting_curves_oracle.py`) | the half-sample SE against the estimator's SD with the true nuisances, for every calibration row at its cell's size and for cell H at 4,000 and 8,000 | the nuisance fits, which the study adds |
| the registered [`targeting-curves` study](method-evidence/targeting-curves.md) (`tests/studies/targeting_curves.py`) | calibration of 34 rows over eight cells at n = 2,000, the band's joint coverage, size and power, and seven controls. 47 of 48 cells pass; the red one is the reporting row, H's paired TOC(0.1), conservative with SE ratio 1.060 (99% interval 1.035 to 1.086) and coverage 0.963, which clears its one-sided gate | a comparator: the `grf` comparison is pending. Configurations outside the eight cells, and calibration below 200 rows in a top fraction |

## Assessment and comparison of external scores

`assess_score` estimates the risk difference and calibration of a fixed external score and,
with `compare=`, the paired risk difference of two
([external scores](conditional-effects.md#external-scores)). None is a `Target`, so none enters
the registry-gated table.

With complete point-treatment data and unchanged known assignment probabilities in the target
population, log-ratio calibration and projection use residual-corrected arm totals for the interval
derivative. The point estimate stays the same. A small sample can give negative totals. We blend
toward the fitted derivative when needed for stability.

Existing safeguards can withhold an interval that the earlier derivative reported. The [rule and how
often that happened](conditional-effects.md#known-assignment-probabilities-for-log-ratios) are on the
method page.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_log_ratio_inference.py` | Both coefficient curves against the derivative of the stacked equations on 24 atoms, with a wrong regression and known probabilities | coverage in finite samples |
| `tests/unit/test_score_assessment_tmle.py`, three-cell law (T1, T3 to T6, T10) | the paired point equals the functional and its curve the Gâteaux derivative on both scales; swapping the scores negates the row; the point without the second moments, the curve without its residual term and a comparator term left in the paired curve each fail, with a witness that each term is not small; missing outcomes enter through the response mechanism | the limit theory, which an exact law cannot test, and the paired curve at $s_1 = s_2$, where every term vanishes |
| `tests/unit/test_score_assessment_tmle.py`, six-cell law (T2, T7, T8, T17, T18) | on a law where the span does not saturate the cells, the paired row equals the difference of the single rows of one fit; every targeted estimate equals the functional under a wrong outcome regression and the oracle mechanism, and dropping the second score from the span, contrast numerators on the log-ratio scale, or calibration columns frozen at the initial coefficients each miss it; the substitution equals the one-step at the targeted fit, and an untruncated $g$ breaks that identity; an alternation that cannot settle raises; a fit at a collinear slope settles on the reduced span, solves every original score equation, while a wrong outcome regression on the same draw is refused | the solver tolerance in production, and coverage on reduced-span fits |
| `tests/unit/test_score_assessment_tmle.py`, range and compositions (T9, T11, T12) | the targeted regressions stay in range where the one-step's weights turn negative, and the log-ratio calibration is the unique minimizer of a convex loss; integer weights equal a duplicated frame; clustered rows sum the curve within clusters and take the few-cluster reference in each of its three cases | coverage under weights, clusters or missing outcomes, which no study measures |
| `tests/unit/test_score_assessment_tmle.py`, study configurations and report (T14, T16) | every group a table names ran and passed in the committed `properties.csv`; the frame, the report and the repr | whether a configuration outside the tables would pass |
| `tests/unit/test_conditional_contrast.py`, refusals (T13) | each `compare=` and fit-setting refusal before any learner, with its text | none beyond the text |
| `tests/unit/test_score_assessment_tmle.py`, compositions table (T20) | the shipped table lists one group of `score-assessment-compositions` for each of the five compositions; the tests distinguish 39 from 40 clusters, three arms and in-sample fits | coverage in each composition, which the registered `score-assessment-compositions` study measures |
| the oracle design computation (`tests/studies/score_assessment_oracle.py`) | the SE ratio and bias of the log-ratio risk differences with the true nuisances, from a first-principles one-step that shares no estimator code, at 2,000 and 4,000 rows | the nuisance fits, which the study adds |
| the registered [`score-assessment` study](method-evidence/score-assessment.md) (`tests/studies/score_assessment.py`) | calibration of 32 rows over six groups at R = 15,200 on both scales, the paired Wald test's size and power, the bias of six rows under a wrong outcome regression, and nine control rows. All 49 cells pass | a comparator: EconML 0.16.0's `DRTester` reports a one-step calibration slope of one score, and nothing reports a risk difference or a paired risk; configurations outside its groups; and the plug-in part of the calibration curve on law `H`'s scores linear in $W_1$, which the binary groups cover |

T15, the bit-equality of the targeting curves across the refactor onto the shared pooled
fluctuation, is a one-time record; `tests/unit/test_targeting_curves.py` keeps the curves'
identity tests.

## The reassignment check

The `reassignment` refutation reads a pipeline against the exact truth of a law built from the
fit's rows ([refutation operations](validation-methods.md#refutation-operations), "The reassignment plasmode"). Its
verdict is a confident fail or nothing, so the evidence it needs is a false-fail rate on valid
pipelines and a detection rate on misspecified ones.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_reassignment.py`, truths and identities (T1, T2, T4) | each shipped target's truth as a finite sum, with a sign or population mutation that fails; the first-order identities of the levels and the ATE and the estimating-equation expectations of the ATT and ATC by exact enumeration over the draws; a large simulation of the risk ratio, odds ratio and ATT remainder with a sign witness; `E[sum D*^2] / n^2 = V_c + U_n` for the levels and the ATE, and the ATT's first-order gap in closed form; an end-to-end recomputation of `U_n` from each refit's nuisance fits, with `b` far from zero and two mutations that move it; the bias and ratio intervals with and without `U_n`, and the coverage jitter | the false-fail and detection rates on real pipelines |
| `tests/unit/test_reassignment.py`, law and verdict (T3, T5 to T8) | the leak witness of an in-sample propensity, the draws from a known mechanism, the selection by out-of-fold log loss with the tie rule, every refusal with its text, and the fail-only verdict: `passed` is `False` or `None`, a reading carries a verdict only where a registry row covers the fit, at the declared bands and exactly 400 draws, the blind note, `bool()` refusing a fail-only report, the learner check's `flagged`, the planned refits and a checkpoint resume | as above |
| the pilot's committed rows (`tests/canonical/reassignment_pilot`, recomputed by `tests/unit/test_reassignment_pilot.py`) | that the readings separated a misspecified pipeline from valid ones for continuous and binary outcomes, and that the standard-error ratio separated an in-sample pipeline whose SE is too small; the registered study replaced it as the source of the registry rows | rates at the registered study's counts; any fit outside the rows' scope, such as DRTMLE, C-TMLE, the ATT, ATC, levels and ratios; laws other than the two pilot laws |
| the [registered study](method-evidence/learner-assessment-reassignment.md) (`tests/studies/learner_assessment_reassignment.py`, its rows in `tests/canonical/learner_assessment_reassignment/run`, recomputed by `tests/unit/test_learner_assessment_reassignment_run.py`; the design in `tests/unit/test_learner_assessment_reassignment_design.py`) | the user-visible false fails of valid witnesses at each gated size against caps that hold a family-wise level of 0.95 at a 2% rate, detection of a misspecified pipeline, the SE-ratio verdict, and two controls that must fail; every rule held as declared, and its arms are the cells of the nine non-exact `reassignment` registry rows, whose scope the test checks lies inside them | a fit outside the rows' scope: a continuous outcome outside 1,000 to 4,000 rows or with more than six covariates per 4,000 rows above 1,000 rows, a binary one at any size but 4,000 or with fewer than 565 events or non-events in an arm, DRTMLE, C-TMLE, the ATT, ATC, levels and ratios; laws other than L1 and L2. |

## Inverse-weight calibration and the balance bands

The [inverse-weight calibration](validation-methods.md#inverse-weight-calibration) test of
`diagnostics.nuisance_models()` and the
[null bands](validation-methods.md#covariate-balance-and-its-null-bands) of `covariate_balance`
are diagnostics, not targets. Each reading is a finding or nothing, so the evidence they need is a
level on oracle scores, a false-finding rate on a correct learner and a detection rate on a
misspecified one.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_weight_calibration.py` and `tests/unit/test_covariate_balance_bands.py`, exact computations | the moments, the null variance with and without clusters, the statistic and the redraw p-value against hand computations and the enumerated null law of six rows; each arm's own column, the realised-arm read, the cluster cross term, the recorded-treatment mask, the unclipped score and the plug-in centre, each with a mutation that fails; the seed rules, the family counts and every omission and refusal | the level and power on a learned score, which no exact law fixes |
| the [registered study](method-evidence/inverse-weight-calibration.md) (`tests/studies/inverse_weight_calibration.py`, its gates recomputed by `tests/unit/test_inverse_weight_calibration_design.py`) | size of the test and the bands on oracle scores with independent rows, clusters, weights and calls above the work cap; the shipped rule's false-finding rate on oracle scores and on a correct logistic; detection of miscalibrated low-score weights on a law where the calibration slope is near 1, and of an omitted interaction; the printed SE scale; three controls that must fail. All 19 gated cells pass | a comparator, which no maintained package offers; point binary treatments outside these laws; the categorical, missingness and intermediate members and the CV-TMLE, `CTMLE` and `DRTMLE` paths, which the unit witnesses cover without a measured rate; and whether a reading with no finding means the weights are right, which no test of finitely many groups or functions can show |
| the [longitudinal registered study](method-evidence/inverse-weight-calibration-longitudinal.md) (`tests/studies/inverse_weight_calibration_longitudinal.py`, its gates recomputed by `tests/unit/test_inverse_weight_calibration_longitudinal_design.py`) | size of each member and family over time on the true factors, with heavy weights, a censoring law that reads treatment, a stochastic policy, an eliminated competing cause, clusters and an incremental tilt; the cumulative members' tail at the learned family's level; the shipped rule's false-finding rate on correct learned `LTMLE`, competing and IPSI fits; detection of a misspecified treatment, lagged, censoring and incremental learner, where the cumulative member finds what the per-node members miss; the over-time bands' size and detection; two controls that must fail. All 106 gated cells pass | a comparator, which no maintained package offers; laws with more nodes or other shapes; SDR, the blip projection and the survival and Riesz fits, which the unit witnesses cover without a measured rate; the clustered and large-call bands, which print an error and no finding because the clustered normal reference over-rejected; and whether a reading with no finding means the weights are right |
| the [families registered study](method-evidence/inverse-weight-calibration-families.md) (`tests/studies/inverse_weight_calibration_families.py`, its gates recomputed by `tests/unit/test_inverse_weight_calibration_families_declared_design.py`) | size of each member and family at the true mechanisms of static and incremental mediation and continuous-time survival; the shipped rule's false-finding rate on mediation, survival, continuous-time longitudinal, adaptive TMLE and EP fits whose learners are correct on the law's terms; detection of overconfident treatment, mediator, censoring and missingness learners and of an $h$ that omits a confounder; the survival confounding bands' size and detection; two controls that must fail. All 47 gated cells pass | a comparator, which no maintained package offers; an oracle for the continuous-time longitudinal family, whose engine takes no declared mechanisms; the designs of the plan's section 2.6 and the survival variants with heavy weights or a binding floor, which the unit witnesses cover without a measured rate; an omitted covariate that leaves a learner calibrated on its own score; and whether a reading with no finding means the weights are right |

## A simulated law is an instrument too, and it can be wrong the same way

A coverage study is only evidence if the number it calls the truth is the number an adjusted
fit is estimating. Two of the generators shipped for clustered inference failed that: the
per-cluster latent drove the treatment mechanism as well as the outcome and was not emitted
as a covariate, so the declared ATE of `1.0` was not identified. The identified value was
`1.83`, and every interval missed by six to ten standard errors while the docstring claimed the
counterfactual means were unchanged. The longitudinal generator failed it twice, since its
shared effect also tilted the outcome on the logit scale, where
`E_S[expit(eta + gamma S)] != expit(eta)` moves the means whatever the mechanism does.

Both now put the sharing where it does not confound, and both assert it. `clustered_dgp` makes
the latent an **effect modifier** independent of treatment. The longitudinal generators share part
of `L2`'s own noise, and preserve its conditional law exactly, so a clustered draw's `truth` is the
*same number* as an unclustered one's. See `tests/unit/test_datasets.py` and
`tests/unit/test_datasets_longitudinal.py`.

The second half is the part that is easy to lose. Removing the confounding *also removes the
clustering*, because a shared additive residual reaches the influence curve only through
`E[H | W]`, which is zero for a well-specified `g`. An additive shared residual measures a design
effect of 1.00. The arm-interacted form `clustered_dgp` ships measures about 1.95 at ten rows per
cluster, which its docstring records. So each generator carries a nonzero within-cluster witness
beside its identification test; without one, a correct-looking fix leaves the study measuring
nothing.

The registered [clustered point-treatment study](method-evidence/clustered-point-treatment-cv-tmle.md)
adds repeated-sampling evidence for that witness. It runs on the **binary** law
`clustered_dgp(family="binomial")`, whose quadrature truths are `ate = 0.10405` and `rr = 1.2513`,
and not on the Gaussian law above. The move is the outcome-scale rule: a cross-fitted continuous
outcome needs a declared support, and this law has none.

The study compares five-fold clustered TMLE against pinned R `lmtp` on one grouped partition that
`cleverly` draws and the R adapter retains. The partition balances nothing. Its IID control reuses
the same rows, estimates, and influence curves. Only cluster aggregation changes.

Two reporting-policy studies extend the clustered evidence. The
[unequal-size study](method-evidence/clustered-unequal-cv-tmle.md) draws 200 clusters of size
uniform on 2 to 18, with the size in the outcome. It measures the row-weighted and the
cluster-average estimands, the stacked and DR-TMLE pairs, a fold-evaluated pair at 40 equal
clusters in 10 folds on $t_{30}$, and the cluster-mean rule of R `tmle`.

The [few-cluster study](method-evidence/clustered-few-cluster-tmle.md) measures the
$t$ reference at 10, 20 and 30 clusters on five fits (in-sample `LTMLE` from 20), and pairs in-sample `LTMLE` with R `ltmle`
1.3-0 at 20 clusters. Below those counts the eight floor studies set each family's interval floor
([few clusters](inference.md#few-clusters)): [`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md),
[`few-cluster-floor-stacked`](method-evidence/few-cluster-floor-stacked.md) and
[`few-cluster-floor-cross-fitted-ltmle`](method-evidence/few-cluster-floor-cross-fitted-ltmle.md)
for the measured contrast, and [`few-cluster-arm-means`](method-evidence/few-cluster-arm-means.md)
and [`few-cluster-arm-means-cross-fitted-ltmle`](method-evidence/few-cluster-arm-means-cross-fitted-ltmle.md)
for the two arm means, and
[`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md) for every other
point-treatment estimate kind.

The point-estimands study also measured both point arm means and raised
the in-sample and stacked arm floors as well as three point ATE floors. The point TMLE
cells of the reference study measure the ATE. The [arm measurements](inference.md#few-clusters)
inform the floors without extending the study.

For longitudinal fits,
[`few-cluster-longitudinal-designs`](method-evidence/few-cluster-longitudinal-designs.md) measures every
other `LTMLE` mean and contrast on 30 panel designs. The eighth,
[`few-cluster-longitudinal-msm`](method-evidence/few-cluster-longitudinal-msm.md), reads the
coefficients of a longitudinal working model on the same designs.
The [in-sample study](method-evidence/clustered-in-sample-tmle.md) measures in-sample `TMLE` of a
binary outcome on the normal reference at 40, 60 and 100 clusters, for the arm means, the ATE and
both ratios. The [site-composition study](method-evidence/clustered-site-composition.md) measures in-sample
`TMLE` at 26, 52 and 104 clusters and stacked `TMLE` at 26 where a tenth, half or all of the clusters respond to
treatment, for the ATE and the arm means. **Rerun pending** for the lowest counts of `few-cluster-longitudinal-msm`.

The gated
[study of few effective clusters](method-evidence/clustered-arm-reference.md) measures the arm means, the ATE and the
ATT where few of 14 to 150 clusters hold an arm, with the rule it replaced as its failing control. One ATT cell is
red, as declared before the run.

The [in-sample width study](method-evidence/in-sample-design-width.md) measures how many columns an
in-sample outcome regression may hold, on independent rows and on 40 to 200 clusters. It checks the
[width limits](inference.md#width-of-an-in-sample-outcome-model) that every in-sample point `TMLE`
fit checks. Its designs at a limit keep a calibrated ATE interval, and its designs past one do not.
The [study of clusters](method-evidence/in-sample-design-width-clusters.md) checks 3 columns on the
fewest effective clusters that row `T12` covers, for the arm means, the ATE and both ratios.
The [study of events](method-evidence/in-sample-design-width-events.md) does the same for rare
outcomes, at one column per 12.5 effective events. The
[longitudinal width study](method-evidence/in-sample-design-width-longitudinal.md) checks the
[limits at each visit](inference.md#width-of-a-longitudinal-regression) that every in-sample
longitudinal fit checks.

## What this table says is missing

Read down the **not covered** column and one thing recurs: the **theorem** column is empty
for every row. The tree contains one such instrument: `tests/unit/test_theorem_drtmle.py`,
which checks `DRTMLE` against Benkeser et al.'s Theorem 1 at values where the correction
does not vanish. This instrument exists because that variant's corrections are zero row by row at
correct nuisances, so the exact-law instruments were blind exactly where it mattered.

The arm, regime, shift, tilt and MSM axes are not in that position: their influence curves
do **not** vanish at the truth, so the Gateaux comparison is anchored where the quantity
lives rather than where it disappears. That is the argument for the empty column, and it is
an argument rather than a measurement. That is why it is written here, where the next
person to add an estimand will read it, instead of being left to be re-derived.

**The condition that would fill the column** is a target whose curve contains a block that
is zero at the truth. Registering one means the row above is no longer available, and the
new row needs a check against its source's own theorem, at a value where its block does not
vanish, before the estimand is reported.
