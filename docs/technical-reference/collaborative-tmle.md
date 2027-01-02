# Collaborative TMLE

## What this solves

You have many measured covariates and you do not know which ones matter. Some are confounders. Some
are instruments: they predict the treatment strongly and do not affect the outcome. Putting an
instrument into the propensity model is not a neutral act. It makes the propensity extreme, which
makes the clever covariate large, which inflates the variance without removing any bias.

A propensity model chosen by predictive loss will happily include an instrument, because an
instrument is exactly what predicts treatment best. Collaborative TMLE chooses the treatment
mechanism against the *target parameter* instead.

| your situation | what this method buys | what it costs |
| --- | --- | --- |
| a large adjustment set with unknown structure | a treatment mechanism selected by cross-validated loss on the targeted estimate, so an instrument is left out | one nuisance fit per candidate along the selection path, on top of cross-fitting. The greedy search fits $p'(p'+1)/2 \times (V + S(V_{\text{inner}} + 1))$ top-level treatment models over $p'$ encoded mechanism columns, $V$ outer folds and $S$ selection folds: about 1.6 million at 100,000 rows and 100 covariates ([the search's cost](#the-searchs-cost)) |
| near-positivity failure driven by strong treatment predictors | a less adaptive mechanism when the data says a less adaptive one estimates better | selection is data-dependent, and post-selection coverage has not been established |
| the outcome regression is already good | the *empty* propensity model is a legitimate choice, and the selector will make it | that is not evidence the search discriminates. See the validation section |
| a risk curve under right censoring with many covariates | treatment and censoring models selected together against the targeted hazard | a serial search of $1 + M(M + 1)/2$ model pairs per arm, horizon and selection fold, $M = 2w + 1$ for $w$ covariates: about 3 days per horizon at 100,000 rows and 100 covariates, priced and warned before the search ([time-to-event outcomes](#time-to-event-outcomes)) |

Reach for a different entry when your worry is the *inference* rather than the *selection*
([DR-TMLE](dr-tmle/index.md)), or when the adjustment set is small and you would include all of it
([point-treatment TMLE](point-treatment-tmle.md)).

Collaborative TMLE is available for point-treatment, arm-axis fits whose target is `ate`, `ey`,
`ey1`, `ey0`, `rr`, or `or`, and for the risk curve of a binary baseline treatment under right
censoring ([time-to-event outcomes](#time-to-event-outcomes)). A treatment at several nodes has no
collaborative derivation, and `available_methods()` says so before any model is fitted.

A worked applied analysis is in the
[collaborative TMLE tutorial](../examples/collaborative-tmle.ipynb). It compares the in-sample
per-arm outcome-adaptive fit with an ordinary TMLE on a law with an instrument.

The selector does not identify a causal adjustment set. Establish the eligible baseline set from
the study design before the selector chooses an assignment nuisance model.

## The algorithm as implemented

The implementation follows the published pooled construction step by step.

| paper operation | implementation invariant | how it is validated |
| --- | --- | --- |
| build increasingly adaptive candidates | the greedy, preordered, and discrete paths retain nested candidate state. The lasso and learners paths index a declared sequence of mechanisms | exact path and treatment-risk tests |
| construct the indexed candidates (lasso, learners) | from the current initial fit, fluctuate with every remaining candidate and take the first smallest criterion. Stop when it does not improve on the best so far. Otherwise record the skipped candidates as fluctuations of the current fit, and continue from the accepted candidate's targeted fit | a scripted criterion table, and R `ctmleGeneral` and `ctmleGlmnet` on R's own propensity arrays |
| take the C-TMLE1 final step (lasso) | fluctuate the selected candidate's targeted fit with each smaller penalty, and report the one with the smallest unpenalized loss | the R `ctmleGlmnet` final step on R's explicit-penalty columns |
| target the outcome regression with each candidate | every candidate carries its complete targeted regression, its fluctuation, and its influence curve | longhand loss, penalty, and score equations |
| cross-validate the stopping index | every selection fold refits the outcome regression, the auxiliary mechanisms, and every candidate. Training-row predictions are inner-fold out of fold, and validation-row predictions come from the full selection-training fit | row-identity spy learners, and the two-fold degeneracy case |
| select the candidate estimator | the final fit persists both the selected mechanism and the selected targeted regression | a mutation test in which discarding the targeted regression fails |
| report and retarget | pooled targeting continues from the selected state, and the continuation score is numerically zero | score, sensitivity, and serialization round trips |

**Selection folds are separate from nuisance cross-fitting.** Inside each selection-training set, a
dedicated inner split produces out-of-fold predictions for its training rows, and one additional
model trained on the whole set predicts the selection-validation rows. Matching fold counts or
seeds is never relied on for independence. A selection-validation observation contributes to no
nuisance fit used to score it, and no training row contributes to the model that predicts that row.
The outcome support transform is fixed from the outer fit, so every fold's loss and influence curve
stay in the same unit.

**Selector-based searches draw folds at every setting, so the fold rules bind in sample.** Both the
selection split and the nested split come from `random_partition`, which reads the row count and
the seed and no column. `cross_fit=False` removes the outer split, and it leaves these two. A
selector-based fit therefore refuses `stratify_by="treatment"` and `stratify_by="treatment+outcome"`
at every `cross_fit` setting. The message says so: "A collaborative fit draws those folds whether
or not cross_fit is set, so cross_fit=False does not make this policy available." This is the one
fit whose fold policy is refused in sample. Outcome-adaptive C-TMLE selects nothing and draws no
selection folds. Its in-sample fit accepts an unused policy. The
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) give the audit behind it.

**The selection split gets its own preflight.** `CTMLE._preflight_selection_folds` asks the
realized selection partition the same support questions the outer split answers, before the first
learner. A selection fold whose training rows lack an arm makes the candidate's propensity
unfittable inside the search, and the fit refuses it up front instead. The selector also needs
positive weight in each selection fold to compute the penalty on the pooled curve. Before the
first learner runs, it checks all repeats and raises `DataError` for any selection fold with no
positive weight. Drop rows of weight 0 before fitting or use fewer selection folds
(`selection_folds=`).

**Selection is joint across arms.** With `K` arms, every candidate is one `n x K` categorical
mechanism, and the mean fluctuation solves all `K` arm equations. For curve matrix `D` the penalty
is

$$
\operatorname{trace}(\operatorname{cov}(D)) + n \lVert \operatorname{mean}(D) \rVert^2 ,
$$

so no contrast is privileged by its position. `ey` contributes all `K` arm curves. `ate`, `rr`, and
`or` contribute all `K - 1` curves against the reference. `CTMLESelection.target_names` records the
exact vector that was optimized.

**The record counts the search's work.** `CTMLESelection.candidate_fits`, `mechanism_fits` and
`target_solves` hold one count per search branch: the analysis sample first, then each selection
fold. A candidate fit is one fluctuation of a candidate mechanism, so a greedy step that retries
from a further targeted fit scores its remaining covariates twice. A mechanism counts once however many
folds it is cross-fitted over.

Each penalty of a lasso path counts as one mechanism, and supplied
`PropensityArrays` count as none. Solves are the candidates plus the logistic preorder's
one-covariate solves. The estimator's final targeting of the chosen candidate is not counted.
Under `patience` the counts are the work done: `lasso` and `learners` pass the stop, and the
logistic preorder scores every covariate before the path starts. With `repeats`, the record
describes the first draw. The summary's "Search work" line sums the counts.

The interval's shape follows the estimate: [small-sample scale](inference.md#small-sample-scale)
explains when shared rows or correlation above 0.3 lead to the skew-widened
$t$, and the `interval_scale` column of `to_frame()` names the one each estimate used.
At a single decision the fit can add [variance for hidden outcomes](inference.md#the-flag-for-several-treatment-decisions)
without changing the support label.

Theory: van der Laan and Gruber (2010), Gruber and van der Laan (2010), and Ju et al. (2019); see
[collaborative TMLE](../references.md#collaborative-tmle). Implementation:
[`estimators/ctmle.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/estimators/ctmle.py).

### The search's cost

The greedy search scores every remaining covariate at each step, so a branch scores
$p'(p'+1)/2 + 1$ covariate sets over $p'$ encoded mechanism columns: each retained numeric
input contributes one column and a categorical input with $L$ observed levels contributes
$L-1$ indicators. The first sorted level is the reference. A binary category therefore
counts once. Use the mechanism's adjustment set after constant columns are dropped. The empty set is the intercept and fits no learner. Each other
set is cross-fitted over the $V$ outer folds on the analysis sample and over $V_{\text{inner}} + 1$
fits in each of the $S$ selection folds, so the search fits
$p'(p'+1)/2 \times (V + S(V_{\text{inner}} + 1))$ treatment models. At 100,000 rows and 100
covariates, 90 numeric inputs and ten categorical inputs with 5, 10, …, 50 levels give
$90 + 275 - 10 = 355$ columns. With the default folds the search makes
$63{,}190 \times 25 = 1{,}579{,}750$ treatment fits. With simple learners the 25 outcome
fits bring the total to 1,579,775. For comparison, a four-level category, a binary
category and a numeric input give 375 search fits and 400 total. `strategy="ordered"` fits $p'$ sets per branch, plus
a logistic preorder of one fit per column and branch. `strategy="lasso"` fits no treatment learner
in its search, and `patience=` stops a path once its risk stops falling.

A fit whose search plans more than 100,000 top-level treatment-learner fits
(`cleverly.estimators.ctmle.SEARCH_FIT_LINE`) raises a `CostWarning` before its first learner,
whatever its learners are. The line is a count, not a time: the default greedy search passes it at
about 90 numeric covariates, and a slow learner can take hours below it. The message states the
count, as an upper bound under `patience=`, the sets per branch and the cheaper strategies. When the
default library's priced time also passes its line, the fit raises one warning that states both.
Nested fits (refits, bootstrap replicates) do not warn again.

**Memory.** The search scores the selection folds first, one candidate at a time in each, and adds
up the penalty fold by fold. It then runs the full-data path to the last scored position and keeps the
row arrays of the selected position alone. So the memory of a search does not grow with the number
of covariate sets on its path. A `strategy="lasso"` search also holds the propensities of every
penalty, one $n \times K$ array each for $K$ arms, and the fitted result keeps one of them.
`tests/unit/test_ctmle_search_memory.py` holds the traced peak at 14 and 28 covariate sets and at 20
and 40 penalties.

## Variations

| option | what it does |
| --- | --- |
| `strategy="greedy"` | the package's scalable candidate path. The default |
| `strategy="ordered"` | both scalable preorders from Ju et al. (2019). `preorder="logistic"` uses one-variable targeting loss and is the default. `preorder="partial_correlation"` conditions the residual-covariate correlation on one-hot treatment indicators rather than on numeric arm codes. Marginal correlation with the outcome is not a published preorder and is not used |
| `strategy="discrete"` | selection among explicitly supplied candidate covariate sets |
| `strategy="lasso"` | the L1-penalized logistic mechanism at each penalty of a decreasing grid, then the C-TMLE1 final step. The analogue of R `ctmleGlmnet(ctmletype = 1)`. See [candidate sequences](#candidate-sequences) |
| `lambdas=` | the penalty grid of `strategy="lasso"`, with two or more penalties. The default is the `glmnet` rule: 100 log-spaced values from `lambda_max` down to `lambda_max` times `1e-4` (or `1e-2` when `n < p`), then 0. Under `strategy="derivative"` it is the pair `(mechanism_penalty, partner_penalty)` |
| `strategy="learners"` | each declared treatment learner in the declared order, then `treatment_learner` on every covariate. The analogue of R `build_gn_seq` with `ctmleGeneral(ctmletype = 1)` |
| `treatment_candidates=` | the declared entries of `strategy="learners"`, least adaptive first. An entry is an unfitted learner or a `PropensityArrays(full=..., cv=...)` pair. Under `strategy="derivative"` it is the pair `(mechanism, partner)`, each an unfitted learner or a full-sample array |
| `strategy="derivative"` | C-TMLE0: one fluctuation that adds the derivative of each arm's clever covariate. It selects nothing and takes the ordinary TMLE status. The analogue of R `ctmleGlmnet(ctmletype = 3)` and `ctmleGeneral(ctmletype = 3)`. See [C-TMLE0](#c-tmle0-the-derivative-covariate) |
| `selection_split=` | fold labels `0` to `V - 1`, one for each row and every label used, in place of the random selection split. Valid on every selector strategy. `selection_folds=` must equal `V`. Labels from `1` are refused with the labels named |
| `strategy="oat"` | the outcome-adaptive mechanism, fitted on the arm-specific outcome predictions. It has no candidate path and no parameter-specific selector |
| `oat_design=` | the design of `strategy="oat"`. `"per_arm"` (the default) fits one binary mechanism per arm on that arm's own prediction. `"shared"` fits the one categorical mechanism of the archived `ctmle3`. See [the per-arm outcome-adaptive design](#the-per-arm-outcome-adaptive-design) |
| `candidates=`, `ordering=` | supply the candidate sets or the preorder explicitly. Every name must be a covariate of the design, named once: an unknown name, an ordering name given twice, or a candidate set declared twice (in any column order) raises `MethodConfigurationError` before any learner fits. A refit that adds a covariate, such as the `random_common_cause` refutation, places it after the declared ordering. Independent noise has no prior relevance, so it ranks last |
| `selection_folds=` | folds for the stopping-index cross-validation. Default 5. The draw is unstratified, and it reads the row count and the seed |
| `patience=` | stop the cross-validated scoring of the candidate path after `patience` candidates that score worse than the best so far. `None`, the default, reads the whole path. See [patience](#patience) |
| `selection_inner_folds=` | the explicit cost control. Default 2, so a selection path uses three fits per nuisance or candidate rather than silently borrowing the outer nuisance fold count. This draw is unstratified as well |
| `loss=`, `penalty=` | the selection loss, and whether the variance-plus-squared-mean penalty is applied |
| `selection_estimand=` | which parameter vector the selection optimizes. The `CTMLE` engine defaults to `"ate"`. `CollaborativeTMLEMethod` leaves it unset, and a study then selects for the identified point mean estimand (`ate`, `rr`, `or`, `ey`, `ey1` or `ey0`), so the method fits `RiskRatio`, `OddsRatio` and `CounterfactualMean` at its defaults. A value that is not among the reported estimands raises `MethodConfigurationError` |

**Only the pooled collaborative estimator is exposed.** `targeting_scheme="fold"` and
`cv_evaluation=True` are refused. Composing collaborative model selection with fold-targeted or
canonical CV-TMLE changes the estimator and needs a separate derivation.

**Two other refusals reach collaborative fits.** The first is `id=`, on every strategy except
`"derivative"`. The refusal names the selected strategy. No reviewed result covers clustered inference for
the outcome-adaptive mechanism. Selector-based fits also lack a result for grouped selection and
nested folds or candidate-selection variance. [X51](../roadmap.md#x51-c-tmle-point-estimates-for-further-targets)
part (e) holds the clustered point estimates, and
[F22](../roadmap.md#f22-grouped-cross-fitting-beyond-point-treatment-tmle) the clustered intervals.
Keep the cluster declaration. Use ordinary TMLE or check whether the derivative strategy
fits the design. `strategy="derivative"` selects
nothing, and it takes the clustered result of the ordinary TMLE. So `available_methods` keeps
`collaborative_tmle` on a design that declares `cluster=`, and every other strategy refuses `id=`
before its first learner. The second refusal reaches every strategy, and it is inherited from
ordinary TMLE: a cross-fitted continuous outcome needs a declared `q_bounds`.

**Retargeting holds the selection fixed.** A sensitivity analysis begins each perturbed targeting
step from the selected candidate's own targeted regression, not from the initial one. Both the
iterative and the one-step sweeps are checked to solve the perturbed score. Rerun the fit to redo
selection. A C-TMLE0 fit has no selection. Its retarget rebuilds the derivative columns at the
requested bounds, as the [C-TMLE0](#c-tmle0-the-derivative-covariate) section states.

**Omitted-variable outputs refuse a collaborative fit unless the call assumes a consistent
mechanism.** The robustness value, the bounds, `elements()` and `benchmark()` raise
`CapabilityError` on every strategy except `"derivative"`. The working mechanism conditions on a
function $V$ of $W$: the selected set $W_S$ on the selector paths, and the fitted outcome
regression under `oat`. Where the working mechanism is $P(A \mid V)$ in the limit, the
representer is $E[\alpha_W \mid A, V]$. That representer averages the full representer $\alpha_W$
within each arm and each value of $V$. Its $\nu^2$ is therefore never larger, and a collaborative robustness value would overstate robustness for the declared
adjustment set. The constant `_CTMLE_BOUND_REFUSAL` in `cleverly.sensitivity.omitted_variable`
gives the full reason, and
[RM11](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm11-sensitivity-bounds-outside-their-derivation) records the refusal.

A call that declares `assume_consistent_mechanism=True` gets the robustness value and the bounds as
point values, with no limits. A per-arm outcome-adaptive fit also needs `mechanism_learner=`,
because its own treatment learner reads one outcome prediction. The declaration does not lift the
refusal on a fit that selects nothing, which points to the ordinary TMLE, or on a fit with missing
treatment, and `elements()` and `benchmark()` stay refused
([scope and refusals](scope-and-refusals.md)).

You [choose and validate the learners](../user-guide/methods-learners.md#choosing-and-checking-learners)
for the collaborative fit and any separate mechanism fit.

**A simulated common-cause surface reruns selection.** Binary complete-outcome fits accept fixed
probability weights for this operation. The operation refuses estimated weights. Its clustered
refusal reaches C-TMLE only through `strategy="derivative"`, the one strategy that admits `id=`.

Each cell keeps the weight with its observed row and refits the complete collaborative estimator.
Selector strategies use the normalized weights in their nuisance fits, losses, penalties,
cross-validated risks, targeting, and plug-in. The outcome-adaptive strategy uses them in its
outcome and mechanism fits, targeting, and plug-in. See the
[simulated common-cause contract](validation-methods.md#simulated-common-cause-stress-surface).

The canonical R `ctmle` and archived `ctmle3` implementations provide no weighted comparator.
This fixed-weight surface claims no numerical parity with either implementation.

**`CTMLE` on an `incremental=` fit is refused** (`implementation_gap`,
[F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions)). Each candidate mechanism
defines a different estimand, so the search would select between estimands rather than between
estimators, and collaborative consistency fails. F5 keeps the composition until a source derives
a collaborative score for it.

### Patience

`patience=p` is the `patience` argument of R `ctmleDiscrete`. It applies to every strategy that
selects a path position by cross-validated risk: `"greedy"`, `"ordered"`, `"discrete"`, `"lasso"`
and `"learners"`. With the default `None`, the fit builds every fold's whole path first.

The fit scores each position `k` by the summed held-out loss plus the penalty from the pooled
influence. The counter then reads the risk of `k`.

| step | rule |
| --- | --- |
| pointer | the smallest risk seen so far |
| a risk above the pointer | the count rises by one. The search stops when the count reaches `p` |
| a risk at or below the pointer | the pointer takes that risk, and the count returns to zero. A tie resets |
| a risk that is not finite | counts as worse |
| selection | the position of the smallest scored risk, the first of ties |

The count is the number of positions since the smallest risk so far. A position below its
predecessor but above that minimum still adds one. This matches the counter in `functions_discrete.R` of R `ctmle`.

The path is lazy under `patience`. The fit builds each fold's path one position at a time, in step
over the folds. So the stop is a function of the summed fold risk. No position after the stop is
scored, and one stop position applies to the full-sample path too. Every stored array
ends at the stop. `CTMLESelection.patience` records the setting. `CTMLESelection.stopped_at`
records the index where the counter fired.

Under `greedy`, `ordered` and `discrete`, no position after the stop is fitted. Under `lasso` and
`learners` the later positions are fitted. `lasso` fits its whole penalty grid before the path
starts, and an indexed pass fluctuates every remaining candidate before it yields. The summary
line says which case applies.

Two differences from R are declared.

| id | R `ctmle` | `cleverly` |
| --- | --- | --- |
| D7 | takes the last tied minimum of the scored risks | takes the first tied minimum |
| D7b | scores the rest of its batch after the counter fires | stops at the counter |

With `preOrder = TRUE` a batch holds one covariate, so neither difference shows in the R fixture
`ctmle_patience.json`. On that fixture, R's counter stops after 6 of 7 candidates. Applied to the
package's own whole-path scores, the same counter stops where the package stops. A mutation
control that stops one candidate late fails the fixture. The scores themselves differ from R's for
the two reasons in [candidate sequences](#candidate-sequences).

The inference status does not change. A fit with `patience=` keeps `working_mechanism_plugin`.

C-TMLE is consistent when the selected treatment model adjusts for what the outcome regression
misses. A candidate that removes an $O(1)$ outcome bias lowers the cross-validated risk by $O(1)$.
A candidate with no bias to remove, an instrument or a precision variable, moves it by noise of
order $1/n$, up or down with comparable probability. What the counter can skip therefore depends
on how the path is ordered.

| path | what an early stop can skip | label of a fit with `patience=` |
| --- | --- | --- |
| `"ordered"`, `"discrete"`, `"lasso"`, `"learners"` | the order is fixed before any risk is read. With `p` noise candidates before a needed one, the probability of stopping before it tends to a positive constant, so the estimate is inconsistent with non-vanishing probability. No check on the data excludes such an order | experimental, permanently. The condition names no roadmap item |
| `"greedy"` | each step adds the candidate that lowers the training risk most, so a candidate that removes bias on its own enters before the counter can stop. This is a heuristic, not a theorem: when only two candidates together remove the confounding, no single step lowers the risk at order one and the counter can stop before the pair. No source read here states a consistency property of an early-stopped path | supported on the row `C12.greedy` of the [patience study](method-evidence/option-patience.md); experimental outside it |

The registered study [`option-patience`](method-evidence/option-patience.md) measures both rows
at $n = 2{,}000$. On the selector law the counter stops the greedy path early on 85% of draws,
and the estimate stays unbiased (standardized bias 0.002). The late-confounder law LC3 has a
confounder $W_1$ that the outcome regression omits, with three instruments before it in the
`"ordered"` path. With patience 2, 71% of the ordered fits leave $W_1$ out, their bias is 3.32
whole-path SDs, and the fit's standardized bias is 1.35, while the whole ordered path is unbiased
(0.020). On the same law the greedy fit with patience 2 returns the greedy whole path's estimate
on 98% of the draws.

On LC3 the greedy path itself, with or without patience, keeps a standardized bias of
0.42 at $n = 2{,}000$. It selects $W_1$ with a varying subset of the instruments, a
logistic model of $A$ on such a subset is misspecified, and the outcome regression omits $W_1$, so
neither selected nuisance is consistent. The bias is a property of the estimator on this law, not
of `patience=`. [Selector-based C-TMLE evidence](method-evidence/selector-based-point-treatment-c-tmle.md)
records it as a limitation of the greedy row.

| check | what `tests/unit/test_patience.py` asserts |
| --- | --- |
| the counter | it equals a transcription of the R loop on nine risk sequences, ties and non-finite risks included, for four values of `p` |
| the lazy path | it equals the eager path at every position when `p` exceeds the path, for every strategy |
| the witness | a law whose global minimum lies past the stop changes `selected` and the estimate |
| mutation controls | `>=` for `>`, and no reset on a tie. Each fails the counter test |
| refusals | R-g1 refuses a malformed `patience`. R-g2 refuses a strategy that scores no path |

### Treatment-mechanism covariates and the candidate pool

A design with `PointTreatment(treatment_adjustment=...)` fixes the candidate pool of every
selector strategy to the declared subset $W_g$. The outcome regression keeps the full set.

| part of the search | reads |
| --- | --- |
| the pool of `"greedy"` | $W_g$ |
| the preorders of `"ordered"`, both `"logistic"` and `"partial_correlation"` | $W_g$. An explicit `ordering=` or `candidates=` must lie inside $W_g$ (R-h5) |
| the candidates of `"discrete"` | $W_g$ |
| the design and default penalty grid of `"lasso"`, and the learners of `"learners"` | $W_g$ |
| `strategy="derivative"` | the mechanism and its partner read $W_g$ |
| `strategy="oat"` | refused (R-h2). The mechanism is fitted on the outcome predictions, so it has no covariates to restrict |
| the outcome regression, the missingness mechanisms | the full set |

`CTMLESelection.covariates` is the pool. `CTMLESelection.restricted_pool` is set only when the
design declares a subset. The search summary then reads the pool, marked "(declared)", under
"Covariates searched", and the fit's full summary says the search drew only from it.

A fit that selects nothing takes the status of the ordinary TMLE. These are a `"discrete"` fit with
one candidate equal to the pool and a `"learners"` fit with an empty declared list. The test
`declares_no_selection` compares the candidate with $W_g$, and not with the full adjustment set.
Such a fit prints the restriction text of the design and claims its interval under that
restriction. Every other collaborative fit prints the same text and keeps
`working_mechanism_plugin`.

[Treatment-mechanism covariates](point-treatment-tmle.md#treatment-mechanism-covariates) gives the
text, the remainder when the restriction fails, and the exact-law witnesses.
`tests/unit/test_treatment_covariates_collaborative.py` checks the pool in three ways.

| strategy | check |
| --- | --- |
| greedy, ordered, discrete | a spy learner sees $W_g$ only |
| lasso, learners | the propensity of the $W_g$ fit equals that of a fit that omits the other covariates, to $10^{-12}$. A control shows that the full set moves it |
| every strategy | a mutation control fails when the pool, the preorder, the lasso design or the learners names read the full set |

On the R fixture `ctmle_wg.json`, the restricted path holds the pool's candidates in R's order
and no other covariate. Both R and the package give the restricted fit and the whole-pool fit
different estimates.

### The targeting options on a collaborative fit

`CTMLE` inherits `stopping=`, `step_bound=`, `step_search=`, `iterate=` and `outcome_by_arm=` from
`TMLE`.

| item | rule |
| --- | --- |
| a candidate solve | it gets the stop context of its training rows, so $n_u$ counts the units of those rows |
| a projection from `effect_modification=` | the steps, norms and rules are read in the design's own scale, as [for `TMLE`](point-treatment-tmle.md#columns-the-user-codes) |
| `outcome_by_arm=True` | it applies at the selection base and at the honest base of `oat` |
| `strategy="derivative"` | it passes the stop context to its update and reads $W_g$. It raises when a step bound stops short of the derivative equation |

`tests/unit/test_x22_derivative_strategy.py` covers these cases. It has mutation controls for the
stop context and the $W_g$ design.

## Candidate sequences

For a weighted point treatment, the selection split and each inner split must retain
[positive weight on the required arms](point-treatment-tmle.md#weights-strata-and-clusters)
in training. The fit checks all repeats before fitting the first candidate.

The `lasso` and `learners` strategies index a declared sequence of treatment mechanisms. They do
not search over covariate sets. The table gives the base result and the locator of each part.

| item | content | locator |
| --- | --- | --- |
| general template | candidates over an index set, ordered by empirical fit. The most adaptive end is consistent for $g_0$. Each candidate gives a TMLE, and cross-validation selects the index | van der Laan and Gruber (2010), Section 2.4 |
| ordering requirement | the empirical losses of the candidates decrease in the index, and the last candidate is consistent | Ju, Gruber et al. (2019), Section 4.1, Algorithm 1, step 2 |
| indexed construction rule | from the current initial fit, fluctuate with every remaining candidate and take the smallest criterion. Record every skipped candidate as a fluctuation of the current fit. The accepted candidate's targeted fit becomes the next initial fit | Ju, Wyss et al. (2019), Appendix A, Algorithm 1, steps 5 to 12. R `ctmle` `construct_candidates_general` |
| construction criterion and stop | the selection `risk`: the loss, plus the penalty when `penalty=True`. Construction stops when the best try does not improve on the best score so far. The remaining candidates then fluctuate the last initial fit. With `penalty=False` the stop never binds | R `ctmle` `R/functions_general.R`, lines 60 to 129 |
| C-TMLE1 final step (`lasso` only) | after the cross-validation selects a penalty, fluctuate the selected candidate's targeted fit with each smaller penalty. Report the one with the smallest unpenalized loss. With no smaller penalty, report the selected candidate | Ju, Wyss et al. (2019), Section 4.2, and Appendix A, Algorithm 1, steps 13 to 16. R `ctmle` `R/ctmle_glmnet.R`, lines 265 to 325 |
| lasso candidate | the `glmnet` objective: weighted mean binomial deviance over two, with the weights normalized to mean 1, columns standardized by the weighted population standard deviation, an unpenalized intercept, and an L1 penalty. At `K > 2` arms it is the symmetric `ungrouped` multinomial | Ju, Wyss et al. (2019), Section 4.2 |
| declared candidates | each entry in the declared order, least adaptive first, then `treatment_learner` on every covariate | R `ctmle` `R/build_gn_seq.R` and `ctmleGeneral` |

The final step of Ju, Wyss et al. (2019), Algorithm 1, fluctuates the selected candidate's
*initial* fit. R `ctmleGlmnet` and this package fluctuate its *targeted* fit
(`R/ctmle_glmnet.R`, line 291).

**The solver has a residual contract.** `cleverly.learners._l1_logistic` solves the lasso by a
proximal Newton method on a working set, warm-started along the grid. Each step minimizes the
penalized quadratic model of the loss on the working coordinates and halves the step until the
objective rises by at most 64 units of rounding, relative to its value. The working set holds
the nonzero coordinates and those the sequential strong rule keeps, and grows by every
coordinate that violates its optimality condition. Its
Karush-Kuhn-Tucker residual is at most `1e-10` at every penalty, and the solver stops near
`1e-14`. `tests/unit/test_l1_solver.py` holds it to the coordinate-descent solver it replaced, run
from a frozen copy in the same process.

When the residual is larger, the fit raises `L1ConvergenceError`, and the message names the layer
and the penalty. The usual cause is separation at penalty 0. A grid that ends above 0 avoids it.

**The ends of the default grid hold on the analysis sample.** There, the first
default candidate is the intercept-only mechanism exactly, and the last is the unpenalized
main-terms logistic fit. The grid is fixed on the analysis sample. The training rows of a
selection fold or an outer fold have their own `lambda_max`, so there the first candidate can
have a nonzero coefficient.

**A `PropensityArrays` pair is the `ctmleGeneral` input.** `full` holds the predictions of a fit on
every row. `cv` holds out-of-fold predictions under the split that `selection_split=` declares. The
analysis-sample path reads `full`. Inside each selection fold, the training and the validation
rows read `cv`, as R does. The pair needs `selection_split=`, `cross_fit=False`, `repeats=1`, and
`n_bootstrap=0`, and a refit refuses it.

**The pair carries a declared exception.** Each training-row prediction in `cv` came from a fit
that used the validation fold's treatment and covariates, though never its outcome. R `ctmle` has
the same property. This is an exception to the rule that a selection-validation observation
contributes to no nuisance fit that scores it. The package cannot check that `cv` respects
`selection_split`, so the caller must make sure it does. A learner entry has no exception: the
package fits it on the same rows a covariate-set candidate uses.

**`CTMLESelection` records the sequence.** `labels` names each candidate, for example
`"lambda=0.0123"`, `"lambda=0"`, `"LogisticRegression[2]"`, or `"arrays[1]"`. `final` is the
final-step candidate, or `None` when no final step ran. `selected` stays the cross-validated index.
The reported mechanism is `final` when it is set, and `selected` otherwise. Under `lasso`,
`path[k]` holds the covariates with a nonzero coefficient in some fit of candidate `k`. Under
`learners`, the summary notes each candidate at which the treatment risk rises, against the order
the template requires. The fit does not refuse.

**R `ctmle` differs in these ways.** The package does not reproduce them.

| R behavior | locator | package behavior |
| --- | --- | --- |
| `cv_general` discards the supplied `folds` and draws new ones | `R/functions_general.R`, line 287 | `selection_split=` is used as given |
| inside each fold, the evaluation refits the fluctuation on all rows before it scores the validation rows | `R/functions_glmnet.R`, lines 32 and 86 to 97; `R/functions_general.R`, lines 184 and 213 to 218 | the fluctuation uses the training rows only |
| inside each fold, `glmnet` is refitted on every row | `R/functions_glmnet.R`, line 24 | each fold fits its own training rows |
| `predict(s = )` interpolates the default path and clamps below its smallest penalty, and the default path can stop early | `glmnet` | each penalty is solved exactly |
| the next accepted column is found by a squared distance below `1e-5` | `R/functions_general.R`, line 209 | candidates are matched by index |
| `calc_varIC(ICg = TRUE)` reads only the first covariate column | `R/functions_general.R`, line 198 | not used |
| type 1 has no branch for a selected last penalty | `R/ctmle_glmnet.R`, line 270 | the selected candidate is reported |
| the construction criterion adds `var(D*)` whatever `PEN` is | `R/functions_glmnet.R`, lines 172 to 177; `R/functions_general.R`, lines 65 to 72 | the construction adds the penalty only when `penalty=True` |
| the construction penalty carries the factor `n_train / n` inside each fold | `R/functions_glmnet.R`, line 172 | no factor |
| the discrete cross-validation fits each candidate mechanism on every row, the validation rows included | `R/functions_discrete.R`, lines 32, 81, 508 and 557 | each fold fits its training rows |
| the discrete path fluctuates with one ATE clever covariate `hAW` | `R/functions_discrete.R`, lines 33 and 82 | one column for each arm |

Under `lasso`, `treatment_learner` remains the fallback for a missingness mechanism, and the lasso
candidates do not use it. A scikit-learn `FrozenEstimator` passes as a learner entry and is not
refitted, because `clone` returns it unchanged. The fit reads a deep copy of it, or of any
learner with a `__sklearn_clone__` of its own, so a later `fit` of the wrapped model does not
reach the result. This holds for every learner argument. A model that `copy.deepcopy` refuses, such
as one that holds a lock, stays shared, so do not fit it again.

**Evidence.** `tests/unit/test_ctmle_candidate_sequences.py` holds the scripted construction rule,
the solver residual, the path ends, the row-identity audits, the refusals, and forced selection.
`tests/unit/test_ctmle_sequence_witness.py` compares the solver with `glmnet`, and the construction
and the final step with R `ctmleGeneral` and `ctmleGlmnet`, on the fixture in
`tests/canonical/ctmle_sequence_witness/`. The registered study
[C-TMLE candidate sequences](method-evidence/c-tmle-candidate-sequences.md) replays R `ctmle`'s
construction and final step on R's own arrays over repeated samples. Its paired selected
estimates are descriptive, because R's cross-validation leaks (quirk 2).

## C-TMLE0: the derivative covariate

`strategy="derivative"` is C-TMLE0. It is an ordinary TMLE whose logistic fluctuation adds one
column for each arm: the derivative of that arm's clever covariate along a path of treatment
mechanisms. A finite difference between the fitted mechanism $g$ and a partner mechanism $g^+$
stands in for the derivative. Nothing is selected collaboratively. The fit has no candidate sequence
and no selection cross-validation.

| item | content | locator |
| --- | --- | --- |
| definition | C-TMLE0 "is exactly the same as the TMLE algorithm, except it updates the estimate by equation 6": $\operatorname{logit} \bar Q^* = \operatorname{logit} \bar Q + \epsilon_1 H_g + \epsilon_2 \tilde H_g$, with $\tilde H$ the derivative of $H$ in the penalty | Ju, Wyss et al. (2019), Section 4.2, equation (6) |
| algorithm | the initial $\bar Q_n$, the mechanism at the cross-validated penalty, then one targeting step with $H$ and $\tilde H$ | Ju, Wyss et al. (2019), Appendix B, Algorithm 2 |
| goal equation | $P_n \frac{d}{dh} D^*(\bar Q^*, G_h) = 0$ together with $P_n D^* = 0$ | Ju, Chambaz and van der Laan (2018), Section 4.2 |
| lasso instance | the mechanism at `lambda.min`, and the partner at the nearest penalty of the grid | Ju, Chambaz and van der Laan (2018), Section 4.2, steps 1 to 3 |
| R comparator | type 3 bounds `g1W` and `g1WPrev`, builds four columns, and fits one `glm` | R `ctmle` 0.1.2, `R/ctmle_glmnet.R`, lines 133 to 174 |

The package builds the update as the table states.

| part | package behavior |
| --- | --- |
| derivative column | $dh_a = h_a r_a$ with $r_a = (g_a - g^+_a)/g_a$. Both mechanisms are bounded at `g_bounds` first. With complete data it is $1\{A = a\}(g_a - g^+_a)/g_a^2$, which is R's `ddH1W` and `ddH0W`, sign included |
| counterfactual block | arm $a$'s block gets $r_a / (g_a \pi_a)$. The factor $1/\pi_a$ is the chain rule for an in-sample missing outcome |
| normalization | each $dh_a$ is divided by its root mean square over the rows with $A = a$ and an observed outcome. The fit does not change. `epsilon` is reported on R's scale |
| solve | one solve of the $2K$ columns on every row, pooled over the outer folds, with the iterative logistic or linear solver |
| reported curve | $D^*(\bar Q^*, g_n)$ with the bounded $g$ only. The derivative columns move $\bar Q^*$ and never enter the curve |
| continuation | the ordinary $K$-column fluctuation from $\bar Q^*$. Its gradient is already below `tol`, so its `epsilon` is 0 |

Three sources supply the two mechanisms.

| call | mechanism $g$ | partner $g^+$ | R comparator |
| --- | --- | --- | --- |
| `lambdas=None` | the L1 logistic at the penalty that `learner_folds`-fold weighted deviance cross-validation chooses over the default grid, inside each training set | the nearest penalty of the grid in absolute distance. A tie goes to the larger penalty | C-LASSO Algorithm 2. Ju, Chambaz and van der Laan (2018), Section 4.2 |
| `lambdas=(lam, lam_plus)` | the L1 logistic at `lam` | the L1 logistic at `lam_plus`, larger or smaller | `ctmleGlmnet(ctmletype = 3)` with `glmnet` at the two penalties |
| `treatment_candidates=(g, plus)` | an unfitted learner, or a full-sample array | the same kinds | `ctmleGeneral(ctmletype = 3, g1W, g1WPrev)` |

Under the first two calls `treatment_learner` fits neither mechanism, and the same holds for every
candidate of `strategy="lasso"`. A declared `treatment_learner` then serves at most as the fallback of
`missingness_learner`, and the fit warns so (`UserWarning`, recorded in `fit_warnings`).

The partner is fitted on exactly the rows of the mechanism: every row in sample, and each outer
fold's training rows when cross-fitted. The grid is fixed once on the analysis sample, and it reads
the treatment and the covariates only. The fit stores the partner in
`NuisanceEstimates.treatment_partner`. `CTMLEDerivativeFit` under `result.extra["ctmle"]` records
the source, the penalty pair of each training set, the cross-validated risk, the $2K$ coefficients,
and the derivative scores before and after the update.

**The sources disagree in print, and the published derivation governs.** The goal equation
$P_n \frac{d}{dh} D^* = 0$ resolves each discrepancy.

| # | discrepancy | resolution |
| --- | --- | --- |
| D1 | Algorithm 2 prints $A/g\,(g_{\lambda+\delta} - g_\lambda)$, without the square. Equation (6) and R use $A/g^2$ | the square, because $\tilde H = dH/d\lambda$ |
| D2 | JCvdL equation (33) prints the direction $C(G)\,G'$. The goal equation needs $\frac{d}{dh} C(G_h) = -G'/(lG)^2$. Per arm, (33) spans $A\,G'/G$, which is the D1 form | the derivative of the clever covariate, as R fits it |
| D3 | equation (6) uses one combined $H$ and one $\tilde H$. R splits each by arm | the per-arm split, $2K$ columns. Its span contains every combined pair |
| D4 | the partner is $\lambda + \delta$ (C-LASSO), the nearest grid value (JCvdL), $1.05\,\lambda$ interpolated (the `ctmle` README), or any `g1WPrev` (R) | the column enters only through its span, so its sign and scale do not matter. The internal default follows JCvdL step 2 |
| D5 | Algorithm 2 prints $H$ as a sum of the two arm terms, not the ATE covariate | the per-arm split contains both combined forms |

**The interval rests on the ordinary TMLE result.** C-TMLE0 selects nothing collaboratively, so
the F18 boundary does not apply. The status is the TMLE status: `influence_curve`, or
`few_cluster_plugin` as for `TMLE`. The curve reads the mechanism the sequence selected, and
`calibrate_propensity=` has no effect on any C-TMLE fit ([calibrated variance
propensity](inference.md#calibrated-variance-propensity)).

| item | content |
| --- | --- |
| base result in sample | van der Laan and Rubin (2006), Sections 1, 3 and 4.2: a fluctuation whose scores span the influence curve, with the expansion, the remainder, the Donsker condition and the $L_2$ conditions |
| base result cross-fitted | Zheng and van der Laan (2011), Section 2, Theorems 1 and 2: a pooled TMLE with a finite-dimensional fluctuation over out-of-fold nuisances |
| the efficient influence curve equation | the $2K$ columns contain the $K$ columns $h_a$. A logistic fit with an offset solves every column's score, so $P_n D^*(\bar Q^*, g_n) = 0$ |
| the expansion | $\psi_n - \psi_0 = (P_n - P_0) D^*(\bar Q^*, g_n) + R_2$, with $R_2 = \sum_a P_0 (g_{0a}\pi_{0a}/(g_{na}\pi_{na}) - 1)(\bar Q_{0a} - \bar Q^*_a)$. It does not depend on how $\bar Q^*$ was built |
| why the penalty is not an F18 selection | the cross-validated penalty minimizes a treatment deviance. It never reads $Y$ or a targeted fit, as a Super Learner treatment learner does not |
| conditions | (i) the $h_a$ scores are solved. (ii) $\bar Q_n$ and $g_n$ are consistent, with a product of rates $o_p(n^{-1/2})$. (iii) the Donsker condition in sample, or cross-fitting. (iv) $g_0$ lies inside `g_bounds`. (v) each derivative column is neither zero nor a constant multiple of $h_a$, and the $2K$ solve converges. (vi) iid rows or independent clusters, and fixed weights |
| what is not claimed | the collaborative claim that the interval holds when $\bar Q_n$ is inconsistent. That claim stays with [F18](../roadmap.md#f18-selector-path-c-tmle-inference) |
| the sources' own warnings | C-LASSO Section 6.4, Table 3: C-TMLE0 covers 0.920 and 0.872 with $\bar Q$ fitted on 10 or 20 of 40 confounders. Section 6.5.1 names "its under-estimated standard error". JCvdL Section 5.4 names "the apparent failure in estimating well their variance". Each outcome regression there is misspecified, outside condition (ii) |

Under condition (ii) the remainder $R_2$ is a product of the two errors, so the interval does not
rest on a remainder linear in one nuisance error.

**R `ctmle` type 3 differs in these ways.** The package does not reproduce them.

| R behavior | locator | package behavior |
| --- | --- | --- |
| a zero finite difference becomes `1e-10` | `R/ctmle_glmnet.R`, lines 143 and 145 | the row keeps 0. Such a row has both mechanisms clipped at one bound |
| `fluctuation=` and `family=` are ignored, and the logistic fit always runs | lines 111, 128 and 150 to 153 | `fluctuation="linear"` is honoured |
| no bound after the update | lines 155 to 162 | predictions shrink at `alpha` |
| a missing outcome enters as 0 | line 105 | `delta=` declares the missing outcome |
| `var.psi` divides by $n - 1$ | lines 173 and 174 | `std_error` divides by $n$. Multiply its square by $n/(n-1)$ to compare |
| `glm` drops an aliased column when `g1W` equals `g1WPrev`, and `est` becomes `NA` | `glm` | the fit refuses |

**Retargeting rebuilds the update.** `retarget(g_bounds=b)` and each `truncation_curve` point
recompute the derivative columns at `b` from the initial fit, the mechanism, and the stored partner,
and then run the continuation. So each point is C-TMLE0 at its bound. The omitted-variable bound
admits a C-TMLE0 fit, because the fit assumes a consistent mechanism as the TMLE does.

**Refusals.** The [refusal reference](scope-and-refusals.md) lists each message. The fit refuses
`targeting="one_step"`, `target_weights=True`, `screen_treatment=True`, baseline strata, a zero or collinear derivative
column, and a $2K$ solve that does not converge. An array entry refuses cross-fitting, the
bootstrap, and every refit, because it describes one fit on the original rows and columns.

**Evidence.** The registered study [C-TMLE0 derivative covariate](method-evidence/ctmle-derivative.md)
measures the default `submodel_alpha="auto"` in its property cells, which the support rows (C10)
cite. Its comparison with R sets 0.995, the number of R `ctmle`, so it is not evidence for the
default. A logistic fit that sets a number is experimental. A linear update ignores the setting
and is experimental because the study used logistic updates.
The Python lasso and learner sequences (C09) used 0.9995 for their point estimates.
Their R comparator and fixed replay used 0.995, which gives no support for a Python sequence
fit at that bound.

For binary treatment, only the ATE (second encoded arm minus first) can qualify under C10.
The study checked it in sample, with cross-fitting, with missing outcomes, and with
cross-fitting and cluster-robust variance.
With three arms, only the second minus the first qualifies (1 vs 0 in the study).
In the [property results](method-evidence/ctmle-derivative.md#theory-properties),
`interval_calibration` for `multi_arm` checks coverage of this difference.
The `multi_arm_treatment_correct` row checks bias and the standard error ratio for the same
difference without testing coverage. The R comparison covers only binary scenarios.

Adding arm risks, risk ratios or odds ratios to a report leaves the eligible difference's
support unchanged. Those estimates and every other arm comparison remain `experimental`.
Interval support requires the usual 95% pointwise interval after the
[arm leverage correction](inference.md#arm-leverage-correction) on the main result or an
equivalent `truncation_curve` point. Intervals from individual draws and direct `retarget`
calls remain `experimental`. A low effective count in either arm (F44) can independently
make the interval experimental, even for the measured difference.

The recorded coverage predates changes to the standard errors and interval limits.
All six truth tests pass. On `binary_declared_pair`, the Python interval covered the truth in
743 of 800 fits. The stated limit on `C10.in_sample` preserves the earlier result of 741 of 800.

The parity witness passes on `binary_declared_pair` and `binary_constant_q`. All 21 property cells pass,
including the both-wrong control, the cluster-robust cell against its IID control, and three
wrong-outcome cells. Three test modules hold the C-TMLE0 checks.

| test module | checks |
| --- | --- |
| `tests/unit/test_ctmle_derivative.py` | an independent transcription of R type 3; the solved derivative scores (W1); the move away from the TMLE estimate (W2); span invariance (W3); the counterfactual block (W4); three arms (W5) |
| `tests/unit/test_ctmle_derivative_strategy.py` | the partner rule and the penalty cross-validation (W6); the row identity (W7); the refusals (W8); the status (W9); the retarget and the save round trip (W10); the omitted-variable and refit paths (W11) |
| `tests/unit/test_ctmle_derivative_witness.py` | the update on R's own arrays from `tests/canonical/ctmle_derivative_witness/`, four blocks. The coefficients match R to a relative 1e-6. The targeted fits, the curve, the estimate and `var.psi` match to 1e-6. Block B fails with an unbounded partner, and block C fails with an unbounded mechanism |

## Time-to-event outcomes

`SurvivalCTMLE` implements the
C-TMLE of Stitelman and van der Laan (2010) for the treatment-specific risk curve
$F_a(t) = 1 - \psi_a(t)$, $\psi_a(t) = E_W S(t \mid a, W)$, their (4). The design is one binary
baseline treatment held over every node, baseline covariates, one event type and right censoring,
as `TimeToEvent` declares it. `CausalStudy` fits it with `method="collaborative_tmle"` on such a
design. The estimates use hazard `LTMLE`'s names and status rules, with one difference: every
estimate takes the `working_mechanism_plugin` status. The paper states no theorem, and its own
simulations read Wald coverage of 0.89 to 0.95 (their Table 7).

For each static arm $a$ and each reported horizon $t$ the fit runs one selection.

| paper operation | implementation invariant | how it is validated |
| --- | --- | --- |
| hold the initial hazard fit fixed (Sec 10) | `outcome_learner` fits $\hat Q_2$ once on the full data, out of fold when `n_folds > 1`. Every path, including each selection fold's, starts from it | `test_the_hand_built_selector_is_the_fit_s` |
| candidates $M_0, \dots, M_J$, $J = 2p + 1$ | $g_1$: a main-term logistic regression of $A$ on the chosen $W$, intercept only at $M_0$. $g_2$: one logistic regression pooled over the person-nodes at risk of censoring, with one indicator per node after the first and the chosen terms of $\{A\} \cup W$. A term leaves its mechanism's pool once used | check 1 against hazard `LTMLE`; checks 2 and 3 |
| evaluate the censoring model at $A = a$ | every unit's $\hat c_k(a, W)$ reads $A = a$, and the bounded cumulative $\operatorname{bound}(\hat g_1 \prod_{s \le k} \hat c_s)$ is formed as hazard `LTMLE` forms it | check 1: the full candidate equals `_run_hazard` at `rtol=0`; evaluating at the observed $A$ fails it |
| target each candidate (16) | a per-horizon logistic fluctuation of arm $a$ alone, with $g$ not updated | check 10: the reported curve is `hazard.influence` at the selected state |
| take the best move | the move of least penalized loss is accepted when its risk is strictly below the current one. Otherwise the current targeted fit becomes the initial fit and the search runs again | `test_check_10_the_greedy_rule_on_a_scripted_table` |
| penalized log-likelihood (24) | the negative weighted log-likelihood of the targeted hazard over the at-risk person-nodes $k \le t$, plus the printed (24) with the initial $\hat Q_2$ | checks 5 and 6, with mutations of the survival ratio, the rows, the initial fit and the last node |
| cross-validate the number of moves (Fig 7) | each selection fold rebuilds the path on its training rows, fitting $g$ there and weighting the fluctuation by the training rows. The test-row penalized loss is summed over folds, and the first least sum chooses the move count. The full-data path is cut there | check 8: permuting validation events leaves the fold's fluctuation unchanged |

**Order within a node.** The paper puts the event check before censoring within an interval, and
its (11) and (24) divide by $g_1 \prod_{i < t}(1 - g_2(i))$. The container puts censoring before
the event check at a node and divides by $g\,G_k$, $G_k = \prod_{s \le k} c_s$. Censoring after the
event check in interval $t$ is censoring before the event check at node $t + 1$, so the two agree
when $c_1 \equiv 1$. `TimeToEvent` places a censoring at grid time $g_j$ at node $j + 1$, which gives
the paper's product. A wide panel with the paper's order writes a loss after interval $k$ as
$C_{k+1} = 0$. Check 7 fits one law coded both ways and gets the same path and estimates, and a
mutation that reads $G_{k-1}$ for $G_k$ moves the one-step value off the truth.

**The penalty.** The fit uses (24) as printed:

$$\operatorname{pen}_a = \frac{1}{n}\sum_i \sum_{k \le t} \frac{1}{\pi_k(a, W_i)}
\frac{\hat S(t \mid a, W_i)}{\hat S(k \mid a, W_i)}\,\hat\lambda_k(a, W_i)\{1 - \hat\lambda_k(a, W_i)\},$$

averaged over every row, with no at-risk or $A = a$ indicator. $\pi_k$ is the candidate's bounded
cumulative mechanism, and $\hat S$, $\hat\lambda$ are the initial fit. The result records
`penalty_form="printed_24"`. Three departures from the paper are stated here:

- (24) is not the influence-curve variance, which has the survival ratio squared and an at-risk
  factor. The printed form is kept because the paper's simulations used it.
- The paper does not say how the penalty enters the loss. The fit adds it to the summed loss, as
  point `CTMLE` does (`combination="sum_loss_plus_penalty"`).
- The paper does not say what follows a restart that still finds no improvement. The fit accepts
  that pass's best move, the rule of van der Laan and Gruber (2010), so every path has $J$ moves.
  Ties go to the try order: $g_1$ terms in data order, then $A$, then the $W$ of $g_2$.

The paper's $\hat Q_2$ sees the test rows of every selection fold, and the fit follows it, so
`selection_inner_folds` is refused. `SurvivalCTMLE` fits $\hat Q_2$ in sample by default
(`n_folds=1`), as the paper does. `CausalStudy` passes the `CrossFitting` default, so a study fit
cross-fits $\hat Q_2$ over 10 folds; set `CrossFitting(enabled=False)` for the paper's fit. The
`CollaborativeTMLEMethod` fields `survival_model` and `simultaneous` default to `None`, which
resolves to `"hazard"` and `False` here. An explicit `"iterated_mean"` or `True` reaches the
engine and is refused. A hazard clipped at $10^{-12}$ inside the loss is counted in
`result.selection[...].clipped`. A held cell already keeps every validation hazard away from zero,
so the clip is a backstop. The default cumulative bound `g_bounds="auto"` applies, as in
[`LTMLE`](longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm), while the
paper truncated nothing.

Each selection record also counts the search's work. `target_solves` holds the candidates scored,
one hazard targeting solve each, on the full-data path and on each selection fold's path, and `candidate_pairs` the distinct
mechanism pairs each path targeted. Regimens on one arm share that arm's search, so their
records report the same counts, and a sum over regimens counts that search once per regimen.

**Trials.** Targeting arm $a$ at horizon $t$ moves no other arm and no later node, and reads neither.
So the search scores a move as a trial: it forms and solves the candidate at arm $a$ and the nodes up
to $t$ alone, with the operations of a whole targeted fit in the same order. The risk, iteration
count and convergence of a trial equal those of the whole fit bit for bit, so exact ties between
moves stay ties. The best trial of each pass is then built as a whole fit, which everything the
search reports comes from. When the two risks of that trial differ, the pass is scored again by whole
fits. A trial whose Newton step fails, and so needs the maximum-likelihood fluctuation, is scored by a whole fit
too. `tests/unit/test_survival_ctmle_search_speed.py` compares every trial of whole searches with the
fit it stands for.

**Cost.** A path scores every remaining move at each of its $M$ steps, so it targets
$1 + M(M + 1)/2$ distinct pairs, and a restart can rescore a step once, so its solves lie between
that and $1 + M(M + 1)$. A fit runs one path per distinct arm, horizon and selection fold plus
one, serially: `n_jobs` reaches only the outcome learner. Each distinct mechanism term set is one
Newton fit per split of its branch, cached across arms and horizons, so the Newton fits lie between
the term sets one path reaches and the sets every path could reach. The full branch fits on each
outer split and a selection fold once on its training rows; the empty treatment set is a weighted
share with no fit, while the empty censoring set is fitted, and a censoring split with no fitted
node makes no fit.

`planned_fits` prints the three counts in its "Search work outside the learners" table, from the
same preflight the fit runs, and `PlannedFits.search_work` holds them; the learner count stays
exact, since the search fits no learner.

`planned_fits` also prices the search as serial work (`PlannedFits.serial_work`, Serial CPU in the
summary). Each kind of call has its own single-core power law, fitted to timings of each call in
isolation. In them $k$ is the columns of a fit, $k_2$ the censoring terms of a candidate and $L$ the
treatment levels.

| call | how many | seconds |
| --- | --- | --- |
| a trial | one per remaining move in each pass | $c\,n^a t^b$ |
| the censoring predictions of a trial | one per trial that adds a censoring term | $c\,n^a t^b(1 + \beta k)$ |
| the targeting solve and score of a whole fit | the start, and one per pass | $c\,(nT)^a$ |
| the build of a whole fit's candidate | the same | $c\,(nTL)^a(1 + \beta k_2)$ |
| a Newton fit, with one law for treatment models and one for stacked censoring models | one per distinct term set and split | $c\,\text{rows}^a k^b$ |

The point price takes the paths with no pass repeated and the middle of the orders of moves. For the
Newton fits it takes the geometric middle of full sharing (the paths of a branch share every model they
can) and least sharing (they share only the single terms), since how far the paths share is known only
as they run. The range runs from the fewest calls at each term's low calibration spread to every pass
run twice, with the most Newton fits, at its high one. Three kinds of work are not priced: a trial
that needs the maximum-likelihood fluctuation and so a whole fit, the censoring predictions formed
again after a pass accepts a censoring term, and the cross-validation score of each accepted
position. The calibration met no trial of the first kind, and the other two are small.

The calibration covers $n$ from 2,000 to 32,000 by $w$ from 7 to 50 at 20 nodes, $w = 100$ at
$n = 2{,}000$, and 10 and 40 nodes, on one BLAS thread. A held-out cell ($n = 8{,}000$,
$w = 50$) ran at a median 0.80 to 1.16 times its price, term by term, and a check at
$n = 100{,}000$, $w = 100$ at 0.86 to 1.31 times. A price past $nT = 640{,}000$, past $w = 100$, or past
$w = 50$ above $nT = 40{,}000$ is marked extrapolated. Two caveats: Newton fits on more BLAS
threads run faster than priced, and the cost per cell of a build and of the censoring predictions
rose sharply from $n = 8{,}000$ to 32,000, a cache effect their exponents carry on, so those parts
are likely priced high far past $n = 100{,}000$.

On the audit's discrete-survival law with 20 nodes and the study's 10 outer folds, at
$n = 100{,}000$ and $w = 100$ with every node a horizon, the price is about 2,000 core-hours
(650 to 14,000), about 4 days per horizon. The last horizon alone is about 340 core-hours (190 to
750): more per horizon, because the horizons share the model fits. At $n = 10{,}000$ the 20
horizons are about 180 core-hours (70 to 1,200).

Because the search runs in turn, its price is wall time whatever `n_jobs` is. When the price
and the learners' priced fits pass an hour at best, the fit raises a `CostWarning` before the
search, whatever learners it was given. The warning names the cheaper routes: fewer `horizons`
(each adds about one horizon's searches), `LTMLE` on the same `TimeToEvent` design,
`SurvivalDRTMLE`, or, as analysis choices, fewer covariates or selection folds.

**Memory.** Before it fits any model, the fit predicts the peak of its search and stops with an
error when that is more than `max_memory_bytes=` or, without it, the memory the machine has free.
The pooled $\hat g_2$ fits never build the stacked person-time design: they read it one block of
rows at a time, so the stack costs four doubles per row.
[The collaborative selection in the guard](longitudinal-tmle.md#the-collaborative-selection-in-the-guard)
gives the prediction and its calibration.

**Positivity.** The at-risk positivity check of
[the longitudinal page](longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm) reads the full-set candidate,
$\hat g_1$ on every $W$ and $\hat g_2$ on $\{A\} \cup W$, built from the cached fits. Positivity
$P(A = a \mid W) > 0$ is a condition for identifying $\psi_a(t)$ on the declared set, not a
property of the mechanism the search selected. When $A$ is collinear with a covariate the outcome
fit also reads, the search can select an intercept-only $\hat g_1$, and the estimate then rests
on $\hat Q_2$ extrapolating to an arm the data never show. The full-set candidate is the
search's own unpenalized main-term logistic fit, so it equals the hazard `LTMLE` mechanism only
when that fit uses the same unpenalized learners. A penalized learner, such as scikit-learn's
default `LogisticRegression`, moves the hazard `LTMLE` factors, and the two fits' warnings can
then differ near the threshold. `share_truncated`, `max_weight` and every other diagnostic read
the selected mechanism.

**Contrasts.** Each arm has its own selection, so a contrast combines two selected curves by the
delta method. `ate_regimen[...]` is the risk difference, and `ratio(..., view="survival")` is the
paper's (6). The paper's printed (22) and (23) are not used. Each horizon is selected separately,
so `curve()` is not forced to rise.

**Refused.** Every refusal fires before any learner and raises `CapabilityError`, as point
`CTMLE`'s do, whether it names a missing implementation or redirects to another estimator. Each
carries its roadmap item:

| request | reason | roadmap |
| --- | --- | --- |
| two or more causes, `eliminate=`, a `Separable` regimen | the paper has one event type and no third mechanism | X62 |
| a rule, a known stochastic policy, or more than two levels | the paper defines static arms of a binary $A$ | X62 |
| a modified treatment policy or a tilt; a treatment at several nodes or a later covariate | no collaborative score is derived | F5 |
| `targeting="one_step"`, a strategy other than `"greedy"`, `stopping`, `step_bound` or `iterate` changed, `msm`, `node_bounds`, `ratio_trim`, `isotonic=True` | not in the paper | X62 |
| `simultaneous=True`, a bootstrap or repeated splits | no interval claim | F18 |
| `id=` | no clustered result | X51 |
| `truncation_curve()` and `simulated_confounding` on a fitted result | each replay would rerun the selection | X62 |

`treatment_learner=` and `censoring_learner=` are refused with a redirection: the candidates are
the paper's main-term models, and `outcome_learner=` fits $\hat Q_2$. The settings of the other
point strategies, `q_bounds=` and `loss="squared"` are refused as invalid declarations. A node at
which every eligible row is censored, at or before the last horizon, is refused with the advice to
set `horizons=` before it.

**Evidence.** Checks 1 to 10 are in `tests/unit/test_survival_ctmle.py`. The reporting study
[collaborative TMLE of a risk curve](method-evidence/survival-ctmle.md) reads the points at the
paper's laws with a correct outcome model, in sample and with two outer folds for the initial fit.
Every gated bias passes, and at OR 15 the RMSE of the risk of arm 1 is 0.54 times that of hazard
`LTMLE` with the full treatment model. The support rows G50 cover the treated risk and the
difference at visit 2 of those fits, points only, with `hazard_pooling="pooled"`; another
configuration reads experimental. The study declares no property cell, so the validation grid does
not list it.

## Validation issues special to this method

The selected fit uses the same arm check as point-treatment TMLE. A constant cost in an
arm leaves each estimate that reads it without a Wald interval.

**A favourable comparison against plain TMLE can be won by a selector that selects nothing.** When
the outcome regression is correctly specified, the *empty* propensity model is a legitimate
mean-squared-error-minimising choice, and the ordered selector makes it on all five fixed
`n = 700` unit-test seeds. That is right rather than a defect. It also means such a comparison is
not evidence that the search discriminates between covariates.

The claim that it does discriminate is therefore tested where selecting nothing is *wrong*. With
the outcome model reduced to a constant, the e2e test fits three seeds at `n = 1,500`. The search
includes the confounder on each seed, and the test allows the instrument on at most one. A
do-nothing selector has mean absolute error 0.695 there, against 0.036
(`tests/e2e/test_ctmle.py::TestSelectionIsForcedWhenTheOutcomeModelCannotHelp`).

**No R package implements the same complete selector.** `tmle3` is a design reference for the
shared out-of-fold-nuisance and pooled-fluctuation architecture, and it localises the convention
that training rows use fold fits while new rows use a full-training refit. It does not implement
C-TMLE selection. The candidate search is therefore accepted on the paper equations, the exact
identities, the row-membership audits, the mutation controls, the score checks, and the registered
studies. It is not accepted on numerical R parity. The indexed construction rule and the final step
are the exception. R `ctmle` implements both, and a fixture compares them on R's own arrays (see
[candidate sequences](#candidate-sequences)).

**Scoring only one contrast is a load-bearing mutation.** The multi-arm selector's joint penalty is
checked by a mutation that scores only the first contrast. It changes the penalty by more than 100.

**The selector paths publish no inference.** The greedy, ordered, discrete, lasso, and learners
paths refuse `ci`, `pvalue`, and `std_error`. Each accessor raises `CapabilityError`. Two declared
fits are the exception, and the paragraph on a declared full candidate below states them. The
refusal says that the reported curve is the ordinary efficient influence curve at the candidate the
search stopped at, or at the final-step candidate. It also says that no result shows it is this
estimator's influence curve when that working mechanism is not consistent for the treatment law.

The point estimate, the selection path, and the curve remain. Two accessors report the retained
diagnostic. `plugin_std_error` gives the plug-in standard error of that curve. `plugin_interval`
gives its Wald interval. Both are a diagnostic. Neither is a confidence statement.

The reports follow the accessors. `summary()` prints the diagnostic in a `plug-in SE (diagnostic)`
column, and prints no interval column. `to_frame()` emits `inference`, `plugin_std_err`,
`plugin_interval_lower`, and `plugin_interval_upper` in place of `std_err`, `ci_lower`, `ci_upper`,
and `p_value`.

Five derived operations refuse for the same reason. A contrast of two refused estimates is itself
refused. A simultaneous band is a joint confidence statement, so a selector fit builds none. An
explicit `simultaneous=True` also builds no band and emits no warning. The default is `None` (a
band wherever the fit defines one), and the Settings section of `summary(detail="full")` names the omission when the fit reports more
than one estimate.

An E-value reads the estimate and its interval, so every E-value branch reports `unavailable` on these
paths. `rank_exposures()` adjusts one p-value per candidate, so it refuses at its entry point
rather than after it has fitted one model per candidate. `tipping_gamma(use_ci=True)` refuses on
these paths, and on every `CTMLE` fit, because the tilt of a collaborative fit keeps the
missing-at-random spread off $\gamma = 0$ as a diagnostic
([targeted missingness tilt](validation-methods.md#targeted-missingness-tilt) gives the reason).

Two sweeps keep running, and each renames three columns. `truncation_curve()` and
`missingness_tilt()` report one point estimate per grid point, which needs no influence curve. Each
one emits `plugin_std_err`, `plugin_interval_lower`, and `plugin_interval_upper` in place of
`std_err`, `ci_lower`, and `ci_upper`. `tipping_gamma()` keeps its default `use_ci=False` search of
the point estimate, and it answers for these paths.

[F18](../roadmap.md#f18-selector-path-c-tmle-inference) is the condition that reopens this. It
reopens when it supplies the estimator's influence curve. A result that reopens a path must bound
the adaptive-mechanism term without conditioning on the outcome regression, or must show that the
term is a product. A term that is linear in $g_n - g_0$ when $\bar Q$ is wrong does not qualify.

**A declared full candidate is the ordinary TMLE.** Two declarations select nothing. A `discrete`
fit whose declared list holds one candidate, equal to the full adjustment set, is the first. A
`learners` fit with an empty `treatment_candidates=` list is the second: its one candidate is
`treatment_learner` on every covariate. Each takes the ordinary TMLE status. It reports `ci`,
`pvalue`, `std_error`, a simultaneous band, and every derived operation that the TMLE fit reports.
The [natural-extension verdicts](natural-extension-verdicts.md) record this as part (j).

A single declared `learners` entry gives two candidates. That fit selects and keeps the plug-in
status.

| item | content |
| --- | --- |
| base result | the TMLE interval result that [point-treatment TMLE](point-treatment-tmle.md) cites |
| argument | the search has one candidate, so it selects nothing. The candidate is the full set, so the mechanism is the TMLE mechanism, and the estimator is the TMLE estimator |
| key | `declares_no_selection` in `src/cleverly/estimators/ctmle.py`. It reads the strategy, the declared lists, and the prepared covariate names. It never reads the fitted path |
| match rule | one candidate that holds each prepared covariate name once, in any order. A repeated candidate counts as two candidates. A repeated name is not the full set |
| admitted configurations | every configuration that `CTMLE` accepts: in sample and cross-fitted, two or more arms, fixed weights, `delta=` in sample, `ey`, `ate`, `rr`, `or`, a simultaneous band, `repeats`, and `n_bootstrap` |
| refit rule | a refit appends each covariate that `CausalData.with_extra_covariate` recorded to every candidate. So the `random_common_cause` refit of an admitted fit is the TMLE refit, and it keeps the status |
| still refused | the omitted-variable bound. It keys on the fitted method, and its sentence tells the caller to fit `TMLE` |
| evidence | `tests/unit/test_ctmle.py::TestEquivalenceWithPlainTmle` pins point, curve, standard error, interval, p-value, band, and bootstrap draws against `TMLE` to `1e-12` on ten configurations. `tests/unit/test_ctmle_candidate_sequences.py::test_an_empty_learners_list_is_the_ordinary_tmle` does the same for the empty `learners` list. The registered `TMLE` studies cover the identical estimator |

The key reads the declaration, so a caller knows the status before the fit. A key on the fitted path
would admit a fit whose candidate list happened to stop at the full set. The caller cannot predict
that stop. `TestOnlyTheDeclaredFullCandidateIsAdmitted` holds the controls. A single partial
candidate, a two-candidate path that stops at the full set, and `[full, full]` all refuse. A
mutation that keys on the fitted path admits the stopping control, and so fails it.

Van der Laan and Gruber (2010), Theorem 2, establishes the population mean-zero identity that
supports collaborative consistency when the outcome regression is correct. It does not establish
the variance of an estimator using an estimated outcome regression and an inconsistent working
mechanism. Theorem 4 assumes the needed mean-zero rate and adaptive-mechanism expansion rather
than proving them for the selector. The pinned R `ctmle` computes a binary parametric term for each
candidate, then uses the selected candidate's variance. Neither source derives the influence
function of the package's nested stopping-index procedure. The cross-validation oracle inequality
does not close that gap either, because it bounds risk and states no limit law.

[F18](../roadmap.md#f18-selector-path-c-tmle-inference) records the gap. Adaptive debiased machine
learning and selective inference for cross-validation are candidate frameworks, but their fixed
oracle-model, Gaussian quadratic-selection, and joint-Gaussian-selection conditions have not been
established for this selector.

The table separates the plug-in interval from R's parametric-term interval.

| interval | what it is | R `ctmle` 0.1.2 at `18de559` |
| --- | --- | --- |
| `plugin_interval` | the Wald interval of the plug-in variance of $D^*$ at the bounded $g$ | the first value `calc_varIC` returns. `ctmleDiscrete` does not report it |
| `logistic_plugin(result)["ate"].plugin_logistic_interval` | the Wald interval of $D^* + \text{term1}\,I^{-1}(A - g)\tilde W$, with $\tilde W$ the selected covariates and an intercept | the second value of `calc_varIC(..., ICg = TRUE)`, which `ctmleDiscrete` reports as `var.psi` and `CI` (`R/functions_discrete.R`, lines 200 and 201, and `R/ctmle_discrete.R`, lines 181 to 196) |

`logistic_plugin` covers `ate`, `ey1` and `ey0` of a greedy, ordered or discrete fit of a binary
treatment, fitted in sample without weights, missing outcomes or `intermediate=`. The term is a
parametric-estimation correction only for an unpenalized main-terms logistic treatment learner.
For any other learner it is R's formula at that learner's prediction. Neither interval carries a
coverage claim, and the `working_mechanism_plugin` status does not change. At a correctly specified
outcome regression the term is close to zero.
`tests/unit/test_ctmle_logistic_plugin.py` compares the diagnostic with R's own `calc_varIC` on the
inputs of one fit, and with a misspecified-outcome witness where the term is not zero.

Leeb and Pötscher (2006) supply a nonuniformity warning in a finite-dimensional regression
subset-selection model; their theorem has not been transferred here. A working-mechanism plug-in
standard error makes no conditional-coverage claim and is not inferential output. The number is
reachable under `plugin_std_error` and `plugin_interval`, and under no inferential name. No result
here covers near-ties between candidates.

### The per-arm outcome-adaptive design

`strategy="oat"` has two treatment designs. The `oat_design=` setting selects one.

| design | treatment mechanism | status |
| --- | --- | --- |
| `"per_arm"`, the default | for each arm $a$, a binary regression of $1\{A = a\}$ on the one column $\bar Q_n(a, W)$. Column $a$ holds $P(A = a \mid \bar Q_n(a, W))$, so the rows are not a distribution over the arms | `"generated_design_plugin"` on every fit that `per_arm_parametric_support` refuses. See [the applied revert](#the-applied-revert). An admitted fit reports `"influence_curve"`. See [parametric per-arm intervals](#parametric-per-arm-intervals) |
| `"shared"` | one categorical regression of $A$ on the vector $[\bar Q_n(a, W) : a]$, as the archived `ctmle3` `LF_oat` fits it | `"generated_design_plugin"` on every fit |

Both designs use the ordinary $K$-column mean fluctuation. Its columns $1\{A = a\}/g_a$ have
disjoint supports, so under the per-arm design each arm keeps its own coefficient. At
convergence, each coefficient equals the scalar fluctuation on that arm's column alone.
`tests/unit/test_outcome_adaptive_per_arm.py` checks this to `1e-9`.

The source is Benkeser, Cai and van der Laan (2020), *Statistical Science* 35(3), 484-495,
doi:10.1214/19-STS735. The published article and its supplement were not readable here, so the
locators below are those of the preprint, arXiv:1901.05056v1. The preprint numbers its
appendices inconsistently: the text cites "Appendix G" for the conditions, which are in
Appendix F, and the Remark cites "Appendix F" for the direct ATE estimator, which is in
Appendix D.

The table states the construction of the per-arm curve of Theorem 1. `plugin_std_error` and
`plugin_interval` report it as a diagnostic. No fit that the predicate refuses reports it as an
interval, because condition (v) fails for an estimated outcome regression. An admitted fit reports
the [stacked curve](#parametric-per-arm-intervals) instead.

| item | content |
| --- | --- |
| base result | Theorem 1 (preprint p. 9) and its construction, Section 3, steps 1-7 (pp. 8-9). Conditions (i)-(vi) and the proof are in Appendix F, "Details for Theorem 1" (pp. 28-33) |
| the diagnostic curve | $D(O \mid \bar Q_0, Q_{0,W}, G_0(\cdot \mid \bar Q_0))$, the influence function of Theorem 1, with $G_0(a \mid \bar Q_0) = P(A = a \mid \bar Q_0(a, W))$. It is not the efficient influence function. Its variance is at most the efficient variance |
| the generated-design term | the proof writes the remainder as $R_{21} + R_{22} + R_{23} + R_{24}$ (pp. 30-31). $R_{24}$ is the effect of the generated regressor. Lemma 1 and condition (v) bound it by $\lVert \bar Q_n - \bar Q_0 \rVert$, and condition (ii) makes the product second order. $R_{22}$ is condition (vi) and $R_{23}$ is condition (iii). Condition (v) fails for an estimated outcome regression, so $R_{24}$ is first order. See [the applied revert](#the-applied-revert) |
| the measurability step | the proof replaces $A$ by $G_0(\cdot \mid \bar Q_n, \bar Q_0)$ inside $P_0[(G_n - A) f]$. That step needs $f$ to be a function of $(\bar Q_n(W), \bar Q_0(W))$. In `cleverly`, $Q^*(a, W) = \operatorname{expit}(\operatorname{logit} \bar Q_n(a, W) + \epsilon_a / g_a(\bar Q_n(a, W)))$, and the fluctuation reads column $a$ only. So $Q^*(a, \cdot)$ is a function of $\bar Q_n(a, W)$, in sample and in each fold |
| (a) one arm mean | Theorem 1 directly. The design is the arm's own initial prediction |
| (b) every arm | an indicator reduction to $1\{A = a\}$ for each arm, as the Remark on p. 10 states: "repeating the entire procedure but switching the labeling of the treatment". Then a fixed-dimension stack of the $K$ curves on the same rows. The joint covariance comes from the stacked curves |
| (c) contrasts | linearity for `ate` and `par`. The delta method for `rr`, `or` and `paf`, with `rr` and `or` on the log scale. `ey_obs` has the curve $Y - E[Y]$. The default band is the multiplier band of the stack |
| (d) cross-fitted | Appendix D, "Cross-validated CTMLE" (p. 26): fold-trained $\bar Q_{n,v}$ and $G_{n,v}(\cdot \mid \bar Q_{n,v})$, and one coefficient pooled over the validation rows. Sample splitting replaces the Donsker part of condition (iv). The fit pools one coefficient per arm and has no fold-local update. The plug-in is the stacked whole-sample mean, not the mean of fold means. Near-equal folds make the difference $O(V/n)$ |
| (e) fixed weights | Theorem 1 under the weight-tilted law. The weighted projection gives the same identity, and the weight is a known bounded factor. Weights declared estimated take the `"estimated_weight_plugin"` status. The argument that an interval conditions on the weights concerns the efficient curve, and this curve is Theorem 1's. No cell of the registered study measures estimated weights |
| (f) repeated splits | each draw is asymptotically linear with the same split-free curve, so the median estimate is the estimator of Chernozhukov et al. (2018), equation (3.14). A default band beside `repeats > 1` is refused, as for `TMLE` |
| variance | in sample, the empirical variance of the reported curve. Cross-fitted, the variance of the stacked out-of-fold curve |
| conditions | (i) the curve equation is solved to $o_P(n^{-1/2})$. (ii) $\bar Q_n$ and $Q^*_n$ converge at $o_P(n^{-1/4})$ in $L_2(P_0)$. (iii) the treatment learner is consistent for $P(A = a \mid \bar Q_n(a, W))$ at $o_P(n^{-1/4})$. A misspecified learner makes $R_{23}$ first order whenever $Q^*_n - \bar Q_0 = O_P(n^{-1/2})$, which includes every correctly specified parametric outcome model. (iv) the curve converges in $L_2$, and in sample its class is Donsker. (v) $G_0(\cdot \mid \bar Q_n, \bar Q_0)$ is differentiable in $\bar Q_0$ with a bounded derivative. This condition fails for a root-$n$ outcome regression on a continuous $W$, as the next section states. (vi) the term from fitting $G$ on the initial $\bar Q_n$ is negligible. Positivity: the projection $P(A = a \mid \bar Q_0(a, W))$ lies inside `g_bounds`. Also iid rows, or fixed known weights, and a consistent outcome regression. A correct $g$ alone does not give consistency |
| the source's warnings | Section 4.1 (p. 12): "the estimated standard errors of CTMLE had poor performance, often underestimating the true variability of the estimator". The Discussion (pp. 17-18) calls the CTMLE "an irregular estimator, it may perform poorly for certain data generating distributions", and notes "the poor behavior of the confidence intervals in both simulations". The limit is pointwise at a fixed law. It is not locally uniform |
| the diagnostic's cases | `strategy="oat"`, `oat_design="per_arm"`, complete outcomes and treatment, no `strata=`, no weights or fixed weights, and `repeats >= 1`. In sample and cross-fitted, at any arm count. Estimands `ey`, `ey1`, `ey0`, `ate`, `rr`, `or`, `ey_obs`, `par` and `paf`. The coefficients of a conditional contrast's projection on complete, unstratified data, as points, are a further case ([per-arm C-TMLE points](conditional-effects.md#per-arm-c-tmle-points)). These fits report the diagnostic curve, and they withhold their interval unless `per_arm_parametric_support` admits them |
| withheld | every `strategy="oat"` fit of either design that `per_arm_parametric_support` refuses. [F19](../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference) holds the generated-design term of both designs. A per-arm fit with `strata=`, `delta=` or `treatment_delta=` reports a point estimate under [the contract below](#baseline-strata-and-missing-data-in-the-per-arm-design), and the predicate refuses it on the `strata`, `missing_outcome` or `missing_treatment` axis |
| `effect_modification=` | the fit is refused when its rows do not [identify the targeting update](msm-projections.md#rows-that-identify-a-point-treatment-model) |
| bootstrap | `n_bootstrap=` is a diagnostic on every `oat` fit. Theorem 1 does not cover the bootstrap of a superefficient estimator |
| predicate | `per_arm_parametric_support(estimator, data)` in `cleverly.estimators.ctmle` returns a `SupportVerdict` with `admitted`, `axis` and `detail`. It admits a per-arm fit with `outcome_learner` exactly `ParametricOutcome` and `treatment_learner` exactly `ParametricMechanism`, on an arm-coded treatment of any arm count, declared with `arm_columns` equal to the number of arms minus one, with complete and unstratified data, and with fixed observation weights or none. The fit is in sample, or cross-fitted inside the fold-count cap with any `repeats`. `axis` names the first unmet requirement. The predicate reads the configuration and the prepared data, and never a fitted array. An admitted fit reports `"influence_curve"` with the stacked-equation curve of [X58](../roadmap.md#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome). An arm whose stack fails takes `"stack_failure_plugin"` on the estimates that read it |

**The shared design publishes no inference.** It fits one categorical mechanism on the outcome
predictions of every arm. Theorem 1 covers one scalar design, and no reviewed result supplies the
vector influence function or the covariance of the shared construction. Cramér--Wold combines
scalar expansions that are already established. It cannot establish the missing ones. DOPE and
outcome-adapted AutoDML prove sample-split results with a representation learned on an
independent sample.

Every `oat_design="shared"` fit takes the `"generated_design_plugin"` status.
`ci`, `pvalue` and `std_error` raise `CapabilityError` with the reason of the status, and the
`summary()` column is `plug-in SE (diagnostic)`.

At `n = 1,000`, the registered point-treatment pair
resolves a finite-sample deficit in the standard-error ratio without invalid coverage. The
multi-arm pair resolves no deficit. Neither measurement identifies a first-order term. The
per-arm measurement does, because its study pins the design to the truth in a paired cell.
[F19](../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference) records the shared
design, the generated-design term and uniformity for both designs.
[RM20](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm20-intervals-outside-every-claimed-contract) records the first decision.

The selector paths report no interval. Each one reports the spread of the ordinary plug-in curve
as a diagnostic. Ordinary TMLE conditions alone do not establish validity after selection, and
`cleverly` claims neither conditional selector coverage nor collaborative-double-robust coverage.

The full-refit bootstrap reruns each adaptive construction. No reviewed theorem validates it for a
selector path or for either outcome-adaptive design. On those paths, `summary()` therefore prints
the standard deviation of the replicate estimates as `bootstrap SD (diagnostic)`, and a
`percentile range (diagnostic)`, with a note that the range is not a confidence interval.
`to_frame()` emits
`bootstrap_sd`, `bootstrap_range_lower` and `bootstrap_range_upper` in place of
`bootstrap_std_err`, `bootstrap_ci_lower` and `bootstrap_ci_upper`. The targeted-HAL bootstrap
result cited in the audit fixes its data-adaptive complexity bound rather than reselecting it.

| where to read the evidence | what is there |
| --- | --- |
| [selector-based point-treatment C-TMLE](method-evidence/selector-based-point-treatment-c-tmle.md) | greedy, ordered, and discrete selectors, comparator-backed against R `ctmle` 0.1.2, with a forced-selection versus empty-path control. Parity is unpenalized, non-cross-fitted, and binary-ATE only |
| [C-TMLE0 derivative covariate](method-evidence/ctmle-derivative.md) | `strategy="derivative"` on three binary scenarios, at a declared penalty pair, at the package's own penalty cross-validation, and with a constant outcome regression. Against R `ctmle` type 3, the constant regression gives `superior` and the other two comparisons give `equivalent`. All six truth tests and all 21 property cells pass |
| [outcome-adaptive point-treatment C-TMLE](method-evidence/outcome-adaptive-point-treatment-c-tmle.md) | the shared design, comparator-backed against the archived `ctmle3`, including a pinned-versus-estimated design pair that measures the finite-sample cost of estimating the design |
| [outcome-adaptive per-arm C-TMLE](method-evidence/outcome-adaptive-per-arm-c-tmle.md) | the per-arm design, comparator-backed against R `drtmle` 1.1.2 with `adapt_g = TRUE`, by a binary recode per arm, on two laws with an arm-specific outcome index and an instrument. Its declared revert cells are red, so every per-arm fit with a scikit-learn learner withholds its interval. [The applied revert](#the-applied-revert) gives the cells |
| [outcome-adaptive per-arm C-TMLE (parametric)](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric.md) | the stacked interval of the in-sample per-arm fit with `ParametricOutcome` and `ParametricMechanism`. Python property evidence, no comparator. Calibration on six laws, two negative controls that read red, the sharp null and power. |
| [outcome-adaptive per-arm C-TMLE (parametric crossfit)](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric-crossfit.md) | the stacked interval of the cross-fitted per-arm fit at five folds, at one draw and at the median of three draws. Python property evidence, no comparator. Calibration from $n = 500$ to $n = 8000$, two negative controls that read red, and the sharp null |
| `tests/diagnostics/x17_generated_design/` | the generated-design term $c^\top \mathrm{IF}_\beta$ restores the standard-error ratio on the binary law |
| `tests/unit/test_outcome_adaptive_per_arm.py` | an exact law on which the two designs differ, the curve of Theorem 1 row by row, in-sample and cross-fitted longhands to `1e-8`, the joint covariance, and fixed weights against duplicated rows. Its class `TestEachMutationFailsItsCheck` applies 13 mutations by `monkeypatch`, and each one fails its check |
| `tests/unit/test_shared_oat_replay.py` | the shared design refits replication 0 of each registered `ctmle3` study to its committed rows |
| [estimator variants over registered targets](evidence.md#estimator-variants-over-registered-targets) | the candidate-path identities, the selection mutations, and the outcome-adaptive design witnesses |

### The applied revert

A per-arm fit takes `"generated_design_plugin"` unless `per_arm_parametric_support` in
`cleverly.estimators.ctmle` admits it. The predicate replaced the global per-arm
flag. Every fit with a scikit-learn learner takes the status, and the reason
names condition (v) and the registered study.

The study `ctmle-oat-per-arm` fits scikit-learn learners. It declared its positive coverage and
calibration cells as the revert cells. Before the run, it declared that a red cell with no defect
withholds the interval of every fit the study measures. The table gives the run at the declared
budgets.

| cells | standard-error ratio | coverage |
| --- | --- | --- |
| primary, binary law, seven estimands | 0.78 to 0.85 | 0.888 to 0.916 |
| primary, three-arm law, nine estimands | 0.76 to 0.92 | 0.859 to 0.936 |
| calibration, binary, three-arm, weighted and repeated fits | 0.84 to 0.89 | 0.900 to 0.911 |
| generated design, estimated $\bar Q_n$ | 0.84 and 0.89 | 0.901 and 0.919 |
| generated design, $\bar Q_n$ pinned to the truth | 0.997 and 1.009 | 0.946 and 0.950 |
| the $n$ ladder, $n$ = 500, 2,000 and 8,000 | 0.83, 0.86 and 0.86 | 0.90 to 0.92 |
| type I error at the sharp null | 0.88 | 0.904 |
| the default band over the three-arm family | not applicable | 0.871 joint coverage |

The shipped fit with scikit-learn learners builds no band. The study's band cell calls `simultaneous_bands` on the plug-in
curves of its own fit. It measures the band that the per-arm design would build from those curves.

The deficit does not shrink with $n$. The comparator-backed comparison with R `drtmle` 1.1.2, with
`adapt_g = TRUE`, shows agreement with `cleverly` to `1e-8` in each estimate and standard error. The bias is equivalent to zero in each
cell. So the code computes the curve that the paper states, and that curve omits a term.

The cause is condition (v). For a root-$n$ outcome regression on a continuous $W$, the
derivative in that condition grows like $n^{1/2}$, so $R_{24}$ is first order. The remainder is
linear in $\bar Q_n - \bar Q_0$, with the factor $1 - g_0 / G$. For a parametric outcome
model, the omitted term is $c^\top \mathrm{IF}_\beta$, with
$c = E[(1 - g_0 / G)\, \partial \bar Q / \partial \beta]$. The paper reports the same
symptom: its Section 4.1 (p. 12) and its Discussion (pp. 17-18) state that the standard errors
underestimate the variability.

`tests/diagnostics/x17_generated_design/run.py` adds $c^\top \mathrm{IF}_\beta$ to the
reported curve, with the true $g_0$, on the binary law. Its `reading.txt` gives the result over
400 draws.

| fit | $n$ = 1,500: ratio, coverage | $n$ = 6,000: ratio, coverage |
| --- | --- | --- |
| per-arm, estimated $\bar Q_n$ | 0.876, 0.900 | 0.831, 0.905 |
| the same curve with $c^\top \mathrm{IF}_\beta$ | 1.034, 0.960 | 0.983, 0.950 |
| per-arm, $\bar Q_n$ pinned to the truth | 0.997, 0.938 | 0.988, 0.950 |

The term needs the full mechanism $g_0$ and the influence function of the outcome learner. The
per-arm design exists to avoid the first, and no source read here gives it for a flexible learner.
[F19](../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference) holds it.

[X58](../roadmap.md#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) part (a)
ships a corrected interval for a regular parametric outcome model. See
[parametric per-arm intervals](#parametric-per-arm-intervals). Outside its support predicate, a
per-arm fit withholds its interval. The point estimate stands, so the per-arm design stays the
default.

### Parametric per-arm intervals

A per-arm fit with `ParametricOutcome` and `ParametricMechanism` reports an interval, in sample or
cross-fitted, when `per_arm_parametric_support` admits it. The reported curve is the curve of one stacked
Z-estimator. It is not the curve of Theorem 1, and it carries the generated-design term that
condition (v) lets Theorem 1 drop. The registered study
[`ctmle-oat-per-arm-parametric`](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric.md)
measures the in-sample fit, and [X58](../roadmap.md#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome)
part (a) delivered it. Part (c) adds the cross-fitted fit, which the next paragraphs call the
V-fold stack. Parts (b) and (d) add three or more arms, known observation weights, the targets
`ey_obs`, `par` and `paf`, and the simultaneous band.

The module `cleverly.estimators._oat_stack` computes the curve.

A [polynomial retry](nuisance-learners.md#parametric-learners-with-a-stacked-score) fixes the
training center and scale separately for each recovered arm and fold. Both training scores and
held-out predictions use those coordinates. Inside the basis clip the derivative of $u^j$
with respect to the input logit is $j u^{j-1}/s$ for $j\ge1$. At and beyond either edge it is zero.

Write $\theta=D\tilde\theta$, where $D$ expands recovered polynomials into raw powers and
acts as the identity elsewhere. With estimating functions $U$ and Jacobian $A$, the transformed
system has score $D^\top U$ and Jacobian $D^\top A D$. Its curve is
$-D^{-1}A^{-1}U$, with the same mean rows, including the generated-design term. This identity
holds for each realized training sample.

**The stack.** Let $x(A, W)$ be the declared outcome feature row, $x_a(W) = x(a, W)$, and
$\phi$ the declared mechanism basis. Write $q_a = \operatorname{expit}(x_a^\top \beta)$,
$R_a = 1\{A = a\}$ and $G_a = \operatorname{expit}(\phi(q_a)^\top \gamma_a)$. The bounds $(lo, hi)$
clip $G_a$ to $\tilde G_a$, and $H_a = 1 / \tilde G_a$. The fit has four stages.

| stage | parameter | estimating function for one row |
| --- | --- | --- |
| outcome GLM | $\beta$ | $x(A, W)\,(Y - \operatorname{expit}(x(A, W)^\top \beta))$ |
| mechanism of arm $a$ | $\gamma_a$ | $\phi(q_a)\,(R_a - G_a)$ |
| fluctuation of arm $a$ | $\epsilon_a$ | $R_a H_a (Y - Q^*_a)$, with $Q^*_a = \operatorname{clip}\big(\operatorname{expit}(\operatorname{logit}(\operatorname{clip}(q_a, 1 - \alpha, \alpha)) + \epsilon_a H_a),\, 1 - \alpha,\, \alpha\big)$ |
| mean of arm $a$ | $\psi_a$ | $Q^*_a - \psi_a$ |

The parameter $\theta = (\beta, \gamma_0, \epsilon_0, \gamma_1, \epsilon_1, \psi_0, \psi_1)$ solves
$P_n U(\theta) = 0$, a square system of fixed dimension. Its Jacobian
$A = E[\partial U / \partial \theta^\top]$ is block lower triangular in that order
(Stefanski and Boos, 2002, Section 3). The curve of $\psi_a$ is the $\psi_a$ row of
$-A_n^{-1} U_i(\theta_n)$, with every block of $A_n$ analytic and evaluated at $\theta_n$ (Saul and
Hudgens, 2020, equation 2). The ATE curve is the difference of the two arm rows. `rr` and `or`
apply the delta method to the two rows, and the arm covariance is the sample covariance of the two
rows over $n$.

No block reads $g_0$. Each block is a sample average of observed quantities. Where a population
term reads $g_0(a \mid W)$, the sample block reads $R_a$, whose conditional mean is $g_0(a \mid W)$.
So the correction needs no full-mechanism model. The full-mechanism route, which would add
$c_a^\top \mathrm{IF}_\beta$ from a declared $g_0$, is dominated: it is correct only when the
outcome model is correct and $\kappa_a = 1$. It is not built, and the refusal of a declared
`treatment_probabilities=` by `CTMLE` stays.

**The closed form.** Write $q = q_a(W)$, $v = q(1 - q)$ and $G = \tilde G_a$ at the limit. Define
$d_a = E[v\, x_a]$ and $e_a = E[(g_0 / G)\, v\, x_a]$. The sample form of $e_a$ is
$P_n[R_a H_a v x_a]$. Define

$$
\kappa_a = \frac{E[v / G]}{E[g_0\, v / G^2]},
$$

with the sample form $P_n[v H_a] / P_n[R_a v H_a^2]$.

When the outcome model is correct, $\bar Q_0(a, W) = \operatorname{expit}(x_a^\top \beta^*)$, so
$\epsilon_a^* = 0$ and $Q^*_a = q$. The blocks that carry a factor $\epsilon^*$ or
$E[Y - q \mid A = a, W]$ vanish. The block $A_{\epsilon, \beta}$ equals $-e_a$ exactly. The
triangular solve then gives

$$
\mathrm{IF}_{\psi_a} = (q - \psi_a) + \kappa_a R_a H_a (Y - q) + (d_a - \kappa_a e_a)^\top \mathrm{IF}_\beta .
$$

When the mechanism model holds for the projection and no bound binds, $G = P(A = a \mid q)$. The
tower property gives $\kappa_a = 1$, and $d_a - e_a = E[(1 - g_0 / G)\, v\, x_a] = c_a$. The curve
is then the oracle diagnostic of [the applied revert](#the-applied-revert), with the observed $R_a$
in place of $g_0$. When the outcome model is wrong, $\epsilon_a^* \ne 0$, every block enters, and
the curve is the general $-A^{-1} U$.

The generated-design term $c_a^\top \mathrm{IF}_\beta$ is large when the outcome design holds a
covariate that predicts treatment and not the outcome. The instrument $W_3$ of `binary_active` is
one. The study's shipped-curve control reads a standard-error ratio of 0.85 on that law. The
quadrature module `tests/studies/oat_parametric_quadrature.py` and `tests/unit/test_oat_stack.py`
give each block a witness on a law where the block is nonzero.

**Conditions.** The claim holds under the conditions of van der Vaart (1998), Theorem 5.21
(Section 5.3, p. 52) for the stacked equations.

| condition | text |
| --- | --- |
| C-model | The feature map and the basis are fixed before the fit, from a fixed vocabulary. They have fixed dimension, and the GLMs are unpenalized |
| C-id | A unique $\theta^*$ solves $P U(\theta) = 0$. $A(\theta^*)$ is nonsingular. The maximum likelihood fits exist with probability tending to one, so there is no separation |
| C-consistency | $\theta_n \to \theta^*$ in probability. Each stage is a concave log-likelihood or a monotone one-dimensional score, so consistency follows stage by stage under C-id |
| C-Lipschitz | On a neighbourhood of $\theta^*$, $\lVert U_{t_1} - U_{t_2} \rVert \le \dot U \lVert t_1 - t_2 \rVert$ with $P \dot U^2 < \infty$, and $P \lVert U_{\theta^*} \rVert^2 < \infty$. The outcome score needs $E\lVert x \rVert^4 < \infty$ and $E\lVert \phi \rVert^4 < \infty$. With `g_bounds="auto"`, $G^*_a$ stays away from 0 and 1 |
| C-clip | No clip has positive probability at $\theta^*$. The paragraph on clips below states the cases |
| C-solve | Each fluctuation score is solved to $o_P(n^{-1/2})$. The fit tests `Fluctuation.converged` |
| C-psi0 | For coverage of $\psi_0$, the outcome model is correct, or $\tilde G^*_a = g_0(a \mid \cdot)$ for each arm |

C-id and C-solve can fail on one sample. The failure status below handles each failure.

**What the interval covers.** The limit is $\psi^*_a = E[Q^*_a(W)]$ at $\theta^*$, where
$\epsilon^*_a$ solves $E[(g_0 / \tilde G^*_a)(\bar Q_0(a, \cdot) - Q^*_a)] = 0$. So

$$
\psi^*_a - \psi_{0,a} = E\big[(1 - g_0 / \tilde G^*_a)\,(Q^*_a - \bar Q_0(a, \cdot))\big].
$$

The gap is zero when the outcome model is correct, because then $Q^*_a = \bar Q_0$. It is also zero
when $\tilde G^*_a = g_0(a \mid \cdot)$ after the clip. Otherwise it is nonzero. The interval covers
the arm mean $\psi_0$ when the outcome model is correct, and its limit $\psi^*$ otherwise. Dropping
$W_1$ from the outcome features of `binary_active` moves the arm means from $\psi_0 = (0.4407, 0.5593)$
to $\psi^* = (0.4041, 0.5959)$. The pseudo-true cells of the study cover $\psi^*$ at the nominal
rate and cover $\psi_0$ at 0.31 to 0.57.

The map $\psi^*(P)$ is defined by smooth equations. It is pathwise differentiable in the
nonparametric model under the conditions above, and the stack is asymptotically linear with that
gradient. So the estimator is regular for $\psi^*$, and its coverage of $\psi^*$ is locally uniform
near each law that meets the conditions. For $\psi_0$ off the outcome model, the claim is regular
only inside the model where the outcome GLM holds.

The interval is pointwise. F19 keeps uniformity over the nonparametric model. The package claims no
efficiency gain. Inside the parametric outcome
model, the g-computation plug-in has the curve $(q - \psi) + d_a^\top \mathrm{IF}_\beta$, so this
estimator is not more efficient than it there.

**The clips and the `"auto"` bound.** Four clips act on the stack: `g_bounds` on $G_a$, `alpha` on
$q_a$ before the logit, the outer re-shrink of $Q^*_a$, and the basis clip of $\operatorname{logit} q$.
Each clip is Lipschitz, and its derivative is 0 or 1 off the kink. The Jacobian carries the
indicator of the unclipped side. A binding `g_bounds` limit is inside the theory, because it only
changes $\kappa_a$. The study cell `bounds_active` measures calibration with a limit that clips a
share of the rows.

Condition C-clip needs $P(\tilde G_{\gamma^*}(q^*) \in \{lo, hi\}) = 0$, $P(q^* \in \{1 - \alpha, \alpha\}) = 0$
and $P(Q^*_a \in \{1 - \alpha, \alpha\}) = 0$, and the same for the basis clip. A continuous $W$
and a nonconstant index meet it. A discrete $W$ can fail it. Under C-clip the map
$\theta \mapsto P U_\theta$ is differentiable at $\theta^*$, and $A_n$ is consistent for $A$.

`g_bounds="auto"` resolves to $lo_n = 5 / (\sqrt{n} \log n)$ and its complement. The stack treats
the resolved bounds as constants of the fit. This is exact for the fit.

Two consequences follow. The limit needs $G^*_a$ bounded away from 0 and 1, because $lo_n \to 0$.
With a wrong outcome model, $\psi^*_n$ can move with $n$ while a bound binds, and the summary says
so. The study cell `auto_bounds` runs the default on `binary_active` at $n = 1500$.

**The alpha caveat.** When the inner `alpha` clip binds with positive probability and the outcome
model is correct, $\epsilon^*_a = 0$. On those rows the pre-clip value of $Q^*_a$ equals the outer
bound $\alpha$. The rows sit on the kink of the outer re-shrink at the limit, so C-clip fails. The
Jacobian takes one side of the kink on each such row. The sign of the solved $\epsilon_a$ decides
which side, and that value is zero only to the solver tolerance.

The effect scales with $\alpha(1 - \alpha)$, the slope of $Q^*_a$ on the logit scale at the bound.
At $\alpha = 0.9995$ the factor is about $5 \times 10^{-4}$, and the effect is negligible. For a user
value such as $\alpha = 0.9$ the factor is 0.09, and the effect is not negligible. The registered
study runs $\alpha = 0.9995$ only, so no cell measures another $\alpha$. The default `"auto"` clips the
start alone and never $Q^*_a$, so it has no outer kink. The stack then reads the resolved
[outcome floor](point-treatment-tmle.md#the-outcome-floor) as a constant of the fit, as it reads $lo_n$.

**The V-fold stack.** A cross-fitted fit is one Z-estimator over every fold. Each fold $k$ has
its own outcome coefficients $\beta_k$ and its own mechanism coefficients $\gamma_{a,k}$. Each arm
has one pooled $\epsilon_a$ and one whole-sample mean $\psi_a$. Write $v(i)$ for the validation
fold of row $i$. The curve is $-A_n^{-1} U_i$ of this finite system, as in sample.

| equation | rows that enter it | coefficients that it reads |
| --- | --- | --- |
| outcome GLM of fold $k$ | the training rows of fold $k$ | $\beta_k$ |
| mechanism of arm $a$, fold $k$ | the training rows of fold $k$ | $\gamma_{a,k}$, on $\phi(q^k_a)$ with $q^k_a = \operatorname{expit}(x_a^\top \beta_k)$ |
| fluctuation of arm $a$ | every row | $\beta_{v(i)}$, $\gamma_{a,v(i)}$ and $\epsilon_a$, with the clip state of fold $v(i)$ |
| mean of arm $a$ | every row | $\beta_{v(i)}$, $\gamma_{a,v(i)}$, $\epsilon_a$ and $\psi_a$ |

So a row enters the outcome and mechanism equations of each fold $k \ne v(i)$. It enters the
fluctuation and mean equations at its own fold. With `cross_fit=False` the system has one fold, and
it is the in-sample stack. `tests/unit/test_oat_crossfit_stack.py` gives each block a witness, and
`tests/unit/test_oat_repeated_stack.py` gives each repeated draw one.

The claim needs a fold count that stays fixed as $n$ grows. The predicate withholds the interval
above `MAX_STACK_FOLDS` (20) folds, or when a held-out fold holds fewer than `MIN_STACK_FOLD_ROWS`
(30) rows. Such a fit takes `"generated_design_plugin"` on the `n_folds` axis and keeps its point
estimate.

| `repeats` | what the fit reports |
| --- | --- |
| 1 | the V-fold stack of one draw |
| above 1 | the median over draws, with the split-adjusted variance of `median_estimates` (Chernozhukov et al., 2018, equation 3.14) |

On a repeated fit, `result.repeats[r].diagnostics` gives each estimand's `source_status`,
`spread`, `curve` and `uncorrected_spread` before combination. The last spread describes the
uncorrected adaptive-propensity curve. Read both raw spreads on `spread_scale`. The status
grants no interval. When the stack of one arm fails on one draw, the median takes
`"stack_failure_plugin"` on the estimates that read that arm. Draws with different fit statuses
make the median raise `ValueError`.

A fit with `repeats` above 1 and at least two estimates builds no band: the band would use the
curve of one central draw and not the split-adjusted median estimator. With the default
`simultaneous=None` it reports pointwise intervals and `summary()` says why; an explicit
`simultaneous=True` raises `CapabilityError` before any learner. The study cells of the repeated
fit set `simultaneous=False`.

**Three or more arms, weights and the population targets.** The stack extends to these cases
without a new construction. The table states what changes.

| extension | what the stack does | what the user declares |
| --- | --- | --- |
| $K$ arms | the outcome features carry $K - 1$ arm indicators and the covariates. One outcome GLM is shared. Each arm has its own mechanism, fluctuation and mean. The shared coefficients $\beta$ couple the arm curves, so the cross-arm covariance comes from the stacked curves | `ParametricOutcome(arm_columns=K - 1)`. A fit with another width raises `MethodConfigurationError` with the code `invalid_declaration`, for `TMLE` and for `CTMLE` |
| `reference` | a contrast reads its arm and the reference arm. `par` and `paf` read the reference arm | the label of the reference arm |
| fixed weights $w_i$ | every equation carries the mass $w_i / \sum_j w_j$. The curve of a row is $w_i$ times the stacked row of $-A_n^{-1} U_i$, and the mean $\psi_a$ is the weighted mean. The interval conditions on the weights | `weights=` with `target_weights=False` |
| estimated weights | the same curve as the fixed-weight fit. The status is `"estimated_weight_plugin"` and the label is `"experimental"` | `weights_estimated=True` |
| `ey_obs` | the weighted mean of $Y$, with the curve $w_i (Y_i - \bar Y_w)$. It reads no arm | none |
| `par` | $\bar Y_w - \psi_{\mathrm{ref}}$. The curve is the `ey_obs` curve minus the stacked curve of the reference arm | the reference arm |
| `paf` | $1 - \psi_{\mathrm{ref}} / \bar Y_w$, by the delta method on the same two curves | the reference arm |

The registered study `ctmle-oat-per-arm-parametric-extensions` measures these cases. Its
[evidence page](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric-extensions.md) reports
the declared run, and every gated cell passes. The exact SD of each curve comes from the quadrature
module `tests/studies/oat_multi_arm_quadrature.py`. The tests `tests/unit/test_oat_multi_arm_stack.py`,
`tests/unit/test_oat_population_weighted.py` and `tests/unit/test_oat_per_arm_k_arm_support.py` give
each extension a witness on a law where it is nonzero.

**The simultaneous band.** An admitted single-split fit with the default `simultaneous=None` builds the max-t
multiplier band over the stacked curves of its estimates.

The band covers the estimates that supply inference. An estimate with the status `"stack_failure_plugin"` stays out of the band, the band is a
joint statement over the others, and the summary names the estimate left out. Below two such
estimates the fit builds no band. The band of a fit with `repeats` above 1 is refused, as
the paragraph on `repeats` states.

The label of the band comes from the `band` kind of the support rows. A band over a set that no
row measures reports the `"experimental"` label.

**The support labels of the stack.** Three registered studies cover the rows in the table. The
study `ctmle-oat-per-arm-parametric` measures the in-sample binary fit. The study
`ctmle-oat-per-arm-parametric-crossfit` fits `binary_active` with `n_folds=5`, at `repeats=1` and
`repeats=3`, and its [evidence page](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric-crossfit.md)
reports the declared run. The study `ctmle-oat-per-arm-parametric-extensions` measures the other
rows. Every gated cell of the three studies passes. Another admitted fit reports its interval with
the `"experimental"` label.

| fit | support row | label |
| --- | --- | --- |
| in sample, binary treatment, no weights, a subset of `ey0`, `ey1`, `ate`, `rr`, `or` | `C11.binary` | `"supported"` |
| the same fit with `ey_obs`, `par` or `paf`, and the band over `ey0`, `ey1`, `ate`, `ey_obs`, `par` and `paf` | `C11.binary` | `"supported"` |
| in sample, three arms, no weights, with `ey`, `ate`, `rr`, `or`, `ey_obs`, `par` and `paf` | `C11.k_arms` | `"supported"`. The band covers `ey` and `ate` |
| in sample, binary treatment, fixed weights | `C11.weighted` | `"supported"` |
| cross-fitted, `n_folds=5`, `repeats=1`, binary treatment, a subset of `ey0`, `ey1`, `ate`, `rr` and `or` | `C11.stacked` | `"supported"` |
| cross-fitted, `n_folds=5`, `repeats=3`, binary treatment, a subset of `ey0`, `ey1` and `ate` | `C11.repeated` | `"supported"` |
| cross-fitted, `n_folds=5`, binary treatment, fixed weights, `ey0`, `ey1` and `ate` | `C11.weighted_stacked` | `"supported"` |
| cross-fitted, `n_folds=5`, three arms, no weights, `ey`, `ate` and the band | `C11.stacked_k_arms` | `"supported"` |
| cross-fitted, `n_folds=5`, three arms, fixed weights, `ey` and `ate` | `C11.stacked_k_arms_weighted` | `"supported"` |
| fewer folds than 5, or an even `repeats` | none | `"experimental"`, interval shown |
| one split of more than 5 folds inside the cap, or an odd `repeats` above 3 at 5 folds | the row of the fit | `"experimental"`, interval shown |
| four or more arms, a weighted in-sample three-arm fit, repeats with weights, or estimated weights | none | `"experimental"`, interval shown |
| a band over `rr` or `or`, or over a set that no row measures | none | `"experimental"`, interval shown |
| cross-fitted, `repeats=3`, with `rr` or `or` | none | `"experimental"`, interval shown |
| cross-fitted, a continuous outcome with declared `q_bounds` | none | `"experimental"`, interval shown |

The support key holds [the fold count and the repeat count](cv-tmle.md#the-fold-count-in-the-support-label),
and a row covers a larger fold count because the nuisances then train on more units. That argument
does not reach the stacked variance, which solves its equations inside each held-out fold. So the
`CTMLE` preflight adds a condition for a fold count other than 5 and for a repeat count other than 1
or 3. The condition makes the fit experimental, and its reason names the measured value. Its evidence is
[X58](../roadmap.md#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome).
`tests/unit/test_oat_per_arm_crossfit_support.py` and `tests/unit/test_oat_per_arm_k_arm_support.py`
check each line of the table.

**The support predicate.** `per_arm_parametric_support(estimator, data)` returns a
`SupportVerdict`. The verdict holds `admitted`, `axis` and `detail`. The predicate is an
allow-list over every constructor option of `TMLE` and `CTMLE`, in `PER_ARM_PARAMETRIC_OPTIONS`,
and over the data properties in the table. `axis` names the first unmet requirement. The predicate
reads the configuration and the prepared data. It never reads a fitted array. It checks the
learner classes exactly, with `type(learner) is ParametricOutcome`, so a subclass is refused.
`tests/unit/test_oat_per_arm_support.py` fails when an option has no entry.

| axis | admitted value | owner of the refused value |
| --- | --- | --- |
| `strategy`, `oat_design` | `"oat"` and `"per_arm"` | F19 for the shared design |
| `outcome_learner`, `treatment_learner` | exactly `ParametricOutcome` and exactly `ParametricMechanism` | F19 for a flexible learner |
| `cross_fit` | `True` or `False` | none |
| `n_folds` | with `cross_fit=True`, at most 20 folds and held-out folds of at least 30 rows, checked on the data | none. Outside the cap the fixed fold-count argument does not apply |
| `repeats` | any positive integer | none |
| `split_plan` | `None`. A supplied partition can depend on the data, and the V-fold argument needs fold labels independent of the data | none. A data-dependent partition needs its own theory step |
| `cv_evaluation`, `targeting_scheme` | `False` and `"pooled"`. The stack has no per-fold fluctuation $\epsilon_{a,k}$ | none. `CTMLE` refuses both values at construction |
| `simultaneous` | any value. The fit builds the band over the estimates that supply inference. With `repeats` above 1 and at least two estimates, the default value raises `CapabilityError` | none |
| `family`, `fluctuation`, `targeting` | `"auto"`, `"binomial"` or `"gaussian"`; `"logistic"`; `"iterative"` | none |
| `q_bounds` | a declared tuple for an outcome that is not binary, checked on the data | none |
| `target_weights`, `screen_treatment` | `False` | none |
| `stopping`, `step_bound`, `iterate`, `outcome_by_arm`, `patience` | `"relative"`, `None`, `"last"`, `False`, `None`. The stacked equations assume the solved fluctuation and one outcome model | none |
| `interventions`, `policies`, `incremental`, `msm`, `learned_rule`, `density_bins` | none declared | none. `CTMLE` does not combine them with this design |
| `preorder`, `ordering`, `candidates`, `selection_estimand` | `None`, `None`, `None`, `"ate"` | none |
| `estimands` | a subset of `ate`, `rr`, `or`, `ey`, `ey0`, `ey1`, `ey_obs`, `par` and `paf` | none |
| `treatment` | arm-coded, one column, any arm count. `ParametricOutcome(arm_columns=K - 1)` | none |
| `weights` | none, or fixed weights with `target_weights=False` | none |
| `strata`, `missing_outcome` | none | X52 part (b) |
| `cluster` | none | X52 part (d) |
| `missing_treatment`, `intermediate`, `known_treatment` | none | none |

Every other option accepts any value, because the stack never reads it. `g_bounds`,
`alpha`, `nuisance_bound`, `n_bootstrap` and `max_iter` are examples. A fit outside the allow-list
takes `"generated_design_plugin"`, with the axis in the reason.

**The failure status.** A failed stack on one arm is not a refusal of the fit. It gives the
estimates that read the arm the parameter status `"stack_failure_plugin"`. The arm stack fails when
one of three conditions holds.

| condition | test |
| --- | --- |
| the fluctuation did not converge | `Fluctuation.converged` is false |
| a diagonal block is singular | the equilibrated reciprocal condition number of the $\beta$, $\gamma_a$ or $\epsilon_a$ block of the Jacobian is below $10^{-12}$ |
| the solver path met the outer re-shrink | $Q^*_a$ recomputed from $\epsilon_a$ differs from the fit's targeted predictions by more than $10^{-10}$, or a `retarget` moved `g_bounds` away from the declared bounds |

A fit whose nuisances lack the learner coefficients, such as one that a `retarget` perturbed, fails
on every arm. A row on which the outer re-shrink binds, with a recomputed $Q^*_a$ that matches, is a
clip and not a failure. Its indicator is in the Jacobian.

The status keeps the point estimate. `plugin_std_error` and `plugin_interval` report the shipped
curve, which omits the generated-design term.

The fit emits a `DataWarning` that names the arm and the failed condition. The arm mean of a sound
arm keeps `"influence_curve"`. Every contrast of a binary fit reads both arms, so `ate`, `rr` and
`or` take the status. A learner that cannot converge, or that meets separation, raises `DataError`
before the stack. An unresolved polynomial retry also stops the fit. An invalid saved retry
record fails the stack on every arm.
[Inference status](inference.md#inference-status) gives the reports that withhold the interval.

A recovered candidate can enter a Super Learner that previously dropped it, changing the
ensemble prediction. A recovered bootstrap draw can change a percentile interval even when
the original point estimate stays fixed. The interval still uses the draws that succeeded.

**Evidence.** The table lists the instruments and what each cannot see.

| instrument | what it checks | what it cannot see |
| --- | --- | --- |
| `tests/unit/test_oat_stack.py` | the stacked equations at the fitted $\theta_n$ to solver tolerance, the analytic Jacobian against a central finite difference, the curve against an exact-law quadrature, and deliberate-mutation controls that fail when a block, a clip mask or an arm index is wrong | the sampling distribution |
| `tests/unit/test_parametric_learners.py` | the point estimate against the `ctmle-oat-per-arm` pipelines to `4e-14` | the uncertainty |
| `tests/unit/test_oat_per_arm_support.py` | the predicate on each axis, the status of a failed stack, and the round trip through `save()` and `load()` | the sampling distribution |
| the registered [parametric study](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric.md) | calibration of the SE ratio and coverage on six laws, two negative controls, the sharp null and power. Python property evidence, no comparator | cross-fitting, repeats, weights, strata, missing data, more than two arms, the band, a user `alpha` |
| the registered [cross-fitted study](method-evidence/outcome-adaptive-per-arm-c-tmle-parametric-crossfit.md) | calibration of the SE ratio and coverage of the V-fold stack at five folds from $n = 500$ to $n = 8000$, the median of three draws, the generated-design pair, two negative controls and the sharp null. Python property evidence, no comparator | a fold count other than 5, a repeat count other than 1 and 3, weights, strata, missing data, more than two arms, the band, a user `alpha` |

### Baseline strata and missing data in the per-arm design

The per-arm design accepts `strata=`, `delta=` and, in sample, `treatment_delta=`. These fits
report point estimates and the `plugin_std_error` diagnostic. They report no interval, p-value or
standard error.

For arm $a$, with $q_a = \bar Q_n(a, W)$, the fit regresses each factor on the one column $q_a$.

| factor | regression | rows it is fitted on |
| --- | --- | --- |
| treatment observation, with `treatment_delta=` only | $\Delta_A$ on $q_a$ | every row |
| treatment | $1\{A = a\}$ on $q_a$ | the rows with a recorded treatment |
| outcome observation, with `delta=` | $\Delta$ on $q_a$ | the recorded rows of arm $a$ |

With `strata=`, the fit regresses each factor inside each stratum. By the chain rule, the
product is $P(C_a = 1 \mid q_a)$, or $P(C_a = 1 \mid q_a, S)$, for
$C_a = \Delta_A \Delta 1\{A = a\}$. This is the composite indicator of
[the DR-TMLE missing-data construction](dr-tmle/theorem.md), regressed on the design and not on
$W$. A factor whose target has one value on its rows predicts that value and fits no learner. The
fit uses the treatment learner for every factor.

The positivity report names the design as the condition of the product row, for example
`P(A=a,Delta=1|Qbar(a,W))`. With strata, the condition is `Qbar(a,W),S`.

**Small strata.** Before you read `plugin_std_error`, count the smaller class of each factor's
binary target in each stratum, arm and fold cell. The study found that class, not the row count,
limits the factor fit. The fit regresses each factor on the rows of one stratum and one arm, and
a cross-fitted fit uses only the training complement of each fold. With a small class, a flexible or
unpenalized treatment learner can extrapolate the design toward zero. The term of one row then
dominates `plugin_std_error`. The point estimate does not move.

The [strata and missing-data study](method-evidence/outcome-adaptive-per-arm-c-tmle-strata-missing.md#the-re-declared-ladder)
measured this effect with an unpenalized cubic learner in $\operatorname{logit} q_a$ and five
folds. Each row of the table is 800 fits of the `strata_missing` law at its n.

| n | expected rows in the smallest cell | expected size of the smallest class | fits with `plugin_std_error` above twice the empirical SD | mean `plugin_std_error` over the empirical SD | median `plugin_std_error` over the empirical SD |
| --- | --- | --- | --- | --- | --- |
| 500 | 29 | 9.9 | 40 | 1.575 | 1.00 |
| 2,000 | 117 | 39.5 | 3 | 0.929 | 0.898 |

| item | content |
| --- | --- |
| base construction | Benkeser, Cai and van der Laan (2020), Section 3, steps 1-7, for each arm, as the per-arm table above states it |
| what the point claims | consistency for each arm mean when $\bar Q_n(a, \cdot)$ is consistent for $\bar Q_0(a, \cdot)$ in $L_2(P_0)$. With $D(Q, G) = C_a / G\,(Y - Q) + Q - \Psi(Q)$ and $P_n D(Q^*_n, G_n) = 0$, the expansion is $\psi_n - \psi_0 = (P_n - P_0) D(Q^*_n, G_n) + R_2$, with $R_2 = P_0[(P(C_a = 1 \mid W) - G_n) / G_n\,(\bar Q_0 - Q^*_n)]$. The bounds `g_bounds` and `nuisance_bound` bound each factor below, so $R_2 \to 0$ by Cauchy-Schwarz. The empirical-process term vanishes for a Glivenko-Cantelli class in sample, and for bounded functions when cross-fitted. The one-step and linear variants are consistent through their plug-in form. `rr`, `or`, `par` and `paf` follow by the continuous mapping, strata by a finite partition, and `repeats > 1` as a median of consistent points |
| what the point does not claim | asymptotic linearity, a rate or an interval. Condition (v) fails for an estimated outcome regression, as [the applied revert](#the-applied-revert) states, and these fits inherit that failure. With $\bar Q_n$ inconsistent, the estimator has neither leg |
| baseline strata | a fixed finite partition with $P(S = s) > 0$. A stratum parameter is the parameter of the law given $S = s$. The update is a function of $(q_a, S)$. The marginal point is the $P_n(S = s)$ mixture. The marginal design conditions on $(q_a, S)$, so the marginal point differs from an unstratified fit. Stratified DR-TMLE uses the same convention |
| missing outcome | an indicator reduction to $O'_a = (W, C_a, C_a Y)$, with $\bar Q_0(W) = E[Y \mid C_a = 1, W]$. $E[C_a (Y - \bar Q_0(W)) \mid W] = 0$, so $P_0 D(\bar Q_0, G) = 0$ for every design $G$. Missingness at random enters through $\bar Q$ only |
| missing treatment | the same reduction with three factors. In sample only. The identification conditions are those of the DR-TMLE composite construction |
| natural course with a missing outcome | the construction with $\Delta$ as the treatment and the design $(A, \bar Q_n(A, W))$. The fit reads the outcome observation factor at the realised arm. `par` follows by linearity, and `paf` by the delta method on the stack with the arm means. With strata, the stratum step applies on top |
| identification | $Y(a) \perp A \mid W$; $Y(a) \perp \Delta_A \mid A, W$; $Y \perp \Delta \mid A, \Delta_A = 1, W$; $W$ recorded on every row; positivity $P(C_a = 1 \mid W) > 0$ almost surely, per stratum with strata. The design bounds do not imply positivity |
| the missingness tilt | `missingness_tilt` and `tipping_gamma` read the full-covariate model $P(\Delta = 1 \mid A, W)$, which the fit stores as `nuisance.tilt_missingness`. No targeting step reads it |
| refused | a cross-fitted fit with a missing treatment, as for every estimator ([X53](../roadmap.md#x53-missing-outcome-cv-tmle-variants) part (c)); `ey_obs`, `par` and `paf` with a missing treatment, which are not identified; a stratum or a training complement in which a factor has no row to fit; when outcomes are missing and the preceding checks pass, no recorded nonrespondent in the sample (`CapabilityError`, `invalid_declaration`) or only in a training complement (`ValueError`), because the full-covariate response model of the tilt needs one; and, when the treatment learner is a package classification `SuperLearner`, a factor target with fewer than two rows of a class in a training complement. Each refusal reads the data and every drawn split before any learner. The selector strategies and the shared design keep their refusals |
| evidence | `tests/unit/test_outcome_adaptive_per_arm_extensions.py`: in-sample and cross-fitted longhands of the factors and the targeting to `1e-8`, a longhand of `target_weights=True`, each stratum point against a fit on the stratum's rows, the marginal mixture and its mass term, the solved scores, the natural course, the route identity, an exact law on which the factor product is the cell share of $C_a = 1$ and the oracle $\bar Q$ gives the truth, fold-local nesting, fixed weights against duplicated rows, the tilt, the status matrix, and 14 mutation controls. `tests/unit/test_capability_row_sweep.py` sweeps the capability rows of a per-arm fit with missing outcomes. The registered study [`ctmle-oat-per-arm-strata-missing`](method-evidence/outcome-adaptive-per-arm-c-tmle-strata-missing.md) pairs all 31 rows with R `drtmle` and passes every `robustness_contract` cell. F19 owns its short-SE truth rows. The study re-declared its ladder at n = 2,000, 4,000 and 8,000 after the first run. F19 owns the three rungs, which have an equivalent bias and a short standard error |
