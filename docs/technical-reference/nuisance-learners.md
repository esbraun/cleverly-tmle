# Nuisance learners

Every estimator in `cleverly` starts from fitted nuisance functions: an outcome regression, a
treatment mechanism and, where the design has them, missingness, censoring, intermediate and
hazard models. This page states how the learners in `src/cleverly/learners/` build those fits,
which checks exist for them, and what none of the checks establishes. How the rows of each fit are
chosen is the subject of [CV-TMLE and cross-fitting](cv-tmle.md). The user guide's
[methods and learners](../user-guide/methods-learners.md) page shows how to pass a learner.

## What a learner must provide

A nuisance slot takes a scikit-learn estimator object with `fit` and either `predict` or
`predict_proba`. A string such as `"glm"` is refused at configuration time, so the configuration
always names the model that is fitted (`_validate_learner` in
`src/cleverly/learners/library.py`; `tests/unit/test_learner_object_contract.py` checks every slot
of `ModelSpec`, `TMLE`, `LTMLE` and `DRTMLE`, and a string library).

For optional weights, `fit_learner` passes observation weights to a learner whose `fit` names
`sample_weight` or accepts `**kwargs`. A learner that accepts neither can fit unweighted.
A discrete point-treatment TMLE with unequal design weights requires every treatment classifier,
including each Super Learner candidate, to name `sample_weight` in `fit`. The estimator checks
the whole design before drawing folds, even if the weights happen to be constant within a fold.
With unit weights it warns once if the classifier cannot take weights. Cluster codes and unit
codes go only to a `fit` that names `groups` and `units`, respectively.

For a scikit-learn `Pipeline`, these checks follow the final step through every nested pipeline.
With metadata routing off, the fit prefixes each argument with the complete step path, for
example `model__classifier__lr__sample_weight` after screening. With routing on, the final
learner in a user pipeline must request each supplied argument under its own name. Other steps
that can consume it must explicitly request or decline it. A transformer can request weights
alongside the classifier. A `transform_input` setting that would transform weights or codes on
the way to a consumer raises an error before fitting.

Screening alone preserves direct calls to a bare learner by configuring the internal copy for
unset requests. It respects explicit refusals. Threads and worker processes use the caller's
routing setting for each parallel fit. `tests/unit/test_treatment_pipeline_routing.py` checks
the vectors and predictions against direct fits on each training split.

Learners receive an unnamed float matrix. On a point-treatment fit it holds the numeric
covariates first, in their declared order, then each categorical covariate one-hot encoded with
its first sorted level dropped, and `study.data.covariate_names` names its columns in order
(`CausalData.from_frame` in `src/cleverly/data/causal_data.py`). The treatment model reads the
subset `mechanism_covariate_names` when treatment covariates are declared, and an outcome model
with an intermediate variable gets that column appended. A longitudinal learner reads the history
design at time `t`, named by `LongitudinalData.history_names(t)`. A column transformer that selects
columns by name, whether by string, by a sequence holding strings or by `make_column_selector`, is
refused at configuration time with `MethodConfigurationError`, at any depth of a pipeline, feature
union, ensemble, search or Super Learner library. So is a non-empty CatBoost `cat_features`, by
name or by index, since the matrix holds no categorical column
(`tests/unit/test_learner_input_refusals.py`).

A learner may write to the matrix it receives, for example to centre it in place. The
covariates of a study are read-only. Inside a longitudinal fit the history design is also built
once and shared, read-only, by every node that reads it. So `fit_learner`, `predict_mean` and
`predict_probabilities` hand a learner its own copy of a read-only matrix for the call, in the
same memory order (`owned` in
`src/cleverly/learners/_fitting.py`; `test_a_learner_may_write_to_the_shared_history` in
`tests/unit/test_survival_memory.py`).

The node predictions of a dose-response curve or a continuous-dose MSM are the exception. They
write a block of rows' covariates into a chunk once and then change only the dose column from one
quadrature node to the next, so the chunk reaches the learner read-only and is not copied. A
learner that raises on the read-only chunk is called again on a writable, refilled one, and after
each call every 64th row of the chunk's covariates is compared with the data, which catches a
learner that writes past the read-only flag. Either way the rest of that prediction refills the
chunk for every call, as for any learner that writes to its input. A write that the check's rows
miss is not caught (`_stacked_predictions` in `src/cleverly/estimators/_nuisance.py`;
`tests/unit/test_stacked_node_predictions.py`).

A fit that splits by cluster, and the classifier ratio route, which stacks each unit's observed
and policy rows, pass unit or cluster codes to every learner whose `fit` names `groups`. A learner
that resamples internally without them splits a cluster across its inner folds. That learner has a
`cv` parameter, is a grid or randomized search, holds out an early-stopping split, or is a Super
Learner. The fit then warns with `UngroupedResamplingWarning`, naming the learner and where it sits.
The walk enters pipelines, a Super Learner's library, and the learner-valued parameters of any
wrapper. A wrapper whose `fit` names `groups` is trusted, and a Super Learner
withholds the codes from a candidate whose `fit` does not name them.

The warning also fires for an object with no `get_params`, whose contents cannot be read, and after
the fit for a Super Learner that a `*args, **kwargs` wrapper fitted without the codes
(`SuperLearner.grouped_`). The outer folds stay grouped, so the estimate and its interval keep
their splitting. What degrades is the learner's own tuning: its folds score candidates on rows
correlated with their training rows. `RidgeCV`, `LassoCV` and `LogisticRegressionCV` warn in a
clustered fit, and a grouped `cv` does not help, because their `fit` cannot receive the codes. Use
a fixed penalty or the library's `SuperLearner` (`ungrouped_resamplers` and `fit_learner` in
`src/cleverly/learners/_fitting.py`; tests in `tests/unit/test_ungrouped_resampling.py` and
`tests/unit/test_ratio_dose_candidates.py`). The package default library is not read.

When an estimator carries a seed, every `random_state` of the learner that is `None`, at any depth
of `get_params(deep=True)`, takes that seed on a clone, and an explicit seed is kept
(`seed_unset` in `src/cleverly/learners/_fitting.py`). A seeded fit is then a function of its data
and its seed. `tests/unit/test_learner_seeding.py` checks it under two global seeds, after showing
that the global seed does move an unseeded SAGA fit.

## The default learner

`resolve_learner` (`src/cleverly/learners/super_learner.py`) turns an empty slot with no fallback
into `SuperLearner(task=task, n_folds=learner_folds, clip=(0.0, 1.0), random_state=seed, n_jobs=1)`
over the default library. `learner_folds` is an estimator argument, 5 by default, and the
adaptive TMLE passes its own count (`inner_folds` of `fit_adaptive_tmle`). A `SuperLearner` that
the caller constructs keeps its own `n_folds`, 10 unless set.

A classification role gives its task to a `SuperLearner` with `task=None`, on a clone. Left to infer
its task, that learner reads only a 0/1 target as classification. On a treatment with three or more
arms, it would fit a regression ensemble with no class probabilities
(`tests/unit/test_untasked_super_learner_roles.py`). A regression role leaves `task=None` to the
target. Several slots never reach that default.

A regression role refuses a learner that only classifies: a classifier, a `SuperLearner` declared
`task="classification"`, or one with no task whose every candidate is a classifier. The outcome
regression of an outcome whose family is not binomial reads `predict`, and a classifier's
`predict` returns a class label, one per distinct outcome value. The point `TMLE`,
`DoseResponseTMLE`, `MediationTMLE` and adaptive TMLE (`AdaptiveTMLEMethod`, and its engine
`fit_adaptive_tmle`) fits refuse such an `outcome_learner=` before any learner
([wrong by construction](scope-and-refusals.md#wrong-by-construction)).

On the classifier density-ratio route of a continuous, vector or mixed dose, a `SuperLearner`
whose `library` is `None` fits the default library plus two candidates,
`dose_second_order_c1` and `dose_second_order_c100`. Each is a ridge-penalized logistic
regression, at `C = 1` and `C = 100`, in each centred dose and its square, their products with
every other design column, and pairwise dose products. Its lasso's inner folds are grouped by unit
(`UnitGroupedLogisticCV`).

For a location-scale dose under an affine policy, the stacked label's log odds have that form.
Elsewhere the candidates are two more members, weighted by grouped
cross-validation (`ratio_library` in `src/cleverly/learners/library.py`; tests in
`tests/unit/test_ratio_dose_candidates.py`). An explicit library, or any other learner, is fitted
as given. A categorical treatment's route is unchanged.

| empty slot | what it fits | code |
| --- | --- | --- |
| missingness and intermediate (`TMLE`); censoring (`LTMLE`, `SDR`, `IPSI`) | the treatment learner, and the default ensemble only when the treatment slot is empty too | `TMLE._plan_learners` in `src/cleverly/estimators/tmle.py`; `_SequentialEstimator` in `src/cleverly/longitudinal/estimator.py` |
| an eliminated competing event | the censoring learner | `_SequentialEstimator` |
| the pseudo-outcome regression of the earlier nodes | the outcome learner | `_SequentialEstimator._pseudo_learner` |
| the `DRTMLE` reduced regressions (a projection with declared probabilities uses only the reduced outcome slot when the guard includes `Q`, otherwise none) | the outcome learner for the reduced outcome and the mechanism residual, the treatment learner for the reduced treatment | `src/cleverly/estimators/drtmle.py` |
| the `SDR` and `IPSI` pseudo-outcome regression, with the outcome slot empty too | the default ensemble with no clip, because a transformed pseudo-outcome leaves $[0, 1]$ | `SDR._pseudo_learner`, `IPSI._pseudo_learner` |
| the pre-node stage of `BlipProjection`: the retention before a declared node, and the regressions of the projection's terms | `censoring_learner` fits the full panel's retention, falling back to the treatment learner; `pseudo_learner` fits each term scaled into $[0, 1]$ by its fold's own range, falling back to the outcome learner, and to the default ensemble when both are empty. The package does not clip a stage-B prediction; the targeting clips it before the logit | `_prefix_stage` and `fit` in `src/cleverly/longitudinal/blip.py`; `src/cleverly/longitudinal/_prefix.py` |
| a regression of `StructuralNestedMean` | the outcome learner, and when that slot is empty too, the default ensemble with no clip; its classifications keep the clip | `src/cleverly/longitudinal/structural.py` |
| every learner of `SequentialGComputation`, `SequentialIPW` and `ParametricGFormula` | a main-terms `GLM`, as R `ltmle`'s `SL.library="glm"` | `_Baseline` in `src/cleverly/longitudinal/estimator.py`; `src/cleverly/longitudinal/gformula.py` |

The outer split is separate. `TMLE` cross-fits by default at ten outer folds, so the default fit
of one nuisance trains each library candidate sixty times: fifty on the inner folds and ten on the
outer training sets ([CV-TMLE and cross-fitting](cv-tmle.md)).

## Super Learner

`SuperLearner` (`src/cleverly/learners/super_learner.py`) is a cross-validated convex ensemble.
On each call to `fit` it:

1. draws the inner folds with `make_folds`. A classification task is stratified on its target
   (`StratifiedKFold`, or `StratifiedGroupKFold` with clusters), and a regression task takes the
   package's `random_partition`, grouped when clusters are passed. The fold count is capped at the
   rarer class count and at the cluster count (`resolve_n_folds`). With clusters, no candidate is
   scored on a row of a cluster it trained on. A candidate's own internal cross-validation, such as
   the penalty choice of the default library's lasso, receives no cluster codes;
2. fits each candidate on each inner training set and predicts the held-out rows, after
   clipping to `clip` when one is set;
3. drops a candidate with a `UserWarning` for an ordinary fold failure, such as a numerical
   error, and raises `DataError` if all candidates fail. Metadata routing errors abort the
   ensemble fit, as do memory errors and failures to retain fitted learners;
4. scores each remaining candidate by its weighted cross-validated risk: squared error for a
   regression task, and the negative log-likelihood for a classification task, with predictions
   clipped to $[10^{-9}, 1 - 10^{-9}]$ before the log;
5. combines the out-of-fold predictions with the meta-learner, and refits the kept candidates on
   every row.

| `meta_learner` | what it solves | R `SuperLearner` analogue | when its solver fails |
| --- | --- | --- | --- |
| `"cc_ls"` | weighted least squares over the simplex, by SLSQP and an exact re-solve on the active set | `method.CC_LS` | the discrete selector, also used when the solution's risk exceeds the best candidate's |
| `"nnloglik"` | weighted negative log-likelihood over the simplex | `method.NNloglik` | `"cc_ls"`, and through it the discrete selector |
| `"nnls"` | non-negative least squares, then divided by the sum of the weights | `method.NNLS` | the discrete selector |
| `"discrete"` | all weight on the candidate of smallest cross-validated risk | `discreteSL = TRUE` | none needed |
| `"auto"`, the default | `"nnloglik"` for a classification task, `"cc_ls"` otherwise | none | as above |

A target with more than two levels is fitted one-vs-rest: one binary ensemble per class, each
with its own weights and risks, normalized at prediction time so each row sums to one. A row whose
class ensembles all predict zero reads the uniform distribution.

Under `task="classification"`, a two-level target coded other than 0 and 1, such as 1 and 2, is
fitted on the indicator of its larger label, and `classes_` reports the original labels in sorted
order. A target that is not numeric raises `DataError` (`tests/unit/test_two_class_labels.py`).

### What the oracle result covers

Polley (2010, Theorem 1) states the Super Learner oracle result under bounded data, squared-error
loss, folds drawn independently of the data, and a finite grid of meta-learner values, as
[references](../references.md) records them. Under those conditions the selected combination does
asymptotically as well as the best combination on the grid. `"cc_ls"` and `"discrete"` on a
regression task minimize squared error. The package solves `"cc_ls"` on the continuous simplex,
which the theorem reaches only through a grid approximation that the package does not state.

For `"nnloglik"`, and for `"discrete"` on a classification task, the package applies the
bounded-loss oracle inequality that its `SuperLearner` docstring attributes to van der Laan, Polley
and Hubbard (2007). This project has not read that source, so the claim is unverified here. The
log-likelihood loss is bounded only because predictions are clipped to $[10^{-9}, 1 - 10^{-9}]$,
which bounds it by about $\log 10^{9} \approx 20.7$. An oracle inequality's constants grow with
that bound and with a variance bound of the loss, so even granted, the statement is asymptotic and
says nothing usable at a practical sample size. This affects the default combination of every
binary nuisance.

When `"nnloglik"` falls back to `"cc_ls"` on a binary target, that fit minimizes squared error,
so its oracle statement is the squared-error one. Its reported `cv_risk` stays the log-likelihood
risk, because the reported loss follows the task. No oracle result covers `"nnls"`: the division
does not give the simplex minimizer, and
`tests/unit/test_super_learner_refit_and_simplex.py::TestTheSimplexLeastSquaresMetaLearner` holds a
law on which it keeps the weight on a much worse candidate. None covers the one-vs-rest
normalization or the stratified and grouped inner split either. The package keeps the inner split
as part of the training algorithm and makes no oracle claim for it
([the Super Learner inner split](cv-tmle.md#the-super-learner-inner-split)).

## The default library

`default_library(task)` (`src/cleverly/learners/library.py`) returns three scikit-learn
estimators. The settings are fixed in the code. Only the two penalized models choose a tuning
parameter from the data, by their own internal cross-validation.

| candidate | classification task | regression task |
| --- | --- | --- |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier` | `HistGradientBoostingRegressor` |
| `random_forest` | `RandomForestClassifier` | `RandomForestRegressor` |
| `lasso` | standardization, then `LogisticRegressionCV` with an L1 penalty (`saga`) over eight penalties `np.logspace(-3, 2, 8)`, chosen by 5-fold log loss | standardization, then `LassoCV` with 5 folds |

Both boosting models use 200 iterations, learning rate 0.05, 15 leaves, at least 20 rows per leaf
and no early stopping. Both forests use 300 trees with at least 10 rows per leaf. Every candidate
that takes a `random_state` receives the ensemble's seed.

Both default lasso pipelines standardize without weights and fit the model with weights.
The classifier also weights each validation fold's log loss when choosing the penalty. The
factory sets these requests on its own steps and scorer, leaving user pipelines and scorers
unchanged (`tests/unit/test_treatment_route_validation.py`).

The [cost estimate](../user-guide/run-time-and-memory.md#know-what-the-default-learners-cost)
covers boosting for both tasks at one and two threads and lasso classification at one thread.
Above those counts, CPU and wall seconds per fit stay at the highest count that passed
for that task. The concurrency calculation still uses the requested thread count.
For the lasso, the estimated rarer-class count in an inner training fold (80% of the training
rows times the smaller class share) must reach four per column. Fits above 90,000 training
rows have no price. Each accepted pair predicted CPU time within a factor of 1.5 on every
held-out test design in its range. Both forests and lasso regression each exceeded that
factor on one design and have no price.

Calibration used one AMD EPYC 9B14 machine with one thread per core in one session. The
factor of three on each side combines the test tolerance with an assumed factor of two for
hardware and machine state. Variation between sessions is unknown. The figures cover only
priced fits and cannot bound the total time.

## Parametric learners with a stacked score

A Super Learner has no estimating equation the package can differentiate. `GLM`,
`ParametricOutcome` and `ParametricMechanism` are parametric fits whose score an estimator can
stack with its own.

| learner | model | used by |
| --- | --- | --- |
| `GLM` (`src/cleverly/learners/glm.py`) | unpenalized maximum likelihood with a canonical link, in the families of R `glm`: binomial (a fractional target is quasi-binomial), baseline-category multinomial, Gaussian. Main terms, with products up to `interactions`. A column aliased on the weighted fit rows takes a zero coefficient and leaves the score, as in R. A covariate holding NaN or infinity raises `DataError`, as it does in `screen_by_outcome`. Fits, predictions and score products read the design in blocks of at most 4,096 rows (or as many rows as columns, for a wider design), so a fit holds one block and square matrices of its columns beside the caller's data. A stacked curve reads the score through `score_residual`, `design_dot` and `design_tdot`, which never build the whole design | the stacked intervals of [sequential g-computation and IPW](sequential-baselines.md) and of the [parametric g-formula](parametric-gformula.md) |
| `ParametricOutcome`, `ParametricMechanism` (`src/cleverly/learners/parametric.py`) | unpenalized logistic regression on a fixed vocabulary of feature maps, solved by Newton steps on equilibrated columns. A numerical failure in the mechanism permits one retry, described below | the stacked interval of the per-arm outcome-adaptive C-TMLE ([parametric per-arm intervals](collaborative-tmle.md#parametric-per-arm-intervals)) |

For `ParametricMechanism`, let $v$ be the logit of the clipped prediction. The fit checks
distinct values of $v$ on positive-weight rows. A knot with both outcomes or any fractional
response forces a root of a separating polynomial. Between consecutive pure knots, add a root
if the intervening roots give the wrong parity for the change of sign. With at least one pure
knot, a count at most the degree means complete or quasi-complete separation. This raises
`DataError`, as does a design with too few distinct logits to identify all coefficients.

The first solve uses the original powers. If Newton fails numerically, the exact class retries
on powers of $u=(v-m)/s$, with the weighted training mean $m$ and standard deviation $s$.
Only positive weights enter, divided by their maximum. The likelihood, clipping and degree stay
fixed. The retry requires an equilibrated information reciprocal condition of at least $10^{-12}$
and a full next Newton correction of at most $10^{-8}$ in absolute training log odds.

For the fitted polynomial $P(u)$ and float64 machine precision $\epsilon$, set
$\rho=\epsilon\max_i(|v_i|+1+\exp(v_i))$ on those rows. The retry requires $s>16\rho$ and
$\rho\max_i|P'(u_i)|/s\le 10^{-8}$. This first-order rounding check holds the fit fixed.
It gives no bound on refitting or extrapolation. Failure of either check, a failed solve or
nonfinite expansion raises `DataError`.

Use `predict` or `predict_proba` even on new rows. They use the saved `diagnostics_.retry`
tuple of $m$, $s$ and centered coefficients when present. The expanded `coef_` and
`diagnostics_.coef` can lose precision through cancellation when multiplied by the raw design.
The score uses the original columns and stable predictions. Iterations and conditioning describe
the successful solve. Choose and check your learners with the
[nuisance quality report](validation-methods.md#nuisance-model-quality).

## Learners built from classifiers

A continuous treatment has a conditional density, which no scikit-learn learner predicts. The
binned density (`src/cleverly/learners/density.py`) factorizes it into discrete hazards on a grid
of bins, so one binary classifier fitted on the long `(unit, bin)` expansion estimates all of
them (Díaz Muñoz and van der Laan 2011, Section 2). The package refines the outer bins and reads
the density as a corrected log frequency polygon, its own construction.
[Modified treatment policies](point-treatment-tmle.md#modified-treatment-policies) states the grid,
the reading and their conditions, and [the density route](longitudinal-tmle.md#the-density-route)
gives its memory cost over time.

The binned fit uses positive observation weights to select rows for the grid, then takes
ordinary quantiles of their doses. Weight magnitudes enter the loss. An explicit grid keeps
the occupancy supplied with it. Without that information, the fit measures occupancy on
the eligible rows before splitting. Each refit uses its own observation weights.

The classifier density ratio (`src/cleverly/learners/density_ratio.py`) stacks the observed rows
and the rows the policy assigns. A classifier of the copy label then gives the ratio as the odds
$\hat u / (1 - \hat u)$ (Díaz, Williams, Hoffman and Schenck 2023, Section 5.4). Two of its
rules are stated on no other page. First, $\hat u$ is read below $1 - 10^{-12}$. That guard
prevents a division by zero and caps the ratio near $10^{12}$, far above any ratio a fit that
passes the positivity checks reports. Second, the outer folds split
units, never stacked rows, and the Super Learner's inner folds are grouped by unit, because a
unit's two copies share its covariates.

For a single dose, the classifier uses the positive-weight training rows to decide which
step columns vary and which duplicate a declared atom indicator. Without a declared support,
the doses on those rows outside the declared atoms also determine the observed range.

### The table-free hazard learner

The long expansion holds about $n K / 2$ records of $p + K$ columns for $K$ hazards. At a wide
design or a large sample it is far more memory than the data: about 21 GiB at one million rows,
100 covariates and 40 bins. `PooledHazardLogistic` (`src/cleverly/learners/pooled_hazard.py`) is
opt-in, and it fits the same model without the table. The model is scikit-learn's
`LogisticRegression` on the expansion, with the same penalty `C` and an unpenalized intercept.
Every record of a unit shares its covariates, so the linear predictor is
$\eta_{ib} = x_i^\top \beta + \alpha_b$, where $\alpha = M \theta$ maps the intercept and the
bin-block coefficients to one effect per bin. Each sum over records is then a sum over units of a
sum over the unit's bins.

A Newton fit needs the covariates and one block of units at a time. The gradient and the Hessian
come from per-unit sums of the residuals and the weights: $X^\top \operatorname{diag}(v_{i\cdot}) X$,
$X^\top V$ and a diagonal over the bins. The stopping rule is scikit-learn's `newton-cholesky`
rule on the objective divided by the total record weight, and a step-halving line search keeps
the objective falling. With `C=numpy.inf` the bin index and the indicators are collinear. The
fit then reads the bin effects through the indicators alone, and it warns when a bin has no event
or only events, whose effect has no finite estimate.

With `C=numpy.inf`, a bin no training unit reaches has no estimate and, without the index, no
extrapolation: it takes the hazard of the last bin a unit reached, with a
warning. Plain `fit` with three or more classes, as the categorical cells and declared atoms of a
dose need, fits scikit-learn's multinomial `LogisticRegression` with the same settings, which
holds no long table.

The memory is about $n p$ doubles for the fit, against $n K (p + K) / 2$ for the table. The
prediction runs a block of rows at a time, beside the $(n, B)$ bin probabilities every route keeps.
The point memory guard counts both (`table_free_bytes` and the density's own term). Measured
peaks came to 0.68 to 0.89 of the fit's count, and to 0.82 to 0.96 of the density's term up to its
reading. At one million rows, 100 covariates and 40 core bins (96 bins after refinement), one
in-sample density fit took 165 seconds on one core and peaked at 4.9 GiB resident, most of it
the reading every route holds after the fit. The table would hold 70 GiB.

The binned density calls the learner's `fit_hazards` through a type test that reads
through a training share and a covariate screen, never through `hasattr`, because the screen
forwards attributes. Any other wrapper, such as a `SuperLearner` or a pipeline, hands the learner
the table through `fit`. It then fits the same model on the table and saves no memory. The
learner counts as a density declaration, so a policy on a continuous dose resolves to the binned
density and `ratio="classifier"` beside it is refused.

The longitudinal memory guard counts the bare learner, with either bin design, with its own
families, calibrated on the table-free fits
([memory](longitudinal-tmle.md#memory)). Behind a training share or a screen it is counted under
the table-backed family, which over-counts it, and a refusal says so and names
`max_memory_bytes=`. The density's own check counts the table-free fit.

## Neural-network learners

The package ships no neural-network nuisance learner. A user who wants one brings their own: any
scikit-learn-compatible estimator, including one that wraps a PyTorch model, fits any slot that
takes a learner and serves as a `SuperLearner` candidate, under the contract of
[what a learner must provide](#what-a-learner-must-provide). The optional extra `cleverly[torch]`
holds the shared training core (`cleverly.learners.torch`, roadmap X94 part (a)). The one
estimator that trains on it is the
[Deep LTMLE joint learner](longitudinal-tmle.md#the-deep-ltmle-joint-learner), which is estimator
code rather than a nuisance learner: it replaces the whole untargeted recursion of `LTMLE` and
takes no learner in its place.

The interval of a fit with any adaptive learner, a network included, assumes each nuisance
converges in $L_2$ fast enough that the products of the errors are $o(n^{-1/2})$. Farrell, Liang
and Misra (2021, Theorems 1 and 3) prove such a rate for the exact empirical-risk minimizer over
a growing ReLU network class; no theorem covers a network trained by a stochastic optimizer with
early stopping ([references](../references.md#neural-network-learners)). A cross-fitted
fit needs no Donsker condition. An in-sample fit with an adaptive learner in any slot or among a
Super Learner's candidates has no Donsker argument behind its interval, so cross-fitting (the
default: `cross_fit=True` on a point estimator, `n_folds` of 2 or more on `LTMLE`) is the
supported route ([what the checks do not establish](#what-the-checks-do-not-establish)).

## Other learners

| learner | what it fits | where it is stated |
| --- | --- | --- |
| the covariate screen (`src/cleverly/learners/screeners.py`) | a lasso of the outcome on the treatment-model covariates with the treatment held fixed, which keeps the covariates the treatment mechanism then reads. R `tmle`'s `prescreenW.g` screens marginally instead | [covariate screening](point-treatment-tmle.md#covariate-screening) |
| the L1 logistic path (`src/cleverly/learners/_l1_logistic.py`) | the propensity candidates of `strategy="lasso"` on a penalty path: the R `glmnet` binomial objective, and the ungrouped multinomial one, with standardized columns and an unpenalized intercept. A proximal Newton solver accepts a solution at a Karush-Kuhn-Tucker residual of at most $10^{-10}$ and otherwise raises `L1ConvergenceError`. No estimator stacks its score | [candidate sequences](collaborative-tmle.md#candidate-sequences) |
| hazard learners (`cleverly.survival`) | Cox models, selected by cross-validated partial likelihood, and stratified Nelson-Aalen estimators as a one-member library | [hazard learners](continuous-time-survival.md#hazard-learners) |
| rule learners | each fold's treatment rule, fitted to a doubly robust pseudo-outcome by any learner the caller passes | [learned rules](point-treatment-tmle.md#learned-rules), "Rule learners" |
| the EP learner | the efficient plug-in curve of a conditional effect | [the EP learner](conditional-effects.md#the-ep-learner), and [learned rules](point-treatment-tmle.md#learned-rules), "The EP rule learner" |

## Fitted learners on the result

With `keep_learners=True` a fit keeps, in every draw, each fold's fitted learner of every
nuisance whose predictions enter the estimate. The option is a constructor keyword of `TMLE`,
`DRTMLE`, `AdaptiveIPTW`, `DoseResponseTMLE`, `EPEstimator`, `StructuralNestedMean` and the
longitudinal estimators (`LTMLE`, `SDR`, `IPSI`, `SurvivalCTMLE`, `SurvivalDRTMLE`,
`SequentialGComputation`, `SequentialIPW`, `ParametricGFormula`), a keyword of
`fit_adaptive_tmle`, and `Runtime(keep_learners=True)` on the method route. It is off
by default, and keeping changes no reported number: the package never reads a kept learner after
the fit, and keeping draws no random numbers. `tests/unit/test_keep_learners.py` checks that
every estimate, standard error and influence curve is bitwise equal with the option on and off,
at `n_jobs=1` and `n_jobs=2`. It checks the two-phase and case-control designs the same way, and a
`replicate_variance="refit"` fit at `n_jobs=1`. A sampling design fits each pass on a copy of the
estimator, and every pass files into the fit's one draw, so `result.fitted_learners` holds every
pass. The nuisances of the pass the estimate reads carry no scope.

`result.fitted_learners` holds the reported draw's learners, and
`result.repeats[r].nuisance.fitted_learners` each draw's. A longitudinal result, whose estimate
combines its draws, holds the first draw's in `result.fitted_learners`, as its `fits` does, and
each draw's in `result.repeats[r].fitted_learners`. Each is a
`cleverly.learners.kept.FittedLearners`: a mapping from a `LearnerKey` to a `FoldFits`, which
maps a fold label to the fitted learner. A result that keeps nothing returns `None`.

| key field | what it indexes |
| --- | --- |
| `nuisance` | the name the fit's diagnostics give the nuisance: `"propensity"`, `"outcome"`, `"missingness"`, `"treatment_observation"`, `"intermediate"`, `"density"`, `"ratio"`, `"tuner"`, `"rule"`, a reduced regression, A-TMLE's `"g"`, `"pi"`, `"pibar"`, `"theta"`, `"qt"`, `"q"` and `"delta"`, EP's `"final"`, or `"ratio"` on the log-ratio scale, the structural nested mean's `"outcome"` and `"treatment"`, and a two-phase fit's `"sampling"` (the fitted sampling probability) and `"phase_one"` (one regression per basis curve, by `term`). Over time: `"treatment"`, `"censoring"`, `"competing"`, `"density"` and `"ratio"` for the mechanisms, `"outcome"` for the regression at the horizon, `"pseudo_outcome"` for each earlier sequential regression, `"hazard"` and `"continuation"` for the hazard fits, `"tuner"`, `"joint"` for the fold networks of the Deep LTMLE joint learner (role `"joint_learner"`, one network, or `n_networks` seeded members, per fold for every node, regimen and horizon), and the parametric g-formula's `"covariate"`, `"outcome"`, `"treatment"` and `"hazard"` models |
| `node`, `horizon` | the time node, and the horizon, of a longitudinal or structural nested mean's nuisance. A pooled mechanism or hazard over the nodes has no node |
| `cause` | the cause label of a competing-risks regression or hazard |
| `arm`, `level`, `regimen`, `stratum` | the arm, intermediate level, regimen or baseline stratum of a nuisance fit separately for each |
| `component` | a dose component of a vector treatment, `"cells"` for its cell classifier, or the factor of a structural nested mean's treatment model |
| `round`, `term` | the alternation iteration of an iterated reduced regression (DR-TMLE's, adaptive IPTW's), `0` for the initial fit, and the basis term that weights it. For a [DR-TMLE projection](conditional-effects.md#the-dr-tmle-projection), `term` indexes the orthonormal columns from zero, with the constant first and the remaining terms in declaration order. The stored reduced predictions are back in the declared basis. Every round is kept, and the highest round of a family is its last refit. A two-phase fit's `"phase_one"` regressions are keyed by `term`, the position of their curve in `result.extra["two_phase"]["basis"]` |
| `scope` | tells apart two fits of one nuisance on the same rows: `"training-fold"` for the mechanism SDR refits on each outer training fold, `"g-formula"` for the parametric g-formula's models, and `"first-pass"` for the nuisances of a two-phase fit's first pass. The second pass's nuisances, which the estimate reads, carry no scope |

Fold label `k` is a learner trained without fold `k` of the draw's split (`fits.folds`), so it
predicts fold `k`'s rows out of fold. A longitudinal fit labels its person-period rows by the
fold of their unit. Label `(k, m)` is trained without folds `k` and `m`: the inner designs of
DR-TMLE, the leave-two-folds-out mechanisms of adaptive IPTW and A-TMLE's fold pairs. Label
`"all"` is a fit on every analysis row of a draw with two or more folds: a tuned cap's tuner on
every row, EP's final learner and the parametric g-formula's models. A fit with one fold has the
only label `0`.

A fold whose binary target took one value keeps a `ConstantFit`, whose `predict` returns that
value. So does each fold label of a longitudinal regression or backward-pass continuation whose
target is 0 on every row it is fitted on, or 1 on every row, which fits no learner. A one-class
categorical model of the parametric g-formula keeps a `ConstantClassFit` of its class
probabilities. `fits.role` names the method field the learner came from, such as
`"outcome_learner"`. A string looks up the one key with that `nuisance`, `select(**fields)`
filters the keys, and `candidates(key, fold)` returns a kept Super Learner's refitted library
members by name, per class for a one-vs-rest ensemble.

These fits are not kept. A learner's own inner fits (a Super Learner's candidates and its
inner-fold fits, a screener's fit) are held by the kept outer learner. Fits that only select
run under an explicit not-kept frame: a learned rule's inner cross-fit (a learned regimen's
too), the rules, mechanism and recursion fitted without each pair of folds, the EP-loss rule's per-size fits, EP's size step under `size="cv"`, and a tuned cap's
preflight. `SurvivalCTMLE`'s collaborative treatment and censoring models and `SurvivalDRTMLE`'s
drift kernel smoother are fitted by the estimator, not by a learner field, and have no key. Bootstrap
replicates, cluster-jackknife refits, the replicate-weight refits of `replicate_variance="refit"`
and every post-fit refit or check (`refit`, `refute`,
`stability`, `targeting_curve`) keep nothing. A supplied nuisance, A-TMLE's working basis and a
`FittedPolicy` are not learners of a nuisance and have no key.
`tests/unit/test_keep_learners_sites.py` fails on a direct fit call that files nothing and
names no reason, and on a not-kept frame without a reason.

The kept learners do not depend on `n_jobs` or the joblib backend: each task returns its
learners with its value, and the parent files them in task order. A learner fitted in a worker
process must pickle; one that cannot is refused with a message naming its class, and fits at
`n_jobs=1` or under the threading backend. A learner whose class was defined in the session,
such as in a notebook, comes back from a worker process as an instance of that same class.
`result.save()` and `cleverly.load()` round-trip the kept
learners. A load that cannot import a module raises `ImportError` naming it, and says when the
result keeps its fold learners, which then need the learner's library.

No memory guard counts kept learners, which cost about draws × folds × kept nuisances fitted
learners. Over time the kept nuisances number about $T \times (r \times h \times c + m)$ for
$T$ nodes, $r$ regimens, $h$ horizons, $c$ causes and $m$ mechanisms per node. To that, a node
that regresses each treatment level apart adds one regression per level, a tuned cap adds its
tuner on every row and per fold, and SDR doubles $m$, since it also keeps each training fold's
mechanism. An iterated reduced regression of DR-TMLE or adaptive IPTW multiplies its own count
by its rounds, up to the fit's iteration cap. A kept Super Learner holds its library and its
out-of-fold predictions. `fitted_learners.pickled_size()` gives the uncompressed pickled size
in bytes.

The option is refused (`MethodConfigurationError`, reason `IMPLEMENTATION_GAP`) where the fit
cannot yet keep its learners: `CTMLE`, whose collaborative search fits on selection splits of
its own; the continuous-time survival engine; a mediation fit; and `rank_exposures`. The
[scope and refusals](scope-and-refusals.md) page lists the texts.

## The checks that exist

| check | what it establishes | test or study |
| --- | --- | --- |
| the object contract | every nuisance slot and a library refuse a string, and a learner the fit cannot clone is refused by name | `tests/unit/test_learner_object_contract.py` |
| seeding | a seeded ensemble and a seeded learner are functions of their data and seed; explicit seeds are kept and the caller's object is not mutated | `tests/unit/test_learner_seeding.py` |
| the default library | the three candidate names and their regression classes, and the library's naming and refusal rules. No test asserts the settings above, whose source is `default_library` | `tests/unit/test_learners.py::TestLibrary` |
| the ensemble | simplex weights, the discrete selector following the cross-validated risk, `"nnloglik"` as the binary default, a failing candidate dropped and all failing refused, clusters kept whole by the inner folds, weights moving the fit | `tests/unit/test_learners.py::TestSuperLearner` |
| the meta-learners | `"cc_ls"` returns the simplex minimizer (against a brute-force search) independently of the outcome's scale, `"nnls"` does not, and both fallbacks fire | `tests/unit/test_super_learner_refit_and_simplex.py::TestTheSimplexLeastSquaresMetaLearner` |
| refits | a refit replaces every fitted attribute, whichever branch either fit took | `tests/unit/test_super_learner_refit_and_simplex.py::TestARefitReplacesTheEarlierFit` |
| the inner split | flipping a held-out row's target moves no inner split of the fold that holds it out, and does move the others | `tests/unit/test_fold_policy_rules.py::TestTheInnerSplitDoesNotReadHeldOutRows` |
| grouped folds | a learner that can memorize a cluster reproduces held-out outcomes exactly under an ungrouped split and cannot under the grouped one | `tests/unit/test_crossfit_leakage.py` |
| the L1 path | agreement with a frozen copy of the coordinate-descent solver it replaced, with mutation controls on its branches | `tests/unit/test_l1_solver.py` |
| the L1 path against `glmnet` | the solver meets its residual tolerance, reads R `glmnet`'s coefficients as near-optimal on the same objective, and matches its predictions within ten times `glmnet`'s own gap, weighted and unweighted | `tests/unit/test_ctmle_sequence_witness.py::TestTheSolver` |
| `GLM` | equality with the unpenalized maximum-likelihood fits, the Jacobian and information against finite differences, aliasing and the refusals | `tests/unit/test_glm.py` |
| the parametric C-TMLE learners | equality with unpenalized scikit-learn fits, invariance to column scale, separation, weighted recovery of a planted polynomial, held-out predictions and parity with the study pipelines | `tests/unit/test_parametric_learners.py` |
| the binned density | exact arithmetic invariants; the grid and the reading against closed forms with deliberate-mutation controls; a tail error that falls with $n$ under the default bin count | `tests/unit/test_density.py`, `tests/unit/test_density_reconstruction.py`, `tests/unit/test_density_bins_consistency.py` |
| the classifier ratio | the folds split units on a vector treatment block | `tests/unit/test_density_ratio_vector.py` |
| the table-free hazard learner | coefficients and hazards equal scikit-learn's `newton-cholesky` on the table to a relative $10^{-6}$, at three penalties, one-hot and index-only, weighted with zero weights; the density, a share refit and a screened fit against their table routes; point TMLE and longitudinal `LTMLE` estimates against the table learner; a traced fit within its memory count. Ten mutations fail the tests: the penalty, the intercept, the risk mask, the own-bin event, the weights, drop-first, the hazard read, the share, the screen and a built table | `tests/unit/test_pooled_hazard.py` |
| the covariate screen | each component of the screen (partialling on the treatment, the interactions, the spline basis, the floor), each with a mutation control that fails | `tests/unit/test_outcome_screen.py` |
| an adaptive learner at few clusters | interval calibration of stacked `TMLE` at 10 to 40 clusters and cross-fitted `LTMLE` at 20, with the default library on every nuisance | the reporting [few-cluster default library](method-evidence/few-cluster-adaptive-learners.md) study |
| the density and classifier routes | interval calibration of a point modified treatment policy through the classifier ratio, and through the binned density with an oracle hazard learner, which isolates the grid and the reading from the learner | the gated [density tails](method-evidence/mtp-density-tails.md) study |
| weights reaching the learners | with linear and logistic learners, the plug-in from weighted nuisance fits is on target for the weighted population and the unweighted plug-in is not; R `tmle` agrees on the same samples. For fixed weights and linear fluctuation (`T07`), the continuous interval without declared bounds reads [experimental](inference.md#rare-outcomes-in-point-tmle) even with that agreement | the gated [learned weighted point-treatment TMLE](method-evidence/learned-weighted-point-treatment-tmle.md) study |
| the PyTorch training core | one seed gives bitwise-equal fits and two seeds differ, with the caller's random state and thread count untouched; each access hook acts (a nonzero witness) and has a control; live objects, caching factories and batch-reading modules are refused; a held-out row leaves its fold's network unchanged; a hooked fit is a function of its seed, with a mutation that removes the generator fork failing; a load without PyTorch names the learner and its hooks. The tests drive the core through a test-only regressor | `tests/unit/test_torch_core.py`, run by the CI torch job |
| the Deep LTMLE joint learner | the seam reproduces the shipped `LTMLE` when the network is replaced by the shipped fit's own initials; the loss with a position-dependent module, each overwrite of the regimen pass, the detached target, the causality probe, predictions from the stored weights and each hook have a witness and a control; the stacked initial (`joint_initial="stack"`) weights each node against the shipped recursion on held-out risk, with a witness that it moves the initial. Interval calibration of the stacked fit on a five-node censored survival panel | `tests/unit/test_joint_seam.py`, `tests/unit/test_joint_stack.py`, and `tests/unit/test_torch_joint_learner.py` in the CI torch job; the reporting [stacked Deep LTMLE](method-evidence/deep-ltmle-stack.md) study |
| rule learners | interval calibration of the learned-rule value with the blip and weighted-classification learners | the gated [rule learners](method-evidence/learned-rule-learners.md) study |

[Nuisance model quality](validation-methods.md#nuisance-model-quality) reports the loss,
calibration and Super Learner weights of one fit's nuisances. It describes that fit and makes no
repeated-sampling claim.

## Checks of one fit's learners

The user brings the nuisance learners and owns their validation. The package keeps no list of
certified or failed learners, and a support label never reads the learner beyond the family rules
below. `result.diagnostics.learners()` (`src/cleverly/validation/_learner_assessment.py`) is the
tool for that validation on a point-treatment `TMLE`, `CTMLE` or `DRTMLE` fit of an arm-coded treatment, on a point `TMLE` fit of a continuous dose, alone or as a component of a vector treatment, and on a longitudinal `LTMLE`, `SDR` or `IPSI` fit ([refutation operations](validation-methods.md#refutation-operations), "Longitudinal learner checks"). A fit of another method is refused with its TMLE
counterpart named, and dose response, which a later part of X130 covers, is refused as an
implementation gap.

X130 Part D reaches a mediation fit (static or incremental), a continuous-time
survival fit, a continuous-time longitudinal fit (calibration and a per-visit history test of the
treatment mechanism only; its refit checks wait for roadmap X105 (d)), a blip projection, and a
projection effect curve, whose checks read `curve.fit` (a controlled direct effect curve too,
whose other diagnostics refuse); an EP curve's checks read its
`nuisance_fit`. It also reaches an augmented trial, whose refits hold the fit's working models, and
two-phase, case-control and replicate-weight samples, whose shares are drawn within the design's
strata (whole PSUs or matched sets where the design samples them); the replicate-weight ladder
refuses. On a point fit, `checks=None` adds the history test of each estimated binary
mechanism, and on `CTMLE` the selected propensity is read with numbers only
(`src/cleverly/validation/_learner_families.py`, pinned by
`tests/unit/test_learner_assessment_families.py`;
[learner checks on the remaining families](validation-methods.md#refutation-operations)).
Each check reads the learners through
their effect on the estimate, in units of the fit's standard error, and states what it cannot
show. None returns a verdict that a learner is adequate.

The registered [learner-assessment study](method-evidence/learner-assessment-point.md) confirms,
on one law at $n = 1000$, that the drift and the subsample ladder compute what they claim. The
ladder rejected at the 0.7 rung on 42% and 32% of data sets from two pipelines known to work, so
its rejection is not a test at its nominal size, and no check gives a verdict on a learner. The
registered [learner-assessment study on a dose](method-evidence/learner-assessment-dose.md)
confirms, at $n = 1000$, that the `density` and `ratio_balance` tests hold their level on the
true density and ratio and detect a mechanism fitted without a confounder, and that the ladder
separates an in-sample pipeline from a cross-fitted one on a scalar dose, a clustered dose and a
dose with missing outcomes.
The registered [learner-assessment study on longitudinal fits](method-evidence/learner-assessment-longitudinal.md)
confirms, at $n = 1000$, that the history test, the per-node coverage test and the balance check
hold their level on the true mechanisms, densities and ratios, that each detects a nuisance
fitted without a variable it depends on and the regression slopes an overfitted regression, and
that the ladder separates an in-sample `LTMLE` pipeline from a cross-fitted one. The valid
pipelines' ladders rejected upward often there too (71 of 200 `LTMLE` fits at the 0.7 rung).

The registered [learner-assessment study on the remaining families](method-evidence/learner-assessment-families.md)
measures the history test at three laws: static mediation at $n = 2000$ with three covariates
and two mediators, continuous-time survival at $n = 1000$ with four baseline covariates, and a
point fit at $n = 1000$ with six covariates. On the true mechanisms it rejected on 4.6% to 5.7%
of 1,000 data sets. It flagged a mechanism fitted without a variable it depends on in all 200
data sets of each law, where the calibration slope flagged at most 1%, and on 69.5% of the
mediation data sets at $n = 1000$. On mediation the ladder rejected an in-sample pipeline with
$\rho > 1$ on 50.5% of data sets against 5.5% for a cross-fitted one; the continuous-time survival
ladder gives no verdict. Nothing outside those laws, sizes and covariate counts is measured.

On the [dose study](method-evidence/learner-assessment-dose.md), a flag reads the treatment model, not the estimate: a hazard density that
cannot represent the true dose was flagged on 16% of data sets while its pipeline's
interval covered 97% of the time, and it went unflagged on the other 84%, so no flag is not a
finding either. The ladder caught an SE about 11% short, with $\rho > 1$, on 106 of 200 data sets,
and rejected the valid pipeline on 41, 38 of them with $\rho < 1$. A rung below 1 says the refits
scatter less than the SE predicts: the SE may be long, or the variance may not shrink as $1/m$.
It is not the short-SE direction, which is $\rho > 1$.

Before the first check, every refitting check is priced from the refit preview of the estimator
it refits, the preview each engine defines beside its `refit`:
the overfit gap's estimator in the other mode once, drift's at its upper bound of
$2 \times 40$ draws (plus one for an unseeded fit) on full rows, each swap set at the swaps' first
seed three times, and the opt-in checks from `planned_refits`. Only the default library's members
carry a price ([the default library](#the-default-library)); a user learner is counted, not priced.
The plan, the report's `cost` and `assess()` state the default-library candidate fits against one
fit's learner fits, and their time where priced. When the whole request's default-library fits
take over one hour at best on the fit's cores, `learners()` raises one `CostWarning` before any
check (`tests/unit/test_learner_check_cost.py`).

A check whose flag rule fires sets `flagged` to `True`; otherwise `flagged` is `None`, never
`False`, because no check can show that a learner is adequate (`tests/unit/test_learner_check_flags.py`).

| check | measures | flag rule | blind to |
| --- | --- | --- | --- |
| `calibration` | the calibration slope of each out-of-fold nuisance, with one intercept per fold, and the [inverse-weight calibration](validation-methods.md#inverse-weight-calibration) of each treatment, response and intermediate score: a binned moment of $D/s - 1$ on groups of the score, a Wald statistic with its null variance referred to redraws of the level's indicator from the score (the chi-square reference on a clustered fit or above the redraw cap; above the cap its member-level rate at 0.0125 was 0.0128 on a heavy-tailed law at $n = 10^5$ in the pilot) | one Bonferroni family over the slopes and the inverse-weight members: a slope interval that lies above 0 and excludes 1, or lies wholly below 0; an inverse-weight p-value below $0.05/K$ | a calibrated learner that is the wrong function of the covariates, or too slow; opposite miscalibrations in two folds |
| `overfit_gap` | one refit with the other evaluation (in sample if the fit is cross-fitted, and the reverse): the estimate gap and each nuisance's in-sample to out-of-fold risk ratio | none; descriptive | bias of the cross-fitted estimate |
| `drift` | $\Delta(f)$, the mean change of the estimate when every learner trains on a random share $f \in \{1/2, 1/4\}$ of its training rows, on the fit's own folds and seeds. Draws start at 5 per share and stop at a 95% half-width of 0.05 SE or 40 draws | none; a reading: $\Delta(1/2)$ and $\Delta(1/4)$ with their 95% intervals, and the extrapolation | a learner that converges to the wrong function |
| `swaps` | the shift and SE ratio of each alternative learner set over 3 seeds, against the fit's own set at the same seeds. The default sets: the default library and a main-terms GLM (point and mediation fits; a penalized logistic treatment model on the classifier policy-ratio route); main-terms Cox hazards and a GLM propensity on a continuous-time survival fit | none; descriptive | which learner is right; on a continuous-time survival fit, dependence on a flexible hazard learner, since the library has none |
| `density` | on a dose fit, the global and local coverage tests of the out-of-fold dose density (Zhao et al. 2021, Alg. 3 and Alg. 1) | the global Monte Carlo p-value at most 0.05, Bonferroni over the factors of a vector dose | a miscalibration the basis does not span, such as an interaction; [the dose checks](validation-methods.md#refutation-operations) |
| `ratio_balance` | on a dose fit, the balance identity $E[r(A, W) h(A, W)] = E[h(d(A, W), W)]$ of each policy component over bounded functions $h$ | a moment beyond the Bonferroni-$t$ critical value | a ratio wrong only along functions outside the set |
| `history` | on a longitudinal fit, and on the estimated binary mechanisms of point, mediation, continuous-time survival and augmented-trial fits, the residual of each estimated binary or categorical mechanism projected on a fixed basis of its history window, $S = n^{-1} \sum_k \lVert Q^\top e_k \rVert^2$, against labels redrawn from the fitted mechanism held fixed | the Monte Carlo p-value at most $0.05/k$ over the $k$ node models, with $M + 1 = \max(200, \lceil 20k/0.05 \rceil)$ redraws and a sequential stop at 20 strict exceedances | a miscalibration the basis does not span, such as an interaction; a cross-fitted parametric mechanism in the directions its model spans; [longitudinal learner checks](validation-methods.md#refutation-operations) and [the remaining families](validation-methods.md#refutation-operations) |
| `subsample` | the `subset` refutation at fraction 0.7 and a small fraction $b/n$, $b = \max(200, \lceil n^{2/3} \rceil)$ when $4b \le n$, 120 draws each | none: a ladder is a reading, because the scatter ratio varies across data sets enough that a valid pipeline is often rejected; each rung's ratio, interval and p-value are printed | bias |
| `reassignment` | the `reassignment` refutation, 400 draws: bias, SE ratio and coverage of the pipeline on its own rows with a treatment drawn from a cross-fitted propensity model of the real one, against the exact truth | fail-only: inside the registered study's scope, a reading wholly outside its band, with an interval widened by the withheld variance, is a confident fail and sets `flagged`; otherwise `flagged` is `None`, never `False` | the outcome model when the generated propensity is one the fit's own propensity model already fits; structure no candidate propensity model can represent |

Under a power-law remainder $R(m) \propto m^{-b}$ with $b \le 1$, the vanishing part of the
remainder at $n$ is at least $\Delta(1/2)$, so a $\Delta(1/2)$ interval wholly beyond 0.1 SE
suggests that part is at least 0.1 SE. The check gives no verdict. The interval is conditional on
the data and folds, so it reads this data set's drift, whose sign can differ from the trend across
data sets, and a fit whose SE is too small moves it beyond 0.1 SE more readily. The reading also
prints the extrapolation $\Delta(1/2)/(\sqrt{2}-1)$, the remainder at the rate $n^{-1/2}$.

Clustered fits subsample clusters. On a longitudinal fit every learner fit of one share refit
keeps the same panel units, so a node's regression and the later regression that composed its
target train on the same units. On a dose fit, the density, atom, cell-model and
classifier-route fits draw whole units, each kept with probability $f$ by a key that depends on
the seed and the unit alone, so every fit of one refit keeps or drops a unit alike. On a clustered
dose fit the same keys are drawn per cluster, so each fit keeps or drops a whole cluster alike
([the dose checks](validation-methods.md#refutation-operations)). The other fits of a clustered
refit keep $\lceil f G \rceil$ of the $G$ clusters each sees.

The drift was planned as a flag at $\tau = 0.1$ SE, with its rates to be fixed by the X130 study on
a slow pipeline and an adequate one. At every declared setting of the slow pipeline, the flag
fired on 61% to 75% of 200 data sets, short of the 87% the plan required, and up to a third of
the flags were on the side opposite to the trend. No flag rate could be stated, so the check ships
as a reading. The X130 study records how $\Delta(1/2)$ spreads on the slow
and adequate pipelines.

The `reassignment` check is opt-in (`checks="all"` or by name) and runs on a fit of a binary
treatment with a continuous or binary outcome. It refits the pipeline on the fit's own rows and
outcomes with a new treatment and an imputed other arm, so its truth is exact, and it reports a
confident fail or nothing ([refutation operations](validation-methods.md#refutation-operations), "The reassignment plasmode").

An earlier learned plasmode, which drew the outcome from a fitted law too, was withdrawn after a
pilot read a misspecified pipeline as adequate on a binary-outcome law. The reassignment design
keeps the real outcomes so that a misspecified outcome model keeps its error where the generated
propensity has structure the fit's propensity model misses. A pilot separated a misspecified
pipeline from valid ones for both outcome types (`tests/canonical/reassignment_pilot`). The
[registered study](method-evidence/learner-assessment-reassignment.md) gave no false fail in any
valid pipeline's gated arm and detected the misspecified one in 27 to 30 of 30 samples. Its arms
license a verdict for the ATE of a cross-fitted TMLE fit only; any other fit gets readings, so
`flagged` is `None`.

On a continuous-time survival fit, besides `learners()`, the analyst checks the hazard and
censoring learners through `result.diagnostics.nuisance_models().calibration`: the censored PIT
of the all-cause survival curve and of the censoring curve the fit used, out of fold on a
cross-fitted fit, with a Wald test of the bin masses
([calibration of the fitted curves](continuous-time-survival.md#calibration-of-the-fitted-curves)).
It reads one fit's curves and refits nothing. The registered
[study](method-evidence/survival-calibration-continuous.md) and a second one, of [models with many
columns](method-evidence/calibration-columns.md), license its verdict on ten-fold
cross-fitted fits inside the scope they measured; any other reading prints its p-value with
`passed=None`. A rejection says the fitted curves are miscalibrated; a non-rejection does not
certify a learner, because the test is global over the covariates and blind to heavy early
censoring. `risk_calibration` sets the predicted risk at each target time beside an IPCW observed
risk, descriptively. Because the global test passes a curve equal to the law given fewer
covariates, the analyst can also run `survival.diagnostics.local_calibration(result)`, which
tests the same bin masses given the arm and the baseline covariates with a sample-split regression
and shows where a miss lies
([local calibration](continuous-time-survival.md#local-calibration-of-the-fitted-curves)). Its
registered [study](method-evidence/survival-calibration-local.md) licenses its verdict with the
default regressor inside its scope, and its non-rejection certifies no learner either.

On the longitudinal families the same two calls read
the fitted event, censoring and visit hazards along each unit's observed path
([calibration of the fitted hazards](longitudinal-tmle.md#calibration-of-the-fitted-hazards)).
Their registered [study](method-evidence/longitudinal-calibration.md) licenses a verdict on
ten-fold cross-fitted `LTMLE` hazard fits and `ContinuousLongitudinalTMLE` fits inside the scope it
measured; its non-rejection certifies no learner either.

## Reduced regressions for complete arm means

For in-sample and pooled DR-TMLE, each [reduced learner](dr-tmle/nuisance-conditions.md#how-the-fit-counts-coefficients)
needs an exact width of at most four coefficients including an intercept to count
as simple. For example, a scalar cubic qualifies and a five-piece step function
exceeds the limit. Foldwise cross-fitting leaves the guard unchanged. Primary learners
remain subject to their own checks.

## What the checks do not establish

The library validates estimators, not nuisance learners. The analyst brings the nuisance learners,
owns their validation, and checks them with the library's tools: the [nuisance model
quality](validation-methods.md#nuisance-model-quality) report with its [inverse-weight
calibration](validation-methods.md#inverse-weight-calibration), the generated-outcome and plasmode
refutations, and `CoverageStudy` on a law like the data. No check reports that a learner passed: the
inverse-weight calibration reads `passed` as `False` or `None`, because calibration within groups of
the score is a necessary condition only. The unit tests above establish that each
learner the library ships computes what its construction states. The studies measure estimators on
their own laws with their own learners, and a learner failure one of them measured is stated beside
the method as information. Neither kind certifies a learner on a user's law, because the rate
condition below depends on the learner, the law and the sample size together ([support labels do not
track nuisance
learners](../architecture-invariants.md#support-labels-do-not-track-nuisance-learners)).

A learner read in the support code takes one of three forms, none of them a certificate. It is a
condition of the estimator's theorem (the Donsker class of an in-sample fit, read from the class or
a declared marker, with the [columns it offers](inference.md#width-of-a-longitudinal-regression)
against the rows and the events of each regression; the parametric score a stacked variance needs, as on the `G29` parametric
g-formula rows; the [column count](validation-methods.md#learners-with-no-column-count) of a model
whose squared error a sensitivity limit or a tilted interval carries), a regime that no rate theorem covers (the few-cluster tier), or a part of the
estimator itself (the binned density and its bins, the classifier ratio, a joint learner path). The
paragraphs below state each one.

The censored PIT of a continuous-time fit tests calibration only: an omitted interaction between
covariates can leave the curves close to the law given fewer covariates, which it passes. The local
test can see such a miss only where its regressor learns it from half the rows, and calibration is
necessary, not sufficient, for the rate below.

No check shows that a learner meets the rate an influence-curve interval needs: that the product
of the $L_2(P_0)$ errors of the outcome regression and the treatment mechanism is $o_P(n^{-1/2})$.
Over time, and with missingness or censoring, the condition covers the other mechanisms too.
The interval assumes it ([CV-TMLE and cross-fitting](cv-tmle.md) lists it among the conditions a
valid interval needs). A fit that is not cross-fitted also needs the nuisance estimators to lie in
a Donsker class, which a data-adaptive learner need not satisfy. Cross-fitting removes that
condition, though it still needs $L_2$ consistency. It is the default for `TMLE` and `LTMLE`, but
not for every estimator: the C-TMLE selection uses its own folds, and the sequential baselines fit
in sample.

The package reads two properties of a learner. One is how many columns it fits. An in-sample fit
reads it for the outcome model, because a linear class is Donsker only at a fixed dimension
([in-sample width](inference.md#width-of-an-in-sample-outcome-model)). The label of a sensitivity
limit or a tilted interval reads it for the models whose [squared
error](validation-methods.md#learners-with-no-column-count) the interval carries. The other: every fit reads whether the
class is Donsker (`nuisance_class` in `src/cleverly/_support.py`), as one of four values:

| value | the learner |
| --- | --- |
| `parametric` | exactly `LogisticRegression`, `LinearRegression` or `GLM`, or a class that declares `cleverly_learner_family = "parametric"`: a fit that solves a regular score equation |
| `donsker` | a penalized or penalty-selecting generalized linear model on a fixed design (`LassoCV`, `RidgeCV`, `LogisticRegressionCV`, `ElasticNetCV` and their kin, `L1Logistic`, `ParametricMechanism`, `ParametricOutcome`), a `Pipeline` of fixed-basis transforms (`SplineTransformer` among them) before a parametric or Donsker step, a `SuperLearner` or tuple whose members all read `parametric`, `donsker` or `known`, or a class that declares `cleverly_learner_family = "donsker"` |
| `known` | a class that declares `cleverly_learner_family = "known"` or `cleverly_density = "known"`, so it returns the law's exact function |
| `adaptive` | every other learner, the default library included |

A fixed-dimension linear class with bounded coefficients is Donsker, and so is a finite union of
Donsker classes, or a Lipschitz map of finitely many with bounded weights: the Super Learner's
convex, non-negative least-squares and logit-scale combinations are each one (van der Vaart and
Wellner 1996, Sections 2.6 and 2.10). Selection among finitely many such candidates keeps the
class. The value is read from the class or a declared
marker, never from a measurement of the learner. The library does not certify nuisance learners:
the analyst judges the rate condition on their own data. Two readers use the value. A theory gate
reads whether the class is `donsker` (`donsker()`), and the stacked-score sites read only whether
it is `parametric` (`learner_family`): the cluster jackknife, `AdaptiveIPTW` and the `G29` rows,
whose interval comes from finite-dimensional estimating equations.

A `supported` label therefore states that a row covers the fit's configuration, not that its
learners meet the rate condition. The reason of a supported interval read from a support row says
so, and names `result.assess()` as the check (`RATE_CONDITION_SENTENCE` in
`src/cleverly/_support.py`). A structural nested mean fit builds no held-out nuisance report, so
its reason (`STRUCTURAL_RATE_CONDITION_SENTENCE`) names `result.structural_diagnostics` instead and
leaves the comparison of plain learners on held-out rows to the analyst. A supported point estimate, which has no interval, carries the row
sentence alone. The survival, dose-response, effect-curve and exposure-ranking labels write their
own reasons, without the sentence. The configuration of a cross-fitted fit includes
[its realized fold count](cv-tmle.md#the-fold-count-in-the-support-label).

The support label applies the Donsker condition to every in-sample fit, on every dependence tier
(X129, B2). A point or longitudinal key whose splitting is in sample, and one of whose learners does
not read `donsker`, carries the soft qualifier `in_sample_adaptive`. The fit keeps its row, and
every estimate that shows an interval reads experimental with the interval shown; only an estimate
whose interval is withheld (kind `point`) keeps the row's label. The reason names the remedy:
cross-fit, which on a point fit with a continuous outcome also needs `q_bounds`, or declare
`cleverly_learner_family = "donsker"` on a class the analyst has shown to be Donsker.

The learners read are the outcome and treatment learners, the missingness and intermediate
learners a fit uses, and the reduced regressions of a `DRTMLE` or `AdaptiveIPTW` fit, an unset one
read as the learner it falls back to. On a longitudinal fit they are the outcome, pseudo-outcome,
treatment, censoring and competing-risk learners, with the same fallbacks (`_in_sample_learners`,
`_longitudinal_nuisance_learners` and `_adaptive_qualifiers` in `src/cleverly/_support.py`). An
`AdaptiveIPTW` row with an estimated mechanism licenses the point estimate only, so B2 moves none
of its labels. The C-TMLE lasso and derivative strategies fit the treatment mechanism on the
package's L1 logistic path, a Donsker class, so they read no treatment learner; a derivative fit
given its own `treatment_candidates` learners reads those.

Below 40 effective clusters, on the $t$ tier, any data-adaptive outcome or treatment learner
makes the interval experimental, cross-fitted or not ([few clusters](inference.md#few-clusters)
states the rule). There the few-cluster reason replaces the in-sample one.

Some fits read the learner in their key. `AdaptiveIPTW` ([adaptive IPTW](adaptive-iptw.md#contract))
records only whether its mechanism is known or estimated. The learned rule fitted on all rows
([learned rules](point-treatment-tmle.md#learned-rules), "One rule fitted on all rows") reads
`donsker` or `adaptive` for each learner, the Donsker condition C5a, and an adaptive learner there
matches no support row. Only the `G29` rows name learner classes
(`SupportRow.stacked_score_learners`), because their stacked score needs the parametric class.
Every other row names no learner, and its `limits` state what its study measured, for information.

An in-sample point policy fit of a continuous dose on the density route reads
`density_learner_family`: `known` when the treatment learner returns the law's exact density, as
the oracle learners of the shift studies do; `donsker` when a learned density reads `parametric`
or `donsker`; `adaptive` otherwise. Knowing the density and estimating it are different fits, so
the in-sample shift rows require `known`. An in-sample fit that learns its density reads
`experimental`. A user who passes the true density may declare it with
`cleverly_density = "known"`. A covered learned density rests on the product-rate condition. Its
SE is conservative only for a parametric MLE density with a misspecified outcome model, where the
influence function is the efficient one minus its projection on the density's tangent space.

A longitudinal policy fit with the TMLE or SDR engine reads the density learner too when its ratio
is on the density route and some treatment node is continuous or mixed (`longitudinal_key`). In
sample it reads `density_learner_family`. Most of these rows give the method the exact dose
density, so they declare `known`. The pricing rows `G40.tau2`, `G40.tau3` and `G40.tau5` and the
hazard row `G61.density` fit a correctly specified density with finitely many parameters, a
logistic hazard on a fixed spline basis and a (truncated) Gaussian location model, so they declare
`donsker`: any learned density that reads `donsker` matches them, its specification being the
analyst's to judge, and an adaptive one reads experimental. `tests/unit/test_support_rows.py`
swaps the density on each kind of row to check that the fit leaves it.

Out of fold, the point and longitudinal keys read the density learner as `known` or `learned`
(`density_learner_kind`; the default treatment learner reads `learned`) and the bin setting
(`density_bins_reading`: the declared count, or `rule` when it is unset). The cross-fitted
exact-density rows keep the 320 bins their studies fit at n = 2,000.
For the in-sample known-density row [T21](method-evidence/continuous-modified-treatment-policies.md#limits),
the fitted grid determines which estimates qualify, provided the outcome model is inside its
[width limit](inference.md#width-of-an-in-sample-outcome-model). With `density_bins=None`, the rule uses
$\max(20, \lceil 2 n^{1/3} \rceil)$ for the $n$ doses used to fit the density. At $n=2{,}000$
that gives 26 core bins, so the default fit is experimental even at the study sample size.
A rule that gives 320 or 20 has the same scope as that explicit setting.

`DensityDiagnostics.core_bins` records the requested count or the count the default rule
chose. `realized_core_bins` counts the bins left after dropping duplicate quantiles, and
`n_bins` counts all bins after refinement in the tails and gaps. With explicit `edges=`,
both core counts are `None`. Only the standard grid builder records `realized_core_bins`
because the final edges alone cannot identify which bins came from refinement.

T21 requires the two core counts to agree. If ties eliminate any core bins, the fit is
experimental even if the surviving count or the final total equals a studied count.
An unknown core grid also leaves the fit experimental.

The [learned-density study](method-evidence/point-shift-learned-density.md) used a regularized
`HistGradientBoostingClassifier` with three folds. Its row requires stacked cross-fitting and
an explicit `density_bins=40`. The fit must report `core_bins=40`, even on replay.
The default rule cannot qualify even when it yields 40. Of these two rows, only T21 checks for
core bins lost to ties.

The fold count and learner settings can differ from the learned-density study's.
Both point shift rows check the [shift, cap and reference comparisons](point-treatment-tmle.md#modified-treatment-policies).

The analyst chooses and [checks the density and outcome learners](#checks-of-one-fits-learners).
A default booster can match the learned row even though its mean SE in
[the probe](point-treatment-tmle.md#modified-treatment-policies) was 3.91 times its empirical SD.
The in-sample learned interval in the registered study covered only 0.8967 for the +1 shift
against the natural course.

The rate at which a density ratio read from the binned density converges is the package's own
argument, measured by the witnesses and the density-tails study, and not a published theorem
(module docstring of `src/cleverly/learners/density.py`). The oracle gaps of the Super Learner are
stated [above](#what-the-oracle-result-covers).

TMLE is doubly robust in this exact sense: under positivity, the point estimate is consistent when
either the outcome regression or the treatment mechanism is estimated consistently. The interval
needs both, at the product rate above.
