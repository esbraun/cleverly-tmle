# Sequential g-computation and IPW

When weights are estimated, read the [caution](../user-guide/reading-output.md#cautions) on treating them as fixed.

## What this solves

The [level check](longitudinal-tmle.md#a-node-with-no-event) reads the final clever weight for IPW and the last regression score multiplier after fit weights for stacked g-computation.

`SequentialGComputation` and `SequentialIPW` estimate the regimen levels and contrasts that
[`LTMLE`](longitudinal-tmle.md) estimates. They estimate the same target under the same
identification assumptions. They are the reference estimators that applied work reports beside a
targeted estimate.

| estimator | what the estimate reads | interval |
| --- | --- | --- |
| `SequentialGComputation` | the outcome and pseudo-outcome regressions | the stacked estimating equation of the `GLM` regressions |
| `SequentialIPW` | the treatment and censoring mechanisms | the stacked estimating equation of the `GLM` mechanisms |

Both intervals hold for the target only when every `GLM` that the estimate reads is correctly
specified. Under misspecification the interval covers the limit of the misspecified fit, which
differs from the target. A targeted estimator has no such condition on one of its two models.
Fit `LTMLE` or `SDR` when the models are not known to be correct. The
[sequential offers tutorial](../examples/sequential-offers.ipynb) fits g-computation and `LTMLE`
with the same misspecified outcome model on a three-level offer campaign.

```python
from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import SequentialGComputation, SequentialIPW

frame, _ = make_longitudinal(n=300, seed=0)
columns = dict(
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
)
gcomp = SequentialGComputation(
    {"always": 1, "never": 0}, reference="never", outcome_learner=GLM()
).fit(frame, **columns)
ipw = SequentialIPW({"always": 1, "never": 0}, reference="never", treatment_learner=GLM()).fit(
    frame, **columns
)
print(gcomp.summary())
print(ipw.summary())
```

`gcomp()` and `ipw()` are the one-call forms.

## The estimators

Write $\lambda_t$ for the cumulative ratio of the intervention density to the treatment and
censoring mechanism through node $t$. Write $R_t$ for the indicator that a unit follows the plan
through node $t$, is uncensored, and is event-free before $t$. The estimators then are:

| estimator | end of study | survival risk at horizon $k$ |
| --- | --- | --- |
| g-computation (ICE) | the mean of the first-node regression $\bar Q_1$ of the untargeted recursion | the same recursion, with the pseudo-outcome $Z_t = Y_t + (1 - Y_t) \bar Q_{t+1}$ |
| IPW, `normalization="hajek"` (default) | $P_n[w \lambda_T R_T Y] / P_n[w \lambda_T R_T]$ | $1 - \prod_{t \le k} (1 - h_t)$, with the IPW hazard $h_t = P_n[w \lambda_t R_t Y_t] / P_n[w \lambda_t R_t]$ |
| IPW, `normalization="horvitz_thompson"` | $P_n[w \lambda_T R_T Y]$ | $\sum_{t \le k} P_n[w \lambda_t R_t Y_t]$ |

A competing-risk fit replaces the hazard product by the Aalen-Johansen sum
$F_j(k) = \sum_{t \le k} S(t - 1)\, h_{jt}$, with $S(t) = \prod_{s \le t} (1 - \sum_j h_{js})$.

| item | source |
| --- | --- |
| the ICE recursion | Bang & Robins (2005), Section 4, p. 969, steps 1 to 5 |
| the shared recursion | `untargeted_recursion` in `longitudinal/sequential.py`. `LTMLE` fits it before its fluctuation |
| the Hajek form | `CalcIPTW` in R `ltmle` 1.3-0, and the delta method on a fixed number of means |
| the survival identity | the end-of-study identity at each node, summed over the nodes |

The g-computation estimate is the first-node mean of the recursion that `LTMLE` fits before its
fluctuation. `tests/unit/test_sequential_baselines.py` (W8) checks that the two agree bit for
bit. The Hajek and Horvitz-Thompson forms are two finite-sample estimators of one target. Hajek
stays in the outcome range. Both read a continuous outcome on its own scale, so `q_bounds=` does
not move them while the bounds contain the outcome.

## Inference

### The stacked curve

Each `GLM` solves its own score equation. The estimate solves one more equation. The influence
curve of the stacked system is the curve that the result reports (Stefanski & Boos 2002,
Section 2).

| estimator | curve |
| --- | --- |
| g-computation | $w (\bar Q_1 - \hat\psi) + \sum_t a_t^\top M_t^{-1} S_t$. $S_t$ is the node-$t$ score, $M_t$ its information over $n$, $a_1$ the derivative of the plug-in mean, and $a_{t+1}^\top = a_t^\top M_t^{-1} N_t$ |
| IPW | the weighted summand minus its mean, plus $b^\top I^{-1} S$ over every estimated mechanism factor. $b = -P_n[x\, \partial \log(g_s c_s)]$ for the summand $x$ |
| Hajek forms | the delta method through the two means, the hazards and the product |

$N_t$ is the derivative of the node-$t$ score in the later node's coefficients. It carries the
pseudo-outcome's dependence on the later fit. A prediction that a bound moves has derivative 0.

| check | test | tolerance |
| --- | --- | --- |
| the curve has mean 0 | W5 | `1e-10` relative |
| the curve is the derivative of the estimate in each observation weight | W6 | `1e-5` relative, at `n = 200` |
| the curve equals the efficient influence curve on a saturated law | `test_the_stacked_curve_is_the_gateaux_derivative_on_a_saturated_law` | `1e-10` |
| an independent numpy construction agrees | W10 | `1e-10` on points, `1e-8` on curves |

Lunceford & Davidian (2004), Section 3.1, eqs. (13) to (16), show the effect of the mechanism
term at a single time point. With a correct ML-fitted mechanism, the stacked IPW variance is at
most the fixed-mechanism variance.

### Status

| fit | status | what the result reports |
| --- | --- | --- |
| every regression that the estimate reads is a `GLM`, or a node with no learner (a declared known factor or no censored unit) | `influence_curve` | the stacked curve, with an interval |
| a regression that the estimate reads uses another learner | `adaptive_baseline_plugin` | the point estimate, and a diagnostic curve under `plugin_std_error` |
| `weights_estimated=True` | `influence_curve` | the stacked interval treats estimated weights as fixed (`fixed_weights`) |
| a boundary node or a single observed outcome value among followers at the last visit | `constant_node_plugin`, on that parameter | as for `LTMLE` |

Only followers with positive observation weight count for the
[boundary check](longitudinal-tmle.md#a-node-with-no-event). G-computation checks each
regression target. Both IPW normalizations check the final outcome for an end-of-study
mean and each event indicator for a risk. With competing causes, IPW checks both the
cause-specific and the all-cause indicator. A zero-weight exception cannot restore the
interval of the affected level or its difference from a reference.

G-computation reads the outcome and pseudo-outcome regressions only. IPW reads the treatment and
censoring mechanisms only. A g-computation fit with a data-adaptive `treatment_learner` therefore
keeps its interval. The mechanism of a g-computation fit enters only the diagnostics.

Under `adaptive_baseline_plugin`, the diagnostic curve of g-computation is the efficient
influence curve at the untargeted fits. That is the curve that R `ltmle` reports for
`gcomp=TRUE`. The diagnostic curve of IPW is the fixed-mechanism curve. No result gives the
asymptotic linearity of either estimator with data-adaptive nuisances over several time points.
Ertefaie, Hejazi & van der Laan (2023), Section 3, Theorem 1, cover IPW with an undersmoothed HAL
propensity at one time point only. For an interval with data-adaptive learners, fit `LTMLE` or
`SDR`.

The full-refit bootstrap runs and reports the percentile interval.
`bootstrap_interval="bca"` is refused
([engine settings on a method object](scope-and-refusals.md#engine-settings-on-a-method-object)).
No registered study measures the bootstrap for the baselines.

### Clusters

A cluster is the unit of the curve, as for `LTMLE`, and the default longitudinal floor of 20 effective clusters applies; only `LTMLE` without repeated splits has lower measured floors ([few clusters](inference.md#few-clusters)). No study measures that floor
for the baselines.

## Settings

| setting | `SequentialGComputation` | `SequentialIPW` |
| --- | --- | --- |
| default learners | `GLM()` for every regression | `GLM()` for the treatment and censoring mechanisms |
| `n_folds` | `1`. `n_folds > 1` raises `CapabilityError` | the same |
| `alpha=`, `max_iter=`, `tol=`, `stopping=`, `step_bound=`, `step_search=`, `iterate=` | `MethodConfigurationError` with code `invalid_declaration`. No fluctuation exists | the same |
| `g_bounds=` | moves only the diagnostics and the diagnostic curve | bounds each cumulative mechanism probability. A bounded prefix has derivative 0 |
| `treatment_learner=`, `censoring_learner=` | fit the diagnostic mechanism only | fit the estimate |
| `outcome_learner=`, `pseudo_learner=` | fit the estimate | `CapabilityError`. IPW fits no outcome regression |
| `normalization=` | none | `"hajek"` (default) or `"horvitz_thompson"` |
| `reference=`, `horizons=` | the reference regimen of the contrasts and the reported horizons, as for [`LTMLE`](longitudinal-tmle.md#variations) | the same |
| `alpha_sig=`, `simultaneous=`, `n_multiplier=`, `multiplier_kind=`, `band_scale=`, `band_reference=` | the interval level and the simultaneous band, which is on by default, as for `LTMLE` | the same |
| `n_bootstrap=`, `bootstrap_resampling=` | the full-refit bootstrap above | the same |
| `learner_folds=`, `n_jobs=`, `random_state=`, `run_id=`, `keep_learners=` | the inner Super Learner split, the worker count, the seed, the run label and whether the fitted models are kept ([fitted learners on the result](nuisance-learners.md#fitted-learners-on-the-result)), as for `LTMLE` | the same |
| `max_memory_bytes=` | the budget of the memory check ([Memory](#memory)); `None` reads the memory available | the same |
| `node_bounds=` | `MethodConfigurationError` with code `invalid_declaration` | the same |
| `variance="policy_weighted"` | `CapabilityError` with code `invalid_declaration` | the same |
| `bootstrap_interval="bca"`, `msm=`, `ratio_trim=`, `hazard_pooling="pooled"`, `repeats` above 1 | `CapabilityError` with code `api_redirection` | the same |

The baselines take no `survival_model=`, `targeting=`, `isotonic=` or `cluster_variance=`, so
passing one raises `TypeError`. The default `GLM()` follows the
`SL.library="glm"` default of R `ltmle`. `GLM(interactions=k)`
adds products of distinct columns.

## Assessment and run size

`refute()` runs on these fits, and the simulated common-cause surface replays them, as
[which operations each result family runs](validation-methods.md#which-operations-each-result-family-runs)
and [longitudinal refutation and sensitivity](longitudinal-tmle.md#refutation-and-sensitivity-checks)
state. `CausalStudy.planned_fits` counts the learner fits before a run and reports the predicted
peak memory.

### Memory

`SequentialGComputation`, `SequentialIPW` and [`ParametricGFormula`](parametric-gformula.md) predict
the peak memory of the whole fit before any learner. They refuse a fit whose prediction exceeds
`max_memory_bytes=`, or the memory available when it is `None`, with `LongitudinalMemoryError` ([its
message](scope-and-refusals.md#the-sequential-baselines-memory-guard)). The check changes no value,
and a bootstrap replicate does not repeat it. A refit that `refute()` runs does, at the same budget.
`planned_fits` reports the same figure.

A fit runs its phases one after another, so its peak is the largest of them.

| phase | what it holds beside the panel and the fitted mechanism |
| --- | --- |
| the model fits | the widest history design, one row block of a `GLM`'s design, and its square information matrix |
| the simulated histories (`ParametricGFormula` only) | one chunk of simulated histories, its derivatives by cause, horizon and class of the simulated variable, the reference regimen's copies (units by derivative draws by causes by horizons), and the curves of the regimens before it |
| the regimens' cells | one regimen, cause and horizon at a time: its regressions, its curve, and the node records of the cells before it; at a policy node g-computation keeps its predictions at each level, and builds one level's design at a time beside the observed one |
| the simultaneous band | the multiplier buffer, with every cell's records |
| the bootstrap | a replicate's largest phase, with every cell's records |

Each phase is a sum of array sizes times fitted constants, except the second design of a policy node
in g-computation, which counts at its own size, and the prediction is 1.35 times the largest phase.
A bootstrap with `n_jobs` above 1 adds every started worker process and 1.35 times one replicate per
busy worker, with 32 MiB for what the worker holds at any size, such as the dataframe libraries that
a rule or a policy imports. `src/cleverly/longitudinal/_baseline_memory.py` holds the terms and the
constants.

The band is counted unless the fit can build none: with one estimate, or where the estimate reads a
learner other than a `GLM`. A model whose target takes one value fits no learner, so a retention
model at a node where nobody leaves keeps the band.

The constants were fitted to 206 runs, all but six of them with `GLM` learners, and checked on 242
runs of other fits (`tests/diagnostics/x137_baseline_memory/`, records in `records.jsonl`). Each run
is a fresh process that records the traced allocations of each phase, or the resident set with its
workers. The prediction reads 1.07 to 1.89 times the resident peaks of the fitted runs and 1.04 to
1.94 times those of the checked ones. The resident peak of one fit varied by up to 13% between
processes, and the constants leave 15% for that on the fitted runs without workers. Other runs left
as little as 4%. `tests/unit/test_baseline_memory_guard.py` recomputes the constants and the bounds
from the records.

The fitted runs span 5,000 to 60,000 units, 2 to 5 nodes, 33 to 113 history columns, 34 to 562
coefficients in one model, 2 to 6 regimens, 2 to 6 treatment levels, 1 or 2 causes, 1 to 5 horizons
and up to 4 workers. For `ParametricGFormula` they also span up to 800 coefficients in one model, 5
to 40 draws, 5 to 20 derivative draws, and simulated variables of 2 to 17 classes. A categorical
covariate that `ParametricGFormula` models counts one history column per class but the first.
Outside that range the refusal says that the prediction is an extrapolation.

No run had a continuous treatment. The guard counts the density ratio of such a node at the size the
density itself predicts, and says that it was not measured. It does not count the density of a node
whose treatment is a vector with a dose. The first fit of a rule or a policy in a process imports
each installed dataframe library, about 20 MB, which the guard leaves to the process. Nor does it
count a learner's own working memory beyond its design and predictions, or the learners that
`keep_learners=True` keeps.
## Diagnostics

`result.diagnostics.support().to_frame()` reports one row per regimen and node. The row holds the
follower count, the assignment share, the largest weight, the effective sample size and the share
of truncated rows. Neither baseline fits a fluctuation. The frame therefore has no `epsilon` column
and no `converged` column, as for `SDR`, and `LTMLE` keeps both. The `rows` of the report hold
`epsilon=()` and `converged=None` for a baseline node.
`tests/unit/test_longitudinal_support_frame.py` checks both baselines on a binary and a categorical
treatment.

## Refusals

| request | estimator | error |
| --- | --- | --- |
| `n_folds > 1` | both | `CapabilityError`. Neither baseline has a cross-fitted root-n result. Fit `LTMLE` or `SDR` |
| `repeats > 1` | both | `CapabilityError`. A baseline fits in sample, so it has no split to draw again, and no source gives the split-adjusted median variance for it. Pass `repeats=1`, or fit `LTMLE` or `SDR` |
| `msm=` | both | `CapabilityError`. `LTMLE(msm=...)` and `SDR(msm=...)` fit a working model |
| `ratio_trim=` other than `None` | both | `CapabilityError`. `LTMLE` and `SDR` trim the per-node ratios |
| `hazard_pooling="pooled"` | both | `CapabilityError`. Each baseline fits its own node models. `LTMLE` and `SDR` fit a pooled hazard |
| an odds tilt with an estimated mechanism | both | `CapabilityError`. Fit `IPSI` |
| a modified treatment policy | IPW | `CapabilityError`. IPW of a shifted law needs a density ratio |
| `ratio="classifier"`, `density_bins=` | IPW | `CapabilityError` |
| a continuous outcome, a binomial `GLM`, and `q_bounds=None` | g-computation | `CapabilityError`. The scale moves with the sample extremes. Declare `q_bounds=`, or pass `GLM(family="gaussian")` |
| `longitudinal_truncation_curve` | g-computation | `CapabilityError`. `g_bounds` does not move the estimate |
| a prediction through a `GLM` column that the followers alias | g-computation | `DataError`. The column has no coefficient, so the prediction assumes that the column has no effect |

A `GLM` drops a design column that is constant, or a combination of other columns, on its fit
rows. G-computation refuses the fit when a row at risk departs from that relation, because no
follower has that history. `test_a_prediction_through_an_aliased_column_is_refused` checks it.

No check finds other positivity failures. `preflight_mechanism_support` checks only that each
treatment level occurs among the rows at risk. Where no unit follows the regimen, the outcome
`GLM` fits extrapolate, and the interval holds only if they are correct there.

A diagnostic mechanism that cannot fit, for example under separation, does not stop a
g-computation fit. The fit warns with `PositivityWarning`, and the diagnostics report `nan`.
On the classifier density-ratio route, a modified policy can leave some recorded doses
unassigned, as one held inside a declared band does. The exact ratio there is zero, so the
policy's step columns separate the stacked observed and policy rows. The default unpenalized `GLM` treatment
learner cannot fit that design. The warning then names the remedy: pass a penalized classifier,
such as scikit-learn's `LogisticRegression`, as `treatment_learner=`
(`tests/unit/test_gcomp_mechanism_warning.py`).

## Validation

| witness | what it checks | test |
| --- | --- | --- |
| W1, W2, W4 | each estimator equals the g-formula on exact binary, survival, competing-risk, three-arm and policy laws | `test_w1_w2_w4_every_estimate_is_the_g_formula` |
| W3 | a point-mass policy gives the regimen's estimate and curve | `test_w3_the_policy_path_on_a_point_mass_is_the_regimen` |
| W7 | the IPW mechanism term and each g-computation chain term move the standard error | `test_w7_each_stacked_term_moves_the_standard_error` |
| W6, bounds | the curve is the weight derivative where `g_bounds` binds, and where the Gaussian clip binds | `test_w6_holds_where_g_bounds_bind`, `test_w6_holds_where_the_gaussian_clip_binds` |
| W5, W6, three arms | the multinomial mechanism term, a known rule and a known policy, off a saturated law | `test_w5_w6_hold_on_multinomial_nodes` |
| scale | the Horvitz-Thompson estimate does not move with `q_bounds=` or with the outcome of a unit that does not follow the regimen | `test_horvitz_thompson_reads_the_outcome_scale` |
| status | a data-adaptive pseudo-outcome learner gives every cell the diagnostic curve | `test_the_status_and_every_cell_curve_agree` |

The registered study `sequential-baselines` adds repeated-sampling evidence. It is Python property
evidence. The [method-evidence page](method-evidence/sequential-baselines.md) reports 27 of 27
primary tests against known truth and 159 of 162 property cells. The three red cells are a declared
negative control on a law where every main-terms `GLM` is wrong. The R comparator parity is
fixture-level, not a registered comparator study. The tests `test_sequential_baselines_ltmle_r.py`
(R `ltmle`, witness W9) and `test_sequential_baselines_stremr.py` (R `stremr`) compare the estimate on
one panel each.
