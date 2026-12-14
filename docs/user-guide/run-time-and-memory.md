# Run time and memory

A fit trains many models. It splits the rows into *folds*, parts of the data held out in turn so
each model is scored on rows it did not see, and it trains a model for the treatment and one for
the outcome on each fold. By default each of those models is an *ensemble*: several candidate
learners, combined by how well each predicts held-out rows. On a large table, or with many
treatment plans or time points, that takes a while and can need a lot of memory. Work through these
steps before a long run: count what it will fit and what it will cost, fit less, use more cores,
set a memory limit, and save progress on the longest checks so a stopped run can resume.

## Count the model fits before a long run

Call `planned_fits` with the same arguments you would pass to `estimate`. It reads your data,
folds, and learners and counts the models the fit would train, without training any of them.

```python
plan = effect.planned_fits(random_state=3)
print(plan.total_fits, plan.total_candidate_fits)
```

```text
20 360
```

With the default learners, a binary-treatment ATE fits two models, one for the treatment and one
for the outcome, on each of the 10 outer folds: 20 fits. Each of those fits is an ensemble of three
candidates, and the ensemble trains every candidate once per inner fold and once more on all the
rows it was given, so 3 × (5 + 1) = 18 candidate fits per model. That makes 360 candidate fits, of
which 120 are random forests. `print(plan.summary())` lists the fits by model and by candidate.
Lasso runs its own 5-fold search for a penalty inside each of its fits, and the summary shows those
folds beside the count rather than adding them to it.

`study.planned_fits(ATE(), random_state=3)` gives the same count straight from the study. Pass
`random_state` when you can. The count then uses the exact folds the fit will use. Without it the
count describes one random draw of the folds, and a count that depends on the folds can differ
from the draw the fit makes.

Some methods stop when a rule is met, so the count is the most they can fit. `plan.exact` is then
`False`, `plan.min_fits` gives the fewest fits, and the printed plan says "at most". On the same
data, `effect.planned_fits("drtmle", random_state=3)` counts at most 3170 fits and at least 230,
because its alternating updates can stop before their limit of 50 rounds. Adaptive IPTW updates,
bootstrap replicates, and folds where a regression target turns out constant give upper bounds for
the same kind of reason. The `why` column of `plan.to_frame()` names the reason for each row.

Some work trains no learner and so is not a fit. Collaborative TMLE of a risk curve searches
pairs of treatment and censoring models, serially, and the search can dwarf the learner fits:
days per horizon at 100,000 rows and 100 covariates. Its plan adds a table, "Search work outside
the learners", with the pairs, the targeting solves and the model fits the search makes, and
`plan.search_work` holds the same counts ([let the data choose the treatment and censoring
models](survival-fitting.md#let-the-data-choose-the-treatment-and-censoring-models)).

If the fit would refuse your data or settings before training its first model, `planned_fits`
raises the same error. To cut the count, use fewer outer folds, fewer inner folds, or a smaller
library, as [Two fold layers](methods-learners.md#two-fold-layers) describes.

`rank_exposures` fits one model set per candidate exposure. `rank_exposures_plan`,
called with the same arguments apart from `keep_fits`, counts those fits in the same way, with each
row labelled by its candidate ([rank candidate exposures](rank-exposures.md)).
`result.diagnostics.planned_refits(...)`, called with the arguments you would pass to `refute()`,
counts the refits a refutation would make ([count the
refits](refutation.md#count-the-refits-before-a-long-test)).
`result.diagnostics.learners(plan_only=True)` counts the refits of the learner checks the same
way ([choosing and checking learners](methods-learners.md#choosing-and-checking-learners)).

## Know what the default learners cost

The default ensemble is the expensive part of most fits, and its 300-tree random forest takes
most of that time. In single-thread timings of each candidate at 10,000 and 30,000 rows, the
forest took 64% to 99% of the ensemble's time, and its time grew faster than the rows did. These
timings, like the ones below, ran on a 4-core cloud machine with every library on one thread.
There, an LTMLE fit over 5 time points at 100,000 rows and 100 covariates had not finished after
5 hours with the default learners. The same fit with CatBoost as every learner took 22 minutes.
Incremental treatment-policy (IPSI) and discrete-time survival fits of the same size behaved
the same way: no result after 5 hours with the default learners, about an hour with CatBoost.

`planned_fits` prices the default library's own candidate fits. `plan.default_core_hours` holds
an estimate of their CPU time in single-thread hours, with a low and a high end, and
`print(plan.summary())` prints it. `plan.priced_fits` and `plan.unpriced_fits` count the candidate
fits the estimate covers and leaves out, and `plan.member_hours` splits it by candidate: the
point, low and high CPU hours and the wall time of each (`plan.member_core_hours` keeps only the
points).

Each candidate fit is priced from its training rows, its covariates by kind (binary; coded, with
at most 32 distinct values; mid, with at most 255; or dense, with more), the prevalence of a
binary target, whether treatment screening may drop covariates first, and the threads it runs on.
A column with more than 1,024 values is counted as dense as soon as its first 1,024 values hold
more than 255 distinct ones. When a fit falls outside what the candidates were timed on (fewer
than 500 rows, very wide designs, or more threads than were measured), or when only the number
of covariates is known, the summary and the warning say so. `plan.extrapolated`,
`plan.beyond_threads` and `plan.shape_unknown` record the same cases. On k busy cores the wall
time is at best that CPU time divided by k, and at worst the CPU time itself. The warning states
the wall time over the whole range: from the low end with every usable core busy to the high end
on one thread.

Some fits are not priced at all, and the summary and the warning name each candidate and the
reason. A fit on more than 90,000 training rows is beyond the timed rows, so no candidate prices
it. A candidate whose cost model did not pass its calibration check is not priced anywhere. A
lasso fit with too few rows, or too few events of the rarer class, per covariate is outside the
range its cost model covers, and the summary gives the most its solver can take when that bound
is known. `plan.unpriced_members` lists these cases. When the gradient-boosting candidate is not
priced, no total is stated, since it takes most of the default library's time:
`plan.total_suppressed` is then true and `plan.default_core_hours` covers the other candidates
only.

The estimate comes from a cost model fitted to timed fits of each candidate, so it is a guide for
planning, not a measurement. Its range allows for that model's error. It also allows, as an
assumption, for a machine different from the one the candidates were timed on. A learner you
pass yourself is not priced, unless it is a `SuperLearner` left on the default library.

Before it trains its first model, a fit that uses the default library makes the same estimate.
It raises a `CostWarning` when the estimate's point would take more than an hour even with every
core the fit's settings let each learner use busy. With `threads_per_fit=None` that counts the
forest and the lasso on one thread each, as they run, and gradient boosting on its OpenMP
threads (`OMP_NUM_THREADS` caps them). The warning states the cost and names cheaper options. It changes no number and is
not stored on the result, and
`warnings.filterwarnings("ignore", category=cleverly.CostWarning)` silences it.

A method can also price serial work of its own, outside any learner fit, such as a search whose
steps each wait on the last. `plan.serial_work` lists it, `plan.serial_core_hours` gives its CPU
range, and the summary shows it as Serial CPU. Since it runs on one core, it adds to the wall time
undivided, and a method that prices it checks the cost whichever learners you pass. For most
methods `plan.serial_work` is empty.

A refit of a fitted result, such as a refutation's, does not check again. The continuous-time
survival estimators do not check at all, because their defaults are hazard and logistic models
rather than the default library. The cheaper options, in the order the warning gives them:

- **More cores.** With `threads_per_fit=None` the forest and the lasso train on one thread, so a
  default fit leaves most cores idle. `threads_per_fit=` and `n_jobs=`
  ([use more cores](#use-more-cores)) give the same numbers faster.
- **An ensemble without the forest.** Pass a `SuperLearner` whose library leaves out the random
  forest ([methods and learners](methods-learners.md)).
- **One boosted learner.** CatBoost, LightGBM, or scikit-learn's
  `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`.

Fewer folds also cost less, but they change the analysis, so that is a choice about the analysis
rather than a way to make the same fit faster.

## Fit less

The count multiplies the number of folds, the number of models per fold and the candidates in each
ensemble, so each of these is a lever:

- **Folds.** `n_folds=` sets the outer folds, and an ensemble's own inner folds come on top of
  them. [Two fold layers](methods-learners.md#two-fold-layers) says how to reduce either.
- **Learners.** The default ensemble trains several candidates, including random forests, on
  each fold. A smaller library, or one learner, cuts the count most;
  [methods and learners](methods-learners.md) shows how to pass your own.
- **Refutation on a sample.** `refute(result, sample_limit=20_000)` runs a refutation on a random
  20,000 of the fit's units. It answers a narrower question, as
  [refute a sample of a large fit](refutation.md#refute-a-sample-of-a-large-fit) explains.
- **The joint network.** `LTMLE(joint_learner=TDTransformer(...))` trains one network per fold
  in place of every per-time-point regression
  ([one network for every time point](methods-learners.md#one-network-for-every-time-point)).
  At the defaults, 2,000 people over 5 time points with two folds took about 45 seconds on one
  CPU thread, with early stopping after about 50 of the 300 allowed epochs. `max_epochs=` and
  `patience=` bound the training. The default network holds about 18,000 parameters, and
  `keep_optimizer_state=True` keeps about twice that again for the default optimizer.
  `predict_batch_size=` caps how many people one prediction pass holds in memory.
- **Distinct times, for treatments over time with exact event times.** A
  `ContinuousLongitudinalTMLE` fit works through each person's record at every distinct event,
  censoring and visit time, so its run time grows with the number of people times the number
  of distinct times. Times recorded to the day keep that number bounded by the follow-up in
  days; times recorded to the second make it grow with the data, and the run time with its
  square ([cost and memory](../technical-reference/continuous-time-longitudinal.md#cost-and-memory)).
- **Kept fits.** `rank_exposures` keeps one shared copy of the covariates and a fixed set of
  per-row numbers for each candidate, and rebuilds a candidate's fit when you read
  it. It keeps no fitted model, so a learner that stores its training data adds nothing per
  candidate. A `diagnostics` or `sensitivity` call rebuilds each candidate twice, and the same
  call again is answered from the result's cache. Each candidate keeps its answers: after
  `assess()`, about five columns of per-row numbers per candidate. `keep_fits=False` keeps only the estimates
  and the summary, so memory grows by one column of per-row numbers for each row of the table,
  which the p-value adjustment reads
  ([large runs](rank-exposures.md#large-runs)).

## Use more cores

Two settings share out the cores, and both are yours. `n_jobs=` sets how many model fits run at
the same time, such as folds fitted side by side; with `n_jobs=1`, the default, the fit runs one
at a time. `threads_per_fit=` sets how many threads each model fit may use inside the numerical
libraries it calls (BLAS, OpenMP, torch), as gradient-boosted models and linear models do. Pass
both to `estimate`; the [settings reference](settings.md) lists the fits that read them.

Often the fastest choice is one fit at a time on every core: leave `n_jobs` at 1 and
`threads_per_fit` at its default, `None`, which leaves each library its own thread count, usually
all the cores. To run several fits at once, give each a share, for example `n_jobs=4,
threads_per_fit=1` on 4 cores. With `threads_per_fit=None` and several jobs, each job gets the
cores divided by `n_jobs`; asking for more threads in total than there are cores makes every fit
wait on the others and can be many times slower.

```python
result = effect.estimate(n_jobs=4, threads_per_fit=1)
```

The default learner library also gives its random forests and its cross-validated lasso
`threads_per_fit` threads when you set a number. A learner you configure yourself keeps its own
thread setting (a forest's `n_jobs`, CatBoost's `thread_count`); `threads_per_fit` limits only the
libraries underneath it. CatBoost and LightGBM run their own thread pools, which it cannot reach:
they use all cores (LightGBM all physical cores) unless you set CatBoost's `thread_count` or
LightGBM's `n_jobs` yourself. With a number set, the estimates are the same, to the last digit, at
any `n_jobs`, unless one of your learners sets its own thread count. With `None`, the thread count
follows the machine, which can move the last digits;
the result's provenance records the setting.

To set the count for a whole session, or around fits you call yourself:

```python
from cleverly.learners import set_thread_limit, thread_limit

set_thread_limit(2)  # every fit from now on: two threads each
with thread_limit(4):  # four threads for the fits inside this block
    pass
set_thread_limit(None)  # back to each library's own count
```

The environment variable `CLEVERLY_THREAD_LIMIT` sets the same default when `cleverly` is
imported, and child processes inherit it.

Each job holds its own copy of the rows it trains on, which with the default folds is most of the
data, plus whatever the learner needs while it fits. So memory grows with `n_jobs`: four jobs hold
four training copies and four learners at once. By default the jobs run as separate Python
processes, which also receive a shared copy of the data the jobs read.

A learner that starts its own threads, such as CatBoost (`thread_count`), LightGBM or XGBoost
(`n_jobs`), gains little from `n_jobs`. In a 2026 measurement on 4 cores with 100,000 rows, 100
covariates and CatBoost at 500 iterations, four CatBoost threads with `n_jobs=1` took 191 s and
held 0.6 GB above the data; one CatBoost thread with `n_jobs=4` took 184 s and held 3.0 GB.
Give such a learner the cores through its own thread setting and leave `n_jobs` at 1.

When you do want several jobs and your learners run their heavy work outside Python's global
lock, as these gradient-boosting libraries do, you can run the jobs as threads of your own
process. Each still holds its training copy, but no process or covariate copy is added, and the
estimates are the same:

```python
import joblib
from sklearn.linear_model import LogisticRegression

with joblib.parallel_config(backend="threading"):
    result = effect.estimate(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_jobs=4,
    )
```

Learners written in Python hold that lock, so on threads they run one at a time. The default
learner library is one of them: with 4 jobs on 4 cores, 5,000 rows and 20 covariates, it took
about three times as long on threads as in processes. Keep the default processes for it.

## Set a memory limit

Three kinds of fit check their memory before they train anything: treatments over time (`LTMLE`,
`SDR`, `IPSI`, the drift-corrected survival fit `SurvivalDRTMLE`, and the collaborative survival
fit `SurvivalCTMLE`), fits with exact event
times, and a straight-line or other simple model of the effect over a continuous dose
(`MSMProjection` with `doses=`). They estimate what the whole fit needs and stop
with an error when that is more than the memory the machine has free. Pass `max_memory_bytes=` to
`estimate` to set the limit yourself, higher or lower; where the system does not report free
memory, as on macOS, only a limit you set is checked. Every other fit refuses the keyword, as the
[settings reference](settings.md#seeds-run-labels-and-parallel-jobs-runtime) shows. The limit changes how a fit runs, never the number it
returns.

| fit | what the limit controls | read more |
| --- | --- | --- |
| treatments over time | the check before the first model | [over time](longitudinal.md); [memory](../technical-reference/longitudinal-tmle.md#memory) |
| exact event times | the check, and how much of the data it keeps in memory between passes | [exact event times](survival-exact-times.md#exact-event-times-without-a-grid); [memory](../technical-reference/continuous-time-survival.md#memory) |
| treatments over time with exact event times, set with `ContinuousLongitudinalTMLE(max_memory_bytes=...)` | the check, and how many blocks of rows it keeps between passes | [memory](../technical-reference/continuous-time-longitudinal.md#cost-and-memory) |
| a simple model of the effect over a continuous dose, `MSMProjection(MSM.linear(doses=...))` | the check, which counts the arrays the fit holds at every dose where it evaluates the model; the fit grows with the number of rows and with `nodes_per_piece` and `density_bins` | [marginal structural models](estimands.md#marginal-structural-models); [memory](../technical-reference/msm-projections.md#the-algorithm-as-implemented) |
| a targeting curve, which checks how well a score sorts people by their effect | how many of its random draws it holds in memory at once, set by its own `max_memory_bytes=` keyword | [targeting curves](../technical-reference/conditional-effects.md#targeting-curves) |

Each check counts the arrays the fit itself holds. A learner's own working memory is not counted,
so a fit that passes can still run out of memory.

A fit with `keep_learners=True` holds every fold's fitted model, so its result grows with the
number of draws, folds and models. DR-TMLE and adaptive IPTW keep their reduced regressions
from every round of their alternation, so the number of rounds multiplies those models. A fit
over time keeps up to one model per time point for each treatment and follow-up model, and one per time
point, regimen, horizon and competing event for the regressions that work backward through the
times, so its count grows with the number of time points. A Super Learner holds its whole
library and its out-of-fold predictions. No memory check counts them, and
`result.fitted_learners.pickled_size()` gives their size in bytes, before the compression
`result.save()` applies.

A point-treatment fit with `repeats=` above 1 keeps every split's estimates with one value per row
each, so that `covariance()`, `contrast()` and `ratio()` can combine the splits. That is the
number of splits times the number of estimates times the number of rows, in floats: 5 splits, 5
estimates and 100,000 rows take 20 MB, in memory and in the saved file. The number of features
does not enter.

A result also keeps the answers of its checks, so a second call returns at once. Set
`result.assessment_cache.max_bytes` to cap that memory, as
[limit the memory of saved answers](results-assessment.md#limit-the-memory-of-saved-answers)
explains.

## Resume a stopped run

Two kinds of run repeat a full fit many times and can save each one as it finishes:

- A refutation with many draws, such as a test that simulates 400 new outcomes and refits each.
  Pass `checkpoint=RefutationCheckpoint("refute-draws")`, from `cleverly.validation`, and run the
  same call again after a stop: it loads the saved draws and refits only the rest
  ([save the draws as they finish](refutation.md#save-the-draws-as-they-finish)).
- A simulation study of your own (`CoverageStudy`), which takes a checkpoint object
  (`ReplicationCheckpoint`) as `checkpoint=` and runs draws in parallel with `n_jobs=`
  ([run a coverage study of your own setup](inference.md#run-a-coverage-study-of-your-own-setup)).

A refutation run over a ranking of candidate exposures saves each candidate's draws in its own
subfolder of the checkpoint folder.

The learner checks of `result.diagnostics.learners()` take no checkpoint. The subsample
ladder (a tuple `subset_fraction`: 120 refits per rung, so 240 from 800 units) cannot resume yet: it has no
checkpoint until roadmap item X130 (A2).
