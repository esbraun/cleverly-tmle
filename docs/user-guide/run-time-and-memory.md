# Run time and memory

A fit trains many models. It splits the rows into *folds*, parts of the data held out in turn so
each model is scored on rows it did not see, and it trains a model for the treatment and one for
the outcome on each fold. By default each of those models is an *ensemble*: several candidate
learners, combined by how well each predicts held-out rows. On a large table, or with many
treatment plans or time points, that takes a while and can need a lot of memory. Work through these
steps before a long run: count what it will fit and what it will cost, fit less, use more cores,
set a memory limit, and save progress on the longest checks so a stopped run can resume.

An [interval check](inference.md#check-the-interval-on-data-like-yours) can cost 2,000
refits, 400 draws in each of five scenarios. It runs one refit at a time by default.
Use `result.check_interval(n_jobs=2)` to run two at once if both fit in memory.
For a quick timing try `n_draws=10`. With so few draws the coverage percentages are imprecise.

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

When Riesz TMLE learns the correction weights directly, the `representer` row counts calls
to the optimizer. Each penalty the fit could try on one training set occupies a slot.
The default search can skip penalties, while [appendix tuning](../technical-reference/riesz-tmle.md#planned-optimizer-calls)
can call the optimizer several times per slot. A call counts even if it stops before convergence.
With a fixed penalty and the default tuning, the count is exact.

Some work trains no learner and so is not a fit. Collaborative TMLE of a risk curve searches
pairs of treatment and censoring models, serially, and the search can dwarf the learner fits:
days per horizon at 100,000 rows and 100 covariates. Its plan adds a table, "Search work outside
the learners", with the pairs, the targeting solves and the model fits the search makes, and
`plan.search_work` holds the same counts ([let the data choose the treatment and censoring
models](survival-fitting.md#let-the-data-choose-the-treatment-and-censoring-models)). It also
prices the search as serial work, described below, and warns before a search that would take more
than an hour.

If the fit would refuse your data or settings before training its first model, `planned_fits`
raises the same error. To cut the count, use fewer outer folds, fewer inner folds, or a smaller
library, as [Two fold layers](methods-learners.md#two-fold-layers) describes.

`rank_exposures` fits one model set per candidate exposure. `rank_exposures_plan`,
called with the same arguments apart from `keep_fits`, counts those fits in the same way, with each
row labelled by its candidate. Memory predictions cover individual candidates and exclude
joint adjustment and accumulated results ([rank candidate exposures](rank-exposures.md)).

`result.diagnostics.planned_refits(...)`, called with the arguments you would pass to `refute()`,
counts the refits a refutation would make ([count the
refits](refutation.md#count-the-refits-before-a-long-test)).
`result.diagnostics.learners(plan_only=True)` counts the refits of the learner checks the same
way, and the default library's fits inside them, which a swap to the library makes many times over
([choosing and checking learners](methods-learners.md#choosing-and-checking-learners)).

## Know what the default learners cost

The default ensemble is the expensive part of most fits, and its 300-tree random forest takes
most of that time. In single-thread timings of each candidate at 10,000 and 30,000 rows, the
forest took 64% to 99% of the ensemble's time, and its time grew faster than the rows did. These
timings, like the ones below, ran on a 4-core cloud machine with every library on one thread.
There, an LTMLE fit over 5 time points at 100,000 rows and 100 covariates had not finished after
5 hours with the default learners. The same fit with CatBoost as every learner took 22 minutes.
Incremental treatment-policy (IPSI) and discrete-time survival fits of the same size behaved
the same way: no result after 5 hours with the default learners, about an hour with CatBoost.

The CPU time in `planned_fits` is an estimate for part of the work, so expect the full run to
take longer. It covers boosting and, when the less common class has enough examples, lasso
classification. It leaves out the random forest, which can take most of the time, and lasso
regression. It also leaves out predictions and learners you supply outside the default library.
Read `plan.unpriced_members` for the reasons and `plan.unpriced_fits` for the count of omitted
default fits.

`plan.default_core_hours` gives the estimate, a low figure at your thread settings and a
high figure on one thread. It returns `None` when no default fit has a price. Above two
threads for boosting or one for lasso, the estimate keeps both CPU and elapsed time per fit
at those counts. Extra threads can use more CPU time, so the estimate can be too low.
They can also leave room for fewer fits at once. With `threads_per_fit=None`, the estimate
uses one thread for lasso. For boosting it uses the OpenMP limit or each parallel job's
share of the available cores, whichever is smaller. See
[the default library](../technical-reference/nuisance-learners.md#the-default-library) for the
calibration limits.

A fit can raise a `CostWarning` when the priced work alone would take over an hour even
with all the cores it can use. A silent fit can still take hours. Time a representative
fit on your machine with the same thread settings before you budget the run.

If you supply a function, the fit skips the extra cost check so it can call your function
in the usual order. This includes treatment rules, densities, weights, model designs and
functions for later visits. You can also miss the warning with a custom learner or splitter,
even inside a pipeline, or another object the check cannot inspect safely. Standard scikit-learn,
CatBoost, LightGBM and XGBoost learners can pass the check. A stored callback, a random
generator or an opaque fitted object can still prevent it. The skip applies to the
whole fit, including a ranking of exposures or a trial with external data.

Call `planned_fits()` yourself if you need the count. It can run your functions, so use
a fresh instance for the fit if their answers depend on earlier calls. Collaborative TMLE
and methods that already plan their own serial work still use that plan to check the cost.
Those plans can also run your functions.

A method can also price serial work of its own, outside any learner fit, such as a search whose
steps each wait on the last. `plan.serial_work` lists it, `plan.serial_core_hours` gives its CPU
range, and the summary shows it as Serial CPU. Work that runs in turn adds to the wall time
undivided; work that a few threads can share divides by its own measured speedup, and
`plan.serial_wall_hours` gives the resulting wall range. A method that prices serial work checks
the cost whichever learners you pass. For most methods `plan.serial_work` is empty.

A collaborative TMLE search states its own fit count. When a `CTMLE` fit's candidate search plans
more than 100,000 top-level treatment-learner fits, the fit raises a `CostWarning` before its
first learner, whatever learners you pass and whether or not any is priced. The default greedy
search crosses that line at about 90 numeric covariates. The message gives the count, as an upper
bound under `patience=`, and names cheaper strategies.
[The search's cost](../technical-reference/collaborative-tmle.md#the-searchs-cost) gives the formula.

A refit of a fitted result, such as a refutation's, does not check again. The continuous-time
survival estimators do not check their learners, because their defaults are hazard and logistic
models rather than the default library. `ContinuousSurvivalTMLE` and `ContinuousLongitudinalTMLE`
price their targeting walks as serial work instead, and warn when the walk and its learners would
pass the hour ([distinct times](#fit-less) below). The cheaper options, in the order the warning gives them:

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
- **Learned treatment rules.** To size the interval, a fit that learns a treatment rule also
  learns it without each pair of folds. With ten folds that is 45 more fits of the outcome model
  beside its usual 10; five folds need 10 more. `LearnedRule(fold_covariance=False)` skips them, but
  the interval is then too short when the treatment effect is small, and the result reads
  `experimental` ([learned treatment rules](learned-rules.md#what-the-interval-allows-for)).
- **Plans learned over time.** With ten folds, `LearnedRegimen()` adds 45 fits. At two
  decisions that adds 360 outcome regressions to the usual 80, plus up to 180 treatment
  and dropout models. At three decisions it adds 765 to 170, plus up to 270 models.
  `n_jobs` shares the pairs across workers. [Skipping those fits](longitudinal-plans.md#declare-a-dynamic-rule)
  saves time and can make the interval too short.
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
  `estimator.planned_fits(frame, **columns)` takes the arguments of `fit` and prices the walk
  before any learner: `print(plan.summary())` shows it as Serial CPU, and `plan.walk_frame()`
  lists its cells by regime and node. `fit(frame, **columns, resolution=1.0)` maps the times to a
  grid of width 1, so the cost grows linearly again. The fit then targets the risk on that grid,
  an approximation of the continuous-time risk, and its label says so
  ([coarsened times](../technical-reference/continuous-time-longitudinal.md#coarsened-times)).
  For a treatment at baseline, each pass of `ContinuousSurvivalTMLE` visits every
  person at each grid time for each cause. At fixed cause count this grows linearly
  with people on a fixed grid and quadratically if the grid grows in proportion.
  The number of passes can vary. At 100,000
  people with 100 covariates each pass of its walk took 35 to 46 minutes on one core, and more
  `n_jobs` do not shorten it. Its warning names the binned-time route,
  `TimeToEvent(grid=...)`, which targets the risk on that grid
  ([run time](../technical-reference/continuous-time-survival.md#run-time)).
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
numerical libraries underneath it. LightGBM runs its own thread pool, which it cannot reach: it uses
all physical cores unless you set LightGBM's `n_jobs` yourself. With a number set, the estimates are the same, to the last digit, at
any `n_jobs`, unless one of your learners sets its own thread count. With `None`, the thread count
follows the machine, which can move the last digits;
the result's provenance records the setting.

For binary treatment, set CatBoost's training and prediction limits separately.
In CatBoost 1.2.10, `CatBoostClassifier(thread_count=1)` limits training, while
`predict_proba` defaults to `thread_count=-1` and can use all cores. The fold calls
`predict_proba` with just the data. Pass this adapter as your treatment learner to
set both limits while keeping `threads_per_fit=1` for the numerical libraries.
It needs CatBoost installed when you fit. Each fold gets a fresh model.
`CatBoostRegressor.predict` has the same default, so an outcome regressor needs a similar adapter.

```python
from sklearn.base import BaseEstimator, ClassifierMixin


class BinaryCatBoost(ClassifierMixin, BaseEstimator):
    def __init__(self, training_threads=1, prediction_threads=1, random_state=0):
        self.training_threads = training_threads
        self.prediction_threads = prediction_threads
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        from catboost import CatBoostClassifier

        self.model_ = CatBoostClassifier(
            thread_count=self.training_threads,
            random_seed=self.random_state,
            allow_writing_files=False,
            verbose=False,
        )
        self.model_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        if self.prediction_threads is None:
            return self.model_.predict_proba(X)
        return self.model_.predict_proba(X, thread_count=self.prediction_threads)


treatment_learner = BinaryCatBoost(training_threads=1, prediction_threads=1)
```

To set the numerical library limit for a whole session or around individual fits:

```python
from cleverly.learners import set_thread_limit, thread_limit

set_thread_limit(2)  # every fit from now on: two threads each
with thread_limit(4):  # four threads for the fits inside this block
    pass
set_thread_limit(None)  # back to each library's own count
```

The environment variable `CLEVERLY_THREAD_LIMIT` sets the same default when `cleverly` is
imported, and child processes inherit it.

If your learner uses PyTorch, import `torch` before the first fit. If it imports torch inside
`fit`, that first block can run without the limit. After the import, wrap the remaining torch
work in `with thread_limit():` to apply the current limit immediately. The next limited block
picks up torch even inside a fit. For other numerical libraries loaded late, call
`cleverly.learners.refresh_thread_pools()`. New native pools join after all open blocks close.

OpenMP keeps a count on each calling thread. A worker gets its previous count back when it
finishes. Some libraries share one count across threads, so the latest active request wins.
Use separate processes if concurrent fits need different counts.

PyTorch sets a default that new threads read on first use. A thread outside the fit can pick
up a temporary count before the library restores that default. Intel's math library (MKL)
can follow OpenMP until PyTorch sets its count explicitly. Restoring the number can leave
that setting explicit. Restart the process if restoration fails.

For reproducible results, keep the data, seed, thread count, machine and library builds fixed.
Changing a count can change rounding or the predictions of a learner that uses the count.
Check your learners on your data.

Each job holds its own copy of the rows it trains on, which with the default folds is most of the
data, plus whatever the learner needs while it fits. So memory grows with `n_jobs`: four jobs hold
four training copies and four learners at once. By default the jobs run as separate Python
processes, which also receive a shared copy of the data the jobs read. Each process also loads
Python and `cleverly` before its first job, a fixed cost of roughly 200 MB per worker.

A learner that starts its own threads, such as CatBoost (`thread_count`), LightGBM or XGBoost
(`n_jobs`), gains little from `n_jobs`. In a 2026 measurement on 4 cores with 100,000 rows, 100
covariates and CatBoost at 500 iterations, four CatBoost training threads with `n_jobs=1` took 191 s and
held 0.6 GB above the data; one CatBoost training thread with `n_jobs=4` took 184 s and held 3.0 GB.
Give such a learner the cores through its own training and prediction settings and leave `n_jobs` at 1.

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

Seven kinds of fit check their memory before they train anything: a single treatment fitted with
`TMLE` (the default method), the Riesz-representer TMLE (`RieszTMLEMethod`) on a single
treatment or over time, treatments over time (`LTMLE`, `SDR`, `IPSI`, the drift-corrected
survival fit `SurvivalDRTMLE`, the collaborative survival fit `SurvivalCTMLE`, the sequential
baselines and the parametric g-formula, the blip
projection `BlipProjection` and the structural nested mean model `StructuralNestedMean`), fits with exact
event times, a straight-line or other simple model of the effect over a continuous dose
(`MSMProjection` with `doses=`), the smoothed dose-response curve (`DoseResponseCurve`), and a
trial combined with external data (`AdaptiveTMLEMethod`).
They estimate what the whole fit needs and stop with an error when that is more than the memory the
machine has free. Pass `max_memory_bytes=` to `estimate` to set
the limit yourself, higher or lower; where the system does not report free memory, as on macOS,
only a limit you set is checked. Some systems report less free memory than they could release, so
a fit can be refused that would have run; a limit you set overrides the reading. The limit changes
how a fit runs, never the number it returns.

For a single-treatment effect curve, check the number of projection terms in
`planned_fits`. Adding interactions can turn a few columns into hundreds of coefficients.
The [memory estimate](../technical-reference/point-treatment-tmle.md#memory) includes the
arrays for those coefficients and their uncertainty. It also allows for a simultaneous
band when the fit could report one. Repeated fits keep each draw's results but build
one band at a time.

For a log ratio with known treatment probabilities, each active fit sets aside extra
space to calculate intervals. This includes each bootstrap fit running at the same time.

With replicate weights, the fit skips the automatic band.
It still keeps the matrices that show which sampling units determine each coefficient.
More replicate columns can also increase the memory needed during the fit.

Each baseline stratum adds arrays as long as the full data during targeting.
When you fit a working model with `msm=`, reducing `n_jobs` can save memory by running
fewer refits at once. The fit also keeps a record of every bootstrap draw, including
coefficient names and values. Reducing `n_bootstrap` shrinks that part of the forecast.
If you resample whole clusters, the fit also keeps one list of row numbers per cluster
for all draws.

When clusters differ in size, a bootstrap sample can have more rows than your data.
The check uses the cluster sizes to set a row count for each worker. The chance that
any sample in the fit exceeds that count is at most one in a million.

A single-treatment fit refuses the keyword where it runs no check: collaborative TMLE, DR-TMLE,
adaptive IPTW, the EP learner, a treatment of several columns, a
continuous treatment whose policy is tuned on the data or fitted by your own function, a
continuous treatment with declared atoms on the binned density, a learned rule (`learned_rule=`)
and a two-phase or case-control sample. Those fits build arrays the check does not count, such as
the tuners' fits or the atom model. The
[settings reference](settings.md#seeds-run-labels-and-parallel-jobs-runtime) lists the fits that
read it.

| fit | what the limit controls | read more |
| --- | --- | --- |
| a single treatment, `TMLE` | the check before the first model, which counts the copies of the covariates each fold fit trains on (one per fit running at once), a whole missingness or intermediate design, the kept predictions, the coefficients of an effect curve or a working model, the simultaneous band, the bootstrap and jackknife refits, and the worker processes `n_jobs=` starts beyond those already running; on a continuous dose, under a policy or for a model of the effect over the dose, it also counts the binned density's table, or the classifier's stacked copies of the data, for each fold fit running at once; `planned_fits` shows the figure | [memory](../technical-reference/point-treatment-tmle.md#memory) |
| the Riesz-representer TMLE, `RieszTMLEMethod` | the single-treatment or over-time check, which on the default learned representer (`DirectRiesz`) adds its fit: one training fold at a time, its matrices grow with the square of the dictionary's columns and with the treatment's levels; the check sizes the dictionary first, so a dictionary over 4,096 columns is refused for its size, never for memory. With `tuning="appendix"` the fit can also keep the dictionary's values for every row, which it does only within a quarter of the limit, at most 2 GiB. When a stage's matrix is singular the fit solves a small linear program, which the check reserves up to 8 MiB for; a larger one is checked against the limit when it runs, during the fit | [memory](../technical-reference/riesz-tmle.md#memory) |
| treatments over time | the check before the first model, including a fixed allowance for parallel folds where the memory formula specifies one | [over time](longitudinal.md); [memory](../technical-reference/longitudinal-tmle.md#memory) |
| sequential g-computation, sequential IPW and the parametric g-formula | the check before the first model, from the units, nodes, history columns, regimens, causes, horizons, draws, bootstrap refits and worker processes; in sequential g-computation and IPW with few covariates the simultaneous band often sets the peak, and `simultaneous=False` removes it | [memory](../technical-reference/sequential-baselines.md#memory) |
| a structural nested mean model, set with `StructuralNestedMean(max_memory_bytes=...)` | the check before the first model, from the units, nodes, history columns, blip coefficients, folds, repeats, regimens and fold workers; the simultaneous band often sets the peak, and `simultaneous=False` removes it | [memory](../technical-reference/structural-dynamic-effects.md#memory) |
| a blip projection, set with `BlipProjection(max_memory_bytes=...)` | the check before the first model, from the units, declared nodes, history columns, levels, slots and features of each node, folds, workers and the simultaneous band | [memory](../technical-reference/blip-projections.md#memory) |
| a trial combined with external data | the check before the first model, from the number of candidate terms the working models choose from, and a second check once they are chosen; with `n_jobs=`, the choice of working models runs in only as many worker processes as fit within the limit, down to none; a refusal names a smaller set of terms and its memory | [trial with external data](trial-with-external-data.md); [memory](../technical-reference/adaptive-tmle.md#memory-and-run-time) |
| exact event times | the check, and how much of the data it keeps in memory between passes | [exact event times](survival-exact-times.md#exact-event-times-without-a-grid); [memory](../technical-reference/continuous-time-survival.md#memory) |
| treatments over time with exact event times, set with `ContinuousLongitudinalTMLE(max_memory_bytes=...)` | the check, and how many blocks of rows it keeps between passes | [memory](../technical-reference/continuous-time-longitudinal.md#cost-and-memory) |
| a simple model of the effect over a continuous dose, `MSMProjection(MSM.linear(doses=...))` | the single-treatment check, which adds the arrays the fit holds at every dose where it evaluates the model; the fit grows with the number of rows and with `nodes_per_piece` and `density_bins` | [marginal structural models](estimands.md#marginal-structural-models); [memory](../technical-reference/msm-projections.md#the-algorithm-as-implemented) |
| the smoothed dose-response curve, `DoseResponseCurve` | the check after the folds are drawn and before the first model, which counts the binned density's table for each fold fit running at once and, after it, the node predictions with the fitted density; fewer `density_bins` can lower both counts but change the density model. Fewer pairs or fewer `nodes_per_piece` can help only the later pass | [dose-response curves](../technical-reference/dose-response.md) |
| a targeting curve, which checks how well a score sorts people by their effect | how many of its random draws it holds in memory at once, set by its own `max_memory_bytes=` keyword | [targeting curves](../technical-reference/conditional-effects.md#targeting-curves) |

Each check counts the arrays the fit itself holds. A learner's own working memory, the default
learner library's included, is not counted, so a fit that passes can still run out of memory. On a
continuous dose the default learner library's inner folds copy the density's table, or the
classifier's stacked data, once more, which the check does not count. The binned density also keeps a check of its own, which reads the
free memory and not `max_memory_bytes=`. With `PooledHazardLogistic` as the treatment learner the
density builds no table, and both checks count its smaller fit when it is passed bare; behind a
training share or a screen the longitudinal check counts the table, which over-counts the fit, and
a refusal says so. A targeting curve's refit of the effect runs under the curve's own limit, not
the single-treatment check.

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
