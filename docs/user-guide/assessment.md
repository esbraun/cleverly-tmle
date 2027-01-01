# Diagnostics

An effect estimate rests on two models, and a fitted result stores what it takes to check them. The
outcome model predicts the outcome from the treatment and the covariates, and the treatment model
predicts each row's chance of the treatment it got. TMLE, the default method, starts from the
outcome model and adds a correction step that uses the treatment model to remove most of the bias
the outcome model leaves, when the treatment model is close to right. That step weights each row by
one over its predicted chance of its own treatment, so a row with a near-zero chance gets an extreme
weight.

To [check the interval on data like yours](inference.md#check-the-interval-on-data-like-yours),
run `result.check_interval()` separately from `result.assess()`.

For a risk ratio, count people without the outcome in each treatment group too.
If very few remain, [widening the interval](inference.md) can help but cannot
guarantee reliable limits. Use `assess()` to check your choice of models.

Diagnostics ask whether the two models predict well, whether the weights are extreme, and whether
the correction step finished its job. You [choose and validate the models](methods-learners.md#choosing-and-checking-learners).
`assess()` combines the diagnostics, refutation tests and sensitivity analyses in one report.
[Refutation](refutation.md) explains the refutation rows and [sensitivity
analysis](sensitivity.md) the rows about a missing confounder, a variable that affects both the
treatment and the outcome but is not in the data.

A clean report says that these checks found no problem with how the estimate was computed. It does
not show that the effect is causal. That needs every confounder to be among the covariates you
adjusted for, and no check can see a variable the data do not hold.

If DR-TMLE reports that it used ordinary TMLE for the treatment groups, read the
equations check. The separate DR-TMLE corrections check does not apply because the
fit used no extra correction. With estimated probabilities, a warning about flexible
models means the interval may be too short even if the equations check passes.

For a DR-TMLE projection with known treatment probabilities, the correction table reports
how far each probability was from the nearest training value in each arm. A large distance
can indicate a site with few observations in one arm. The arm averages need not be zero.
Their difference should match the correction recorded for each term.

## Budget for the model checks

On a single-time treatment fit (`TMLEResult`), check the simulation cost before calling
`assess()` on a large sample. Even with `include_refits=False`, the default, the weight check can
simulate treatment assignments from the fitted probabilities thousands of times. Keep it on
when you can. It can catch errors among people with low predicted chances that a check across
the whole sample misses.

```python
work = result.assessment_work()
print(work["per_assessment_upper_bound"], work["unit"])
print(work["members"], work["draws_per_member"], work["reuse"])
```

Use the first line to budget for one default assessment. The second shows the grouped row
count for each probability the weight check examines, the redraw count and the
[prospect of reuse](results-assessment.md#limit-the-memory-of-saved-answers).
The preview itself summarizes predictions and groups rows, without
fitting models, drawing random numbers or changing the cache.

Suppose you have 100,000 independent rows and 100 adjustment columns. If the check uses all
rows for each of two treatment options and makes 2,000 redraws per option, one run
(`per_reading`) takes 400 million yes-or-no draws. Each draw asks whether one person got one
option. Once you have the predictions, neither the column count nor the number of training
splits multiplies that total.

The [work cap](../technical-reference/validation-methods.md#inverse-weight-calibration) limits
one such run to two billion draws. With unlimited cache space, validation and diagnostics
share the result, so budget for at most 400 million in this example. If you set a byte limit
on `result.assessment_cache.max_bytes`, the cache can drop the answer between checks.
Budget for up to two runs, or 800 million draws here, even if the preview finds a saved answer.

Repeating `assess()` normally reuses the model report or both the validation and diagnostics
reports without new draws. Either of those two reports alone may leave work for the other
check. For a case-control bootstrap the unit counts whole resamples. Zero draws can still
mean extra model fits in a two-phase sample (`may_fit_augmentation`).

If the work exceeds your budget, use `result.assess(include_redraws=False)` for a partial report.
This skips the **whole model report**, even if cached or free of simulation. The partial report
leaves out measures of prediction accuracy, checks across training splits, calibration slopes
(whether predictions are too extreme) and the weight check. The slopes and weights share a
threshold that depends on which tests run.

An available model check now reads `deferred`, and validation cannot pass with that required
check missing. Other findings still count. Run `result.assess()` later to get the full default
checks. You can still request `include_retargets=True` on a partial report, but
`include_refits=True` needs redraws enabled because the extra model checks can request calibration.

In the 100,000-row example, the first default assessment took 3.68 seconds, including
3.22 seconds for redraws. Fitting took 1.47 seconds. Repeating the full assessment on
the same result took about 3 milliseconds.

:::{dropdown} What took time and what the partial report missed

These [measurements](https://github.com/esbraun/cleverly-beta-plans/blob/2ceef89aba478716e57539cdfba729a88f59d1c8/rows/X190/results.md)
come from one machine using one compute thread and no cache limit. Each call sequence started in a
fresh process. The first column of times gives the first run, and the second gives the
median of three more runs, each with a fresh fit on the same data.

| Work on 100,000 rows | First run (seconds) | Later median (seconds) |
| --- | ---: | ---: |
| Fit for the default assessment | 1.47 | 1.32 |
| First default assessment | 3.68 | 3.63 |
| Time in redraws | 3.22 | 3.20 |
| Time left after subtracting redraws | 0.46 | 0.44 |
| Repeat on the same fit | 0.0027 | 0.0029 |
| First assessment with explicit `include_refits=False` | 3.67 | 3.66 |
| Preview alone | 0.149 | 0.141 |
| Partial assessment | 0.211 | 0.196 |
| Full assessment after a partial one | 3.49 | 3.44 |

The first default assessment took 2.20 seconds longer than fitting (2.50 times as long).
For the later runs, the median difference was 2.31 seconds and the median ratio was 2.75.
Each comparison pairs an assessment with its own fit, so the medians need not add up.
Skipping the model report saved more than the redraw time because it also skipped the
other model checks.

Fitting trained the outcome and treatment models twice each on 50,000 rows per training
split. Assessment trained neither model. During the first default assessment, memory use
started at 454 MiB and peaked at 534 MiB in the samples. The later medians were 645 and
725 MiB. We sampled the process and its children at the start, end and every 20 milliseconds,
so brief peaks can go unseen.

In a separate test on 10,000 rows, the model predicted a 20% chance of treatment for
everyone when the true chance was 50%. The partial report marked the model check
`deferred`. The next full call flagged both treatment options (`inverse_weight_finding`),
and the cached report kept the warning.
:::

## Run every check at once

Call `assess()` on your fitted result:

```python
battery = result.assess()
print(battery.summary())
```

The [quickstart](../getting-started/quickstart.md) fit of a care-navigation offer prints this
report:

```text
                            Assessment of the fit
==============================================================================
Result:      nothing needs attention    Need attention:                      0
Checks run:  8                          Not run:                             9
==============================================================================
Results
analysis                       finding
------------------------------------------------------------------------------
overlap                        0.0% of units were capped at [0.015, 0.985], so
                               the estimate does not lean on the cap.
outcome and treatment models   The models show no problem these metrics can
                               detect.
unmeasured confounding         Left-out variables with both strengths at 0.514
                               could, at worst, move the estimate to 0; weaker
                               ones, with both strengths below 0.514, could
                               not.
robustness value               Left-out variables with both strengths at 0.514
                               could, at worst, move the estimate to 0; weaker
                               ones, with both strengths below 0.514, could
                               not.
confounding bound inputs       see report.report('elements')
confounding grid               see report.report('contour')
E-value                        With equal links to the treatment and the
                               outcome, an unmeasured confounder would need a
                               risk ratio of 3.52 with each (approximate,
                               because the effect was converted to a risk
                               ratio), beyond the measured covariates, to
                               explain away the estimate, and 3.34 to move the
                               interval to the null; a weaker link to one
                               needs a stronger link to the other, and
                               sensitivity.evalue(...).plot() draws the pairs.
==============================================================================
Checks
check              result   finding
------------------------------------------------------------------------------
equations solved   passed   The correction step solved every estimating
                            equation to within its allowed error.
==============================================================================
Not run
check                        why
------------------------------------------------------------------------------
cap on extreme weights       not run by default because it retargets the fit
refutation tests             not run by default because it refits the models
learners                     needs an explicit checks argument, which a
                             combined report has no basis to choose
covariate benchmark          needs an explicit covariates argument, which a
                             combined report has no basis to choose
simulated confounder         needs an explicit grid argument, which a combined
                             report has no basis to choose
worst-case bounds            not run by default because it refits the models
DR-TMLE corrections          the fitted method does not use the correction
                             system
missing not at random        the identified functional has no observation
                             mechanism: missingness_tilt requires a fit with
                             missing outcomes
missing-data tipping point   the identified functional has no observation
                             mechanism: missingness_tilt requires a fit with
                             missing outcomes
==============================================================================
No check needs attention.
Notes:
[1] Suggested next steps: call result.diagnostics.truncation_curve() directly,
    or pass include_retargets=True; call result.diagnostics.refute() directly,
    or pass include_refits=True; call result.diagnostics.learners() directly
    with checks; call result.sensitivity.benchmark() directly with covariates;
    call result.sensitivity.simulated_confounding() directly with grid; call
    result.sensitivity.marginal_bounds() directly, or pass
    include_refits=True.
[2] report.to_frame() lists every row with its detail, report.next_steps() the
    suggested calls, and report.report(name) the full report of one check.
```

Look first at the header. `Need attention` counts the checks that failed or warned, and they print
first under `Checks`; any count above 0 is the thing to read before you report. The finding of such
a row and the notes under the report say what to look at next; in the printed text, `report` stands
for your report object, here `battery`. For a manager, the header is the summary: 8 checks ran and
none needs attention. The quickstart interval still reads experimental. Good overlap and
accurate predictions cannot rule out [unseen outcomes](inference.md#when-rare-outcomes-are-missing).

`Results` gives one line for each analysis that has no pass or fail rule. The `overlap` row reads
the cap on predicted chances: the fit limits each row's predicted chance of treatment to between
0.015 and 0.985, so that no row gets an extreme weight. A share of 0.0% means the cap changed no
row, which is what you want; a large share means the estimate leans on the cap, and the weight-cap
curve below shows how much. The `outcome and treatment models` row says whether either model
predicts poorly; a calibration-slope warning there is explained under [Read a calibration-slope
finding](#read-a-calibration-slope-finding).

The `equations solved` check reads the correction step. That step adjusts the outcome model's
predictions until their weighted errors average to about zero, one such estimating equation per
estimate, and it solved them here. That is needed for the standard error to describe the estimate,
though it does not show that the standard error is right.

`Not run` lists what was skipped and why; a skipped row is no failure. The first six wait for a
flag or an argument, and note 1 names the call that runs each; [Run the slower checks before you
report](#run-the-slower-checks-before-you-report) covers them. The last three do not apply to this
fit: `DR-TMLE corrections` applies only to `DRTMLE`, a variant of the method, and the two
missing-data rows need a data set with some outcomes missing. Print `battery.summary("full")` to see
each row's whole finding, and call `battery.to_frame()` for one row per check with its status and
next step.

### Read the confounding rows

The `unmeasured confounding`, `robustness value`, `confounding bound inputs`, `confounding grid` and
`E-value` rows are sensitivity analyses: each says how strong a missing confounder would have to be
to move the estimate. Here a confounder would need both of its strengths at about half (0.514) to
move the estimate to 0, or equal risk ratios of about 3.5 with the treatment and the outcome. The
3.5 is approximate, because the effect was converted to a risk ratio, and a weaker link to one needs
a stronger link to the other. [Sensitivity analysis](sensitivity.md) explains each number and how to
judge it against a covariate you recorded.

### Run the slower checks before you report

Two flags add work beyond the [default model checks](#budget-for-the-model-checks).
`include_retargets=True` reruns the correction step on the stored models at
other caps on extreme weights (the `cap on extreme weights` row). `include_refits=True` adds the
checks that fit new models:

- the refutation tests (`refute()`), which change the problem so that the answer is known, such as
  shuffling the treatment so that the effect should be about zero, and refit about 60 times;
- the "worst-case bounds" row (`marginal_bounds()`), the range of effects if a missing confounder
  could change each row's odds of treatment by up to a set factor, with no limit on its link to the
  outcome;
- the covariate benchmark (`benchmark()`) and the planted confounder (`simulated_confounding()`),
  which adds a made-up confounder to the data and refits. These two also need a choice from you,
  so they run only when you pass their arguments as well.

Before you report a result, run at least the refutation tests and the covariate benchmark. Pass both
flags, and give the checks that need a choice their arguments:

```python
from cleverly.sensitivity import ConfounderStrengthGrid

full = result.assess(
    include_refits=True,
    include_retargets=True,
    random_state=21,
    arguments={
        "benchmark": {"covariates": ("W1", "W2")},
        "simulated_confounding": {
            "grid": ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.5)),
        },
    },
)
print(full.summary())
```

Replace `W1` and `W2` with covariates of your own that you understand well. The grid sets the
planted confounder's strengths: a treatment strength of 0.1 switches the treatment of the 10% of
rows highest on the made-up confounder, and on a continuous outcome a strength of 0.5 lowers the
outcome by 0.5, in its own units, for each standard deviation of the made-up confounder. The grid
above is a fair first try. Its report, `full.report("simulated_confounding")`, measures your named
covariates on the same scales, so widen the grid until it reaches them ([Sensitivity
analysis](sensitivity.md) shows an example). `random_state` seeds every check that draws at random.

On the quickstart fit, with its own covariates `discharge_risk` and `prior_utilization`, the header
reads `Checks run: 13` and `Not run: 4`, and the new rows include:

```text
cap on extreme weights         Across these caps the estimate moves by at most
                               0 (0 std. errors).
refutation tests               No test failed, and none of the three tests
                               gives a pass or fail for this kind of fit, so
                               compare each mean with the expected column.
covariate benchmark            see report.report('benchmark')
worst-case bounds              see report.report('marginal_bounds')
```

The cap row says the estimate did not move at any cap tried, so it does not lean on rows with
extreme weights. A refutation test prints `passed` or `failed` only where a simulation study backs
it for this kind of fit; otherwise it prints the numbers for you to compare with what is expected,
as here. Healthy looks like a shuffled-treatment average near 0 and refits that spread about as much
as the standard error predicts. Open the full tables with `full.report("refute")`,
`full.report("benchmark")` and `full.report("marginal_bounds")`. On this fit the worst-case range
stays above 0 even when a missing confounder could double or halve each row's odds of treatment.
[Refutation](refutation.md) reads the refutation table, and [Sensitivity
analysis](sensitivity.md) reads the benchmark and the bounds.

### What each status means

Each row carries one status, and [the technical
reference](../technical-reference/validation-methods.md#the-status-contract) lists them all.
`passed` and `failed` belong to checks with a pass or fail rule, and `completed` means an analysis
ran without one. `warning` means a check's fixed rule found something you should qualify in your
report. `failed` and `warning` are the two that need your attention. `deferred` means the check can
run once you supply a choice or pass one of the two flags above, and its `next_steps` column names
the call. `not_applicable` means the check has no meaning for this question, such as a
missing-outcome analysis on complete data, and `unavailable` that the check has meaning but cannot
run on this fit. A fit of the plain outcome mean alone (`NaturalCourseMean()` with every outcome
recorded, no strata) is the weighted average of the outcome and fits no model, so the overlap
check, the nuisance-model report, the weight-cap curve and the learner checks are
`not_applicable` there. The marginal sensitivity bounds are `unavailable`, because they bound an
arm mean and this fit reports none.

For a [trial with outside records](trial-with-external-data.md), the prediction model
report lists the learners and the terms selected in each fold. Its status is `completed`
(“done” in the summary). The list tells you what the fit used. It gives no verdict on how
well those models predict.

A check that reads one estimate needs to know which. On a fit with several estimates and no average
treatment effect named `ate`, such as a fit with three treatment groups, it defers and asks for
`estimand`, the name of the estimate as `result.estimates` lists it, which you pass through
`arguments`. [More on rows that did not run](#more-on-rows-that-did-not-run) gives the details.

## Run one check at a time

Most rows of the report are also calls of their own, which return the full report of that check.
For a [hazard risk at a limit](../technical-reference/longitudinal-tmle.md#a-hazard-cell-with-no-event),
the score row says that the fit skipped the equation. A zero there does not establish
convergence. When the fit needed a separate pass at a bound, read that pass's step count
and convergence on the row.

```python
validation = result.validate()
scores = result.diagnostics.score_equations()
stability = result.diagnostics.truncation_curve()
influence = result.diagnostics.influence()
```

`validate()` checks whether the correction step solved its equations
(`score_equations()`), how much the groups overlap in predicted chances and weights
(`result.diagnostics.support()`), and how well the outcome and treatment models predict
(`result.diagnostics.nuisance_models()`). `truncation_curve()` re-estimates at other caps on extreme
weights; print `stability.summary()` to see each estimate's change from the fitted one and the share
of rows each cap changed. A large change means the estimate leans on a few rows with extreme
weights. An `AdaptiveIPTW` estimate divides by the capped chances themselves, so there a cap that
binds on the true chances also changes what the estimate measures, and each cap costs a refit of
its small regression on the propensity
([truncation curve](../technical-reference/adaptive-iptw.md#truncation-curve)).
[Other single checks](#other-single-checks) lists the rest.

`influence()` is not in the report. It shows whether a few rows drive the estimate, and on the
quickstart fit it prints:

```text
estimate   effective rows   skewness   SE uncertainty   coverage loss   flag
------------------------------------------------------------------------------
ate                 612.8       0.02            0.034            .000      -
```

The estimate is an average of one contribution per row. `effective rows` is how many equal
contributions would give the same spread (the Kish count), and `skewness` measures how lopsided the
contributions are. `SE uncertainty` is how noisy the standard error is itself, and the column to
watch: above 0.125, close to 64 effective rows, the `flag` column marks the estimate, because its
standard error is itself noisy. A fit of a treatment over time also warns when it is fitted
(`SparseInfluenceWarning`). `coverage loss` is how much the 95% interval is predicted to fall short
because of lopsided or heavy-tailed contributions. Here 0.034 is far below 0.125 and the predicted
loss is zero, so a few rows do not drive this estimate.

### Check covariate balance

Weighting by the fitted treatment model should make the treated and untreated groups look alike on
the covariates you adjusted for. `covariate_balance(result)` measures how far it succeeded. For each
covariate it gives the standardized mean difference, the gap between the two groups' means in
standard deviations, before and after weighting.

```python
from cleverly.sensitivity import covariate_balance

balance = covariate_balance(result)
print(balance.summary())
fig = balance.plot()
```

On the quickstart fit the table reads:

```text
covariate           before weighting   after weighting
------------------------------------------------------------------------------
discharge_risk                 0.272            -0.001
prior_utilization             -0.129             0.000
medication_burden              0.100             0.000
age                           -0.050             0.001
```

Read the `after weighting` column. A gap near zero says the weights balanced that covariate. One
larger than 0.1 in size, the threshold the summary holds against, says the weights left that
covariate imbalanced: the treatment model may have missed something about it, or few rows overlap.
Here `discharge_risk` starts at 0.27 and ends near zero. The check ignores covariates you did not
adjust for. A treatment decided at several times gets a balance over time
([balance over time](#balance-when-treatment-repeats-over-time)).

On a cross-fitted TMLE fit, or one whose data declare each row's chances, the table adds two
columns: a null band and a p-value for each gap after weighting (the
[technical reference](../technical-reference/validation-methods.md#covariate-balance-and-its-null-bands)
lists the fits that get none). The band is the range of gaps the weights would leave if the
predicted chances were the true ones, found by redrawing every row's treatment from its predicted
chance many times. A gap outside its band is a finding, a sign that the treatment
model has not balanced that covariate; the band is not a confidence interval for the gap. The
quickstart fit is fitted in sample, so its table carries no band and says why. On a sample
drawn by design (survey replicate weights, a case-control sample or a two-phase sample), the band
comes from that design's standard error instead of redraws; a two-phase table prints its bands
but calls no finding.

A cross-fitted
treatment model nearly balances the covariates it uses as terms, so the test is cautious on them;
pass `functions=` to test other functions of the covariates, such as a product of two of them.
The [technical reference](../technical-reference/validation-methods.md#covariate-balance-and-its-null-bands)
gives the reference, the cost and the seed. Pass the balance table to `plotting.balance`, or call
its `.plot()`, so the figure draws the same bands as the printed table.

When the data declare each row's chances (`treatment_probabilities=`), no treatment model is
fitted: the weights read the declared chances, and the summary says so. A gap past 0.1 is then a
chance difference or a sign that treatment did not follow those chances, as the
[randomized pilot](../examples/randomized-pilot.ipynb) example discusses.

## Go deeper

### Read a calibration-slope finding

A model's calibration slope says whether its predicted chances are too extreme or too timid. The
report fits a small logistic regression of the observed yes/no values on the model's out-of-fold
predictions (each row's prediction from a model trained without it), expressed as log-odds (the
logarithm of chance over one minus chance), with a separate intercept for each fold, and reads its
slope. A slope below 1 means the predictions are more extreme than the observed rates; a slope above
1 means they are more moderate. The report tests the slope of each model that predicts a
probability, and names the treatment model `propensity`. For a continuous outcome it also tests
the outcome model, with an ordinary least-squares fit of the outcome on the predictions in place of
the logistic one. The [calibration-slope
rule](../technical-reference/validation-methods.md#calibration-slope-rule) gives the statistic and
its standard error.

The report warns only when the slope's interval lies above 0 and excludes 1. The interval's level is
corrected for testing several models at once: it splits a level of 0.05 over the tested slopes and
the [inverse-weight tests](#read-an-inverse-weight-finding) together. A yes/no treatment with an
outcome model gives four tested models, two slopes and one inverse-weight test per arm, so the
interval is 98.8%. A finding reads like this line, from a cross-fitted learner whose predictions on
the log-odds scale are doubled:

```text
propensity: the out-of-fold predictions are more extreme than the observed rates (calibration
slope 0.46, 98.8% interval 0.29 to 0.64, AUC 0.585, largest untruncated inverse weight 10.5).
Estimation noise can cause this even in a correctly specified model when the signal is weak or
the model has many covariates. Review the learner before you change the model
```

The AUC measures how well the model ranks treated rows above untreated ones (0.5 is chance, 1 is
perfect), and the largest untruncated inverse weight is the biggest weight any row would get before
the cap. To review the learner, look at its settings (a learner that overfits gives extreme
predictions), and for the `propensity` model of a yes/no treatment given once, read
`result.diagnostics.support()`, which describes the weights that model creates, to see whether its
extreme predictions give some rows very large weights. The slope cannot detect a wrong model,
because a misspecified logistic model with an intercept also has a population slope of 1. It
measures the spread of the predictions, so a finding says nothing about bias in the estimate.

A fit without cross-fitting gets no finding. The report tests out-of-fold predictions only, and such
a fit's model report records `nuisance.evaluation` as `in_sample` (`nuisance` is the outcome and
treatment model report from `result.diagnostics.nuisance_models()`). A slope read on the rows a
model was fitted to cannot show how the model does on new rows. For an unpenalized two-class
`LogisticRegression` with an intercept, fitted by an ordinary TMLE, the slope is 1 by construction,
up to the solver's tolerance. The summary note names such models, and their reports have
`slope_one_in_sample` set to `True`.

When a slope is missing, `nuisance["propensity"].calibration_omission` names the cause for that
model, for example predictions that are constant within every fold. `nuisance.summary()` prints
each cause under the table, and `nuisance.to_frame()` has no column for it. The
[calibration-slope study](../technical-reference/method-evidence/calibration-slope-warning.md)
measures the rule's false-warning rate and its detection rate for a yes/no treatment.

On a fit whose treatment has a dose and a categorical column, such as `["dose", "F"]` fitted by a
density, the report adds one yes/no model per observed level of the categorical columns. Each is
named after the density fit that holds it, like `density[cells: F=1]`: the chance of that level
given the covariates, with its calibration slope read as above. With two levels it reports the second only, because the first level's model
is its complement and has the same slope.

### Read an inverse-weight finding

TMLE divides by each row's predicted chance of the treatment it got, so a model whose small
predictions are off gives the wrong weights where they are largest. The same report tests this
directly. It sorts the rows into about ten groups by their predicted chance, and in each group
compares how many rows got the treatment with how many the predictions expect, each row counted by
one over its prediction. A model is calibrated when those counts agree in every group. The test
adds up the disagreement across the groups into one statistic, run once for each treatment arm,
for the model of whether the outcome was recorded, and for the model of a targeted intermediate.

Its p-value comes from redrawing every row's treatment from its predicted chance 2,000 times and
counting how often the redrawn statistic is as large as the observed one. That count is exact
when you declared the chances yourself; with a learned model it treats the predictions as fixed.
On a fit with clusters, or where 2,000 redraws would take too long, the p-value comes from a
chi-square distribution instead, and the report says so. In a pilot at 100,000 rows with some very
small chances, that version flagged the true chances of one arm 1.28% of the time (intended: 1.25%).

The same doubled learner gives these findings, one per arm:

```text
propensity[0]: the inverse weights are not calibrated within groups of the score (Wald 69.2 on
10 groups, p 0.0005 by 2,000 redraws, below the family level 0.0125); the largest departure,
z 4.21, is in the scores 0.0876 to 0.333. Review the learner before you change the model
propensity[1]: the inverse weights are not calibrated within groups of the score (Wald 64.9 on
10 groups, p 0.0005 by 2,000 redraws, below the family level 0.0125); the largest departure,
z 4.65, is in the scores 0.115 to 0.337. Review the learner before you change the model
```

The family level is 0.05 split over the four tested models, and the score range names the group
that moved the statistic most. A p-value of 0.0005 is the smallest 2,000 redraws can give: none of
them reached the observed statistic. The redraws use the fit's seed, so the same fit prints the
same p-value. The test catches what the slope cannot: a logistic model that leaves
out an interaction has a slope of 1 at any sample size, yet its weights can be wrong in the groups
where the predictions are smallest. Read `nuisance.weight_calibration_frame()` for one row per
test and `nuisance.weight_groups_frame("propensity[1]")` for its groups, or call
`cleverly.validation.inverse_weight_calibration(result)`. On a mediation, trial with external data,
continuous-time survival or continuous-time longitudinal fit, only that call and the calibration
check of `diagnostics.learners()` hold the test: there `nuisance_models()` carries no reading of
its own.

When a dose contributes to the weight, the report omits the cumulative weight check.
The dose model gives a ratio at the observed dose, while the check needs the chances
of all possible treatment levels. For `ratio_balance`, use distinct final plan names.
If a density model combines a dose with categories, each combination of categories
seen among people at risk needs positive total weight.

No result says a model passed: agreement within groups is necessary for correct weights, not
enough. A fit without cross-fitting reads its fitted models without a test, because a model read on
the rows it was fitted to looks better than it is. The test reads the predictions before the cap
on extreme weights, and says so when the cap moved any row. On a single-time fit of a sample drawn by design (survey
replicate weights, a case-control sample or a two-phase sample), the test reads the design and
prints its statistic and p-value, but calls no finding: no design version held its stated level
in a pilot. The [inverse-weight
calibration](../technical-reference/validation-methods.md#inverse-weight-calibration) gives the
statistic, its null and the fits it refuses.

### Other single checks

```python
support = result.diagnostics.support()
nuisance = result.diagnostics.nuisance_models()
corrections = (
    result.diagnostics.corrections()
    if result.diagnostics.capability("corrections").available
    else None
)
diagnostics = result.diagnostics.run_all()
```

Calling `validate()`, `nuisance_models()` or `diagnostics.run_all()` directly can still trigger
the [weight simulation](#budget-for-the-model-checks) after a partial assessment.
`support()` and `nuisance_models()` return the overlap and model reports behind the first two
`Results` rows, and `battery.report("support")` returns the same overlap report from a combined run. On an
`LTMLE` fit with a joint network, the model report's `networks` also lists each fold's network
training: its epochs, the epoch it kept and its loss curves
([one network for every time point](methods-learners.md#one-network-for-every-time-point)).
With `joint_initial="stack"`, its `stacks` gives, for each regimen and horizon, the weight the
network's prediction took at each time point against the shipped sequential fit, and each one's
held-out risk.
`corrections()` applies to a `DRTMLE` fit (a TMLE variant whose interval aims to stay valid
when one of the two models is wrong) fitted with a guard, an extra term the fit subtracts to protect
that interval, and to an adaptive TMLE fit of a [trial with external data](trial-with-external-data.md),
which reports its own updates. Ordinary and collaborative TMLE report it as `not_applicable`. `run_all()` with no
flags runs every check of `result.diagnostics` that reads only what the fit stored, and
`result.diagnostics.run_all(include_refits=True, include_retargets=True)` runs the model and weight
checks, including the refutation tests, without the missing-confounder analyses. `random_state`
on `assess()` defaults to the fit's seed on a seeded fit, and an unseeded fit draws a seed and
records it on the returned row.
On a fit with a cap tuned from the data, `result.diagnostics.tuning()` reports the cap each fold
chose and how close it sits to the edge cases the [policies guide](policies.md) names. Like
`influence()`, it is a direct call outside `run_all()`.

`result.diagnostics.learners(checks=...)` checks the prediction models through refits of the
estimate. The combined report lists it as deferred, because its cost depends on the checks you
choose ([choosing and checking learners](methods-learners.md#choosing-and-checking-learners)).
It runs on point, longitudinal, blip, trial-with-external-data, continuous-time, mediation and
effect-curve fits; a curve's checks read the fit it came from
([checks on mediation, survival and point treatment models](methods-learners.md#checks-on-mediation-survival-and-point-treatment-models)).

### More on the combined report

```python
ledger = battery.to_frame()
deferred = ledger[ledger["status"] == "deferred"]
print(deferred[["surface", "check", "next_steps"]])

for step in battery.next_steps():
    print(step)
```

`battery.to_frame()` carries the `surface`, `check`, `status`, `detail`, and `next_steps` columns.
The `surface` column names the group a check belongs to, with `validation` for the required checks,
`diagnostics` for further checks such as the refutation tests and the weight-cap curve, and
`sensitivity` for the missing-confounder analyses. `battery.next_steps()` lists the follow-up calls.
`battery.attention` contains failures and warnings, and `battery.omissions` contains deferred,
not-applicable, and unavailable analyses. `battery.report(name)` retrieves the full report of a
check that ran, and `battery.report(name, surface="diagnostics")` a diagnostic that also appears
under validation. Each row keeps the arguments it ran with and the returned object, and
`report.report(name)` on any combined report retrieves that object.

`assess()` refuses `arguments` for `score_equations`. The combined report runs it under validation
with no arguments and shows that row, so it would compute your answer and then hide it. Call
`result.diagnostics.run_all(arguments=...)`, or call the check itself. The combined report also runs
`support` and `nuisance_models` under validation. Neither accepts an argument, so an argument for
either is a `TypeError` from the signature. An empty mapping applies nothing, so `assess()` accepts
it for all three names.

A refusal names the first thing that is wrong. A check that needs a choice you did not pass names
that choice, and not a cost flag. No flag supplies the covariates for `benchmark`, so the row says
so under every flag.

### Checks that cost more on some fits

The cost belongs to the fit, not to the name of the check, so read it from
`result.diagnostics.capability(name).execution` (or `result.sensitivity.capability(name)`), which
holds `"summarize"`, `"retarget"` or `"refit"`. Besides the weight-cap curve, the missing-outcome
analyses `missingness()` and `tipping_gamma()` are retargets on a fit with missing outcomes.

The weight-cap curve of a `DRTMLE` fit with a guard refits the smaller regressions that the guard
needs (its reduced regressions) at every cap, and that of a treatment over time reruns its whole
backward recursion (the step-by-step fit from the last time point to the first), so both ask for
`include_refits=True`. An E-value that needs one more outcome regression is a refit too, and so is
an E-value derived from a risk ratio on a guarded `DRTMLE` or an `AdaptiveIPTW` fit, which refits
the smaller regressions its guard needs to recompute the ratio. On a fit of
a treatment over time, a check whose formulas have not been worked out for that kind of fit reads
`unavailable`, and its reason says why; the package does not reuse the formulas for a treatment
given once.

### More on rows that did not run

A deferred row keeps its next step and the arguments you passed, with the seed a combined run
supplies, in its `arguments` field (each record in `battery.omissions` has one); pass those
arguments to the direct call it names to run it. The status contract's subsection "The ambiguous
default estimand" lists the checks that read one estimate and their defaults. A sensitivity analysis
picks the estimate itself when the fit reports exactly one it can read. `refute()` does not, so on a
fit whose one estimate is not named `ate` its row defers as well.

Four rows can also defer on another argument: the row defers when the call refuses the default
value and another value runs, and reads `unavailable` when no value runs, quoting the sentence the
call raises. `NaturalCourseMean` below is the mean outcome under the treatments people actually got,
and an incremental fit multiplies each row's odds of treatment.

| check | argument | the row defers when |
| --- | --- | --- |
| `refute()` | `tests` | the fit refuses one default test and admits another, such as `placebo` on a fit of `NaturalCourseMean` |
| `truncation_curve()` | `mechanism` | the fit refuses the default axis and admits the other, such as the treatment axis of an incremental fit with missing outcomes |
| `benchmark()` | `covariates` | always, because the call needs the argument. A fit with one covariate reads `unavailable`, because the call cannot drop every covariate |
| `simulated_confounding()` | `estimand` | the call refuses the default estimand, and another estimand that the fit reports runs |

A refusal the call raises after it starts becomes `unavailable`. An estimand you name that the fit
never reported is such a refusal. The combined run then continues with the other checks, and a
direct call still raises the precise refusal. `not_applicable` and `unavailable` rows also appear in
`omissions`.

Known omissions carry the reason the check gives. Examples include an E-value without a supported
contrast and a missingness analysis without missing outcomes. Such a row records no arguments,
because the fit refuses it before the report considers your request. A row that your request refuses
is different. It records your arguments with the signature defaults filled in, and its reason names
the refused value. An example is `truncation_curve` with `mechanism=False` on an incremental fit
with missing outcomes.

A check can also refuse after it starts, such as the missing-confounder bound when its weight term
(the estimate of $\nu^2$, the average squared weight, built from the treatment model) is not
positive. That row becomes an `unavailable` omission, keeps its
arguments, and names the direct call. The other checks still run.

Structural errors still stop the report. Examples are an invalid argument name, an unknown `refute`
test, and a malformed `benchmark` request. An empty `covariates`, an indicator column of an encoded
covariate, and an unknown covariate are malformed. A direct call raises the same error.

### Checks of a mediation fit

`result.validate()` on a [mediation fit](mediation.md) runs three checks: the support label, the
score equations of every correction step, and the out-of-fold models of the treatment, the
confounder and the outcome, and of the treatment and the confounder given the mediators. It does
not check the `pseudo_learner` regressions. `covariate_balance` refuses the fit, because its rows
are weighted by three models together and no balance under those weights is built. The truncation
curve and the refutation tests are not available for it yet, and the report says so on each row.
`result.diagnostics.learners(checks=...)` runs on it: a mediation fit keeps its estimator, so its
nuisance models refit for the learner checks.
`result.inner_codes` counts, for each correction step, the codes its inner solver recorded, such as
`singular_hessian` for an ill-conditioned step; a recorded code never ends the fit.

### Balance when treatment repeats over time

When treatment is decided at several times, as in a longitudinal or time-to-event fit, the same call
returns a balance over time, a `BalanceOverTime`, following Jackson (2016). At each treatment time
it compares the covariates recorded so far across that treatment, among the people who had the same
earlier treatments (the same treatment history). Only people still in the study at that time count,
and on a survival fit only those still free of the event. After weighting, each person counts as one
over the fitted chance of the treatments and the follow-up they had up to that time. The summary
averages each comparison over the groups of earlier treatments, each group counting by its size, and
`to_frame()` keeps every group. Leaving the study is checked as one more treatment.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.datasets import make_longitudinal
from cleverly.sensitivity import covariate_balance

frame, _ = make_longitudinal(n=600, seed=0)
study = CausalStudy(
    frame,
    design=LongitudinalTreatment(
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
    ),
)
regimes = study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    censoring_learner=LogisticRegression(max_iter=1000),
    random_state=0,
)
over_time = covariate_balance(regimes)
print(over_time.summary())
per_time = over_time.average(over="history")
fig = over_time.plot(diagnostic="confounding", view="panels")
```

On a cross-fitted fit, each comparison within one group of earlier treatments also gets a null
band, as a single-time table does. The band is the range the weighted difference takes when each
person's treatment at that time is redrawn from the fitted chance of it, given their history; a
difference outside it is a finding, evidence that the fitted treatment or follow-up model does not
balance that covariate there. The bands sit in `to_frame()` (`smd_null_low`, `smd_null_high`,
`smd_weighted_p`, `finding`), and the summary counts the findings.

The averaged rows carry no
band, a group too small to reach a finding is left out, and `draws=0` skips the redraws, which
take a few seconds on a fit like this one. A clustered fit, or a call too large for the redraws,
prints each difference's standard error with no band: the normal approximation that would replace
the redraws is not reliable for weights that multiply over time. The
[technical reference](../technical-reference/validation-methods.md#covariate-balance-and-its-null-bands)
gives the rule, and its
[registered study](../technical-reference/method-evidence/inverse-weight-calibration-longitudinal.md)
the measured false-finding and detection rates.

The feedback check compares a later covariate across an earlier treatment. After weighting, a
difference there means the treatment changed the covariate; before weighting it also mixes in
confounding. Weighting is not meant to remove it. When that covariate also affects later treatment,
adjusting for it in an ordinary regression gives a biased effect, which is why these fits weight or
model each time in turn instead. A survival fit has no feedback check, because its later covariates
are recorded only for people still free of the event.

A continuous-time survival fit has one treatment, at baseline. It compares the covariates across the
arms at baseline. At each target time it also compares the arms among the people whose status is
known (an event seen, or follow-up past that time), and those people with their whole arm.

On a cross-fitted fit the baseline comparison gets a redraw band, as a single-time table does. The two
comparisons at a target time print their standard error but no band and no finding. A person
censored before that time does not show when their event would have happened, so their treatment
cannot be redrawn with the rest, and the normal-approximation band that could replace the redraw
flagged balanced data too often in a pilot, most at late target times and on the covariates that
drive censoring. Read those rows as sizes of imbalance with their standard errors. The
[plotting reference](../api/plotting.md#fits-over-time-and-with-external-data) describes each view.

### Overlap at each time point

To see where support thins out in this fit, plot each unit's predicted chance of the
plan's treatment at each time point:

```python
from cleverly.plotting import overlap

fig = overlap(regimes, regimen="always", censoring=True)
```

Each top panel holds the units still following the plan up to that time point. Those who then took
the plan's treatment sit above the axis, and those who did not sit below. Bars near 0 on the
horizontal axis mark units with little chance of the plan's treatment. When few of them sit above
the axis, the plan was rarely followed by units like them, and those who did follow it carry large
weights. The lower panels show each time point's chance of staying in the study, among those who
took the plan's treatment. The fit's limits apply to the product over time points, which
`cleverly.plotting.weights(regimes)` draws, so no limit line is drawn here.

`cleverly.plotting.learners(regimes)` and `cleverly.plotting.calibration(regimes)` draw the learner
weights and calibration of each prediction model by time point.

### Other diagnostics of a fit over time

Longitudinal results provide cumulative support, targeting-score, and nuisance-model reports by
node. Call `regimes.diagnostics.support()` for leverage and truncation by stage. Its column
`share_at_risk_below_bound` reads every unit still following a plan at a time point, not only those
who took the plan's treatment there. It gives the share whose predicted chance of the plan's
treatment, or of staying in the study, is below a small threshold: the fit's lower limit (0.01
under the default, even where the default limit itself is smaller) or, when larger, the limit a
single-decision fit would use. Above 5%
the fit warns with `PositivityWarning` and the `overlap` row asks for attention, because the
estimate then leans on the outcome model for units the data hardly cover.
For a plan that draws treatments at random, the share counts the draws that go to such a treatment.
The table of such a plan also has `unseen_history_share`, the part of the plan that falls in treatment
sequences that nobody who follows it had. When it is large enough to matter, the estimate reports
[no interval](longitudinal-plans.md#declare-a-stochastic-policy).

The nuisance report separates four roles. Each fitted treatment and censoring model appears once
per node. Outcome and pseudo-outcome models appear per fitted regimen, cause, horizon, and node.
Each row labels its loss as `out_of_fold` or `in_sample`.

The report uses weighted negative log likelihood for treatment and censoring. It uses weighted
Brier loss for a binary final target and weighted mean squared error otherwise. Earlier
pseudo-outcomes use weighted mean squared error. A complete-data fit records why no censoring
learner appears in `nuisance.omissions`.

Use an explicit grid to describe point-estimate movement across cumulative mechanism bounds:

```python
curve = regimes.diagnostics.truncation_curve(bounds=[0.01, (0.05, 0.95)])
```

A scalar `b` means `(b, 1)`, not the point-treatment shorthand `(b, 1 - b)`. The pair bounds each
cumulative treatment and censoring product after multiplication. The diagnostic keeps raw
mechanism predictions fixed and reruns the complete backward recursion at every pair. It refits
every bound-dependent outcome or pseudo-outcome regression and targeting update.

The curve is descriptive. It reports no standard error, confidence interval, preferred bound, or
pass threshold. It refuses `mechanism=True`, which is a point-treatment option. It also refuses a
learner it cannot replay.
[Replay-only unavailability](../technical-reference/scope-and-refusals.md#replay-only-unavailability)
states the `random_state` rule each outcome and pseudo-outcome learner must satisfy.

[Truncation stability](../technical-reference/validation-methods.md#truncation-stability) holds the
returned frame's columns and its two score-cell counting rules.

A combined report requires both the grid and permission for expensive refits:

```python
report = regimes.diagnostics.run_all(
    include_refits=True,
    arguments={"truncation_curve": {"bounds": [0.01, 0.05]}},
)
```

A blip projection (`BlipProjection`) fits one model at each declared treatment time. Its
support, model and score reports combine the reports of those fits, and its weight-cap curve
refits every time on the fit's own split. It has no refutation test or sensitivity analysis yet;
[blip projections](../technical-reference/blip-projections.md#assessment) gives the reason for
each.

Refutation tests and sensitivity analyses of a fit over time have sections on their own pages:
[refutation of a fit over time](refutation.md#refutation-of-a-fit-over-time) and [sensitivity
analysis of a fit over time](sensitivity.md#sensitivity-analysis-of-a-fit-over-time).

### The model report on other fits

For a fit of a treatment over time, `nuisance.rows` covers every stored model fit. Each fitted
treatment and censoring model appears once per time point (node). Outcome rows, and the rows of the
regressions a sequential fit runs on its own predicted outcomes (pseudo-outcomes), also name their
regimen, cause, and horizon when those fields apply.

The `evaluation` field is `out_of_fold` when the fit used more than one outer fold, and `in_sample`
for a one-fold fit. The `loss_name` field is `log_loss`, `brier`, or `mse`, and the `loss` field
holds the named value. Treatment and censoring rows report weighted negative log likelihood. An
outcome row reports weighted Brier loss for a yes/no target, or mean squared error otherwise, and a
pseudo-outcome row reports weighted mean squared error.

The `mse` field answers about the outcome regressions alone, and a treatment row or a censoring row
reports `nan` there. On a weighted fit the value averages under the observation weights. The nested
`model` keeps calibration and Super Learner details when the learner supplies them.
`nuisance.omissions` keeps a typed reason for each model row that is missing, such as the censoring
model of a fit with complete data. [Nuisance model
quality](../technical-reference/validation-methods.md#nuisance-model-quality) lists every reason.

A categorical treatment row uses `kind="multinomial probability"` and an empty calibration table.
The report does not turn the top class's predicted chance into a yes/no calibration for one favoured
arm. A yes/no row reports `calibration_slope` and `calibration_slope_se`. An outcome or
pseudo-outcome row with a continuous target reports its linear slope as `regression_slope`. On an
out-of-fold fit each slope is read with one intercept for each fold, and a pseudo-outcome row reads
it against the target its own fold built. The report of a treatment over time applies no calibration
rule; `result.diagnostics.learners()` tests these slopes ([checks on treatments over
time](methods-learners.md#checks-on-treatments-over-time)).

On a collaborative TMLE fit or an outcome-adaptive fit, which choose the treatment model's
covariates from the data, `nuisance.selection` keeps the whole record of that choice, and
`nuisance.treatment_role` is `collaborative_working_model`. The propensity values then describe the
chosen model, which predicts treatment from the chosen covariates only. The role drops the two
claims that read a treatment model the fit never estimated: that an AUC below 0.55 means overlap is
excellent, and the calibration-slope finding. The report keeps every other claim it makes about the
propensity, and [nuisance model
quality](../technical-reference/validation-methods.md#nuisance-model-quality) states the rule.

A `method="riesz_tmle"` fit weights each residual by its Riesz representer, the weight the fit
stored. `nuisance.representer_frame()` gives one row per arm or plan and stage, with the
largest weight, the share of the effective sample size the weights leave and whether the tail
check flagged them. When the tail check flags the learned weights, the fit also warns with
`PositivityWarning`, as a fit with a treatment model does when its predicted chances reach the
bounds. When the fit learned the representer directly, with no treatment model, the
report has no treatment or censoring rows, and the checks that read a predicted chance of
treatment, such as
the overlap table, stop with an error that says so. [Riesz TMLE
fits](../technical-reference/validation-methods.md#riesz-tmle-fits) lists each check.

### Repeated cross-fitting

A fit with `repeats` above 1 runs cross-fitting several times on new folds and combines the
estimates. On such a fit, `nuisance.repeat_spread` contains one typed row per reported estimate,
with `standard_deviation` (the spread across the repeats), `reported_standard_error`, and
`ratio_to_standard_error`. The first two are on the scale the interval is built on: the log scale
for `rr` and `or`, and the outcome scale otherwise, so the two are comparable. The ratio describes
and carries no pass threshold.

For two plans that share people, the log-scale interval can extend farther on one
side. Read the reported limits when deciding whether the interval includes 1.

Use `nuisance.repeat_spread_frame()` for a dataframe in the input backend. A one-draw fit keeps no
spread row. `nuisance.repeat_spread_omission` then names the cause, and every absent or non-finite
spread gets its own machine-readable reason. A table cell with no finite value prints `-`.

The model rows and the collaborative selection describe draw 1, and the spread rows read every
stored draw. The model check states the scope in its header, as `Split shown: split 1 of 3`. A
repeated fit of a treatment over time uses the same rows:
`result.diagnostics.nuisance_models().repeat_spread` holds one row per reported estimate,
`result.repeat_spread()` returns the standard deviations alone, and the report records `n_repeats`
and `reported_repeat`. Its score report has one row per node and draw, with a `draw` column. The
combined report states the draw only beside the collaborative selection, so an ordinary repeated fit
carries no draw text in that row.

### How concentrated the weights are in each equation

The correction step solves one estimating equation per estimate. In each, every row's error after
the correction step is multiplied by a weight built from the treatment model: for row $i$ and
equation $j$ that multiplier is $w_i H_{ij}$, which for a mean grows as one over the row's predicted
chance of its own treatment. The `group_score_load` table summarizes how unevenly those multipliers
are spread. Its group row picks the equation whose multipliers concentrate most: the one with the smallest Kish
load ratio, the effective share of rows, among the rows whose multiplier is not zero. Its `equation` field names it.

```python
mean_load = support.group_score_load["mean"]
print("equation:", mean_load["equation"])
print("Kish load ratio among targeted rows:", mean_load["targeted_ratio"])
print("top 5% load share:", mean_load["top_5pct"])
print("fitted bound:", (mean_load["lower_bound"], mean_load["upper_bound"]))
```

Read this row as a measure of how concentrated the weights are. It does not include the residual, so
it describes neither the estimate's sample size nor any row's pull on the estimate. `n_targeted`
counts the rows the equation reads, including rows whose term is zero by construction. The
printed overlap summary instead counts only the rows with a nonzero multiplier. The row also
cannot prove or rule out overlap in the population.

The overlap report provides these group rows for `mean`, `att`, `atc`, and `msm` fits. Regime,
shift, and incremental fits return their own overlap reports instead, with the matching fitted
equation in each policy row's `score_load`. Read those rows, not the generic overlap function. A fit
of a treatment over time carries no load row. Missing-outcome and controlled-direct-effect fits add
a product row for the combined denominator, and the report names each estimate that row does not
describe. [Positivity and
overlap](../technical-reference/validation-methods.md#positivity-and-overlap) gives the product row,
the policy rows and each omission.

### The weight-cap curve

`truncation_curve()` re-estimates at other caps on extreme weights. A cap is a choice made for a
finite sample, and changing it leaves the question the same. A large movement shows that the
estimate leans on rows whose predicted chances lie near 0 or 1, where the data hold few similar
rows.

The curve records `upper_bound`, the fitted limits and estimate of each parameter, and
`delta_from_fitted`. Its default grid contains each fitted pair of limits exactly. An explicit
`bounds=` grid keeps the number of limits you asked for and can therefore have no fitted marker; the
fitted columns still name the limits it left out.

A curve of a treatment over time has no default grid, so supply `bounds=`. A single number `b` there
means the pair `(b, 1)`, not `(b, 1 - b)`. Each row reruns the whole backward recursion under one
fixed bound on the cumulative treatment and censoring probabilities, and reports no standard error
or interval. Before the grid runs, a check at the fitted bound must reproduce every reported
estimate exactly, or the curve is unavailable. Its frame names the lower endpoint `lower_bound`,
where the frame of a treatment given once names it `bound`.
[Other diagnostics of a fit over time](#other-diagnostics-of-a-fit-over-time) gives the rest, and [truncation
stability](../technical-reference/validation-methods.md#truncation-stability) holds the column table
and the two counting rules.

`estimands=` restricts the rows to the estimates you name. Name a reported estimate, such as
`ey[high]`, to select its own row. Name a whole family, such as `ey`, to select one row for each arm
the fit reports. The two forms coincide on a two-armed fit. The curve refuses any other name, and it
refuses an empty selection.

A combined report gives one signed movement range for each reported estimate or working-model
coefficient, measured from that estimate's own fitted value. It also counts the estimates whose
fitted pair of limits the grid skipped. Read the fitted estimate and the fitted pair from the stored
curve.

### Score equation tolerance

`score_equations(tolerance=...)` sets how small each equation's error must be, on the scale each
kind of fit uses. A fit of a treatment given once compares the error in the outcome's own units
against `tolerance * se / sqrt(n)`. A fit of a treatment over time bounds each node's relative
error, the same quantity its step-by-step correction loop checks, so the tolerance can only make the
fit's own convergence check stricter.

For a logistic correction the table also shows the limits that its starting predictions were held
to, on a scale from 0 to 1 (`outcome_lower`, `outcome_upper`), the share of predictions that the
limits moved (`share_floored`), and the fewest events behind any reported mean (`effective_events`).
Fewer than about ten events with predictions near a limit make the result experimental. For
treatments over time, they do so only for the estimates that use those predictions.

### The checks in the tutorials

| tutorial | what it runs |
| --- | --- |
| [One treatment, one outcome](../examples/point-treatment-tmle.ipynb) | `assess()` and the weight-cap curve |
| [Flexible models and shared teams](../examples/cross-fitting.ipynb) | `assess()` and repeated cross-fitting |
| [Readmission by day 30, 60 and 90](../examples/discharge-to-readmission.ipynb) | `assess()`, balance over time and the weight-cap curve on a survival fit |
| [Weekly offer policies](../examples/sequential-offers.ipynb), [Weekly orders under repeated offers](../examples/weekly-outcomes.ipynb) | balance over time and the weight-cap curve on longitudinal fits |
| [Plot results](../examples/plots.ipynb) | covariate balance and the weight-cap curve as figures |
