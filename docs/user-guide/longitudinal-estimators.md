# Estimators over time

Longitudinal TMLE (`LTMLE`) is the default estimator for a treatment decided at several times.
The other estimators on this page answer the same plan means and contrasts by leaning on
different models: the sequentially doubly robust estimator, sequential g-computation and inverse
probability weighting, structural nested mean models and the parametric g-formula. Fitting more
than one is a check, since estimators that rest on different models should agree when each is
close to right. The examples build their own panels with `make_longitudinal`; [describe data over
time](longitudinal.md) declares the roles.

## Longitudinal TMLE, the default

`study.estimate(...)` on a `LongitudinalTreatment` design fits `LTMLE`, which works backward from
the last time point, fitting an outcome regression at each one and correcting it with the treatment
and censoring models.

With `n_folds > 1`, each group of held-out rows (a fold) gets predictions from regressions
trained on the other rows. At each visit, `LTMLE` usually corrects the predictions across
folds in one step. With [a policy chosen from the data](longitudinal-plans.md#choose-a-policy-from-the-data)
and `target="fold_average"`, it corrects each fold separately under that fold's policy.
Each fold needs positive total weight after the fit scales the weights to sum to the
sample size. The fit stores the fold assignments in `result.folds`.
[Cross-fitting the recursion](../technical-reference/longitudinal-tmle.md#cross-fitting-the-recursion)
gives the steps and the published result they follow.

In the pooled case, each node's fluctuation solves its score over every follower.
`res.diagnostics.score_equations()` reports one `solver` row per node. If you choose
[`stopping="sample_size"`](../technical-reference/longitudinal-tmle.md#targeting-options-at-each-node),
the threshold counts people with positive weight even if they no longer follow the plan.
With clusters it counts each cluster with positive weight once. The
[interval](longitudinal.md#clustered-units-and-survey-weights) can use a smaller count when
only a few clusters follow the plan.

The default learners are expensive over time. Every node fits an outcome, a treatment and a
censoring ensemble on each fold, and the history each model reads grows with the node. At 100,000
people, 100 covariates and 5 time points, a fit with the default learners on one thread had not
finished after 5 hours. With CatBoost it took 22 minutes. These timings describe that run alone.

Use `planned_fits` to count candidate fits before you start. When none has a price,
`plan.default_core_hours` returns `None`. Otherwise, the figure covers the priced fits
alone. It leaves out the random forest, which can take most of the time, and the lasso for
regression. Read `plan.unpriced_members` for the missing work at each task. Time a smaller
run even if you see no warning, or try a smaller library without the forest. For example,
if a treatment rule at a later visit calls your function, LTMLE and SDR skip the automatic
cost check. Asking for a plan yourself can run the rule.
[Know what the default learners cost](run-time-and-memory.md#know-what-the-default-learners-cost)
explains the separate warnings for the cost of collaborative survival selection and the
number of treatment fits in point-treatment collaborative TMLE.

The [cross-fitted end-of-study study](../technical-reference/method-evidence/cross-fitted-end-of-study-longitudinal-tmle.md)
measured standard-error ratios from 0.9797 to 1.0130 over 1,600 replications at `n=2000`. Those
results apply only to that study's law and estimator settings. They do not establish calibrated
variance for other laws, weights, clusters, survival outcomes, or sample sizes.

`LTMLE(joint_learner=TDTransformer(...))` replaces the backward regressions with one transformer
network per fold ([the Deep LTMLE joint learner](../technical-reference/longitudinal-tmle.md#the-deep-ltmle-joint-learner)).
It needs the optional extra `cleverly[torch]`. A fit with the network alone is marked
experimental.

With `joint_initial="stack"`, the fit blends the network with a chain of regressions.
On a survival panel with five time points and censoring, cross-fitting with at least five
folds can give `supported` for the risks of always and never treating and their difference
at times 3 to 5. The study found a slightly wide Wald interval and a small bias.

The fit can still
[flag a difference](inference.md#when-a-policy-difference-gets-a-flag) based on the
observed outcomes. The study match does not check the network, the chain of
regressions or the sample size. The
[validation study](../technical-reference/method-evidence/deep-ltmle-stack.md) measured one
network, one chain, 2,000 people and one simulated population.
[One network for every time point](methods-learners.md#one-network-for-every-time-point)
shows a fit.

### When one treatment group has just one outcome value

The estimate stays, but its standard error, interval and p-value can disappear.
For example, everyone who followed a rule and received treatment might report zero cost,
even though some untreated followers had costs. The data cannot tell you how much costs
vary among those treated followers. The [check](../technical-reference/longitudinal-tmle.md#a-node-with-no-event)
can also remove intervals that would have covered the true value.

For a yes/no outcome, a rule with one or two treatment decisions can have a
[wider interval for the mean](../technical-reference/inference.md#a-binary-rule-mean-with-a-constant-final-level)
when only one group at the last visit has a single outcome value. Check how many people
followed the rule in that group and how likely they were to receive that treatment.

For a single event, a hazard fit can still show the risk interval. If a group has
zero events, the fit checks that its extra variance covers every follower who
contributes to that group's score at the visit. Check how many people still
follow the plan. With few events, even the wider interval can be too narrow.

For a yes/no outcome, you may still see an interval for a difference or ratio
when one mean has none. For example, if the plans agree for some people, the
uncertainty for those people can cancel when you subtract. Check the numbers of
events and non-events among followers at that visit. With few events, even an interval
that [accounts for the missing variation](../technical-reference/inference.md#a-difference-with-a-constant-treatment-level)
can be too narrow.

A risk ratio or odds ratio can use this check for a final yes/no outcome
or an iterated risk. It does not cover ratios from a hazard fit or costs.

If the value is fixed by design, treat it as known. Otherwise consider a plan or a longer
follow-up with more variation. A later visit can still have no events. With many distinct
doses, check the counts before treating each dose as a category. A single observation
is enough to lose an interval.

A shown interval does not rule out a problem. The check can miss a treatment history
or a group defined by other variables, a level with one or two exceptions, or an earlier
visit with no events. It skips continuous doses, treatments that mix categories and
continuous doses at one visit, and plans that leave the observed course unchanged.

Form interaction columns inside `design`, or store them in double precision.
A stored product that was rounded can join two groups' lines, and a constant
outcome in one group can then go unnoticed.

Separate fitted lines for two groups are checked separately. With columns 1, V and Z,
the groups share the Z slope. A constant outcome within V = 1 at one treatment level can
then go undetected. In a cost example the interval for V covered the true value in 0 of
29 such samples. Count followers with observed outcomes at the horizon and list the
smallest and largest outcome by V and treatment received at each visit. For events,
include only followers still at risk and use the event of interest at that horizon.
Equal limits in a nonempty group deserve attention even when the fit shows an interval.

In 60 samples of 600 people, an indicator for a group of 8 lost its interval 19 times.
For groups of 12, 20 and 40 the counts were 15, 3 and 0. With effect coding the intercept
also depends on that group and loses its interval too.

### When one visit costs a coefficient its interval

For a survival working model fitted with SDR or IPSI, read the estimate alone if the
note names a visit. At that visit the values used to fit the regression were all zero
or all one among people with positive weight, still observed and following the plan. At a
visit where IPSI shifts the odds of treatment, either treatment follows the plan. Consider combining visits if that still answers your question.

In one example with 600 people, 60 of the 303 people following plan a had the event
at the first visit. None of the remaining 243 had it at the second. The SDR estimate
for a minus b was −0.193. Only the intercept, the risk under b, kept its interval.
The [visit check](../technical-reference/longitudinal-tmle.md#a-node-with-no-event)
can remove intervals that would have covered the true difference.

:::{dropdown} Details

In 200 two-visit examples, 17 SDR and 16 IPSI intervals for the difference disappeared.
All had covered. With five visits, hazards of 1% and 3% and a model for plan and time,
92 of 400 samples (23%) had such a visit. In the first 60 of those samples, 151 of 180
coefficient intervals disappeared. Of these, 145 had covered. These counts describe
the examples, not the chance of losing an interval in another study.
:::

### Check the total across causes

When you add risks such as readmission and death, check the
[total at each visit](inference.md#when-every-patient-has-had-an-event).
The last visit can lose its interval even if each cause has one.
You choose the prediction models and [check how well they work](assessment.md#run-every-check-at-once).
One person who stays free of both events can keep an interval available without making it reliable.

## Fit the sequentially doubly robust estimator

Pass `method="sdr"` to `estimate()` to fit the sequentially doubly robust estimator. It reports
the same parameters as the default method. It stays consistent when, at each node, either the
mechanism or the regression of the node's transform is consistent.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast
from cleverly.datasets import make_longitudinal

frame, _ = make_longitudinal(n=300, seed=0)
study = CausalStudy(
    frame,
    design=LongitudinalTreatment(
        outcome="Y",
        treatment=("A1", "A2"),
        baseline=("W1", "W2"),
        time_varying=((), ("L2",)),
        censoring=("C1", "C2"),
    ),
)
result = study.identify(RegimeContrast({"always": 1, "never": 0}, reference="never")).estimate(
    method="sdr",
    outcome_learner=LogisticRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(),
    censoring_learner=LogisticRegression(),
    n_folds=5,
    random_state=0,
    simultaneous=False,
)
print(result.summary())
```

Give `pseudo_learner` a learner of a real-valued target. A transform can leave $[0, 1]$, so a
level can leave the outcome range too. The fit then warns with `ParameterSpaceWarning`, and
`ratio()` refuses a scale that is undefined at that level. A classifier passed as
`outcome_learner` cannot fill in for `pseudo_learner`, so without one a fit over more than one
time point refuses before fitting.
[The sequentially doubly robust estimator](../technical-reference/longitudinal-tmle.md#the-sequentially-doubly-robust-estimator)
states the contract and what differs from the default method. The
[weekly orders tutorial](../examples/weekly-outcomes.ipynb) fits it beside `LTMLE` on a repeated
outcome.

On an outcome that is not 0/1, `outcome_learner` must be a regressor too. A classifier would
return class labels where the fit needs an average, so the fit refuses it before fitting.

## Report the sequential baselines

`SequentialGComputation` and `SequentialIPW` estimate the regimen levels and contrasts that
`LTMLE` estimates. Report them beside an `LTMLE` or `SDR` fit as reference estimators.

| estimator | the estimate reads | use it to |
| --- | --- | --- |
| `SequentialGComputation` | the outcome and pseudo-outcome regressions | check the targeted estimate against the plug-in |
| `SequentialIPW` | the treatment and censoring mechanisms | check the targeted estimate against the weighted mean |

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
regimens = {"always": 1, "never": 0}
gcomp = SequentialGComputation(regimens, reference="never", outcome_learner=GLM()).fit(
    frame, **columns
)
ipw = SequentialIPW(regimens, reference="never", treatment_learner=GLM()).fit(frame, **columns)
print(gcomp.summary())
print(ipw.summary())
```

`gcomp()` and `ipw()` are the one-call forms. Both take the same columns and `regimens=`.

The interval of each baseline holds only when every `GLM` that the estimate reads is correctly
specified. Under misspecification the interval covers the limit of the misspecified fit, not the
target. A targeted estimator has no such condition on one of its two models.

When a regression that the estimate reads uses a data-adaptive learner, the result reports the
status `adaptive_baseline_plugin`. It gives the point estimate only. The standard error is a
diagnostic under `plugin_std_error`. Fit `LTMLE` or `SDR` when you need an interval with
data-adaptive learners.

The answers can differ from `LTMLE` for three reasons.

| reason | effect |
| --- | --- |
| g-computation applies no fluctuation | its estimate reads the outcome regressions alone |
| IPW uses no outcome regression | its estimate reads the mechanisms alone, and a large weight moves it |
| both baselines fit `GLM` models by default | `LTMLE` fits a Super Learner by default |

With the same outcome learner, the g-computation estimate equals the untargeted first step of
`LTMLE`. [Sequential g-computation and IPW](../technical-reference/sequential-baselines.md) gives
the estimators, the stacked influence curve, the settings, and the refusals. The
[sequential offers tutorial](../examples/sequential-offers.ipynb) fits g-computation and `LTMLE`
with the same misspecified outcome model on one campaign.

### Use GLM for the sequential baselines

`cleverly.learners.GLM` is an unpenalized maximum-likelihood fit with a canonical link. Its score
and information are public, so `SequentialGComputation` and `SequentialIPW` stack them into an
interval. See [Report the sequential baselines](#report-the-sequential-baselines).

| behavior | what `GLM` does |
| --- | --- |
| `family="binomial"` on a target with three or more labels | raises `ValueError`. Pass `family="multinomial"` or `"auto"` |
| a design column that is constant, or a combination of other columns, on the fit rows | aliases the column. It gets no coefficient |
| `alias_` | holds each aliased column as a combination of the active columns |
| `outside_span(x)` | returns `True` for each row where an aliased column departs from that combination |

A prediction through an aliased column assumes that the column has no effect. On a row that
departs from the fit rows, the data cannot support that assumption. Sequential g-computation
refuses such a fit with `DataError`, because no follower has that history.
[Sequential g-computation and IPW](../technical-reference/sequential-baselines.md#refusals) lists
this refusal for g-computation only.

```python
import numpy as np

from cleverly.learners import GLM

x = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
model = GLM().fit(x, np.array([0, 1, 1, 0]))
print(model.active_)
print(model.outside_span(np.array([[0.0, 1.0], [1.0, 1.0]])))
```

The first column is constant on the fit rows, so the fit aliases it with the intercept. The row
`[0.0, 1.0]` departs from that relation.

## Estimate structural blips

`StructuralNestedMean` fits a linear structural nested mean model. Use it to report the effect of
each treatment node on the end-of-study outcome, and to let that effect vary with declared
features. It is a separate method. `LTMLE` and `SDR` fit no model for the effect.

| you want | fit |
| --- | --- |
| the effect of node $t$ with later treatment at the reference, as a coefficient matrix | `StructuralNestedMean` |
| the mean outcome under a static regimen, with no model for the effect | `LTMLE` or `SDR` |
| the value of a rule, a policy or an incremental intervention | `LTMLE`, `SDR` or `IPSI` |

Declare the features of each node in `blip_features`. A key is a node counted from one, or its
treatment column. A value lists columns. A tuple of columns declares a product. The intercept is
always a feature. A feature may read the baseline columns, the covariates through its node, and
the earlier treatments.

A categorical column stands for its indicator columns, one per level after the first. A column
the covariate screen drops, because it is constant or duplicates another, is refused by name, and
so is a categorical column any of whose indicators the screen drops
([refusals](../technical-reference/structural-dynamic-effects.md#refusals)).

```python
from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean

frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
result = StructuralNestedMean(
    {"always": 1, "never": 0},
    reference="never",
    blip_features={1: ["W1"], 2: ["W1", "A1"]},
    outcome_learner=GLM(family="binomial"),
    treatment_learner=GLM(family="binomial"),
    n_folds=5,
    random_state=0,
).fit(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
)
print(result.summary())
print(result.blip(2))
```

`snmm()` is the one-call form. `result.blip(node)` returns the coefficients of a node as a matrix
with one row per feature and one column per coding component. It is the transpose of the matrix
$\Psi_t$ of the
[technical page](../technical-reference/structural-dynamic-effects.md#the-model). A categorical node has one column for each level
after the first sorted level. A continuous node has one column, the dose. The regimen levels and
contrasts follow from the blips and the mean outcome at the reference level `ey_reference`.

Pass `regression_learner=` when the outcome is binary and a node holds a dose or a feature is
continuous. A classifier takes no target outside $\{0, 1\}$, and `regression_learner` fits those
targets. It defaults to `outcome_learner`.

Read the result with this condition. The intervals are valid under the linear structural nested
mean model with the declared blip features. Every row of the summary and of `to_frame()` carries
that label. A blip that depends on an undeclared earlier treatment or covariate makes the
coefficients answer a different question.

The summary's `support` column describes each estimate separately. For the blip coefficients
and `ey_reference`, `supported` means your fit matches a
[support row](../technical-reference/structural-dynamic-effects.md#support-label).
For a plan mean or a built-in difference, the study must also have checked that mean or
difference for those plans. For example, with three binary decisions the gain from always
treating versus never treating can read `supported` while the mean under always treating reads
`experimental`. The mean under never treating is `ey_reference` itself, so the two share a label.
The rows need ten folds, or five for fits with two binary time points, no weights and no
clusters. Fits outside the rows, including fits in sample, read `experimental`.

Check whether people with similar histories received different treatments in your data.
You also choose and
[validate the learners](../technical-reference/nuisance-learners.md#checks-of-one-fits-learners).
The label certifies neither treatment overlap nor your learners.

A small group can decide an answer. Suppose almost everyone who was treated at the first visit was
treated at the second, and 7 people were not. The effect of the first treatment then rests on
those 7.

The fit widens its standard errors for this, refuses when the least informed group holds
less information than 5 comparable people, and warns below 10. The warning names the group and the
estimates it decides, and `result.structural_diagnostics.limiting_cell` holds the same facts. Read
an estimate that the warning names as the answer of a very small study
([the leverage correction](../technical-reference/structural-dynamic-effects.md#the-leverage-correction)).

If your data have clusters, such as patients of one clinic, the fit counts how many clusters hold
the people who decide each estimate. It widens the interval when they are few. It reports no
interval when the count is below 3, and three clinics can count as fewer when one holds most of
those people. In a [study with 150 to 250
clusters](../technical-reference/method-evidence/snmm-clustered-thin.md), 95% intervals that rested
on about four to six of them contained the truth 95% of the time. With a strongly skewed outcome it
was 93%. Where one cluster held about half of those people, the standard error was about 9% too
small.

Without clusters, when the fit reported an interval, 95% intervals for such an estimate contained the
truth about 95% of the time in a
[study of small groups](../technical-reference/method-evidence/snmm-few-rows.md). With a strongly skewed outcome it
was 93%, and with a cost that is zero for nine people in ten it was 91%.

With a yes/no outcome, look at the events too. If nobody among those 7 people had the event, the data
cannot show how uncertain the estimate is, and the fit reports it without an interval. With one or a few events
the interval is shown, and it tends to be too wide rather than too narrow. An average effect over everyone can
lose its interval as well, when the event is rare and the model has many subgroups. Fewer subgroups help.

A few cases can still give an interval that is too short. One is a continuous dose that only a few
people took at a high level, with no event among them, while events are common at low doses. Check for it before you
report the effect of such a dose
([the full list](../technical-reference/structural-dynamic-effects.md#rare-events-and-constant-cells)).

The [structural nested mean study](../technical-reference/method-evidence/structural-nested-mean.md)
includes binary treatments, treatments with three levels, doses, known weights and clustered
data. It compared results directly with EconML 0.17.0 `DynamicDML` in five scenarios.
Other scenarios and repeated splits have no paired comparison.

A cross-fitted fit that draws one split needs at least five realized folds. A request of two to
four folds, or one that the row count or the cluster count caps below five, raises
`MethodConfigurationError`. In a study with sparse groups, intervals from one two-fold split
missed the truth too often. Pass
`n_folds=5` or more, `repeats=11` or more, or `n_folds=1` to fit in sample
([refusals](../technical-reference/structural-dynamic-effects.md#refusals)).

`repeats=R` requests R splits into folds. The method fits the whole estimator on each split
with its own seed. Each estimate is the median of the R draws, and its variance adds each draw's distance from
that median to the draw's own variance, as `LTMLE` does. A regimen contrast and a `contrast()` are
computed in every draw and then combined, so the reported contrast is the median of the draws'
contrasts, not the difference of the median levels. `result.repeats[r]` holds draw r's folds, seed
and points. Its spread describes just that split. Use `result.repeat_spread()` to see how much
the points vary across splits and the combined result for intervals.

```python
repeated = StructuralNestedMean(
    {"always": 1, "never": 0},
    outcome_learner=GLM(family="binomial"),
    treatment_learner=GLM(family="binomial"),
    n_folds=2,
    repeats=11,
    random_state=0,
).fit(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
)
print(repeated.repeat_spread())
```

Two splits give the same partition if they hold out the same groups of rows, even when the
fold numbers differ. When the fit combines more than one partition, `supported` requires an
odd number of at least 11 drawn two-fold splits on at least 500 independent, unweighted rows.
The fit and estimate must also match a
[support row](../technical-reference/structural-dynamic-effects.md#support-label).
For example, theory extends support for a measured difference to 13 splits on 600 rows
when the other conditions hold.

The [repeated two-fold study](../technical-reference/method-evidence/structural-nested-mean-repeated.md)
used 11 splits and `GLM` models. It tested all five scenarios at 2,000 rows and three of them
at 500 and 8,000 rows. At 2,000 rows the intervals covered within the study's tolerance of
the nominal 95%. With two folds each model is trained on half the rows, so a flexible learner
needs more data to be accurate enough than at ten folds.

An earlier study measured two folds with 11
splits at n = 500 and 2,000 on discrete-node laws. There the intervals covered about as often as ten
folds with a GLM, and more often with a spline learner, so the spline intervals are conservative
([repeated splits](../technical-reference/structural-dynamic-effects.md#repeated-splits)).

At two to four folds each split needs a different partition. The fit redraws duplicates.
With clustered data a split moves whole clusters, so 11 distinct two-fold splits require
at least seven clusters. The refusal message gives the cluster count.

With multiple partitions, 12 splits, three folds or folds supplied through
`refit(frozen_folds=...)` each make the estimates `experimental`. The reason names what
differs from the nearest [support row](../technical-reference/structural-dynamic-effects.md#support-label).

At five folds or more, one split can stand alone. If you supply 11 copies of one valid
five-fold split, the method checks each estimate against the single-split support row.
A learner that uses randomness can still make different predictions across copies. With
two binary decisions, always versus never can read `supported` while treating only at the
second decision versus never reads `experimental`.

When a fold's training rows cannot identify a blip, or a model fitted inside the estimate (such
as a logistic regression at separation) fails on a fold's training rows, the fit draws that split
again with a new seed, at most three draws per requested split in all.
`result.repeats[r].fold_redraws` and `result.repeats[r].learner_redraws` record how many it
replaced of each kind. A fit with `repeats` above 1 stores each draw separately, so
`result.folds` and `result.fitted_learners` refuse. Instead, read them from `result.repeats[r]`. `check_model()` reads the R
recorded splits and refits no structural estimator.

Check the model against `LTMLE`.

```python
check = result.check_model()
print(check.summary())
```

`check_model()` fits `LTMLE` on the same rows and folds. A cross-fitted check refits both
estimators on `n_splits` seeded splits (default 5) and averages the difference. `check.ltmle` holds
the `LTMLE` result on the first split, or `None` where that split has two to four folds, which
`LTMLE` refuses. The check reports a joint
Wald statistic on the difference of the contrasts. A rejection says that the model fails for these contrasts. A
non-rejection does not confirm the model.

| the fit | what it reports |
| --- | --- |
| `n_folds` of 5 or more | the influence-curve intervals |
| `n_folds=1` and every learner a `GLM` | the influence-curve intervals, valid when every `GLM` is correct and stays [narrow for the rows on each plan](longitudinal-plans.md#count-the-rows-behind-each-plan) |
| `n_folds=1` and another learner | the point estimate, with a diagnostic standard error |

Suppose you want a separate effect for each of two groups. If everyone in one group received
treatment, you cannot compare treated and untreated people there. Calling the groups 1 and 2
instead of 0 and 1 leaves the same gap. The fit [refuses both
codings](../technical-reference/structural-dynamic-effects.md#refusals) before training any
learner. It checks for missing comparisons in the full sample and in each training set.

With three untreated people in that group, the comparison exists but falls below the minimum
of five effective rows in the full sample. Weights and the balance between treatments affect
how much information the rows provide. If the model adds effects across several features,
other groups can sometimes supply the missing comparison.

After fitting, a `PositivityWarning` flags a coefficient when the treatment model leaves
little unexplained variation for that feature. This depends on the learner and checks one
coefficient at a time. You can still lack a comparison within a group even without a warning.

The estimator refuses a rule, a policy, censoring, survival and repeated outcomes. It refuses a
static level, a contrast and `check_model` when a feature reads a time-varying covariate.
[Structural dynamic effects](../technical-reference/structural-dynamic-effects.md#refusals) lists
each refusal and its alternative. The
[three offers after discharge tutorial](../examples/model-based-over-time.ipynb) fits blip models
to ask how much each single offer adds.

## Summarize the effect of a node by its history

`BlipProjection` answers the question `StructuralNestedMean` answers without assuming its model.
At each declared node $t$ it takes the effect of setting the node's treatment to a level instead
of its reference, with earlier treatments as observed and later treatments at their reference.
That effect can depend on the whole history. The estimator reports the best weighted linear
summary of it in the features you declare, a weighted least-squares fit of the effect on the
features.

The intervals do not assume that the effect is linear in the features. They target
that summary asymptotically, under the identification, positivity and rate conditions of
[the influence curve](../technical-reference/blip-projections.md#the-influence-curve). A
[validation study](../technical-reference/method-evidence/blip-projection.md) measured that
coverage on simulated data with known answers: for a nominal 95% interval, the cross-fitted
intervals for single coefficients covered between 0.94 and 0.96 of the time in each setting the
study checks for coverage.

```python
from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjection

frame, _ = make_longitudinal(n=300, seed=3, censoring=False)
result = BlipProjection(
    features={1: ["W1"], 2: ["L2", "A1"]},
    outcome_learner=GLM(family="binomial"),
    treatment_learner=GLM(family="binomial"),
    n_folds=2,
    random_state=0,
).fit(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
)
print(result.summary())
print(result.blip(2))
```

`features` reads as `blip_features` does: a feature may read the baseline columns, the covariates
through its node and the earlier treatments, and the intercept is always one. `weights=` takes a
known function `weights(node, frame)` of the history at the node, declared with
`weights_kind="known"`; without it every unit weighs the same. The coefficients of every node
share one covariance, so `result.contrast` and the simultaneous bands read them together.
Pass `result.node_fit(t)` to the overlap, weight, calibration and learner plots. At two to
four folds it gives points and descriptive spreads. Otherwise it gives the full node fit.

| | `StructuralNestedMean` | `BlipProjection` |
| --- | --- | --- |
| what a coefficient is | a parameter of the linear blip model | the weighted least-squares summary of the blip |
| when the blip is linear in the features | the blip | the blip, for every weight |
| when it is not | at the last node, the projection with weight $g(1 - g)$; at an earlier node, that kind of projection plus the error the later nodes' misspecified models carry back; neither weight is one you choose | the summary, which depends on the weight and on the treatment before the node |
| plan means and contrasts | read from the blips | not reported; fit `LTMLE` |

It fits end-of-study, survival, competing-risk and repeated outcomes, with censoring at any node.
On an outcome measured at each time, a node reports one set of coefficients per time point at or
after it, chosen with `horizons=`; on a survival or competing-risk outcome the summary covers
the units still event-free at the node. `eliminate=` prevents a competing cause, as `LTMLE`
reads it. Censoring before a declared node is handled by a second targeting stage over the earlier nodes:
`censoring_learner` fits the chance of staying in the study there, and `pseudo_learner` the
regressions of the projection's terms.

A cross-fitted fit of a yes/no outcome at the end of study, with censoring after or before the
node, or of a survival outcome, reads `supported` when it matches a setting the validation study
checked, which for most settings means ten folds or more; the example uses two to run fast.
With three nodes and drop-out before the node, or with a survival outcome, the study
needed 16,000 rows for the intervals to reach their nominal coverage.
An in-sample fit, a competing-risk or repeated outcome, `eliminate=`, clusters and observation
weights read `experimental`. [Status](../technical-reference/blip-projections.md#status) lists the
settings.
A coefficient whose feature few people share gets a wider interval, or none when fewer than 3 people
or clusters decide it, or when those people show too little variation in the outcome, such as a small
group without an event ([the rows behind a
coefficient](conditional-effects.md#a-modifier-value-that-few-rows-have)).
[Blip projections](../technical-reference/blip-projections.md) gives the estimand, the curve and
each refusal.

## Simulate the parametric g-formula

The final outcome model pools rows across plans. If all its observations have the same cost,
the estimates have no intervals. A constant cost among followers of just one plan need not
make the pooled outcome constant.

`ParametricGFormula` estimates the same regimen levels and contrasts as `LTMLE`. It fits a model for
each time-varying covariate and for the outcome. It then simulates each unit forward under each
regimen and averages the simulated outcomes. `SequentialGComputation` reaches the same target by
regression backward through the nodes.

| reason | choose |
| --- | --- |
| you need the forward-simulation form that `gfoRmula` and `pygformula` report, with an analytic interval | `ParametricGFormula` |
| a plan fixes a continuous dose at a node, or sets it by a known rule | `ParametricGFormula`. `LTMLE` and `SequentialGComputation` refuse both |
| you doubt the law of a time-varying covariate | `SequentialGComputation`, `LTMLE` or `SDR`. They model no covariate law |
| you want a fit that a misspecified model of one kind cannot bias | `LTMLE` or `SDR` |

The parametric g-formula needs a correct model for every covariate and for the outcome. It reads
more models than the backward form, and each one must be right.

```python
from cleverly.datasets import make_longitudinal
from cleverly.longitudinal import ParametricGFormula

frame, _ = make_longitudinal(n=300, seed=0)
result = ParametricGFormula(
    {"always": 1, "never": 0},
    reference="never",
    covariate_types={"L2": "normal"},
    n_draws=20,
    random_state=0,
).fit(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
)
print(result.summary())
print(result.simulation.summary())
```

`gformula()` is the one-call form. The fit refuses an undeclared time-varying column that is not
coded 0/1, before any learner. Declare it in `covariate_types=` as `"binary"`, `"categorical"` or
`"normal"`; on a study, pass `method=ParametricGFormulaMethod(covariate_types=...)`. A text column with three or more levels measured after the first decision is refused
too: recode it as integer codes and declare it `"categorical"`
([text and category columns](longitudinal.md#text-and-category-columns)).

You can combine two ways of assigning treatment in one `DynamicRegimen`. For example, give
everyone a 50% chance of treatment at the first visit and double the odds of treatment at the
second with `Incremental(2.0)`. You can also reverse the order. At the visit where you double
the odds, the treatment must have two levels. The fit uses the treatment probabilities you
supply or estimates them from the history up to that visit.

If you change the odds at every visit, call `result.diagnostics.support().to_frame()`
to check overlap. At each visit, `share_assigned_1` averages the treatment probabilities
under your plan over the people still at risk. It uses their observed histories.
The estimate uses simulated histories.

When you compare two plans, the interval uses the probabilities under each plan.
Two different odds changes can give different probabilities even when you observe
the same treatment. Accounting for this can narrow the interval for the difference
without changing either mean.

The interval includes the simulation error. `result.simulation.summary()` lists the models the
simulation draws from and the share of each variance that the simulation contributes, and the fit
warns above 10%. Raise `n_draws=` to lower it. `result.simulation.monte_carlo_share` holds the same
shares as a dictionary. A fit with the same `random_state=` repeats exactly.

A data-adaptive learner for any model that the estimate reads gives the status
`adaptive_baseline_plugin`: the point estimate only. A fixed number at a continuous treatment node
is a fixed dose, and a `DynamicRegimen` rule with `rule_kind="known"` there sets the dose from the
simulated history. The result then states its model reliance and reports a support diagnostic. No
published analytic variance exists for the simulation form, so the interval is a natural
extension. [Parametric g-formula](../technical-reference/parametric-gformula.md) gives the
estimator, the argument, the settings, the refusals and the validation. The
[three offers after discharge tutorial](../examples/model-based-over-time.ipynb) uses it for its
main answer and compares it with structural blips and longitudinal TMLE.

### Use GLM for the parametric g-formula

`ParametricGFormula` fits a `GLM` for every covariate, outcome and hazard model by default. The
fit chooses the family of each covariate, hazard and treatment model from its response: binomial
for a binary column, multinomial for a categorical one and Gaussian for a normal one, and a `GLM`
with another family is refused there. The outcome model keeps a declared family:
`GLM(family="gaussian")` fits a continuous outcome on its own scale.
The forward draw of a Gaussian column needs the residual variance of the fit, so a Gaussian
covariate accepts a `GLM` only. A data-adaptive learner for any other model gives the status
`adaptive_baseline_plugin`. See
[Simulate the parametric g-formula](#simulate-the-parametric-g-formula).

Choose `ParametricGFormula` over `SequentialGComputation` when the plan fixes a continuous dose,
or when you need the forward-simulation form. Choose `SequentialGComputation` when you doubt a
covariate law, because it models no covariate.

## Weight trimming, shorter histories, and node bounds

Five settings change how `LTMLE` and `SDR` fit their models. None of them changes the quantity
being estimated.

`ratio_trim=q` caps each node's weight at the `q` quantile of all the node weights, the rule of
R `lmtp`. Through a study, pass `Targeting(ratio_trim=q)`. The cap tames extreme weights, but no
published result gives an interval for the capped fit. A fit whose cap moves any weight therefore
reports its point estimate with a diagnostic standard error, under the status
`trimmed_ratio_plugin`. `RegimenFit.trimmed_share` gives the share of weights the cap moved.
With `survival_model="hazard"` the cap applies to the weight of every hazard update, and the
fit reports the same status. `IPSI` refuses the option, and so does a separable-effects regimen.

`LongitudinalTreatment(markov_order=k)` lets each model at node `t` read the baseline covariates
and only the last `k + 1` nodes of history. It assumes that the earlier history adds nothing to those
models. The causal conditions still need the full history: every confounder of each decision must
be recorded somewhere in it. The estimate stays on target in large samples when one family of
models, the outcome models or the treatment and censoring models, is right on the window. The
interval needs both. `ParametricGFormula` and `StructuralNestedMean` refuse the declaration.

A treatment given once and held stays in every model, since it is the treatment at every
node. A covariate measured before that treatment leaves the models once it is out of the window,
so declare it in `baseline=` to keep it.

`LTMLE(hazard_pooling="pooled")` fits one censoring model over every node, with the time as a column,
in place of one model per node. On a hazard survival fit it also fits each cause's hazard once.
Through a study, pass `ModelSpec(hazard_pooling="pooled")`. The option needs one baseline
treatment and no covariate measured after the first time point.

The pooled model is fitted on one row per person and time point, which the fit builds from each
person's covariates as the model reads them rather than copying the data once per regimen. A pooled
hazard fit on 100,000 people, 20 time points and 100 covariates allocated about 1.3 GB, against 10
GB before the rows were built this way, and about 2.4 GB when nearly everyone stays at risk to the
last time point. The memory check before the fit counts them
([pooled hazards in the guard](../technical-reference/longitudinal-tmle.md#pooled-hazards-in-the-guard)).

`LTMLE(g_bounds=...)` sets the lower bound on each cumulative treatment and censoring probability.
The default `"auto"` resolves once per fit to 0.01, or to a smaller value from about 3,700 effective
rows, and the settings line prints the pair it chose.

An `LTMLE` or `SDR` estimate reports no
interval, under the status `truncated_cumulative_plugin`, when the bound hides too much of its
error or, for plans under automatic bounds, when a few rows carry its weights. The fit warning prints two numbers of each such
estimate. `bound_ratio` is its standard error divided by the error it would have without the bound.
`omission_reach` is the error that the bound could hide, in standard errors, given how much of the
population it affects. The interval is withheld when the first is below 0.95 and the second at least
0.65, even if the bound moved few rows. A smaller lower bound can bring the interval back.

An interval shown with a `bound_ratio` below 0.95 can cover about 90% in place of 95%, and less when
a dozen or fewer people or clusters carry the affected weight. A
[simulation study](../technical-reference/method-evidence/cumulative-bound-omission.md) checks the
rule and lists its limits.

For a working model or a blip, check each coefficient separately. Read
`result.config.g_bounds`, then `result[name].support`, `result[name].bound_ratio` and
`result[name].omission_reach`. For a blip, inspect `result.node_fit(2)` for the second
visit. Its coefficients answer a different question. Only a full node fit can show intervals.
A withheld coefficient keeps its point. Its `plugin_interval` is a diagnostic. A
[second study](../technical-reference/method-evidence/msm-cumulative-bound.md) checks the rule for these
coefficients. An interval that is shown can still miss often when few people followed the plan, or when `bound_ratio` is just
above 0.95 and `omission_reach` is large.

Check how many people with similar histories followed each plan. Try a smaller bound
when the data and subject matter justify it. A zero ratio can signal a raw probability
of zero. Lowering the bound cannot fix that. Check overlap and choose and validate
learners that predict well in those histories.

The rule behind `"auto"` was tuned
in the literature for a single treatment decision. `cleverly`'s own
[simulation study](../technical-reference/method-evidence/cumulative-bound-rate.md) checks it over
five time points on one family of simulated data, for `LTMLE` and `SDR`, and at 2,000 rows its
intervals cover less often than the stated 95%.
[Finite-sample choices](../technical-reference/longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm)
states the rule, its source and both triggers.

`LTMLE(node_bounds={t: (lower, upper)})` declares the known range of the outcome regression at chosen
nodes, keyed by grid time. Through a study, pass `Targeting(node_bounds=...)`. The node's
regression and its correction step then stay inside the range. When the weighted mean outcome of
the units still following the plan at a node lies outside the declared range, the node runs no correction, and the fit
warns with `ConvergenceWarning` and names the node. `SDR` refuses the option, because it runs no
correction step.

The [survival node-bounds study](../technical-reference/method-evidence/survival-node-bounds.md)
fits node bounds and pooled censoring in repeated samples. The
[ratio-trim study](../technical-reference/method-evidence/option-ratio-trim.md) checks the capped
point estimate of the mean under always treating, and only when every outcome model is a
`LinearRegression`. Any other capped estimate prints `experimental`. The
[Markov-order study](../technical-reference/method-evidence/option-markov-order.md) checks the
estimate and interval of a windowed `LTMLE` fit on four treatment nodes. Exact-law tests check
both settings, and [Ratio trimming](../technical-reference/longitudinal-tmle.md#ratio-trimming),
[Markov order](../technical-reference/longitudinal-tmle.md#markov-order),
[Pooled censoring](../technical-reference/longitudinal-tmle.md#pooled-censoring) and
[Node bounds](../technical-reference/longitudinal-tmle.md#node-bounds) state each rule and its
refusals.

## Repeat the fold draws

Pass `repeats=R` to `estimate()` to fit the whole estimator at `R` independent fold draws. The
result reports the median of the draws, and its variance adds the spread of the draws. Use it when
one split moves the estimate by more than you accept.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast
from cleverly.datasets import make_longitudinal

frame, _ = make_longitudinal(n=300, seed=0)
study = CausalStudy(
    frame,
    design=LongitudinalTreatment(
        outcome="Y",
        treatment=("A1", "A2"),
        baseline=("W1", "W2"),
        time_varying=((), ("L2",)),
        censoring=("C1", "C2"),
    ),
)
repeated = study.identify(RegimeContrast({"always": 1, "never": 0}, reference="never")).estimate(
    outcome_learner=LogisticRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(),
    censoring_learner=LogisticRegression(),
    n_folds=2,
    repeats=3,
    random_state=0,
)
assert repeated.n_repeats == 3
assert len({draw.seed for draw in repeated.repeats}) == 3
print(repeated.repeat_spread())
```

To see how much the split moves the answer, plot one point for each draw against the reported
estimate and its interval:

```python
import cleverly.plotting

fig = cleverly.plotting.repeats(repeated)
```

For a separate interval with `LTMLE`, `SDR` or `IPSI`, fit the same estimator again with
`repeats=1` and `random_state=repeated.repeats[r].seed` on a draw with at least five
realized folds. The two-fold example above cannot supply that interval. A separate fit
has its own checks. Supply matching folds too if they were supplied or frozen.
Redraws or choices that depend on the seed can change the fit.

| task | how |
| --- | --- |
| read one draw | `repeated.repeats[r]` holds its folds, seed, fits and points marked `one split`, without an interval, test or evidence label |
| see how much the split moves each estimate | `repeated.repeat_spread()`, the standard deviation of the draws |
| contrast or ratio the levels | `contrast()` and `ratio()` run in every draw and report the median |
| set it on a method | `CrossFitting(repeats=3)` |

The fit refuses `repeats` above 1 with `n_folds=1`, because one fold has no split to draw again. It
also refuses `repeats` above 1 with `n_bootstrap` above 0. `SequentialGComputation` and
`SequentialIPW` refuse `repeats` above 1, because they fit in sample. A fit with `repeats` above 1
carries the `experimental` label until a registered study covers its configuration. With
`isotonic=True` each draw projects its levels and the fit builds no simultaneous band.

The rows of the support and nuisance reports describe draw 1. The support warning of `validate()` grades every draw and names the draw.
The score report has one row per node and draw. A repeated outcome, `Repeated([...])`, takes
`repeats` too.
[Repeated fold draws](../technical-reference/longitudinal-tmle.md#repeated-fold-draws) states the
rule, the seeds and the refusals.
