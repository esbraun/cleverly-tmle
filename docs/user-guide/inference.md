# Confidence intervals, the bootstrap and bands

Inference is the step that says how uncertain an estimate is. This page covers every interval a fit
reports, for any design: the interval from the standard error, the bootstrap, bands over several
estimates, and intervals of ratios and differences. Whether a simulation study has checked an
interval is the job of the [support label](reading-output.md#read-the-support-label).

A result reports a 95% confidence interval for each estimate by default, built from the standard
error. It is not always the estimate plus or minus two standard errors, and it can sit unevenly
around the estimate. The interval of a yes/no outcome's mean stays between 0 and 1. For a
continuous outcome, and at each dose of a dose-response curve, the interval is widened on the side
where skewed data make it more likely to miss the true value. The note under the table says which form an estimate carries, and [which
interval each estimate carries](#which-interval-each-estimate-carries) lists the forms.

The summary adds a `df` column, the degrees of freedom of a t distribution, when the interval uses
one with fewer than 250 of them, which widens it. A treatment group that shows only one outcome
value, or an estimate at exactly 0 or 100 percent, gets no interval, and neither do the effects that
use it. The same holds for an estimate whose own correction step has no solution, for example the mean of a
treatment group in a stratum where that group has no events. The mean of that group over all strata keeps
its interval and reads experimental, because the interval leaves out the uncertainty of that stratum. [Small-sample scale](../technical-reference/inference.md#small-sample-scale) gives each
formula and every case.

A fit that reports several estimates also prints a band that covers them all at once, wider than
each interval. Use it when you read several rows together, for example to pick the largest effect
([bands](#bands-that-cover-several-estimates-at-once)). A bootstrap adds a second interval, from
refits on resampled data, beside the usual one.

## When rare outcomes are missing

For a treatment given once with two choices, ordinary TMLE compares the average outcomes
under each choice. Before using the interval for either mean or their difference, check what
values the outcome can take in the population. The same check applies to ratios and effects
among the treated or untreated.

- For a continuous outcome without declared bounds, `OutcomeTailWarning` explains why the
  interval reads `experimental`. A small observed skew (little measured asymmetry) cannot
  rule out a rare cost. A bootstrap draws from the same rows and cannot recover a cost
  absent from all of them.
- For a yes/no outcome, the warning asks you to verify that 0 and 1 are the only possible
  values, even if you set the family yourself. A sample of costs containing just zeros and
  ones could also come from a population with occasional large bills.
- For a continuous outcome, first check how the fit will read it. If the sample contains
  only zeros and ones, set `outcome_family="gaussian"` on
  [`PointTreatment`](data-design.md#point-treatment) and choose a regression model for the
  outcome. Otherwise the fit treats the outcome as binary and rejects `q_bounds`.
  If the measurement fixes the range independently of the sample, pass those limits as
  `q_bounds` to `estimate()`. The summary then notes that even true limits can leave rare
  values unseen. Never use the sample minimum and maximum to justify the range.
- True limits far above every value in the sample do not pull the estimate toward them
  ([`submodel_alpha`](settings.md)).

Check independent records for extreme values and how often they occur. The warning leaves
the estimate and interval unchanged. [Rare outcomes in point TMLE](../technical-reference/inference.md#rare-outcomes-in-point-tmle)
shows how the same sample can hide effects of opposite sign.

When everyone in the control group costs the same amount, the sample cannot tell you
how much control costs vary. If you know from the study design that control always costs
zero, use the treated mean's interval for the average effect if that interval is available.
For a known fixed cost of 5, subtract 5 from each limit. Seeing only fives in the sample
does not establish a fixed cost.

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

For a yes/no outcome, you may still see an interval for a difference, risk ratio or odds ratio
when one mean has none. For example, if the plans agree for some people, the
uncertainty for those people can cancel when you subtract. Check the numbers of
events and non-events among followers at that visit. With few events, even an interval
that [accounts for the missing variation](../technical-reference/inference.md#a-difference-with-a-constant-treatment-level)
can be too narrow.

If the plans first differ at an earlier visit, the interval can also be
wider than needed. The fit can count the same followers twice because
they can represent different people at the two visits. Keeping only the
larger of the two allowances can miss some of that uncertainty.

For a ratio, even shared followers can contribute uncertainty.
The exception does not cover costs, comparisons with the observed course or later
transformations of the reported pair. With `AdaptiveIPTW`, this check covers
a direct difference between two policies with shared followers. The two fits
can give the same person different weights even when the policies agree.

If the value is fixed by design, treat it as known. Otherwise consider a plan or a longer
follow-up with more variation. A later visit can still have no events. With many distinct
doses, check the counts before treating each dose as a category. A single observation
is enough to lose an interval.

A shown interval does not rule out a problem. The check can miss a treatment history
or a group defined by other variables, a level with one or two exceptions, or an earlier
visit with no events. It skips continuous doses, treatments that mix categories and
continuous doses at one visit, and plans that leave the observed course unchanged.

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

### When a working model uses a visit with only one outcome

In a survival model fitted with SDR or IPSI, check `event_free_visits` in the exported
table. It names the plan and visit behind a missing interval. That includes a visit where
everyone still following the plan had the event, or was predicted to have it later. Report the estimate alone. The limits under
`plugin_interval_lower` and `plugin_interval_upper` describe the fitted spread.

Other coefficients can keep their intervals. A contrast that selects the affected
coefficient loses its interval even if its slope is zero. One affected split suffices.
A bootstrap cannot restore the interval. Both kinds of simultaneous band leave that
coefficient out and need at least two eligible estimates.

## When every patient has had an event

An interval for readmission and one for death can both look reasonable even when their
sum looks almost certain. If everyone still under observation who followed the plan had
one of the events, the data can miss the chance of surviving without either.

In `result.incidence_total()`, check each row's `inference` column when present.
For a [withheld total](../technical-reference/longitudinal-tmle.md#when-every-follower-has-had-an-event),
report the point alone. The spread under `plugin_std_err` is a diagnostic.
An earlier visit may still have an interval.

## Change the level or add a bootstrap

Pass `alpha=0.1` for 90% intervals. The usual interval of a fitted average treatment
effect keeps its support label when you change the level. For a treatment given once, a
[ratio built after the fit](#ratios-differences-and-tests-of-estimates) needs the 95% level
the studies checked. The bootstrap percentile interval also has its own label, which depends
on the level. Pass `n_bootstrap`
to add a bootstrap, which refits every model on resampled copies of the data. A result can refit
itself with its own models and settings, whether you fitted it in this session or loaded it from a
file:

```python
bootstrapped = result.identified_effect.estimate(result.method, alpha=0.1, n_bootstrap=20)
print(bootstrapped.summary())
```

`result.identified_effect` is the question the result answered, on the data it was fitted to, and
`result.method` holds its models and settings; keyword arguments after it change only the settings
you name. On the quickstart fit the summary then adds:

```text
      estimate   std. error           90% CI    p-value   support
------------------------------------------------------------------------------
ate      1.513        0.046   [1.437, 1.589]    <0.0001   experimental
==============================================================================
Bootstrap (iid resampling, 20 usable replicates)
      bootstrap SE   percentile 90% CI
------------------------------------------------------------------------------
ate          0.036      [1.472, 1.583]
==============================================================================
...
```

The "Bootstrap" table gives the bootstrap standard error and a percentile interval, the middle 90%
of the refitted estimates. With just 20 refits, the lower limit falls between the two smallest
estimates. A few hundred refits can make the limits less sensitive to chance variation in the
resamples. [Count the fits](run-time-and-memory.md#count-the-model-fits-before-a-long-run)
first, since each resample requires fitting every model again.

The 20-refit example at 90% would read `experimental` even on a fit the study covered.
For a [supported percentile interval](../technical-reference/inference.md#bootstrap), request
exactly 200 refits at 95% confidence. All 200 must succeed and give a finite value for that
estimate. More refits can improve precision, but the studies did not check coverage at those
counts.

If you call `bootstrapped.bootstrap.interval("ate")` again, the result keeps the fit's
warnings about a diagnostic or withheld interval, a boundary node or too few clusters.
Changing the interval method can change the limits. Read the attached summary for the
evidence behind the method you fitted.

The bootstrap interval has its own label in `bootstrapped["ate"].bootstrap.support`.
The [full-refit bootstrap study](../technical-reference/method-evidence/full-refit-bootstrap-and-derived-contrasts.md)
checked the average treatment effect (ATE) for a yes/no treatment and a yes/no outcome.
For example, fit ordinary TMLE without weights on all rows (`cross_fit=False`) and request
just the ATE. At 95% with all 200 refits usable, the percentile interval reads `supported`
if the fit matches `T01.binary` and meets the other
[conditions for support](reading-output.md#read-the-support-label). Asking for a risk ratio
in the same fit makes even the ATE bootstrap interval `experimental`.

The quickstart's continuous outcome also gives an `experimental` bootstrap interval. For these treatment comparisons, cross-fitting gives an experimental bootstrap interval
too. Read `bootstrapped["ate"].bootstrap.support.reason` for the reason. [Bootstrap options](#bootstrap-options) covers
clustered resampling and the fits that refuse a bootstrap.

## Go deeper

### Check the interval on data like yours

For a yes/no outcome at one visit, you can see how often the usual interval would contain
the true value in samples like yours. Start with a TMLE or DR-TMLE fit on independent rows.
Run `result.check_interval()` for a single estimate. If the fit reports several, pick one by
name, for example `print(result.check_interval("ate", random_state=7).summary())`.

Read the **as fitted** row first. The check draws people from your data with replacement,
then draws their treatment and outcome using the chances from your fit. That gives a population
whose true effect you can calculate. The check repeats your analysis on 400 new samples and
counts how often the intervals shown contain that effect.

Look at **Failed** and **Withheld** too. When either count is positive, compare **Interval covers**
with **Covers, of all draws**. The [second percentage](../technical-reference/validation-methods.md#interval-check)
counts every requested draw in the denominator.

The other rows ask what would happen if people least likely to get each treatment had a
different risk under it. Compare **Interval covers** with the level you asked for. A low row
points to a risk worth investigating, even when your original analysis is sound. Check whether
that risk makes sense for those people. High rows can miss a difference your outcome model
left out, especially if it predicted the same risk for everyone on a treatment.

The [scenario rules](../technical-reference/validation-methods.md#interval-check) explain the
ranges and blind spots. The check leaves your results unchanged and excludes bootstrap intervals
and bands.

### Run a coverage study of your own setup

Run a coverage study if the interval label reads `experimental` or if your sample size or
outcome differs from those studied. You can also use one if the
[interval check cannot simulate your design](../technical-reference/scope-and-refusals.md#interval-check-refusals)
or you want to try a risk pattern outside its scenarios.

A coverage study draws many data sets from a simulated process whose true effect you know,
runs your analysis on each, and
counts how often the interval holds the truth (`CoverageStudy`). One fit cannot tell you this,
because coverage describes repeated samples ([coverage
studies](../technical-reference/validation-methods.md#coverage-studies)).

```python
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.validation import CoverageStudy


def simulate_data(n, seed):
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = rng.binomial(1, expit(0.5 * w1))
    y = 1.0 * a + w1 + 0.5 * w2 + rng.normal(size=n)
    frame = pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})
    return frame, {"ate": 1.0}


coverage = CoverageStudy(
    dgp=simulate_data,
    estimator=lambda: TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        cross_fit=False,
    ),
    n=300,
    n_replicates=50,
    estimands=("ate",),
    fit_kwargs={"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]},
    seed=1,
).run()
print(coverage.summary())
```

`simulate_data` is the part you write: a function that simulates data like yours. It takes a row
count and a seed, and returns a data frame and the true value of each quantity you estimate.
`CoverageStudy` takes a function that builds a fresh estimator from `cleverly.estimators`, not a
`CausalStudy`, and passes the column names through `fit_kwargs`. Give it the learners and the
`cross_fit` setting of your own fit. Here the outcome has normal errors and no declared
bounds, so each interval carries the experimental label. If a rare bill could change the
average, include that possibility in your simulation even if your sample contains none.

The summary has three numbers to read. `coverage` is the share of intervals that held the truth,
which should be near 95%. `bias` is the mean error of the estimates, and `summary(detail="full")`
adds it times the square root of the row count (root-n bias). `SE ratio` divides the average
reported standard error by the actual spread of the estimates (`MC SD`), and a value near 1 means
the reported uncertainty is honest. Monte Carlo error is the noise that comes from running a finite
number of draws. The line under the table flags coverage below 95% by more than three Monte Carlo
standard errors, or a bias more than three of its standard errors from zero.

The numbers hold only for the process you simulated, so make it resemble your data: the row count,
the covariates, the treated share and the kind of outcome. The truth that `simulate_data` returns
must be the quantity your fit estimates, on the same population. Fifty draws keep the example fast,
but at 50 draws the coverage has a Monte Carlo standard error of about 3 points, so it cannot tell
92% from 95%; an analysis needs several hundred. Each draw is one full fit: `n_jobs=` runs draws in
parallel, and `checkpoint=` lets a stopped study resume. A checkpoint written by another `cleverly`
version loads with a `VersionMismatchWarning`. A draw whose fit fails stays in the study as a
failure and is not dropped: `coverage.n_replicates` counts the draws that succeeded, and
`coverage.n_declared` counts every draw the study asked for.

Your study does not change the support label. Labels come from the fixed support entries in the
package, each backed by a study in the [validation
grid](../technical-reference/method-evidence/validation-grid.md), and `CoverageStudy` only reports
the label its draws carried. Report your numbers beside the label as your own check. If you run your
own loop of fits, build one `ReplicationRecord` (the estimate, standard error and interval of one
fit) per fit and pass the records to `summarize_replications`, which returns the same numbers for
one estimate.

### Which interval each estimate carries

In a TMLE fit without clusters, the interval of the mean of a yes/no outcome is built on a scale
that keeps it between 0 and 1, and the interval for their difference depends on whether the policies
give weight to the same people. For an outcome on a continuous scale, without clusters, the interval uses a t
distribution and is widened on the side where a skewed outcome makes misses more likely. Each dose
of a [dose-response curve](policies.md#a-curve-over-a-continuous-dose) takes the same interval, also
when the outcome is yes/no: near the ends of the dose range a few rows can carry most of the weight. Some
effects, such as the effect among the treated or the untreated (`att`, `atc`), keep the ordinary
interval centred on the estimate, and so does a fit with clusters. On a clustered fit the summary
also adds the `df` column below 40 clusters ([clusters](#clusters)).

The value of the best possible rule (`OptimalRuleValue`) and its comparisons get one more step. The
rules learned from the data are a little worse than the best rule, so the estimate sits a little
too low. On a cross-fitted fit with two treatment options, `cleverly` estimates that gap and adds it
to the end of the interval on that side. A note under the table gives the amount, and
`estimate.regret` holds it ([learned rules](learned-rules.md#learned-treatment-rules)).

When almost everyone in one treatment group has the outcome, a few people without it
can make the uncertainty in the risk ratio uneven. For two fixed treatment levels,
`cleverly` can widen one end of the interval. The test then finds the confidence level
at which the interval just includes the value being tested, usually 1. Read
`log_skew_t` for this adjustment and `log` for the ordinary log interval.

Use `result.ratio()` for this comparison. A function passed to `result.contrast()`
can give the same estimate without identifying the comparison as two risks.
A simultaneous band answers a different question and can end inside a widened
interval. See [when the adjustment applies](../technical-reference/inference.md#risk-ratios-of-static-arms).

Each estimate records which interval it carries in `estimate.interval_scale`: `"range_logit"` for a
mean kept inside its range, `"mover"` for separate arms with low correlation or policies that agree on every row, `"skew_t"` for the
widened t interval and `"identity"` for the ordinary one. `estimate.effective_df` holds the t
distribution's degrees of freedom. The summary also adds a `df` column on a fit that averages the
estimates of each fold (`fold_evaluation=True`), where a fold is one of the groups of rows that
cross-fitting holds out in turn.

When two policies give weight to the same people or their estimated means are
strongly correlated, read the widened t interval for their difference. Few events
among the people whose treatment changes can make that interval wide. If fewer
than about 25 people distinguish the policies, the interval can still be too short.
When none do, the result says `experimental`. Agreement in the sample gives no
evidence that the policies have equal effects in the population.

A difference between two means from the same fit gets this check for missing
variance. So does a ratio or a transformed contrast of two such means. A contrast
of more than two means skips it, and so does one built from another difference.
Clustered fits skip it too. Those intervals can be too short.

If the check was needed to show a difference, a further calculation using that
difference loses its interval. A bootstrap cannot recover the missing variation either.

#### When a policy difference gets a flag

When the people who matter most to the difference all have the same outcome, the
usual standard error can miss some uncertainty. For a difference that uses the widened
t interval, `cleverly` checks how much larger the standard error could be if another
outcome were possible. With one treatment decision it adds that variance without
changing the label. A treatment chosen once and held throughout counts as one decision.

When a treatment level has only one outcome, an eligible comparison takes
the full allowance. Otherwise, with several decisions, the fit adds it only if it would
multiply the standard error by **more than 1.3**. It then marks that difference
`experimental`. The two means keep their own labels. Changing the confidence level
after fitting leaves that decision in place.

A median over repeated splits uses the variance from each split, including any
increase that split took. With several decisions it flags the median if the middle
multiplier across splits exceeds 1.3. Even one split can change the standard error
without changing the label. A fit that
averages the splits checks the average once, as described in the
[interval calculation](../technical-reference/inference.md#the-flag-for-several-treatment-decisions).

The checks below used simulated data. Coverage is the share of intervals that included
the true difference when the analysis was repeated. A law specifies how to draw a new
sample, including the chances of treatment and of each outcome.

1. The cutoff of 1.3, chosen on 27,247 laws, failed two of four checks on 22,118
   fresh laws. At 20,773 of those laws at least 10% of fits escaped the flag. A screen
   estimated that their 95% intervals covered at least 94.5% of the time at 99.2% of
   those laws. Coverage fell below 93% at 17 laws, down to 88%. There is no guaranteed
   minimum. Laws designed to expose failures gave coverage as low as 73%.
2. Coverage can be poor when few people follow the treatment paths that distinguish the
   policies. It can also be poor at any sample size when almost every fit gets a flag.
3. The flag depends on the outcomes. Keeping only unflagged fits can shift the estimates
   and put every miss on one side. Do not use one end alone for a one-sided conclusion.
4. At ordinary risks, flagged intervals can be too long. No coverage claim applies to them.
5. Even with well-estimated risks, 63% of fits of one contrast in
   `hazard-time-varying-multinode` got a flag. Two almost identical samples can fall on
   opposite sides of the cutoff, making one standard error 1.3 times as large. With
   `variance="policy_weighted"` the interval can grow by less.
6. With one treatment decision, even a `supported` interval can be long. In one simulation
   with few events, the standard error averaged 1.4 times the original size, the interval
   averaged 1.5 times the length of a normal interval and coverage was 99.4%.
   When variance is added, `estimate.variance_source` reads `"hidden_variance"` and
   `estimate.to_dict()["hidden_std_err"]` gives the square root of the added amount.

### Bootstrap options

`bootstrap_resampling="cluster"` resamples whole clusters, which `"auto"` does by itself when the
design declares them. Some fits refuse `n_bootstrap`, such as a treatment rule and the dose-response
curve, and the error says what to use instead. Collaborative TMLE, a variant that builds the
treatment model step by step, runs the bootstrap but prints its spread only as a diagnostic, because
that fit reports no interval. A fit of a treatment given once reports the percentile interval only
and refuses the bias-corrected `bootstrap_interval="bca"` ([intervals and
bands](settings.md#intervals-and-bands-inference)). The [inference
status](../technical-reference/inference.md#inference-status) table lists the fits that report no
interval. A treatment that repeats over time has its own bootstrap options: see [bootstrap for
sparse regimens](#bootstrap-a-fit-over-time).

### Clusters

A cluster is a group of rows that are not independent of each other, such as patients of one clinic,
declared when you describe the data ([data and study design](data-design.md)). With clusters, the
independent unit is the cluster, not the row. A cluster counts when at least one of its rows has a
nonzero weight. Below 40 such clusters, the interval uses a t distribution with the cluster count
minus 2 degrees of freedom, and the summary prints a `df` column. An estimate that weights
treatment groups by the propensity model can take fewer, at any number of clusters: the count then
reflects how evenly the clusters share each group's weight. When the clusters differ in
size or weight, these rules read the effective number of clusters instead, a smaller count when a
few clusters hold most of the weight or most of one treatment group, and the summary prints both
counts ([the effective number of clusters](../technical-reference/inference.md#the-effective-number-of-clusters)).

A fit with 40 or more clusters of unequal size or weight can therefore read an effective count
below 40. It then takes the t distribution, and its estimates are labelled `experimental` rather
than `supported` until a study registers that design: the validated rows were measured at 40 or
more equal clusters on the normal reference, and no row yet covers a t reference at that many
clusters. The summary says that no registered study covers the configuration. The rows are added
when the few-cluster studies are regenerated on the effective count. Each clustered row also
covers only fits with at least as many clusters, and clusters no more unequal, than its own study
drew; many were measured at 200 or 800 clusters, and a fit with fewer reads `experimental`
([unequal cluster sizes](../technical-reference/inference.md#unequal-cluster-sizes)).

Each estimate has a floor: below it the interval carries the `experimental` label, and below 3
effective clusters the fit reports no interval. The note under the table then gives the estimate's
effective count, such as 2.32 effective clusters among 3.

A floor under 40 holds only for an estimate that a
simulation study measured at few clusters for that kind of fit. For example, the average treatment
effect of an in-sample TMLE fit holds from 9 clusters, the mean outcome under each treatment (the
arm means) and the effect on the treated from 15, and a mean under a rule the fit learned from 40.

For a treatment over time the floor also depends on the panel. In a cross-fitted `LTMLE` fit with
dropout, the mean under a fixed plan can hold from 5 clusters with two time points and two treatment
levels, and needs 40 with three time points and three levels. A fixed `g_bounds` smaller than the
default also needs 40, unless you declare the treatment and dropout probabilities.

An estimate without a floor study, such as a contrast you build after the fit, has a floor of 40, and
`result.estimand_floors` and `result.estimand_floor_reasons` give each estimate's floor and why.
A fit that no study covers at all keeps 10 clusters for a treatment given once and 20 for a
treatment over time.
[Few clusters](../technical-reference/inference.md#few-clusters) gives each floor and the
estimators it covers.

A `StructuralNestedMean` fit also counts the clusters behind each estimate, or the rows where the data have
no clusters. If only 6 of 250 clinics
have patients who stopped treatment, the effect of stopping rests on those 6, and its interval uses
a t distribution sized for them. The count gives less credit when one clinic holds most of those
patients, so three uneven clinics can count as fewer than 3. The coefficients of an effect curve or a
working model use the same count, of rows where the data have no clusters. Below 3, or when all the rows behind
it [have the same outcome](../technical-reference/inference.md#rows-of-one-outcome-value), that estimate reports no
interval, and the other estimates of the fit keep theirs ([how the units are
counted](../technical-reference/structural-dynamic-effects.md#deciding-rows-and-clusters)).

For TMLE and `DRTMLE` (a TMLE variant whose interval aims to stay valid when one of the two models
is wrong), these rules also apply to each reported subgroup (stratum). Below the floor, the fit's
bootstrap is published as `bootstrap sd` and a percentile range, and its summary labels both as
diagnostics ([few clusters](../technical-reference/inference.md#few-clusters)).

[Flexible models and shared teams](../examples/cross-fitting.ipynb) compares the interval with
patients and with navigator teams as the units.

### Kinds of clusters the sample can miss

An interval with clusters describes a population of clusters: the average effect over the patients
of all the clinics that yours were drawn from. Suppose a treatment works in one clinic in ten. A
study of 26 clinics can include very few of those clinics, or none. The interval then comes out too
short and in the wrong place, and more patients in the same clinics do not help.

If your sample holds none of those clinics, nothing in the data can show it, because the effect
looks small and steady. If it holds one or two, they may stand out. So compare the effect between
your clinics, and treat a result that rests on one or two of them as a warning.

Every interval with clusters carries this condition, whatever its label, and the summary prints a
note under the table. (A fit with replicate weights does not: its survey design says which
population it describes.) For most estimates the note counts the clusters that could have shown such
a difference: those with observed outcomes, in the treatment group that has the fewest of them. From
that count it gives the share of the population that a kind of clinic can make up and still be absent
from 1 in 20 samples. With 26 clinics the share is 10.9%, with 60 it is 4.9%, and with 200 it is 1.5%.

That share is not a safe limit. A more common kind of clinic can be drawn, but too few times. The
note therefore also gives the lowest coverage measured in simulations where a tenth of the clusters
responded to treatment. Before you apply a result to a wider population, compare the clinics you
sampled with the ones you want to describe, by size, region, staffing or whatever could change the
effect. If some kinds are missing, report the result for clinics like those in the study.
[How the count is made](../technical-reference/inference.md#a-population-of-clusters) gives the
formula and the evidence.

### Treatment groups with few effective rows

When the model of who receives each treatment (the propensity model) puts a treatment group's
weight on a few rows, a TMLE interval for that group's mean, or for an effect that reads it, is
widened for the leverage of those rows and read from a t distribution. Below a floor of effective
rows the estimate is labelled `experimental` (`sparse_arm_plugin`), and the note under the table
says so.

An estimate whose weight is not one treatment group's, such as a learned rule, a stochastic policy,
or a plan's mean from an `LTMLE`, `SDR` or longitudinal `IPSI` fit, is not widened, but it takes the
same label below the floor. For the value of a learned rule on a cross-fitted fit, the rows counted
are all those whose treatment agrees with the rule. When a learned rule gives nearly every row the
same treatment, the summary warns that its value may be too high.

A survival or longitudinal `LTMLE` interval can be very wide when nobody who follows the plan has the
event at some visit. The fit reads the risk there as zero, but a few followers without an event say
little about the true risk. The interval therefore also reaches the risk that these followers could
hide, and the fit warns with their number at each such visit. [A node with no
event](../technical-reference/longitudinal-tmle.md#a-node-with-no-event) gives the rule.

A coefficient of an effect curve or of a marginal structural model has
[a widening of its own](conditional-effects.md#a-modifier-value-that-few-rows-have), for the rows
that share its modifier values. A fit with no count of those rows, such as one that estimates the
weights directly (`DirectRiesz`), takes the label too, and its note says that the count is missing.

The standard error of a learned rule's value also allows for the rule itself changing with the data
([what the interval allows for](learned-rules.md#what-the-interval-allows-for)).

TMLE also corrects for a treatment model that overstates a small chance of treatment. In a large
part of the sample where few people were treated, a penalized model tends to do that, and the
standard error then comes out too short. So the standard error, and only that, reads probabilities
adjusted to match the share of people treated. The estimate does not change.

The adjustment can also make an interval narrower. With many irrelevant covariates and a small
sample, the unadjusted standard error can be far too long. In one simulation of that kind (600 rows,
28 irrelevant covariates), the adjusted standard error was 5% to 7% too short, and 95% intervals
held the truth 92% to 93% of the time. DR-TMLE does not make the adjustment, because its own
correction terms already do that work.
`calibrate_propensity=False` switches the adjustment off, and the fit then reads `experimental`.

The widening and its floors were chosen on development simulations. A separate simulation study then
checked them, and an earlier version of it failed. That version asked that very few intervals carry
the label, also where the treatment is assigned by cluster. There about 3% of the ATE intervals and
6% of the intervals for the effect on the treated still carry it. The current version checks those
intervals directly, and passes.

Where the treatment is assigned by cluster, one cluster can
carry most of a group's weight. The interval is then labelled and wider, because few clusters
inform it: in the study, typically 1.7 to 3.3 times the uncorrected one. If one
cluster holds nearly the whole comparison group, the interval for the effect on the treated can still
be too short: in [another study](../technical-reference/method-evidence/clustered-arm-reference.md)
it held the truth 91% of the time.

Read an interval close to the floor with care. From the floor to
ten clusters, a 95% interval without the experimental label held the truth about 91% to 96% of the
time in the studies, depending on the fit. Below the floor it can hold the truth much less often, or
be withheld.
The interval for the effect
on the treated with three treatment groups is slightly narrow: its standard error is about 2% to 3%
too small.
[Arm leverage correction](../technical-reference/inference.md#arm-leverage-correction) gives the
factor, the floors and the limits of the study, and [Calibrated variance
propensity](../technical-reference/inference.md#calibrated-variance-propensity) gives the adjustment
and the fits it does not reach.

### Bands that cover several estimates at once

A fit that reports several estimates adds a simultaneous band by default. The band is built to cover
all the estimates at once in 95% of samples (at the default `alpha`), so it is wider than each
interval, and it prints as a "Simultaneous 95% bands" table. Use the band when you read several rows
together, for example when you pick the largest of several effects. Pass `simultaneous=False` to
turn it off; the continuous-dose example in [sensitivity analysis](sensitivity.md) does, because it
reads one estimate. The dose-response curve always reports its band and refuses `simultaneous=False`
([study route](../technical-reference/dose-response.md#study-route)).

Some fits build no band unless asked, and some build none at all, such as a clustered fit below 40
clusters, one that averages per-fold estimates, or a fit that withholds its interval;
`summary(detail="full")` then says why. [Evidence for the default
band](../technical-reference/inference.md#evidence-for-the-default-band) lists the fits that publish
no band, and [intervals and bands](settings.md#intervals-and-bands-inference) the settings that
change it.

By default, the band of a probability of a yes/no outcome is built on the log-odds scale, and the
band of a difference of two probabilities on a matching scale for the range -1 to 1, so its limits
stay inside the possible range and can sit unevenly around the estimate. The dose-response curve is
the exception: its band is built on the scale of the outcome itself, so a limit can fall below 0 or
above 1.

The band carries its own label in `result.simultaneous.support`, apart from the labels of the
intervals. `result.to_frame()` prints it in the `simultaneous_support` column, beside the band's
limits. A band reads `supported` only when a simulation study measured that band, with the same
settings, for that kind of fit. So the default band can read `experimental` while every interval
reads `supported`. The settings that build the band (`multiplier_kind`, `band_scale`,
`band_reference` and `n_multiplier`, which the [settings
reference](settings.md#intervals-and-bands-inference) describes) can change the band's label either
way. The label's reason names what was measured. [Simultaneous
bands](../technical-reference/inference.md#simultaneous-bands) states the rule.

For example, the default `TMLE()` fit for a yes/no treatment and a yes/no outcome pools
predictions from separate folds. The [band
study](../technical-reference/method-evidence/default-simultaneous-bands.md) used ten folds, and
the [five-fold study](../technical-reference/method-evidence/five-fold-cvtmle.md) used five. Both
checked 95% bands for exactly seven rows together (`ate`, `att`, `atc`, `ey1`, `ey0`,
`rr` and `or`). You can list them in any order. Keep the default band settings and use at
least 10,000 draws for that evidence to apply.

Adding the observed mean (`ey_obs`) makes the band `experimental` even if all eight intervals
read `supported`. The study also checked a band with three extra rows (`ey_obs`, `par` and
`paf`), but that fit used the same data to train the models and make predictions.

### Ratios, differences and tests of estimates

Two policies can give almost everyone the same treatment. Then a few outcomes can
decide the ratio. If everyone in that small group had the same outcome, a narrow
interval can be misleading. The interval can widen on one or both sides to allow
for what those few people did not show. For two fixed treatment arms, a risk ratio
can still give too narrow an interval when almost everyone has the outcome.

For a treatment given once, ask for the average treatment effect (`ATE`) to compare the
mean outcome if everyone got treatment 1 with the mean if everyone got 0. For a yes/no
outcome, that difference is the risk difference. If you already have a `CounterfactualMean()`
fit, use `ratio()` to compare the two risks without refitting.

Here `study` is the original study and `result` holds the two means. Use the treatment
group names from `result.estimates` and a positive risk in each group.

```python
import numpy as np
from cleverly import ATE
from cleverly.inference import Transform


def quotient(p):
    return p[0] / p[1]


def gradient(p):
    return np.array([1 / p[1], -p[0] / p[1] ** 2])


effect = study.estimate(ATE(reference=0), method=result.method)
names = ["ey[1]", "ey[0]"]
risk_ratio = result.ratio(*names)
ratio = result.contrast(quotient, names, gradient=gradient, scale="ratio")
logged = result.contrast(quotient, names, gradient=gradient, transform=Transform.log())
print(ratio.wald_test(null=1).pvalue, logged.wald_test(null=1).pvalue)
for estimate in (effect["ate"], risk_ratio, logged):
    print(estimate.psi, estimate.ci, estimate.support.label)
print(logged.support.reason)
```

The two custom calls use the same formula and its rates of change (`gradient`).
They give the same p-value when both test a ratio of 1. The built-in ratio
can give the same estimate and limits. The built-in ratio can read `supported`
when both inputs qualify and a study checked that comparison and interval for your fit.
The [in-sample](../technical-reference/method-evidence/canonical-point-treatment-tmle.md)
and [cross-fitted](../technical-reference/method-evidence/stacked-point-treatment-cv-tmle.md)
studies checked 95% intervals for risk and odds ratios on the log scale for binary outcomes.

Both custom contrasts read `experimental`. Different functions can give the same answer and
rate of change at the two fitted risks, yet differ on another sample. Naming the result
`rr`, supplying its derivative or choosing a log scale cannot establish which question it answers.
For example, the fraction of the treated risk above the untreated risk is a separate question,
even though you can calculate it from the risk ratio.

For a smooth function, the interval uses how much each row moves both estimates together. A difference of two
bounded means can use their component intervals. A transformed contrast builds the interval
on the chosen scale and maps the limits back. With clusters, a contrast takes the smallest
available degrees of freedom from its inputs and any applicable
[cap](../technical-reference/inference.md#arm-leverage-correction). A contrast has no band of
its own. If an input has no interval, the contrast also refuses `ci` except for the
[direct difference of two risks](#when-one-treatment-group-has-just-one-outcome-value)
when the fit can account for the missing variation.

Use `risk_ratio.wald_test(null=1.5)` to test a risk ratio of 1.5. In the formula for a
transformed interval, $q$ is the critical value from the normal or t distribution.

| call | what it reports | the null it tests by default |
| --- | --- | --- |
| `result.ratio(a, b)` | $\psi_a / \psi_b$, interval on the log scale, widened for shared rows | 1 |
| `result.ratio(a, b, kind="or")` | the ratio of the two odds. The outcome must be binary | 1 |
| `estimate.wald_test(null=c)` | the Wald statistic and its two-sided p-value at $c$ | the scale's default: 0, or 1 for a ratio |
| `result.contrast(fn, names, transform=f)` | $fn$ of the estimates, with limits mapped back through the inverse of $f$, allowing for shared rows | $f(0)$, so pass `wald_test(null=...)` when 0 is outside the domain of $f$ |

By default, `contrast` tests against 0. The log is undefined there, so use
`logged.wald_test(null=1)` for the transformed example. With `scale="ratio"`, the default
null is already 1.

[Transformed parameters](../technical-reference/inference.md#transformed-parameters) gives the
arithmetic.

### Bootstrap a fit over time

Pass `n_bootstrap=` to refit the whole estimator on resamples. Each estimate then carries a
percentile interval beside its influence-curve interval.
[The full-refit bootstrap](../technical-reference/longitudinal-tmle.md#the-full-refit-bootstrap)
states what each replicate resamples and refits. Check the [percentile interval's own
label](#change-the-level-or-add-a-bootstrap) even when the usual interval reads `supported`.

On a clustered fit, an estimate with fewer clusters than its interval floor prints a
`bootstrap SD (diagnostic)` column and a percentile range, both diagnostics.
[Clustered units and survey weights](longitudinal.md#clustered-units-and-survey-weights) gives the floors for a fit
like the one there and links the full table. At or above the floor the bootstrap prints a percentile
interval under the experimental label. The [cluster bootstrap study](../technical-reference/method-evidence/full-refit-bootstrap-and-derived-contrasts.md)
found that the interval for the difference between plans missed its coverage target.

Three registered studies measured this feature at three to five decisions: [binary `LTMLE`](../technical-reference/method-evidence/long-horizon-longitudinal-tmle.md), [three-level `LTMLE`](../technical-reference/method-evidence/long-horizon-categorical-longitudinal-tmle.md) and [`SDR`](../technical-reference/method-evidence/long-horizon-sequentially-doubly-robust-estimation.md).
The BCa interval and bootstrap band have separate labels under `G46`. A fit outside those rows prints `experimental`, and the label makes no coverage claim.

Use the refit bootstrap for `LTMLE` or `SDR` when few units follow a regimen, or when the
influence curve has heavy tails. The Wald interval reads its variance from those few rows. The
interval then under-covers, because the variance estimate is noisy and the sampling distribution is
skewed.

A Wald fit warns with `SparseInfluenceWarning` when this happens. A fit with a percentile
bootstrap warns too, because the percentile interval keeps the skew. A fit with BCa does not warn.
The bootstrap is opt in. A fit never turns it on.

A study fit computes each plan's estimate and each difference between plans, then reports only the
ones you asked for, and it checks all of them for this warning. So a fit of the differences
(`RegimeContrast`) can warn about one plan's estimate, which its table does not show. The warning
then says so, and names each reported difference whose interval is built from that estimate's
interval. It does not name a restricted mean that adds up the flagged estimate.

A policy that shifts a continuous dose needs another interval, because the bootstrap does not
help there. [When few customers carry the interval](longitudinal-plans.md#when-few-customers-carry-the-interval)
gives it.

| option | what it does | label today |
| --- | --- | --- |
| `n_bootstrap=B` | refits the whole estimator on `B` resamples and attaches an interval to each estimate | `supported` only for a covered fit, otherwise `experimental` |
| `bootstrap_interval="percentile"` | takes the quantiles of the usable draws. This is the default | a covered fit also needs [200 usable refits out of 200 at 95%](#change-the-level-or-add-a-bootstrap) |
| `bootstrap_interval="bca"` | reads bias-corrected and accelerated limits from the draws. It needs `n_bootstrap` | `supported` for a single-fold fit that matches a long-horizon row, within the limits below, otherwise `experimental` |
| `simultaneous=True` | adds a studentized bootstrap sup-t band to the fit, for two or more estimates | `supported` for a three-level `LTMLE` fit at five decisions that matches `G46.tmle.categorical_k5`, otherwise `experimental` |
| `variance="policy_weighted"` | for a continuous-dose policy, reports the larger of the usual standard error and one read at each row's policy dose. Not combined with `n_bootstrap` | `supported` where a support row licenses it ([policy-weighted variance study](../technical-reference/method-evidence/mtp-policy-variance.md)), otherwise `experimental` |
| `result.diagnostics.influence()` | reports how few rows carry each influence curve. Call it directly: `run_all()` does not include it | a diagnostic, with no label |

The BCa label checks the plan family of the fit, and that the study gated the BCa interval of the
quantity you read. It does not check $n$. For the outcome models of a fit without cross-fitting it
checks two things: that each is a simple enough model, not a forest or boosted trees, and that it has
[enough rows and events for its columns](longitudinal-plans.md#count-the-rows-behind-each-plan).
The long-horizon studies gate the BCa interval at $n$ from 4,000 to 128,000, and the first note of
each row lists its sizes. At three and four decisions, BCa is `supported` for static and dynamic
plans only. A known stochastic policy at those decisions reads `experimental`.

`LTMLE` and `SDR` take each of these options, and `IPSI` takes all of them except `variance`.
`CausalStudy.estimate()` takes the same keywords and passes them to its estimator, with
`cross_fit=False` in place of `n_folds=1`.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_longitudinal
from cleverly.longitudinal import LTMLE

frame, _ = make_longitudinal(n=300, seed=0)
result = LTMLE(
    {"always": 1, "never": 0},
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    censoring_learner=LogisticRegression(max_iter=1000),
    n_folds=1,
    n_bootstrap=20,
    bootstrap_interval="bca",
    simultaneous=True,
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
print(result.bootstrap_band.critical_value)
```

The example uses 20 resamples to run fast. Use at least 199 in an analysis. With `B` resamples a
BCa limit is an order statistic of the draws, so a small `B` gives a coarse limit.

To see whether the resampled estimates look normal, plot them:

```python
import cleverly.plotting

fig = cleverly.plotting.bootstrap(result, name="ate_regimen[never vs always]")
```

The histogram shows the 20 resampled differences, the curve is a normal density with their mean
and spread for comparison, and the vertical lines mark the reported estimate and the BCa limits.
When the draws sit off-centre around the estimate or trail off to one side, the BCa limits move
away from the percentile limits, as "Percentile or BCa" explains.

**Percentile or BCa.** The percentile interval takes the 2.5% and 97.5% quantiles of the draws. It
assumes the draws are symmetric about the estimate. The BCa interval shifts both limits by a bias
correction, from the share of draws below the estimate, and by an acceleration, from the skew of
the influence curve. Choose BCa when `diagnostics.influence()` reports a large skewness. For a
symmetric curve the two intervals are close.

**The sup-t band.** Pass `simultaneous=True` with `n_bootstrap` to get `result.bootstrap_band`.
Each replicate records its own standard error. The band takes the largest studentized deviation
across the estimates in each replicate. Its critical value is a high order statistic of those
maxima. When too many replicates give an estimate a standard error of zero, as a small sample with
few early events can, the fit warns and `result.bootstrap_band` is `None`.

The band is $\hat\psi_j \pm c^* \widehat{SE}_j$ for each estimate. The multiplier band in
`result.simultaneous` does not change. The summary lists both. A `CausalStudy` fit computes each
plan's estimate and each difference, and its band covers only the estimates its table reports: a
fit of the differences (`RegimeContrast`) bands the differences, and a fit of the plans' estimates
(`RegimeMean`) bands those estimates. When the fit computed more than its table reports, the band
reads `experimental`, because no simulation study measures a band over part of what the fit
computed.

**The influence report.** `result.diagnostics.influence()` returns one row for each estimate.

| column | meaning |
| --- | --- |
| `kish` | the effective number of rows that carry the curve, $n / \hat\kappa$. With `id=` the unit is the cluster, and $n$ counts clusters |
| `skewness`, `kurtosis` | the third and fourth standardized moments of the curve. A normal curve has kurtosis 3 |
| `variance_rel_sd` | the relative standard deviation of the variance estimate |
| `edgeworth_loss` | the Wald coverage shortfall that the second-order Edgeworth term predicts. A positive value is a loss and a negative value is a predicted excess. The flag does not read this column |
| `bca_z0`, `bca_acceleration` | the BCa bias correction and acceleration. They are `nan` without a bootstrap |

The warning fires when `variance_rel_sd` is above 0.125, which is close to a Kish count of 64. The
warning lists the relative SD of each flagged row, with its Kish count and Edgeworth loss. A
flagged row can show a negative loss, because the skew term can predict an excess while the noisy
variance estimate still triggers the flag. The
pilot runs set that threshold, so it is not a pre-registered rule.
A cross-fitted fit, a hazard-model fit and an isotonic fit warn too, but the message does not
advise the bootstrap. For the cross-fitted fit the bootstrap over-covers, and the roadmap owner
`X20-bootstrap` in the roadmap holds that result.

To see how few rows carry the standard error, plot the influence values:

```python
fig = cleverly.plotting.influence(result, name="ate_regimen[never vs always]")
```

The plot ranks the rows by how much each one moves the estimate and draws the share of the
variance that the top rows carry. A curve on the diagonal means every row counts equally, and a
steep rise means a few rows carry the interval. `cleverly.plotting.notes(fig)` gives the Kish
count, the effective number of rows.

**Cost.** Each resample refits every nuisance. A fit of 64,000 rows and five decisions takes about
0.2 seconds for each resample on the fast path, a development measurement that no committed
artifact records yet. The long-horizon studies declare `B = 199`, so one such fit costs about 40 seconds of
bootstrap time.

The fast path fits the distinct rows with the resample counts as weights. It
applies to an in-sample, unclustered, unweighted fit with declared treatment and censoring
mechanisms, categorical treatment, and learners that declare `frequency_exact`. Any other fit
refits each materialized resample, which costs much more. Set `n_jobs` to run resamples in
parallel.

**Evidence.** The three long-horizon studies fit the bootstrap with `B = 199`. Each study gates a BCa interval only where its Wald interval does not gate, that is where $n$ is below twice the exact-law tail size. The three-level `LTMLE` study gates the sup-t band over six plans at five decisions.

The `SDR` bootstrap band, the cross-fitted bootstrap and an MSM fit stay `experimental`. The R packages `ltmle` and `lmtp` give the same estimates and standard errors as `cleverly`, to within $10^{-6}$, on the cells the studies compare exactly. Neither package fits a bootstrap, so the BCa interval and the band are checked against the known truth only. No study gates the warning threshold.

### Bootstrap a time-to-event fit

Pass `n_bootstrap=` to refit the whole estimator on resamples of the data. Each estimate then
carries a percentile interval beside its usual interval. The example fits the risk of an event by
two time points under a treatment decided at each one, the panel of [treatments over time with an
event outcome](survival.md#treatments-over-time-with-an-event-outcome).

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.datasets import make_longitudinal_survival

panel, _ = make_longitudinal_survival(n=2_000, seed=12)
panel_study = CausalStudy(
    panel,
    design=LongitudinalTreatment(
        outcome=("Y1", "Y2"),
        treatment=("A1", "A2"),
        baseline=("W1", "W2"),
        time_varying=((), ("L2",)),
        censoring=("C1", "C2"),
    ),
)
bootstrapped = panel_study.estimate(
    RegimeMean({"always": 1, "never": 0}, horizons=(1, 2)),
    outcome_learner=LinearRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    n_bootstrap=200,
    random_state=0,
)
print(bootstrapped.summary())
```

With these discrete times, a failed refit triggers a warning and drops out without a redraw.
If every refit fails, the fit stops with an error. A refit can also succeed but lack a finite
value for one estimate. The percentile limits use the finite values left for that estimate,
which can leave out the hardest cases. With fewer than two, there are no limits.

`ratio` and `rmst` use the same resamples as their inputs. Check the
[usable count](reading-output.md#read-the-support-label) for the result as well as each input.
A missing input or an undefined ratio makes that percentile interval `experimental`.
Report the usual interval
as the main result. When the fit warns with `SparseInfluenceWarning` that an estimate rests on
few people, show the bootstrap interval beside it.

A fit with exact times, `grid="continuous"`, takes `n_bootstrap=` too. Each resample refits every
model and the risks, so it costs about as long as the fit itself. A person drawn twice into a
resample stays in one group when the fit splits the rows to fit predictions on the other rows, so
a copy never predicts its twin. The bootstrap interval of each risk sits in `estimate.bootstrap`
and in the `bootstrap_ci_lower` and `bootstrap_ci_upper` columns of `result.to_frame()`;
`bootstrap_interval="bca"` gives the BCa interval, which corrects the
percentile interval for skew. If more than 1% of the refits fail, the fit warns, drops every
bootstrap interval and keeps the usual ones. Below that share the bootstrap intervals use only the
refits that worked, without a warning; the summary's bootstrap note gives the count, and
`result.bootstrap_failures` says why the others failed.

On these fits the bootstrap interval always reads
`experimental`. With the default cross-fitting no theory yet shows that the bootstrap is valid,
and for a fit without cross-fitting the conditions of the theory that would cover it have not
yet been checked. [The full-refit bootstrap](../technical-reference/continuous-time-survival.md#the-full-refit-bootstrap)
gives both reasons. A [simulation
study](../technical-reference/method-evidence/continuous-survival-bootstrap.md) of fits without
cross-fitting, on one simulated population of 1,000 patients with two events, found the
percentile interval covering 94% to 95% of the time, as often as the usual interval of the same
fits. A [second study](../technical-reference/method-evidence/continuous-survival-bootstrap-cross-fitted.md)
of the default cross-fitted fits on the same population found it covering 93% to 96% of the time,
close to the usual interval. The label waits on the theory, not on more simulation.

:::{dropdown} Details: which bootstrap fits a study covers
For the discrete-time fits of the earlier sections, the registered study covers an in-sample,
single-cause survival fit on the wide layout with one
treatment decision at each time point, static plans, and no weights, measured with correctly
specified cell-mean models on finite binary laws at $n = 1000$. The two-sided 95% percentile
interval also needs 200 requested refits with no failures and 200 finite estimates.
A `TimeToEvent` fit, whose one
treatment is held over the time points, and a competing-risk fit print an experimental bootstrap. A fit with fewer clusters than its floor (groups such as care teams whose members' outcomes move
together; the floor is 20 for most longitudinal fits) prints its bootstrap standard deviation and percentile range as diagnostics.
[The full-refit bootstrap](../technical-reference/longitudinal-tmle.md#the-full-refit-bootstrap)
states what each resample redraws and refits, and
[Bootstrap for sparse regimens](#bootstrap-a-fit-over-time) covers the BCa
interval and the band for plans that few people follow.
:::
