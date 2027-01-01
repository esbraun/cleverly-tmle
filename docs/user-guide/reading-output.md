# Read cleverly's output

Every tutorial prints the same three kinds of output: the study description, the summary of the
causal question, and the summary of an estimate. This page reads each one, and the support label
that says whether a simulation study has checked an estimate's interval.
[Confidence intervals](inference.md) covers how the intervals are built, and [use and save a
result](results-assessment.md) covers the result object in code.

## The study description

A study description writes down the study you would run if you could assign the treatment
yourself: who is in it, when follow-up starts, what is compared, and what is measured. `cleverly`
stores it as a `StudyProtocol` and prints one line for each field. You write every field in your
own words; `cleverly` records them with the result and does not check them against the data.

```python
from cleverly import StudyProtocol

protocol = StudyProtocol(
    target_population="Adults discharged home from a participating hospital",
    eligibility=["Age 18 or older", "Discharged alive"],
    time_zero="Hospital discharge, before the navigation offer",
    treatment_strategies=["Offer navigation", "Usual discharge support"],
    treatment_versions=["Two navigator calls within 30 days", "No navigator calls"],
    outcome="Readmission within 30 days",
    horizon="30 days after discharge",
    intercurrent_event_handling=["Treat death before readmission as a competing event"],
    interference_unit="Individual patient",
    assumption_rationale=["The recorded baseline variables cover the common causes"],
)
print("\n".join(protocol.summary_lines()))
print(protocol.fingerprint)
```

| printed label | what it records |
| --- | --- |
| Population | the people the answer applies to |
| Eligibility | who enters the study |
| Follow-up starts | time zero: the moment that lines up eligibility, the treatment decision and the start of follow-up. Only information recorded before it should be adjusted for, that is, used to compare like with like |
| Strategies | the treatment plans compared, such as offering a program or not |
| Versions | what each plan delivers in practice, in the same order as the plans |
| Outcome and Horizon | what is measured, and by when |
| Intercurrent events | what to do about events after time zero that change what the outcome means, such as death before readmission or leaving the health plan (see below) |
| Interference unit | the unit within which one person's treatment may change another's outcome. "Individual patient" says that no patient's treatment affects another patient |
| Rationale | why you believe the conditions for a causal answer, listed under "The causal question" below, hold in this study |

The `fingerprint` is a short code computed from every field. Each result keeps the fingerprint of
the description it was fitted under. Different fingerprints mean the descriptions differ in at least
one field, even a reworded rationale, so compare the printed fields before you compare the numbers.

### Intercurrent events

An intercurrent event happens after time zero and changes what the outcome means. Each way of
handling one asks a different question, and a tutorial names the composite or hypothetical
strategy in parentheses where it uses one.

| strategy | what it does | example |
| --- | --- | --- |
| treatment policy | use the outcome whatever happened in between | analyze the offer regardless of how many contacts the patient completed |
| composite | fold the event into the outcome | score death before day 30 as the worst transition score |
| competing event | report each event as it happens in the real world, with the other events left as they are | readmission and death, where a patient who dies can no longer be readmitted |
| hypothetical | ask what would have happened had the event not occurred | the readmission risk had every patient stayed enrolled, or had death been prevented |

A hypothetical strategy needs extra conditions, because the data never show the world it
describes: whether the event happens must depend only on what was recorded before it, and every
kind of person must have had a real chance of avoiding it. `cleverly` cannot check either one.
Censoring columns on the design already ask the "had everyone stayed in follow-up" question, and
`eliminate=` on the design, such as `TimeToEvent(..., eliminate=["death"])`, asks "had death been
prevented". [Time-to-event outcomes](survival.md) shows how to ask each of
the event questions.

## The causal question

Run `effect = study.identify(question)` to check that the design can pose the question.
Then run `print(effect.summary())` before fitting a model. A causal answer still depends
on the listed conditions. The heading names the question with a short code in brackets, such as
`Causal question (ate)` for an average effect or `(ey_regime)` for the mean outcome under each
treatment plan over time.

| part | what to read |
| --- | --- |
| Question, Outcome, Treatment, Adjusted for (Baseline over time) | the question in words and the role of each column. Check that every adjusted-for column was recorded before the treatment |
| Answered by | how the data answer the question. "adjusting for covariates" means comparing people with the same recorded characteristics; "adjusting for history" does the same at each treatment time, using everything recorded up to then; "randomized assignment" uses the recorded chances of a randomized treatment |
| What each treatment time adjusts for | for a treatment given more than once, the columns each decision is compared within |
| Conditions the answer rests on | each condition in plain words, and in the `checkable` column whether the data can check it. `no` means only your knowledge of the study can support it; `partly` means a check after the fit can find a problem but cannot prove the condition |
| Methods | the estimators that can fit this question, by the name you pass as `method=` |

The Methods table shows `method` and `name`. Notes give the settings some methods need
and count the methods that cannot fit. Run `print(effect.summary(detail="full"))` to read
each reason under “Why a method does not fit”.

For all methods, run `print(effect.available_methods().summary())`. In “Estimation methods”,
the `fits` column reads `yes, see note` when you need to change a setting. On the
[quickstart](../getting-started/quickstart.md) score, TMLE needs known outcome limits
(`q_bounds=(lower, upper)`) or a fit without cross-fitting (`cross_fit=False`).

The tutorials use `tmle`, targeted maximum likelihood
estimation. It fits a model of the outcome and a model of who got the treatment, then corrects the
outcome model's estimate with the treatment model. Its interval is valid when both models
predict well, and its estimate stays unbiased in large samples if either model is right. Start
with `tmle`. The others answer special situations, such as a treatment model that a strong
predictor makes extreme (`collaborative_tmle`); the
[examples index](../examples/index.md#find-the-example-for-your-problem) groups the examples by
situation, and its topic pages match each situation to its example.

## The estimate

An estimate summary has a header that repeats the question and the fitted models, a table of
estimates, a table that says what each row estimates, and numbered warnings and notes.

### Reading a summary

The [quickstart](../getting-started/quickstart.md) fit asks how much a care-navigation offer
(the treatment) changes patients' transition score (the outcome), and prints this:

```text
                            Effect estimate (TMLE)
==============================================================================
Question:      average effect of        Rows:                            2,000
               transition_navigation    Treated share:                   0.506
               on transition_score (1   Out-of-fold predictions:            no
               compared with 0)         Outcome model:       linear regression
Outcome:       transition_score         Treatment model:   logistic regression
               (continuous)             Probability limits:  [0.01471, 0.9853]
Adjusted for:  discharge_risk,
               prior_utilization,
               medication_burden, age
Method:        targeted maximum
               likelihood (TMLE)
==============================================================================
      estimate   std. error           95% CI    p-value   support
------------------------------------------------------------------------------
ate      1.513        0.046   [1.422, 1.604]    <0.0001   experimental
==============================================================================
Notes:
[1] This fit has a feature the validation study of its kind does not cover, so
    cleverly marks ate experimental. ate: No outcome bounds were declared.
    Rare costs or other extreme outcomes may be absent from this sample. The
    interval can miss the target even when observed skew is small. Check the
    outcome tails against independent evidence before relying on this
    interval. The numbers are computed as for a validated fit; read the
    interval with more caution. The full summary gives the reason.
[2] The interval of ate is widened on the side where a skewed outcome makes
    misses more likely, so it need not be centred on the estimate. Its t
    distribution has 250 or more degrees of freedom, so it is close to the
    normal one. The p-value is the level at which the interval would just
    reach the null value.
```

The row `ate` is the average treatment effect: the change in the mean score if every patient got the
offer, compared with no patient. The `estimate` is on the scale of the outcome, here score points.
The `std. error` measures how much the estimate would move from sample to sample, and the `p-value`
tests whether the effect is zero. The `95% CI` is the 95% confidence interval: a range built so
that, if the analysis were repeated on many new samples, about 95 in 100 such ranges would contain
the true effect. This approximation needs accurate enough models and enough data
to represent extreme scores.

In words a manager can follow: offering navigation raised the mean score by about 1.5 points, and
the experimental interval runs from 1.42 to 1.60 points. That sentence is causal only if
the adjusted covariates include everything that drove both the offer and the score, and no data can
check that. [Sensitivity analysis](sensitivity.md) asks how strong a missing one would have to be.

The header records the question and how it was fitted. The fit uses two models: the
outcome model predicts the score from the offer and the covariates, and the treatment model predicts
each patient's chance of the offer from the covariates. The method, targeted maximum likelihood
estimation (TMLE), starts from the outcome model's predictions and adds a correction step that uses
the treatment model to remove most of the bias the outcome model leaves, when the treatment model is
close to right. The correction weights each patient by one over their predicted chance of the option
they got.

`Out-of-fold predictions: no` means both models were fitted and scored on every row
(`cross_fit=False`). That is sound for simple models like these linear and logistic regressions
while they stay narrow: at most one column in the outcome model for every 50 rows and, for a
yes-or-no outcome, for every 12.5 events (or non-events, if they are rarer). A wider model
partly fits the noise in its own rows, so its errors look smaller than they are and the interval
comes out too narrow. The estimate then reads `experimental`, and the reason gives both counts. A
treatment decided more than once has [fewer rows to count](longitudinal-plans.md#count-the-rows-behind-each-plan).

With flexible models, such as random forests, boosting or the default library, fitting on
every row can make the interval too narrow, so the estimate then reads `experimental`. For those, keep the default,
cross-fitting: each row's predictions come from models trained without that row, like out-of-fold
predictions in cross-validation. A cross-fitted continuous outcome needs the range its values can
take by how it is measured, such as `q_bounds=(0, 100)` for a 0-to-100 score, passed to
`estimate()`. The quickstart's score has no such range, so fitting on every row with simple models
is its only route ([quickstart, on your own data](../getting-started/quickstart.md)).

The `Probability limits` cap each predicted chance, so that no patient gets an extreme weight. When
the cap changes some patients' weights, a note says so; no such note prints here, so the cap changed
no patient.

Numbered notes follow the table, and they appear only when something changes how to read a number,
with any warning first. The quickstart's first note explains why the interval is experimental.
The second describes how skew affects its width. A note can also say that a row has no interval
and why: where the effective number of clusters is the reason, the note gives that number. On the value
of the best possible rule, a note gives what the interval adds for the gap between the learned rules
and the best rule, and the share of rows that are unsettled: the folds disagree so much there that
the rule could go either way ([learned rules](learned-rules.md#learned-treatment-rules)). A `df`
column on an effect curve's coefficients means that few rows or clusters decide one of them
([how the interval changes](conditional-effects.md#a-modifier-value-that-few-rows-have)).
`summary(detail="full")` adds the assumptions under which the effect can be read as caused by the
treatment, one per line, and the settings that change how to read the numbers, such as the limits on
predicted chances and how many patients reached them.

### Row names

Each row's name reads as follows.

```text
ate_regimen[always vs never, readmission @ t=2]
 |    |       |                 |           |
 |    |       plans compared    cause       time point
 |    kind of plan
 what is estimated
```

| part | values you will meet |
| --- | --- |
| what is estimated | `ey`: the mean outcome under one plan (`ey1` and `ey0` for a yes-or-no treatment). `ate`: the difference between two plans, the first named minus the reference named after `vs`. `att` and `atc`: the effect among the treated and among the untreated. `risk`: the chance of the event by a time. `cif`: the cumulative incidence, the chance that one cause happens first by a time when other events compete. `rr` and `or`: the risk ratio and the odds ratio |
| kind of plan | none for one treatment given once at fixed levels, such as `ate`, or `ey[high]` with several levels. `regime`: a rule for one treatment given once, such as offering only to high-risk patients. `regimen`: a plan over time, or a baseline treatment held over follow-up. The question summary of a plan over time is headed `ey_regime` even though its rows say `regimen`. `policy`: a change to each person's dose. `ipsi`: a change to each person's odds of treatment. Other names, such as `ey_learned_rule`, follow the same pattern |
| inside the brackets | the plan or plans, named as in your code; a cause when several events compete; and `t=`, the position of the time point: on a grid of check days 30, 60 and 90, `t=2` is day 60 |

The "What each row estimates" table under the estimates spells out every row name in words, such
as "probability of readmission by time 2 if every unit followed plan always". Read that table
whenever a name in your output is unfamiliar. A `TimeToEvent` result also reports the actual grid
time in the `time` column of `curve()` and `to_frame()`.

[One treatment, one outcome](../examples/point-treatment-tmle.ipynb) prints a full summary and explains
it line by line.

### Labels, warnings and notes

If the control group costs nothing by design, the treated mean and the average effect
are equal. Use the treated mean's interval if the fit reports one. A sample with zero
control costs alone cannot justify this step. See [rare outcomes](inference.md#when-rare-outcomes-are-missing).

A `support` column appears when an estimate is `experimental`, and a note below the table says
why. [Read the support label](#read-the-support-label) explains the two labels.

The word "licenses" in a warning means "covers". For example, the E-value says how strongly a
missing confounder would need to be tied to both the treatment and the outcome, if the two links
were equally strong, to explain the effect away, and its "limit" version does the same for the end
of the confidence interval nearer no effect. "No validation study licenses the E-value of the limit"
means no study covers that number. You can still report it, with a plain caveat such as "this
E-value describes this sample; no simulation study has checked it for this kind of analysis".

On a fit without clusters a note often says that an interval need not be centred on the estimate:
it was built on the log-odds scale of a proportion, from two proportions' intervals, or widened on
the side where a skewed outcome or a few heavily weighted rows make misses more likely
([confidence intervals](inference.md#confidence-intervals-the-bootstrap-and-bands)).
For a [learned treatment rule](learned-rules.md#what-the-interval-allows-for), a note gives the
standard error without its allowance for rules that change with the data, and another says when the
rule gave every row the same treatment as the plan it is compared with.

Other notes appear only when something changes how to read a number: for example, that a model was
fitted and scored on the same rows, that a cap on extreme weights (the inverse chances of treatment that the correction step uses) changed
some people's weights, or that an
estimate's interval leans on few rows (`SparseInfluenceWarning`).

### Read the support label

Every estimate carries a support label, `supported` or `experimental`. For intervals it says whether
simulation evidence applies under the stated conditions. Coverage is
the share of intervals that hold the true value across many simulated data sets; a 95% interval
should cover about 95% of the time. The package keeps a fixed list of the setups its simulation
studies checked, each one a combination of method, kind of treatment and data, and question. You do
not request the label, and no argument turns it off.

A `supported` label means that a simulation study checked this estimate in a setup like your fit and
passed. The
label names the study, and `result["ate"].support.limits` lists any conditions the study set, such
as the smallest number of rows. Limits may also say which models the study used, as information
about the study, not as a condition on your fit.

An `experimental` label means that the package computes the estimate but makes no coverage claim: no
study checked this setup, or a stated condition applies, such as too few clusters (groups of related
rows), fewer clusters than the study drew, clusters more unequal in size than the study drew
(one cluster much larger than the rest; a study run on equal clusters covers only equal
clusters), a number of cross-fitting folds the study did not cover, or a correction step that stopped before it solved its equation (`result.diagnostics.score_equations()`
fails). The label carries the reason. A label belongs to one estimate, so one fit can hold both. On a
risk curve, the study may have measured
[some of the fit's estimates and not others](#why-a-difference-can-be-supported-and-its-risks-not).

For a difference between policies, read the reason before interpreting the interval.
The fit can [flag the difference](inference.md#when-a-policy-difference-gets-a-flag)
when few people who matter most to the comparison show both outcomes.
A median over repeated splits includes each split's own variance. A flag warns
that few outcomes decide the comparison, even after the interval widens.

The quickstart's `ate` reads `experimental` because the score has
[no declared bounds](inference.md#when-rare-outcomes-are-missing).

The number of folds counts because it sets how many rows each model learns from. With the default
report, where all held-out rows are corrected together, a fit needs at least as many folds as the
study used. More folds are fine: each model then learns from more rows. Two settings need the
study's number exactly: `fold_evaluation=True`, which scores each fold on its own, and `repeats=`,
which splits the data several times. cleverly reads the number of folds the split really has, which
is lower than you asked for when there are few groups of related rows. Most studies used 10 folds,
the default, so a fit with 5 or fewer often reads `experimental`, and the reason gives both numbers.
[The technical
reference](../technical-reference/cv-tmle.md#the-fold-count-in-the-support-label) gives the rule for
each setting.

The main estimators refuse a single split into two, three or four folds. With two, each model learns
from half the rows, and the answer can
move a lot with the random seed that draws the split, which the interval does not show. In a
[study of samples of 500](../technical-reference/cv-tmle.md#one-split-of-two-folds), such intervals
covered the truth less often than ten-fold ones, while five folds did about as well as ten. Keep the
default of ten when you can.

For example, the [derivative collaborative TMLE study](../technical-reference/method-evidence/ctmle-derivative.md#theory-properties)
checked the average treatment effect with two treatment options. With three options it checked
only the second minus the first, in the order the fit uses. If the order is 0, 1, 2, the
difference in risk between 1 and 0 can be `supported` while 2 versus 0 is `experimental`.
Adding each option's risk, a risk ratio or an odds ratio leaves the difference's label
unchanged. Those extra estimates are `experimental`.

Check the note for a second reason. If [too few observations carry most of the weight](../technical-reference/inference.md#arm-leverage-correction)
for either option, the interval for the difference is `experimental` even when the study
checked that comparison.

Read a bootstrap interval's own label in `estimate.bootstrap.support.label`.
For a [two-sided percentile interval](../technical-reference/inference.md#bootstrap), a covered fit
also needs 95% confidence and 200 usable refits out of exactly 200 requested.
Compare `bootstrap_n_usable` with `bootstrap_n_requested` in `result.to_frame()`.
Even if `bootstrap_n_failed` is zero, a refit can lack a finite value for this estimate.
Read `bootstrap_support_reason` for the explanation.

An `experimental` bootstrap can still show an interval beside a `supported` usual interval.
If the table says `percentile range (diagnostic)`, use the range to describe how much the
refits vary. It gives no confidence limits for the effect.

You choose and [validate the models](../technical-reference/nuisance-learners.md#checks-of-one-fits-learners)
for the outcome and treatment. A `supported` label does not certify them. The interval assumes
their predictions get close to the truth fast enough as the sample grows.
The reason of a `supported` interval from most methods says so and points to `result.assess()`,
whose checks include how well those models predict rows they were not fitted on. A model that
predicts poorly can make a `supported` interval wrong. [Choosing and checking
learners](methods-learners.md#choosing-and-checking-learners) lists the checks.

An `experimental` label does not mean the estimate is wrong. Report the reason
alongside the interval. For example, "A study measured this method on a bounded score.
For our costs, the sample might omit rare large payments." [Run a coverage study of your
own setup](inference.md#run-a-coverage-study-of-your-own-setup) shows how to check it yourself. A `supported`
label says how the interval behaved in simulations; it does not show that the effect is causal.

Read the label with `result["ate"].support.label`, or in the `support` column of
`result.to_frame()`. The summary adds a `support` column when any estimate is experimental.
Even a supported interval can carry a note about what it assumes: the possible outcome values, or,
with clusters, that the sample holds enough of [every kind of cluster that
matters](inference.md#kinds-of-clusters-the-sample-can-miss). [Where the label appears](#where-the-label-appears) lists every place, and the
[validation grid](../technical-reference/method-evidence/validation-grid.md) lists the studies
behind the labels.

## Go deeper

### Where the label appears

| place | what it shows |
| --- | --- |
| `repr(estimate)` | `experimental` for an experimental estimate and a short reminder of a condition: `binary only`, `true bounds` or `rare costs` for the outcome, `see cluster note` for an interval with clusters, and `one-sided rule` or `one treatment for all` for the value of the best rule |
| `result.summary()` | a `support` column, only when an estimate is experimental, and an `experimental` note below the table that says in plain words why. `summary(detail="full")` prints each reason under Settings. With clusters, a `cluster_population` note gives the number of clusters behind each interval. For a learned plan, the note about dependence between folds gives the standard error without that addition when it increases the interval. For a learned rule that gives nearly every row the same treatment, a `one_sided_rule` warning says that its value may look too good, and a `one_treatment_rule` note marks a rule that treats all rows alike |
| `estimate.support` | a `Support` record with `label`, `reason`, `evidence`, `row` (the support entry) and `limits` |
| `estimate.to_dict()` and `result.to_frame()` | `support` on every row. An experimental row adds `support_reason` and `support_evidence`. A supported row with a condition on the outcome, on the clusters or on a rule the fit learned also includes `support_reason`. A row with limits adds `support_limits` |
| `estimate.bootstrap.support` and `bootstrap_support` | the label of the percentile interval, which a support entry can cover apart from the usual interval built from the standard error (the Wald interval) |
| `result.simultaneous.support` | the label of the band that covers several estimates at once. It can read `experimental` where every estimate reads `supported` |
| `simultaneous_support` in `result.to_frame()`, `band_support` in the dose-response table, `curve()` tables and `TargetingCurve.to_frame()` | the same band label, beside the band's limits. `_reason`, `_evidence` and `_limits` columns follow it |
| `result.config.support_key` | the key that matched the fit to a support entry. `result.save()` and `cleverly.load()` keep it with every label |

The `evidence` of a `supported` estimate holds the short names of its studies. The `evidence` of an
experimental estimate can hold the ids of the [roadmap](../roadmap.md) items, such as `X54`, that would
supply the missing evidence. Read `estimate.support.row` to see the matched entry. In the quickstart
it is `T01.continuous`, and `estimate.support.reason` explains why the study does not settle
whether the interval covers the effect for a score with no declared range.

### Why a difference can be supported and its risks not

A fit with several treatment decisions, or of [event risks over time](survival.md), reports each
plan's result and the difference between plans, at every check time. Many simulation studies
measured only some of these, often the difference at the last check. On such a fit the difference
reads `supported` and the two risks it is built from read `experimental`. The difference does not
vouch for the risks: a bias that both plans share cancels when one is subtracted from the other, and
stays in each risk. A one-time treatment fitted with both `targeting_scheme="fold"` and
`fold_evaluation=True` reads the same way: only the difference between the treatments was measured.

The label compares each risk or difference with what the study measured: the plans, the kind of
event and the check time. Plans are matched by what they do, not by the names you give them, so
"always treat" under any name matches the study's plan that always treats. A few rules decide the
close cases.

- `a - b` reads as `b - a` does, because reversing a difference only flips its sign. A ratio
  reads the same in either direction too.
- A check time between two that the study measured counts as measured. One before the first or
  after the last does not.
- A plan that reads the data, such as "treat if the score is high", matches the study's plan of the
  same kind, whatever column it reads. The label's `limits` name the plan that the study used.
- When a fit reports no interval, the label describes the estimate itself, which can still read
  `supported`.

For [structural nested mean models](../technical-reference/structural-dynamic-effects.md#support-label),
the study must have checked each requested plan mean or difference for it to read `supported`.
For example, with three yes/no decisions, the gain from always treating versus never treating
can read `supported` while the mean under always treating reads `experimental`. For the
individual effect coefficients and the reference mean (`ey_reference`, the mean under never
treating), the label still describes the fit setup alone.

Read `estimate.support.reason` for the alternatives the study checked or look up
[what each study measured](../technical-reference/longitudinal-tmle.md#which-estimates-a-support-row-covers).

The same comparison applies to some fits of a one-time treatment with a yes/no outcome and no
cross-fitting. These include `TMLE` or `DRTMLE` when both the treatment and the outcome are [missing
for some rows](data-design.md#missing-outcomes-and-missing-treatments), and `DRTMLE` with two arms
when only the outcome is missing and the treatment was not randomized. Such a fit reports each arm's
average outcome, the differences and the ratios, and studies measured each of these. A comparison
that you build yourself with `result.contrast(...)` is experimental there. Request the difference by
name instead, with `ATE()`.

### Labels of ratios and other derived estimates

For a risk ratio of two fixed treatment levels, few people without the outcome in
one group can make one end of the interval too short. The summary says when the
interval widens that end. The estimate, standard error and support label stay the
same. A supported comparison can still miss the true ratio too often in small groups.

In `interval_scale`, `log_skew_t` means the interval allows for skew on the log
scale before returning to a ratio. A transform name followed by `_skew_t` means
the same adjustment on that scale. The attributable risk and fraction use `skew_t`
on their own scales when the two means share rows and no separate reference applies.

For a treatment given once, check the label on the comparison itself. Two risks can both
read `supported` while their ratio reads `experimental`. A study must have checked that ratio
for the same treatment groups and the same way of building the interval. For example, the
[binary outcome study](../technical-reference/method-evidence/canonical-point-treatment-tmle.md)
checked risk and odds ratios with 95% intervals built on the log scale.

Use [the fitted average effect or the built-in ratio](inference.md#ratios-differences-and-tests-of-estimates)
when it answers your question. A function you pass to `result.contrast()` reads `experimental`,
even if it reproduces a measured result on your data. Read `estimate.support.reason` for the
gap and each input's `support.evidence` for the studies behind that input. The
[bootstrap interval](inference.md#change-the-level-or-add-a-bootstrap) has its own label.

For a fit with several treatment decisions or
[risks over time](../technical-reference/longitudinal-tmle.md#which-estimates-a-support-row-covers),
the study must have measured the ratio itself. A ratio checked at the last visit can read
`supported` there even when the two risks alone read `experimental`. To compare two plans,
name one as `reference=` when you fit. A function you pass to `contrast()` on such a fit
reads `experimental`.

A restricted mean is the average time free of the event up to a set horizon. A mean read
from a grid of visit times and a difference of two plans' means have separate support
entries. A study that checked the difference need not have checked either mean alone.
