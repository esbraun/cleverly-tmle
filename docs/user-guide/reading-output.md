# Read cleverly's output

Every tutorial prints the same three kinds of output: the study description, the summary of the
causal question, and the summary of an estimate. Read the
[cautions](#cautions) and assumptions under the table first.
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
      estimate   std. error           95% CI    p-value
------------------------------------------------------------------------------
ate      1.513        0.046   [1.422, 1.604]    <0.0001
==============================================================================
Notes:
[1] Assumptions: No outcome bounds were declared. Unseen extreme values can
    make the interval miss.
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
the interval runs from 1.42 to 1.60 points. That sentence is causal only if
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
comes out too narrow. Compare the number of columns with both counts. A
treatment decided more than once has [fewer rows to count](longitudinal-plans.md#count-the-rows-behind-each-plan).

With flexible models, such as random forests, boosting or the default library, fitting on
every row can make the interval too narrow. Keep the default,
cross-fitting: each row's predictions come from models trained without that row, like out-of-fold
predictions in cross-validation. A cross-fitted continuous outcome needs the range its values can
take by how it is measured, such as `q_bounds=(0, 100)` for a 0-to-100 score, passed to
`estimate()`. The quickstart's score has no such range, so fitting on every row with simple models
is its only route ([quickstart, on your own data](../getting-started/quickstart.md)).

The `Probability limits` cap each predicted chance, so that no patient gets an extreme weight. When
the cap changes some patients' weights, a note says so; no such note prints here, so the cap changed
no patient.

The assumptions note explains why the quickstart score needs care.
“No outcome bounds were declared. Unseen extreme values can make the interval miss.”
Another note describes how skew affects the width. When the fit withholds an interval,
look for the reason and the effective number of clusters below the table. On the value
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

Read the [cautions](#cautions) beside the intervals you plan to use.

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

## Cautions

Look for a dagger (†) beside an interval. A caution leaves the numbers in place.
An asterisk (`*`) indicates withheld uncertainty. Report the reason instead of
calculating limits yourself.

Before quoting the limits, find the estimate or treatment plan below the table.
Each caution names the estimates or plans it concerns. It names up to three and counts the
rest, as in “and 7 more”. If the number differs between them, the line gives the worst
one, and the export keeps each. For rows, events and clusters, the line also says what
would have been enough, such as “this note appears below 20”.

Suppose two dose windows on a curve have different numbers of effective rows. This count
tells you how many equally weighted observations would carry as much information as the
rows in the window. Unequal weights can make it much smaller than the number of people.

| Dose window | Effective rows | What to report |
| --- | ---: | --- |
| Middle | At least 60 | Interval |
| Upper | 36 | Interval † |

Only the upper window has fewer than 60 effective rows. Its interval may be too narrow.
Compare it with a wider window, keeping in mind that the wider window averages over more doses.

The summary explains what happened in words. It rounds counts of people, rows,
events and clusters to whole numbers. The export keeps the exact counts.
Here is how to act on each kind of caution.

- **Thin data**. Check the count by group, visit or fold.
  Few events, non-events or independent groups may decide the estimate.
  Even in a large sample, a few rows can account for most of the variance.
  If a group of 240 people makes up 4% of the population and you expect only
  one treated person in that group, a different effect there can make the interval miss.
  Compare with an estimate for people who could receive either option.
  For rare treatment levels, merge them or choose a population with more of them, if
  that still answers your question. For a dose window, try a wider one. For a plan that
  few people follow, compare with a plan that more people follow.
- **Fit setting**. When the models predict their own training rows,
  try cross-fitting. If the limits on treatment chances could shift the estimate by
  1.1 standard errors, refit with different limits and compare. If the fit treats
  estimated weights as known, the interval can be too narrow or too wide. Use `CoverageStudy` to examine the effect of estimating them.
- **Unfinished calculation**. A step stopped short, had no finite
  solution or left numerical error out of the interval. A remaining score of 0.02
  standard errors tells you how far the calculation fell short. Check the named
  step before using the limits.
- **Gap in theory**. No count settles this question. Treat the marked
  uncertainty as exploratory. This applies to the value of a learned or optimal rule
  and comparisons with it, and to the working model used by adaptive TMLE with external
  data. For a bootstrap after cross-fitting or an in-sample continuous-time fit, read the
  mark on the bootstrap column. For Benjamini-Hochberg adjustments it belongs to the
  adjusted p-values.

With no caution, the counts `cleverly` could check are on the safe side of their cutoffs.
Read the assumptions below the table even when there is no dagger. One note groups
the assumptions and says which checks the fit could not make. A missing check alone
gets no dagger. There is no guarantee that a 95% interval will contain the truth
in 95 out of 100 samples.
For example, with [no declared outcome bounds](inference.md#when-rare-outcomes-are-missing),
a sample can miss rare large bills even if none of the bills you see stands out.

To find the windows with few effective rows in an [export](results-assessment.md),
look for `few_rows` in `cautions`. In `caution_counts`, find the record with that
`code` and window (`where`). Compare the effective row count (`count`) with its
cutoff (`line`). For checks that concern part of the population, `share` gives
the fraction affected. The group or plan in `where` uses the label from your data or
plan. When `non_events` is true, the count is of people without the event.
For a constant outcome where the fit restored the interval, `level_outcome` gives
the outcome value and the number of units in that group. A withheld interval
shows only its reason. The export keeps the findings.

A ratio, contrast, band or bootstrap carries the cautions of the estimates it uses.
For a band, bootstrap or adjusted p-value, the summary refers back to shared
cautions and spells out any additional concerns.
A median over repeated splits reports a reason when it occurs in at least half the splits with intervals.
One check is stricter: an estimate reports `few_events` as soon as one split had fewer than 10
events or non-events when its predictions were adjusted. A contrast you take from it later follows
the rule of half the splits, so it can lack that caution.

If the summary suggests `result.check_interval()`, use it to
[check the interval on data like yours](inference.md#check-the-interval-on-data-like-yours).
It cannot clear a caution.

For a difference between policies, read the reason before interpreting the interval.
The fit can [flag the difference](inference.md#when-a-policy-difference-gets-a-flag)
when few people who matter most to the comparison show both outcomes.
A median over repeated splits includes each split's own variance. A flag warns
that few outcomes decide the comparison, even after the interval widens.

## Go deeper

### How much data goes into each fit?

With `fold_evaluation=True`, check the rows in each fold separately. With related
rows the split can have fewer folds than you requested. Check the actual number of
folds for each split when you use `repeats=`.

The main estimators refuse a single split into two, three or four folds. With two, each model learns
from half the rows, and the answer can
move a lot with the random seed that draws the split, which the interval does not show. In a
[study of samples of 500](../technical-reference/cv-tmle.md#one-split-of-two-folds), such intervals
covered the truth less often than ten-fold ones, while five folds did about as well as ten. Keep the
default of ten when you can.

For example, the [derivative collaborative TMLE study](../technical-reference/method-evidence/ctmle-derivative.md#theory-properties)
checked the average treatment effect with two treatment options. With three options it checked
only the second minus the first, in the order the fit uses. If the order is 0, 1, 2, the
difference in risk between 1 and 0 was studied. The study did not check 2 versus 0 or the ratios.

Check the note for a second reason. If [too few observations carry most of the weight](../technical-reference/inference.md#arm-leverage-correction)
for either option, the difference can have a wide interval.

For the [percentile interval](../technical-reference/inference.md#bootstrap), the study
used 95% confidence and 200 usable refits out of exactly 200 requested.
Compare `bootstrap_n_usable` with `bootstrap_n_requested` in `result.to_frame()`.
Even if `bootstrap_n_failed` is zero, a refit can lack a finite value for this estimate.
Read the cautions for the bootstrap separately from those for the usual interval.
If the table says `percentile range (diagnostic)`, use the range to describe how much the
refits vary. It gives no confidence limits for the effect.

You choose and [validate the models](../technical-reference/nuisance-learners.md#checks-of-one-fits-learners)
for the outcome and treatment. The interval assumes their predictions get close
to the truth fast enough as the sample grows. Use `result.assess()` to check
predictions on rows the models did not see. [Choosing and checking
learners](methods-learners.md#choosing-and-checking-learners) lists the checks.

Report the reason alongside the interval. [Run a coverage study of your
own setup](inference.md#run-a-coverage-study-of-your-own-setup) shows how to check it yourself.
Compare your design with the [validation grid](../technical-reference/method-evidence/validation-grid.md).

### What did the study measure?

For a new fit, read the [cautions](#cautions) and check the assumptions about the population.

A fit with several treatment decisions, or of [event risks over time](survival.md), reports each
plan's result and the difference between plans, at every check time. Many simulation studies
measured only some of these, often the difference at the last check. A bias
that both plans share cancels when one is subtracted from the other, and
stays in each risk. A one-time treatment fitted with both `targeting_scheme="fold"` and
`fold_evaluation=True` reads the same way: only the difference between the treatments was measured.

Check the plans, kind of event and check time in
[the study](../technical-reference/longitudinal-tmle.md). For example, with three
yes/no decisions, the study may have checked the gain from always treating versus
never treating without checking the mean under always treating.

The same comparison applies to some fits of a one-time treatment with a yes/no outcome and no
cross-fitting. These include `TMLE` or `DRTMLE` when both the treatment and the outcome are [missing
for some rows](data-design.md#missing-outcomes-and-missing-treatments), and `DRTMLE` with two arms
when only the outcome is missing and the treatment was not randomized. Such a fit reports each arm's
average outcome, the differences and the ratios, and studies measured each of these. A comparison
that you build yourself with `result.contrast(...)` may answer a different question. Request the difference with `ATE()`.

#### Read the `support` label

An older report may include a `support` column. Look up the comparison in the
study itself before using that label to describe what the study measured.

### Ratios and other derived estimates

For a risk ratio of two fixed treatment levels, few people without the outcome in
one group can make one end of the interval too short. The summary says when the
interval widens that end. The estimate and standard error stay the same.

In `interval_scale`, `log_skew_t` means the interval allows for skew on the log
scale before returning to a ratio. A transform name followed by `_skew_t` means
the same adjustment on that scale. The attributable risk and fraction use `skew_t`
on their own scales when the two means share rows and no separate reference applies.

Check which ratio the study measured and how it built the interval. The
[binary outcome study](../technical-reference/method-evidence/canonical-point-treatment-tmle.md)
checked risk and odds ratios with 95% intervals built on the log scale.

Use [the fitted average effect or the built-in ratio](inference.md#ratios-differences-and-tests-of-estimates)
when it answers your question. Check each input and read the
[bootstrap interval](inference.md#change-the-level-or-add-a-bootstrap) separately.
To compare two plans, name one as `reference=` when you fit.

A restricted mean is the average time free of the event up to a set horizon. A mean read
from a grid of visit times and a difference of two plans' means are separate questions.
