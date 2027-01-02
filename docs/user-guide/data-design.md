# Data and study design

A design names the role of each column: the outcome, the treatment, the covariates to adjust for
(the adjustment set), and any weights, clusters or missing values. Identification starts here,
because the design and the estimand together say what the data can answer. This page covers a
treatment decided once; the designs at the end of the page have their own guides.

## Accepted table backends

`CausalStudy` accepts pandas, polars, Arrow-backed pandas, and `pyarrow.Table` inputs through
narwhals. Table-returning output comes back in the backend the study was built from, so
`result.to_frame()` on a `pyarrow.Table` study returns a `pyarrow.Table`. Column-role and dtype
validation happens before nuisance fitting. A role read as a number, such as the outcome,
`weights=`, `delta=` or `sampling_probability=`, needs a numeric or boolean column. A column stored
as text, or as a pandas or polars categorical, is refused with its name, even when every value or
category is a number, so convert it first: `pandas.to_numeric` after removing thousands
separators, or `astype(float)` on a categorical of numbers.

The input must have one row per independent observational unit unless `cluster=` declares the unit
at which inference is independent. A cross-fitted fit needs each treatment arm in at least two of
those units, because a split moves whole units. It also needs the outcome's known support when the
outcome is continuous.
[Fold and outcome-scale rules](../technical-reference/cv-tmle.md#fold-and-outcome-scale-rules)
gives both requirements and their refusals. Missing values are supported only in roles whose design
explicitly models missingness; a missing adjustment or treatment value is not silently imputed.

### Edit the data after a study is built

A study copies the columns it reads, so a later edit of your frame changes neither the study nor
its results. To analyze edited data, build a new study from the edited frame:

```python
from cleverly import CausalStudy, PointTreatment

design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
study = CausalStudy(frame, design=design)
frame.loc[frame["Y"] > 100, "Y"] = 100
capped = CausalStudy(frame, design=design)
```

`study` still answers for the original outcomes, and `capped` for the edited ones. The arrays inside
a study, such as `study.data.outcome`, are read-only: writing to one raises an error.

### Column names and text columns

Name every column that has a role with a string. A frame built as `pd.DataFrame(array)` has integer
labels, which are refused in a role with the fix: `frame.columns = frame.columns.astype(str)`. A
column with no role may keep any label. A role that takes several
columns, such as `adjustment` or `strata`, reads one string as one column.

An adjustment column whose dtype is not numeric is read as a set of categories. Each category but
the first in sorted order becomes its own 0/1 column, named `<column>__<category>`, so the first
category is the one every other is compared with. A boolean column stays one 0/1 column.
A text column with more than 50 categories is refused: if it holds numbers stored as text, convert
it to a numeric dtype; if it is a true category, group its rare values first. A generated name that
equals another column's name is refused, so rename one of the two.

A role that is read as numbers, such as an outcome, a weight, a follow-up time, an event code or an
external score, takes no text or categories, not even text such as `"2"`. The error names the
column. Convert it first, for example with `pandas.to_numeric`.

A column with one value, numeric or not, is dropped with a warning, as is an exact copy of another
column. The fit never uses a dropped copy, so a request that names it, as a modifier, in a
[benchmark](sensitivity.md) or as a measurement-error variable, is refused and names the column
that was kept. Strata declared by a dropped copy are read through the kept column, so a benchmark
on a stratum value refuses the kept column and `bootstrap_measurement_error` holds it at its
recorded values.

## Point treatment

```python
from cleverly import CausalStudy, PointTreatment

study = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3", "region"),
        weights="sampling_weight",
        cluster="household",
        strata=("region",),
    ),
)
```

- `adjustment` is the measured pre-treatment set used by the identification argument.
- `weights` names a column of sampling or survey weights. They set the population the answer
  describes: every model, the correction step that removes the outcome model's remaining bias,
  and the standard error use them. If the weights came from a model fitted to these same data,
  such as a nonresponse model, also pass `weights_estimated=True`. That changes no estimate or
  standard error, because cleverly never sees the weight model and treats the weights as fixed
  numbers. The standard error therefore leaves out the error of the weight model, and the
  summary's Weights line says the weights were estimated. Some fits then carry the
  `experimental` label (the status table in [inference](../technical-reference/inference.md)).

  [An interview of a sample of patients](../examples/sampling-weights.ipynb) weights a sample
  drawn with known chances, and reports effects for two risk groups with `strata`.
- `cluster` selects cluster-robust inference, and it selects a grouped fold draw that keeps each
  cluster whole. It is not another adjustment variable. A cluster is then the independent unit a
  cross-fitted fit counts, so each treatment arm must appear in at least two clusters.
  Collaborative TMLE (C-TMLE), a variant that fits its treatment model in light of the outcome
  model, refuses `cluster=` at every setting except `strategy="derivative"`
  ([scope and refusals](../technical-reference/scope-and-refusals.md)). Longitudinal TMLE
  cross-fits with whole-cluster folds.
  [Flexible models and shared teams](../examples/cross-fitting.ipynb) declares the navigator team
  of each patient as the cluster.

  Every row needs a cluster identifier: a missing one is refused rather than read as a cluster
  of its own.

  Clusters may differ in size. Below 40 clusters that hold at least one row with a nonzero
  weight, a clustered fit reports a Student t interval with the cluster count minus 2 degrees of
  freedom. When a few clusters hold most of the weight, or most of one treatment arm, these rules
  count the effective number of clusters instead, which is smaller, so the interval is wider and
  the label stricter ([the effective number of clusters](../technical-reference/inference.md#the-effective-number-of-clusters)).
  The interval describes the population your clusters were drawn from. It can miss if a kind of
  cluster where the treatment acts differently is absent from the sample, or drawn too few times
  ([kinds of clusters the sample can miss](inference.md#kinds-of-clusters-the-sample-can-miss)).

  Below the fit's floor the interval carries the `experimental` label, and below 3
  clusters the fit reports no interval. The floor is 10 clusters for most fits of a treatment given
  once and 20 for fits over time. It differs only for the estimates a simulation study measured at
  few clusters for that kind of fit: the treatment effect, which can hold from fewer clusters, and
  the mean outcome under each treatment, which can need fewer or more. For TMLE and DR-TMLE these
  rules also apply to each reported stratum ([clusters](inference.md#clusters),
  [few clusters](../technical-reference/inference.md#few-clusters)).

  A fit that averages one estimate per cross-fitting fold (`CrossFitting(fold_evaluation=True)`)
  uses the cluster count minus the number of folds, at every cluster count. Outside learned
  treatment rules, that fit needs clusters of equal size, or of equal total weight on a weighted
  fit, and the effect among the treated also needs the same number of treated rows in each
  cluster. Otherwise it refuses and points to the default, which estimates from all folds at once
  ([clusters of unequal mass](../technical-reference/cv-tmle.md#clusters-of-unequal-mass)).
- `strata` requests subgroup parameters and preserves the stratum in structured parameter keys.
  A stratum variable must also appear in `adjustment`: it conditions the reported parameter, so a
  design that stratified on a variable it did not adjust for is refused rather than fitted.
  Arm, regime, shift, incremental, MSM and natural-course targets fit strata, and so does
  DR-TMLE at every `guard`.

  A fit that averages one estimate per cross-fitting fold (`CrossFitting(fold_evaluation=True)`)
  also fits strata. It
  reports the mean under each treatment option and their differences, the means under fixed plans,
  and a learned rule's value, on complete data without `cluster=`. A
  [simulation study](../technical-reference/method-evidence/fold-evaluated-strata.md) checks the
  option means and the average effect with a single draw of five folds (`n_folds=5`, `repeats=1`),
  so those read `supported`. The means under plans, more than one draw, and the band that covers every estimate
  at once read `experimental`. Running the correction step separately inside each fold
  (`targeting_scheme="fold"`) refuses strata.
  [Point-treatment TMLE](../technical-reference/point-treatment-tmle.md), section "Weights,
  strata, and clusters", lists every case and refusal.
- `outcome_family` is the outcome's type. The default `"auto"` reads an outcome with only the
  values 0 and 1 as yes-or-no (`"binomial"`) and anything else as continuous (`"gaussian"`).
  Declare it when the sample could mislead, such as a score that happens to take only 0 and 1 in
  a small pilot. A continuous outcome, declared or read, needs its known range (`q_bounds`) for a
  cross-fitted fit, as the opening section says. A declared `"binomial"` checks that the recorded
  outcomes are 0 or 1.

  For point TMLE arm means and contrasts with two treatment choices,
  interval support requires that no other outcome is possible in the population. The
  [outcome warning](inference.md#when-rare-outcomes-are-missing) applies whether you specify
  the binary type or let the fit infer it.
- `intermediate` and explicit missingness roles activate supported controlled-direct-effect and
  missing-outcome compositions. The intermediate takes two values, in any coding (0/1, 1/2,
  strings); a controlled direct effect names the value to hold in that coding. The next section
  gives the two missingness roles.

For a randomized study with no adjustment variables, declare the design:

```python
randomized = CausalStudy(
    frame[["Y", "A"]],
    design=PointTreatment(outcome="Y", treatment="A", randomized=True),
)
```

A trial that records the probability with which each unit was assigned each arm declares that
known mechanism. Name the frame column of each arm's probability. In this example, every unit had
probability one half:

```python
trial = CausalStudy(
    frame.assign(p_control=0.5, p_treated=0.5),
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2"),
        treatment_probabilities={0: "p_control", 1: "p_treated"},
    ),
)
```

- Every method that accepts the design divides by the declared probabilities and fits no
  treatment learner. On complete
  data, the estimate is then consistent for any outcome learner, and the interval is not
  conservative. With missing outcomes, the fit still estimates the missingness mechanism, and the
  outcome learner must also be consistent.
  [Known treatment mechanism](../technical-reference/point-treatment-tmle.md#known-treatment-mechanism)
  gives each case.
- The probability columns are not adjustment variables, and they can depend on the adjustment
  set, as a stratified allocation does. The [randomized pilot](../examples/randomized-pilot.ipynb)
  example analyzes a pilot whose chances depend on a risk group.
- `CollaborativeTMLEMethod` is unavailable on such a design, because there is no mechanism to
  select.
- A fit refuses a bound pair that would move a declared value, before any learner. Pass
  `g_bounds=` wide enough to hold every declared probability.
- For the effect on the treated (ATT) or on the controls (ATC), pass
  `conditional_form="known_score"` to `TMLE` or `Targeting`. It averages the effect over every
  unit, weighted by its declared chance of being in the treated (or control) arm, instead of over
  the units that landed there. When the outcome model converges to the truth, this can improve
  precision in large samples if the effect varies with the covariates.
  For the ATT, this targets the treated population. For the
  treated units actually in this sample, keep the default.

  Knowing the assignment chances cannot rule out
  [rare outcomes](inference.md#when-rare-outcomes-are-missing). With two treatment
  choices and a continuous outcome without declared bounds, the interval reads experimental.

[Known treatment mechanism](../technical-reference/point-treatment-tmle.md#known-treatment-mechanism)
gives the forms, the curves and the refusals. `LongitudinalTreatment` takes the same declaration
per node ([known node mechanisms](../technical-reference/longitudinal-tmle.md#known-node-mechanisms)).

[A randomized pilot](../examples/randomized-pilot.ipynb) passes the known treatment chances of a
trial.

### Known chances beside weights

With `weights=`, the fit estimates the effect in the population the weights describe, so it needs
the chance of treatment in that population. The weights can change that chance when they depend on
the treatment or the outcome. A design that declares chances beside weights that are not all
equal must therefore say which population the chances describe, with `mechanism_law=`. Without it,
the fit refuses before it fits any model.

Pass `mechanism_law="target"` when the declared chances already hold in the weighted population.
That is the case when the treatment was randomized before the sampling or loss that the weights
undo. In a case-cohort study drawn from a trial, the trial randomized everyone, then measured a
subsample, and the weights restore the whole trial. A non-response weight is the same case:
everyone was randomized, people answered the follow-up survey at rates that differ by arm, and
each answer is weighted by one over that person's chance of answering, so the answers stand for
everyone randomized. It is also the case when the weights depend only on the adjustment columns.
The fit then divides by the declared chances, as on unweighted data:

```python
case_cohort = CausalStudy(
    frame.assign(p_control=0.5, p_treated=0.5),
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2"),
        weights="sampling_weight",
        treatment_probabilities={0: "p_control", 1: "p_treated"},
        mechanism_law="target",
    ),
)
```

Pass `mechanism_law="sample"` when the declared chances hold in the rows you have, and you add
weights afterwards that depend on the treatment and are not meant to restore a larger randomized
group. For example, every row was randomized with the declared chances, and the analysis weights
each row by its arm and covariates to stress the treated patients at the highest baseline risk.
The weighted rows then no longer have the declared chances. The fit learns how the weights shift
the chances, by a classification of the treatment that starts from the declared chances, and
treats the result as an estimated treatment model:

```python
analysis_weighted = CausalStudy(
    frame.assign(p_control=0.5, p_treated=0.5),
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2"),
        weights="analysis_weight",
        treatment_probabilities={0: "p_control", 1: "p_treated"},
        mechanism_law="sample",
    ),
)
```

The two readings give different guarantees. With `"target"`, the interval holds even when the
outcome model is wrong. With `"sample"`, the estimate is still consistent when either the outcome
model or the treatment learner is right, but the interval holds only when both are close to the
truth, as for any estimated treatment model. The treatment learner must accept `sample_weight`. The
`"sample"` fit also does not use the declared chances as efficiently as a method built for known
chances could. A [simulation study](../technical-reference/method-evidence/known-mechanism-sample-weights.md)
checked the `"sample"` claims on one point-treatment and one two-time-point design with logistic
and linear models: the estimate stayed on target with either model wrong, and the interval covered
when both were right.

When the weights depend on the outcome, the weighted population is a causal target
only if the weights describe how that population was sampled, with known sampling fractions.
With `"sample"`, a weight that depends on the outcome also undoes the randomization in the
weighted rows, so the estimate is not a causal effect without a further argument. A weight that
depends only on the treatment and the adjustment columns keeps the causal reading.
[Known treatment mechanism](../technical-reference/point-treatment-tmle.md#known-treatment-mechanism)
gives the formulas, and
[known node mechanisms](../technical-reference/longitudinal-tmle.md#known-node-mechanisms) gives
the same choice at each node of a `LongitudinalTreatment`, `TimeToEvent` or `LongPanel` design.

### Let the treatment model read fewer columns

When you know that the treatment was assigned from only some of the adjustment columns, name them
in `treatment_adjustment`. The treatment model then reads only those columns, and the outcome
model keeps every column of `adjustment`. The declaration is an assumption about how treatment was
assigned. If it holds, the estimate stays on target when either model is right; if it fails, only
a right outcome model keeps it on target. The interval needs the assumption and both models to be
reasonably accurate. To leave out a column that predicts who is treated and has no other path to
the outcome, drop it from `adjustment` instead, which removes it from both models.

An adjustment column that exactly copies an earlier one is dropped with a warning, because it adds
no information. If `treatment_adjustment` names the copy, the treatment model reads the column it
copies. A column dropped because it is constant is read by neither model.

```python
restricted = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        treatment_adjustment=("W1",),
    ),
)
```

A fit's full summary (`summary(detail="full")`) lists the assumption under Assumptions. A design
refuses `treatment_adjustment` beside `treatment_probabilities=`, which already fixes the treatment
model, and a question that tilts the odds of treatment (`IncrementalMean` or `IncrementalEffect`)
refuses it too ([scope and refusals](../technical-reference/scope-and-refusals.md), the rows on
`treatment_adjustment=`). The
[simulation study](../technical-reference/method-evidence/option-treatment-adjustment.md)
checks how often the interval for the average treatment effect covers the truth when the
[assumption](../technical-reference/point-treatment-tmle.md#treatment-mechanism-covariates)
holds for a binary outcome. It also shows how the interval can fail when treatment depends
on a column you left out.

## Missing outcomes and missing treatments

Declare each missingness role with a 0/1 indicator column. The column is 1 where the value is
recorded. The package does not infer missingness from a missing value, so an accidental gap is
refused rather than analyzed.

| role | `PointTreatment` | `fit()` and `CausalData` | `tmle()` |
| --- | --- | --- | --- |
| outcome recorded | `missingness=` | `delta=` | `Delta=` |
| treatment recorded | `treatment_missingness=` | `treatment_delta=` | `DeltaA=` |

A declared missing treatment supports the arm means and their contrasts on in-sample `TMLE` and
`DRTMLE` fits. In-sample `TMLE` fits also support regime means and arm-indexed `msm=` coefficients. Each arm uses the composite indicator: the treatment and the outcome are recorded,
and the treatment is that arm. The recording of the treatment may depend on the treatment, so the
ATT, the ATC and the population-intervention targets are not identified and are refused.
A comparison that you build from such a fit with `result.contrast(...)` has its own
[support label](reading-output.md#read-the-support-label), which reads `experimental`.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, DRTMLEMethod, PointTreatment
from cleverly.datasets import make_missing_outcome

observed, _ = make_missing_outcome(n=600, seed=1)
rng = np.random.default_rng(1)
observed["A_recorded"] = (rng.random(len(observed)) < 0.85).astype(float)
observed.loc[observed["A_recorded"] == 0.0, "A"] = np.nan

missing_study = CausalStudy(
    observed,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        missingness="Delta",
        treatment_missingness="A_recorded",
    ),
)
effect = missing_study.estimate(
    ATE(),
    method=DRTMLEMethod(
        reduced_outcome_learner=LinearRegression(),
        reduced_treatment_learner=LogisticRegression(max_iter=1000),
    ),
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    missingness_learner=LogisticRegression(max_iter=1000),
    cross_fit=False,
    random_state=0,
)
print(effect.extra["missing_data"])
```

The fit records the construction it ran as `composite`. The
[composite contract](../technical-reference/dr-tmle/theorem.md#observational-missing-data-the-composite-indicator)
states the conditions, and [scope and refusals](../technical-reference/scope-and-refusals.md)
lists the refused compositions.

With a missing treatment, collaborative TMLE with `strategy="oat"` (`CollaborativeTMLEMethod`)
also gives in-sample point estimates of the arm means and their contrasts. If outcomes are
missing too, at least one person with a recorded treatment must have a missing outcome for
the fit to estimate the chance of observing the outcome. Its treatment model reads only the outcome
model's prediction for each arm, so these estimates are on target only when the outcome model
is right. They come with no interval
([collaborative TMLE](../technical-reference/collaborative-tmle.md), section "Baseline strata and
missing data in the per-arm design", and the status table in
[inference](../technical-reference/inference.md)).

[Missing survey answers](../examples/survey-nonresponse.ipynb) and
[Gain over current practice](../examples/population-impact.ipynb) fit effects when some outcomes
were never recorded, and [An interview of a sample of patients](../examples/sampling-weights.ipynb)
fits one when some treatment records are missing.

## Continuous treatment

Set `treatment_kind="continuous"` when the treatment is a dose, such as a price or a discount.
The design answers a modified treatment policy, a working model over doses (`MSMProjection`)
and the smoothed dose-response curve ([`DoseResponseCurve`](policies.md#a-curve-over-a-continuous-dose)).
Arm-indexed estimands are refused on this design.

```python
dose_study = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y",
        treatment="dose",
        adjustment=("W1", "W2"),
        treatment_kind="continuous",
    ),
)
```

If you know the range the dose can take, declare it with `treatment_support=Support(lower, upper)`
(from `cleverly.interventions`). If many rows share one dose, such as zero, list it in
`dose_atoms=`. The section "Modified treatment policies" of [estimands](estimands.md) says what
each declaration changes. A trend line over doses (`MSMProjection`) refuses both declarations, so
fit it on a study without them (the refusal table of
[MSM projections](../technical-reference/msm-projections.md)).

## Several treatment columns

Pass a list to `treatment=` when the treatment has several parts, such as a coupon offered or not
and a discount amount. When every part takes a few values, cleverly treats each combination as one
option (up to 20), and the questions about options, such as `ATE` and `CounterfactualMean`,
report one estimate per combination. When a part is an amount, name it in `continuous_treatment=`.

For example, suppose a policy offers both a coupon and free delivery, and changes the
discount amount. If nobody with positive weight received both offers together, the fit
stops even if each offer was common on its own. At a later visit only people still
eligible at that visit count. This check covers only the categories and says nothing
about the dose within a combination. Check the range of discounts for people like
those the policy would reach.

Such a treatment has no fixed options. It answers policy questions that change one or more parts
(`JointPolicy` inside `ModifiedTreatmentPolicy` or `ModifiedTreatmentPolicyEffect`), and the
questions about options, such as `ATE`, refuse
([point-treatment TMLE](../technical-reference/point-treatment-tmle.md), section "Vector
treatments").

```python
bundle = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y",
        treatment=["A", "dose"],
        adjustment=("W1", "W2"),
        continuous_treatment=["dose"],
    ),
)
```

`treatment_support=` and `dose_atoms=` then take a mapping from the amount's column to its
declaration, such as `treatment_support={"dose": Support(0.0, 10.0)}`.

## Two-phase and case-control samples

Some studies measure their costly columns only on a sample chosen by design. Fixed weights
(`weights=`) reweight that sample, but they treat it as the whole data: the rows that were never
measured drop out, and the interval ignores how the sample was drawn. The point `TMLE` reads two
such designs directly and estimates the effect in the population the sample was drawn from.

### A cohort with a measured subsample

In a two-phase study, every unit of a cohort has some columns recorded, the phase-one columns.
A subsample, phase two, then has the remaining columns measured. The chance of entering phase two
may depend on any phase-one column, the outcome included, so a case-cohort study that measures
every case and a share of the other units is one such design. Declare the 0/1 phase-two column
with `phase_two=`, the columns recorded on every row with `phase_one=`, and the known chance of
selection with `sampling_probability=`. A column measured only in phase two may be missing on the
other rows:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_binary_outcome

cohort, _ = make_binary_outcome(n=2000, seed=3)
rng = np.random.default_rng(3)
cohort["pi"] = np.where(cohort["Y"] == 1, 0.8, 0.3)
cohort["C"] = (rng.random(len(cohort)) < cohort["pi"]).astype(float)
cohort.loc[cohort["C"] == 0.0, ["A", "W3"]] = np.nan

two_phase_study = CausalStudy(
    cohort,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        phase_two="C",
        phase_one=("W1", "W2", "Y"),
        sampling_probability="pi",
    ),
)
two_phase_effect = two_phase_study.estimate(
    ATE(),
    outcome_learner=LogisticRegression(max_iter=1000),
    treatment_learner=LogisticRegression(max_iter=1000),
    cross_fit=False,
    random_state=0,
)
```

The fit first estimates the effect on the phase-two rows, each weighted by one over its chance of
selection. It then predicts each unit's contribution to the estimate from its phase-one columns,
adjusts the chances of selection until the weighted phase-two rows match the whole cohort on those
predictions, and estimates again. The unmeasured rows enter the interval through their phase-one
columns, so it is narrower than the weighted fit's when those columns predict the outcome well.

Leave out `sampling_probability=` when the chance is not known: the fit then estimates it from the
phase-one columns. Units sampled with certainty, such as every case of a case-cohort study, are
declared with `certain=`, a 0/1 column that is a function of the phase-one columns. The outcome
cannot be that column itself, so copy it into a separate 0/1 column, list the copy in `phase_one=`
and pass it as `certain=`. The fit estimates the selection chance with `sampling_learner=` and
the phase-one predictions with `phase_one_learner=`, which `estimate` takes beside the other
learners ([settings](settings.md)). Each defaults to the default library.

`phase_one_learner=` predicts a signed contribution, so it must be a regression learner, and a
classifier is refused before any fit
([refusals](../technical-reference/point-treatment-tmle.md#two-phase-and-case-control-samples)).
A declared chance of 1 is a unit sampled with certainty, so its row must be in `certain=`. The fit
raises a declared chance below its lower bound to that bound, as it does a fitted one, and warns
with the column and the number of rows it moved. The bound is `sampling_bounds=`
([settings](settings.md)), by default 5/(√n log n), about 0.015 at n = 2,000. Pass a smaller value
to keep every declared chance as declared.

The design needs two conditions. Selection may depend only on the phase-one columns, and each unit
is selected on its own, given those columns. A phase two drawn as a fixed number of units without
replacement is not covered by the interval.

### Cases and controls sampled separately

A case-control study draws a set number of cases, units with the outcome, and a set number of
controls, units without it. The share of cases in the sample is a choice of the design, so the
sample cannot tell how common the outcome is. The fit needs that prevalence from outside the
sample, for example from a registry, and the outcome must be 0/1. Declare it with
`CaseControl(prevalence=...)`:

```python
import pandas as pd

from cleverly import CaseControl

population, _ = make_binary_outcome(n=2000, seed=6)
prevalence = float(population["Y"].mean())
cases = population[population["Y"] == 1].sample(frac=0.3, random_state=6)
controls = population[population["Y"] == 0].sample(frac=0.6, random_state=6)
case_control_sample = pd.concat([cases, controls], ignore_index=True)

case_control_study = CausalStudy(
    case_control_sample,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        case_control=CaseControl(prevalence=prevalence),
    ),
)
case_control_effect = case_control_study.estimate(
    ATE(),
    outcome_learner=LogisticRegression(max_iter=1000),
    treatment_learner=LogisticRegression(max_iter=1000),
    cross_fit=False,
    random_state=0,
)
```

The fit weights the cases and the controls so that they stand for the population, and its
interval treats the two counts as fixed. When the prevalence was estimated in a separate sample,
pass its standard error as `prevalence_se=`, and the interval adds that uncertainty. A matched
study draws the controls of each case from units that share its level of a discrete column, such
as an age band. Declare the column that names each matched set with `matched_set=`, the matching
column with `matched_on=`, and the prevalence within each level with `prevalence_given_match=`, a
mapping from level to probability. The matched sets are then the independent units of the
interval.

Both designs require point `TMLE`. You can also request effects on the treated or untreated
and shifts of a continuous dose. For a binary outcome, the
two-phase support label covers in-sample fits of the arm means and their contrasts for a binary
treatment, and a dose shift with a known dose density.

For case-control samples, support requires a binary treatment, exact prevalence and an
in-sample fit. The study measured only the two arm means, the average treatment effect and
the risk ratio. When both fitted risks and the 95% interval qualify, the built-in
[`ratio()`](inference.md#ratios-differences-and-tests-of-estimates) can report a supported
risk ratio in either direction. The odds ratio and custom functions passed to `contrast()` remain
`experimental`, even when both risks are supported.

Matched samples also need at least 2,000 sets and must pass the checks on differences in set
size. Without matching, intervals ran slightly wide for the untreated mean at one and three
controls per case and for the risk ratio at one control per case
([study limits](../technical-reference/method-evidence/case-control-known-prevalence.md#limitations)).

You [choose and validate the learners](methods-learners.md#choosing-and-checking-learners)
for your data. A support label does not certify them.
[Two-phase and case-control samples](../technical-reference/point-treatment-tmle.md#two-phase-and-case-control-samples)
gives the estimator, its conditions and every refusal.

## Designs with their own guide

Two designs change more than the column roles, so each has its own pages. `TrialWithExternalData`
pools a randomized trial with external rows on the same outcome; [A small trial with external
data](trial-with-external-data.md) declares and fits it, and [a small pilot with outside
records](../examples/trial-with-external-data.ipynb) runs it. `LongitudinalTreatment` records a
treatment decided at several times, with the history known at each one, censoring, and an
end-of-study outcome or an event; [describe data over time](longitudinal.md) declares it, and
[weekly offer policies](../examples/sequential-offers.ipynb) reads a long panel with one row per
customer and week. A time to an event uses `TimeToEvent`, which [risks at set check
times](survival.md) introduces.

`MediatedTreatment` declares a treatment given once whose effect runs partly through mediators:
it names the mediator columns and, if there is one, a yes/no mediator-outcome confounder that the
treatment changes. [Direct and indirect effects](mediation.md) declares and fits it, for a set
treatment or for a change in the odds of a yes/no treatment (`IncrementalMediation`). Like
`PointTreatment`, it needs a non-empty adjustment set unless you declare `randomized=True`.

## Change one field of a design

A design object cannot be changed in place. To try another adjustment set or another known
mechanism, copy the design with `dataclasses.replace`:

```python
import dataclasses

narrower = dataclasses.replace(study.design, adjustment=("W1", "W2", "region"))
```

Pass the copy to a new `CausalStudy`. The copy equals the design built directly from the same
arguments. This works on
`PointTreatment`, `TimeToEvent`, `LongitudinalTreatment` and `LongPanel`
(`tests/unit/test_design_replace.py`). A mapping field passed as pairs that repeat a key, or that
use an unhashable key, raises `DataError`.

## Write down the study description

`StudyProtocol` stores the study description in words. It records who is in the study, when
follow-up starts, what each option means, and how the outcome is measured. Three of its fields are
easy to misread.

`treatment_versions` says what each option delivers in practice, such as "a bedside plan and two
scheduled calls", because two programs with one name can differ. `intercurrent_event_handling`
says how the analysis treats events after the start that change what the outcome means, such as a
readmission before the score is measured.
A "composite strategy" folds such an event into the
outcome, for example by counting a death as the worst score. `interference_unit` names the group
within which one person's treatment can change another's outcome, such as a household. The
[workflow page](../workflow.md) shows a complete description and the sources of these terms.

## Observation weights are not estimand weights

Sampling weights change the population represented by the empirical distribution. MSM projection
weights change the definition of the projection. Clever covariates weight observations inside an
estimating equation. These three roles are deliberately separate.

The standard error counts only rows with positive weight for its small-sample correction.
If zero weights mark people outside a survey subgroup, check whether your analysis needs
[replicate weights](../technical-reference/replicate-weights.md) for the full survey design.

For a point treatment, check that each treatment group you want to compare has at least
one row with positive weight. Include the reference group. If you request separate results
by stratum, check each stratum too. For example, if every patient who received treatment B
has weight zero, the data cannot tell you the mean outcome under B. Give those rows positive
weights if they belong in the population, or remove them and revise the comparison.

A training set can also lose the last row with positive weight in a group. The fit names
the affected group and fold before training starts. See the
[conditions for weighted estimates](../technical-reference/point-treatment-tmle.md#weights-strata-and-clusters).

Sampling weights that rest the sample on a few rows cost precision. The Kish effective sample size
$(\sum w)^2 / \sum w^2$ counts the unweighted rows carrying the same information, and
`data.weight_report()` prints it. Below a quarter of the rows the data warn with
`WeightingWarning`. Below three effective rows they refuse with `DataError`: one weight of a
million among a few thousand rows makes the estimate one unit's outcome, and no standard error is
defined. The sample-size rule of `g_bounds="auto"` reads this effective size, not the row count.

### Replicate-weight designs

Many national surveys publish replicate weights: extra weight columns, each a perturbed copy of
the survey weight, that let you compute a standard error without seeing the full sampling design.
Pass them with `replicates=`. The survey weight column still sets the population the answer
describes, so an in-sample estimate does not change. Only its standard error, interval and p-value
come from the replicate columns. A cross-fitted fit with `strata=` splits the rows differently, as
the `strata=` item below says, so its estimate comes from that split.

```python
import numpy as np
from scipy.linalg import hadamard

from cleverly import CausalStudy, PointTreatment, ReplicateDesign

# Sixteen strata of two primary sampling units (PSUs), as the survey would supply them.
psu = np.arange(len(frame)) % 32
frame["stratum"], frame["psu"] = psu // 2, psu
half = hadamard(32)[:, 1:17][:, psu // 2].T > 0
columns = []
for r in range(32):
    keep = (psu % 2 == 0) == half[:, r]
    frame[f"brr{r}"] = frame["sampling_weight"] * np.where(keep, 2.0, 0.0)
    columns.append(f"brr{r}")

study = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        weights="sampling_weight",
        cluster="psu",
        replicates=ReplicateDesign(columns=tuple(columns), type="BRR", strata="stratum", degf=16),
    ),
)
```

- `type` names how the agency built the columns: `"BRR"`, `"Fay"` (with `rho=`), the jackknives
  `"JK1"` and `"JKn"`, the `"bootstrap"`, or `"other"` with the constants from the agency's
  documentation. The type fixes the constants that turn the columns into a variance, so a wrong
  type gives a wrong interval. `CausalData` refuses `"JK1"` when a column drops more than one
  PSU or a PSU is dropped in more than one column, and `"BRR"` when a PSU is dropped in fewer than 3/8 or more than 5/8 of
  the columns, where half-samples drop each PSU in half of them.
- `cluster` names the PSU, or the masked pseudo-PSU of a public-use file. Without it the PSUs are
  read from which rows each column zeroes or up-weights.
- `strata=` names the design strata, which also keep each PSU whole and balanced when the fit
  splits the rows into folds. The fold count is then at most the smallest stratum's count of
  PSUs with positive weight, 2 for BRR, whatever `n_folds` asks for, and the summary says so when
  it falls. `degf=` declares the design's degrees of freedom from the agency's documentation, and
  caps the count the package makes.

Intervals use a t distribution on the design's degrees of freedom. A coefficient or curve point that
rests on few sampling units, such as the effect in a group that only a few hold, gets fewer degrees of
freedom and a wider interval. With fewer than three such units it has no interval
([how they are counted](../technical-reference/inference.md#leverage-of-a-projection-coefficient)). `Inference(replicate_variance=)`
chooses how the columns are read ([settings](settings.md)). The default applies each column to
every row's contribution to the estimate, which costs no refit. `"refit"` fits the whole estimator
again under each column. Its theory needs regression-model nuisances (a fixed number of
parameters) fitted in sample and at least 15 degrees of freedom, so it refuses other fits.

The same declaration works on the longitudinal and survival designs (`LongitudinalTreatment`,
`LongPanel` and a binned `TimeToEvent`), where `LTMLE`, `SDR` and `IPSI` read it. Each replicate
column must hold one value per person. The refit there runs only on `LTMLE`, in sample, with
regression models in every role
([longitudinal fits](../technical-reference/replicate-weights.md#longitudinal-and-survival-fits)).

The two agree when every regression model is right. Choose `"refit"` when you fit in sample with
regression models that may be wrong, because only the refit counts the uncertainty those models
add. Keep the default for cross-fitted or machine-learning fits
([replicate weights](../technical-reference/replicate-weights.md#when-to-choose-the-refit)).

The [replicate-weight study](../technical-reference/replicate-weights.md#validation) measured
arm means and the ATE with fixed weights, a separate outcome model for each arm
(`outcome_by_arm=True`) and a continuous outcome. For these point TMLE intervals, support
requires that setup, cross-fitting with known bounds (`q_bounds`), the default variance
and at least 15 design degrees of freedom. The study checked BRR, Fay, JKn, JK1 and bootstrap replicates on that route.
On the study design the bootstrap needs more than 15 strata to reach that many degrees of freedom.

The study also measured BRR, Fay and JKn in sample by both variance methods, and the
bootstrap by the default method. Those fits lacked declared bounds, so their intervals read
[experimental](inference.md#when-rare-outcomes-are-missing). A binary outcome also reads
experimental because the [study](../technical-reference/replicate-weights.md#validation)
measured continuous outcomes only.

A second study, `replicate-weight-ltmle`, supports
`LTMLE` over time in sample on BRR and JKn by either variance, with fixed weights, no dropout, two
yes-or-no treatment decisions, a yes-or-no outcome at the end and fixed treatment plans.
Other replicate fits read experimental
([which fits it covers](../technical-reference/replicate-weights.md#validation)).

With `weights_estimated=True`, a replicate fit reads experimental. Its interval needs each
replicate column to repeat the whole weighting that made the weights, such as recalibrating to
the same totals, and cleverly cannot check that. The study measured post-stratified weights
only: with every replicate recalibrated the interval was calibrated, and without recalibration
the standard error came out about 1.6 times too large. Raking, regression calibration and
nonresponse models were not measured.

[Scope and refusals](../technical-reference/scope-and-refusals.md) lists the declarations the
package refuses and why.
