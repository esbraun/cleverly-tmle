# Plans and policies over time

A plan over time says which treatment each person would get at each time point. The simplest
plans fix the treatment, such as always or never treat, and [describe data over
time](longitudinal.md) fits them. This page covers the others: a rule that reads the history so
far, a random draw from known chances, a shift in a continuous dose, a change in each person's
odds of treatment, and a trend line that summarizes several plans.

The first examples use this panel of two treatment times, with censoring:

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast
from cleverly.datasets import make_longitudinal

frame, truth = make_longitudinal(n=2_000, seed=11)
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
```

## Declare a dynamic rule

Write each plan that holds a rule as a `DynamicRegimen`, and declare `rule_kind="known"`. The
declaration states that every callable node is a fixed rowwise function of the history.

```python
from cleverly.longitudinal import DynamicRegimen

adaptive = DynamicRegimen(
    "adaptive",
    (1, lambda history: (history["L2"] > 0).astype(int)),
    rule_kind="known",
)
rule_result = study.estimate(
    RegimeContrast({"never": 0, "adaptive": adaptive}, reference="never"),
    outcome_learner=LinearRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    n_folds=5,
    learner_folds=3,
    random_state=0,
)
```

This plan treats at the first node. At the second node it treats each unit whose `L2` is positive.
`DynamicRegimen` raises `CapabilityError` for `rule_kind=None` and for `"estimated"`. The fit
refuses a callable written inline in `regimens=`, such as `{"adaptive": (1, rule)}`. An inline
callable carries no declaration. A plan of labels alone, such as `{"never": 0}`, needs no
declaration. Code cannot inspect a closure, so the fit accepts a false `"known"` declaration.

For a comparison of two known plans, count events among followers still
at risk at each visit. People who had an event earlier cannot tell you
whether outcomes [vary within a treatment group](longitudinal-estimators.md#when-one-treatment-group-has-just-one-outcome-value)
at the visit you report.

To learn the rules from the data instead, at two or more decision nodes with a binary treatment at each, fit `LTMLE(regimens=LearnedRegimen())`. The fit
splits the rows into folds. Each fold learns a rule for each node from the other folds' rows, and
each row is scored under the rules its own fold learned. The result
`ey_regimen[learned regimen]` estimates the average outcome had every unit followed those learned
rules, which is not the value of the best possible rules.

```python
from cleverly.longitudinal import LTMLE, LearnedRegimen

learned = LTMLE(
    regimens=LearnedRegimen(),
    outcome_learner=LogisticRegression(max_iter=1000),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    censoring_learner=LogisticRegression(max_iter=1000),
    n_folds=10,
    random_state=0,
).fit(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
)
learned_value = learned["ey_regimen[learned regimen]"]
print(learned_value.psi, learned_value.inference, learned_value.support.label)
print(learned.learned_regimen.describe())
```

The fit reports the average outcome under the learned rules. One treatment group among
followers has a single outcome value, so the fit withholds the interval. The
description says how the rules behave. By fold, they treat 97% to 100% of the people still
following them at the first time point and 94% to 100% at the second. Across folds, the rules
disagree on 3% of rows at the first time point and 14% at the second. Rules that treat almost
everyone should be worth about as much as treating always, and `truth` gives 0.780 for that plan.

Every learned plan reads `experimental`. When the treatments make little difference, small
changes in the training rows can change the rules for many people at once. The interval can
then miss the value of the learned rules too often, especially if few people took one of the
treatments at both decisions. The fit cannot tell you whether the effects are small.

Each group of rows helps choose rules for other groups. To allow for that dependence, the fit
leaves out each pair of groups in turn and learns the rules again. With ten groups that adds
45 fits. `LearnedRegimen(fold_covariance=False)` skips them and can give an interval that is
too short. With just two groups or a pair that cannot be fitted, the fit also leaves out this
part of the uncertainty. A warning identifies a failed pair.

The [two-decision study](../technical-reference/method-evidence/learned-regimen-ltmle.md)
and [three-decision study](../technical-reference/method-evidence/learned-regimen-ltmle-three-node.md)
measured intervals without this extra allowance. Both used correct models for treatment and
dropout. A [third study](../technical-reference/method-evidence/learned-regimen-fold-covariance.md)
measures the interval with the allowance, also where the treatments make no difference. There the
95% interval contains the true value in about 94% of samples of 2,000 rows, and in 87% without the allowance.

The fit needs a yes-or-no treatment at each time point. With three or more time points it learns
one rule for each combination of earlier treatments, so each fold needs rows that took every
combination; it refuses before fitting, naming the empty combination, when one has none. Such a
fit is marked experimental until a study measures it.

The fit refuses the default library, or any learner that picks among models by an internal cross-validation, for the models below the last
time point (`pseudo_learner`, or `outcome_learner` when `pseudo_learner` is not passed),
because that cross-validation would score rules learned from its own rows. Pass a single learner
there, as here. It also refuses `n_folds=1`, `n_bootstrap=` and `repeats=` above 1, and a study
cannot declare a learned plan, so call `LTMLE` directly.
[Learned regimens](../technical-reference/longitudinal-tmle.md#learned-regimens) lists every
refusal, and [two decisions after discharge](../examples/two-decision-rules.ipynb) works through a
learned pair of rules from the data to the conclusion.

## Declare a stochastic policy

Check who received each treatment the policy might assign. If it can assign a treatment
to anyone still at risk with positive weight, at least one person of positive weight
following the policy must have received it at that visit in each training sample.
See [survey weights](longitudinal.md#clustered-units-and-survey-weights).

A node can draw its arm from a known distribution. Write the node as a `Stochastic` node with
`density_kind="known"`, inside a `DynamicRegimen`. The density function receives the history and
the earlier treatments, and it returns one column per treatment level, in sorted level order.

```python
import numpy as np
from cleverly.interventions import Stochastic


def half(history):
    return np.full((len(history), 2), 0.5)


def by_marker(history):
    treat = np.where(history["L2"] > 0, 0.75, 0.25)
    return np.column_stack([1.0 - treat, treat])


mostly = DynamicRegimen(
    "mostly",
    (
        Stochastic(half, "half", density_kind="known"),
        Stochastic(by_marker, "marker", density_kind="known"),
    ),
)
policy_result = study.estimate(
    RegimeContrast({"never": 0, "mostly": mostly}, reference="never"),
    outcome_learner=LinearRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    n_folds=5,
    learner_folds=3,
    random_state=0,
)
```

This plan treats half of the units at the first node. At the second node it treats three quarters
of the units whose `L2` is positive and a quarter of the others. The parameter is the mean outcome
if every unit drew its arms this way.

A rule node cannot read an earlier treatment, because the history it receives holds none. To
continue the arm that an earlier policy node drew, write a one-hot `Stochastic` node that reads
it. The fit resolves a one-hot density as the rule it equals.

```python
def continue_drawn(history):
    drawn = (history["A1"] == 1).to_numpy(dtype=float)
    return np.column_stack([1.0 - drawn, drawn])


continued = DynamicRegimen(
    "continued",
    (
        Stochastic(half, "half", density_kind="known"),
        Stochastic(continue_drawn, "continue", density_kind="known"),
    ),
)
```

Positivity is required wherever the policy puts mass. A policy that can draw a level that no unit
on the plan received at that node raises `LongitudinalError` before any learner.
[Known stochastic policies](../technical-reference/longitudinal-tmle.md#known-stochastic-policies)
gives the estimator, its conditions, and its evidence. Code cannot inspect a closure, so the fit
accepts a false `"known"` declaration.

A policy can also ask for a sequence of treatments that nobody in the data had. Suppose people who
were untreated at the first visit never start later, and your plan starts some of them at the second
visit. The model must then guess their outcomes, and the usual standard error does not show how wrong
the guess may be. The fit warns, and it gives no confidence interval when a wrong guess could move the
estimate by half a standard error or more. Report an earlier time point, or choose a plan that the
data can follow. `result.diagnostics.support().to_frame()` shows how much of the plan falls in such
sequences, in the column `unseen_history_share`.
[Histories that no unit has](../technical-reference/longitudinal-tmle.md#histories-that-no-unit-has)
gives the rule.

## Choose a policy from the data

Use `FittedPolicy(name, fit=..., target="fold_average")` inside a `DynamicRegimen` when you
want to choose a policy from the training rows. For example, one training set might lead you
to leave the treatment unchanged and another to set it to the lowest level. Return a fixed
policy from `fit` and use only the rows it receives.

Each group of held-out rows (a fold) gets the policy chosen on the other rows. Both `LTMLE`
and `SDR` give each fold's mean the same weight, even when folds differ in size.
For a policy that raises a dose at random, each fold uses its own chance of raising the dose.
The dose balance check averages each function over the stored choices without calling
`fit` again.

A clustered `LTMLE` fit whose treatments are all categories can use `cluster_variance="jackknife"`,
which repeats the analysis with one cluster left out at a time. Each repeat keeps the policy that
each fold already has. The
[cluster jackknife](../technical-reference/inference.md#cluster-jackknife) lists what else it needs.

Be careful when your step chooses between options that are about equally good. The folds may then
pick different ones, and a 95% interval can cover the true value less than 90% of the time. In
simulated `LTMLE` fits with 100 clusters and two equally good options, it covered 89% with the
jackknife and 88% with the default. This can happen when the step reads the outcome, and also when it
reads a covariate that changes how well the treatment works.

Treat such an interval as too narrow. The fit cannot see how your step chooses, so the result's
summary repeats this warning for every estimate that depends on a policy fitted at a visit with
treatment categories. To learn which fixed policy is better, compare the fixed policies in one fit. That answers a different
question and does not repair this interval.

Both the preview and the fit check that the reported plan names are distinct before
fitting any policy or learner. A fitted policy or a cap with `target="fold_average"`
turns the plan name `raise` into `raise, fold average`. A fixed plan called
`raise, fold average` would have the same name. Call it `raise, fixed` instead.

If there are several problems, both calls first check whether you can use a fold
average with your settings and whether each validation fold has positive weight.
The preview can also report a problem such as missing outcome bounds before it checks
the names. The fit checks the names before it calls your policy.

If a visit combines a dose with categories, the density model has a column for each
combination seen among people still at risk who have positive weight. Only those people
contribute to the balance check.
[Data-tuned caps and fitted policies](../technical-reference/longitudinal-tmle.md#data-tuned-caps-and-fitted-policies)
gives the conditions for an interval.

### Change the odds at one visit and learn a rule at another

You can combine these choices in `LTMLE` when you know the treatment chances at the
visit where you change the odds. Suppose a trial randomly assigns treatment to half
the participants at the first visit. Doubling the odds raises that chance to two
thirds in every fold. At the second visit, treat people whose baseline score exceeds
the average score in the training rows.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.interventions import FittedPolicy, Incremental, ModifiedPolicy
from cleverly.longitudinal import LTMLE, DynamicRegimen

rng = np.random.default_rng(3)
score = rng.normal(size=400)
first, second = rng.integers(0, 2, (2, 400))
trial = pd.DataFrame(
    dict(
        score=score,
        first=first,
        second=second,
        half=0.5,
        outcome=score + first + second + rng.normal(size=400),
    )
)


def choose(rows):
    cutoff = rows["score"].mean()
    return ModifiedPolicy(
        "above average",
        apply=lambda arm, history: (history["score"] > cutoff).astype(float),
        policy_kind="known",
    )


rule = FittedPolicy("score rule", fit=choose, target="fold_average")
plan = DynamicRegimen("trial", (Incremental(2.0), rule))
mixed = LTMLE(
    [plan],
    outcome_learner=LinearRegression(),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(),
    q_bounds=(-9.0, 9.0),
    n_folds=5,
    random_state=0,
).fit(
    trial,
    treatment=["first", "second"],
    baseline=["score"],
    outcome="outcome",
    treatment_probabilities={"first": {0: "half", 1: "half"}},
)
assert "ey_regimen[trial, fold average]" in mixed.estimates
```

The reported mean gives equal weight to the five rules, each evaluated on people
left out when choosing its cutoff. The `half` column comes from the trial design.
If you only have estimated treatment chances, you cannot use them for this combination.
You can instead specify fixed chances yourself with `Stochastic` if that answers your question.

## Shift a continuous dose over time

A plan can change each person's dose at each time point instead of fixing it. A dose is an amount
such as a price, and the plan might raise every month's price by 10%. Name each dose column in
`continuous_treatment=`, mapped to the band of values its doses can take. Write each time point's
change as a policy from `cleverly.interventions`, and put one policy per time point in a
`DynamicRegimen`, the plan object of [Declare a dynamic rule](#declare-a-dynamic-rule).
[Modified treatment policies](policies.md#modified-treatment-policies) describes each kind of
change, including a cap that holds a dose where it is.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast
from cleverly.datasets import make_sequential_pricing
from cleverly.interventions import Scale, Shift, Support
from cleverly.longitudinal import DynamicRegimen

prices, _ = make_sequential_pricing(n=2_000, seed=1)


def band(month):
    engaged = f"engaged_{month}"
    return Support(lambda h: 4 + 2 * h[engaged], lambda h: 8 + 2 * h[engaged])


price_design = LongitudinalTreatment(
    outcome="renewed",
    treatment=("price_1", "price_2", "price_3"),
    baseline=("usage",),
    time_varying=(("engaged_1",), ("engaged_2",), ("engaged_3",)),
    continuous_treatment={f"price_{month}": band(month) for month in (1, 2, 3)},
)
current_prices = DynamicRegimen("current", (Shift(0.0, cap=None),) * 3)
rise_plan = DynamicRegimen("rise 10%", (Scale(1.1, cap=8.0),) * 3)
price_fit = CausalStudy(prices, design=price_design).estimate(
    RegimeContrast({"current": current_prices, "rise 10%": rise_plan}, reference="current"),
    outcome_learner=LogisticRegression(max_iter=1000),
    pseudo_learner=LinearRegression(),
    treatment_learner=make_pipeline(
        PolynomialFeatures(2, include_bias=False),
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    ),
    cross_fit=False,
    random_state=0,
)
rise_effect = price_fit["ate_regimen[rise 10% vs current]"]
low, high = rise_effect.ci
print(round(rise_effect.psi, 3), round(low, 3), round(high, 3), rise_effect.support.label)
```

The rise plan multiplies each month's price by 1.1, but a customer whose raised price would pass 8
keeps their own price that month. Against current prices it lowers renewal by about 4 percentage
points, with a 95% confidence interval from about 2 to 6 points. `price_fit[...]` picks that
comparison by the name the fit gives it, and `.psi` is the estimate and `.ci` the interval.
`Shift(0.0, cap=None)` adds nothing to any price, so the `"current"` plan is the prices customers
actually got.

The label `supported` means a simulation study checked fits like this one: three monthly prices, a
yes-or-no outcome, and the default way of learning the weights described below. The example fits
and checks its models on the same rows (`cross_fit=False`). The study covers that fit, and also
the fit with out-of-fold predictions from five folds or more, where models fitted on other rows
predict each row. The
policy-weighted interval of [When few customers carry the interval](#when-few-customers-carry-the-interval)
needs `cross_fit=False`. The label is read for each estimate: with out-of-fold predictions the study
measured the average outcome under new prices, and not its difference from the current ones, which
reads `experimental`.

### Keep the new doses inside the band

The fit can only learn what customers would do at prices that customers like them actually paid,
so each new price must stay inside the band of prices they could get. Here the band depends on
that month's engagement, which is 0 or 1: prices run from 4 to 8 for a customer who is not engaged
and from 6 to 10 for one who is. The example declares the band with `Support(lower, upper)`. Each
bound is a function of `h`, the history the fit hands it, so the band can read that month's
`engaged_` column. The cap of 8 is the top of the lower band, so a raised price either stays at or below 8 or
goes back to the customer's own price, and the plan never leaves either band.

A plan that never moves a price outside the band needs no cap, as with `Shift(0.0, cap=None)`.
`Scale(1.1, cap=None)` would raise some prices past the top of their band, and the fit refuses it.
The message names the time point and how many customers the raise would send outside the band. Add
a cap that keeps every raised price inside, as the example does with 8.
[Modified treatment policies at a node](../technical-reference/longitudinal-tmle.md#modified-treatment-policies-at-a-node)
states the rule.

### How the fit weighs each customer

The fit corrects its outcome model's predictions with a second model, the treatment model. That
step needs, for each customer and time point, how much more or less common the plan's price is
than the price the customer got, given their history. This number is the density ratio, which the
summary calls the policy ratio. By default the fit learns it with a classifier: the treatment
learner learns to tell the plan's prices from the observed ones, and the summary's `Policy ratio`
line names this route.

When you leave the price range unspecified, the classifier estimates its edges separately
at each visit. It uses training customers still under observation with positive weight and
leaves out prices listed in `dose_atoms=`.

The classifier must follow how the plan changes prices. A 10% rise held at 8 moves high and low
prices by different amounts, so the example gives the classifier squares and products of the
history and the price. With a plain logistic regression the same fit warns with
`SparseInfluenceWarning` that its interval rests on few customers. When your fit gives that
warning, try a richer classifier before you read the interval. If the fit warns with a
`DataWarning` about a few prices far from the rest, pass `ratio="density"`, which learns the ratio
from a binned density of the price instead
([density-ratio route](../technical-reference/scope-and-refusals.md#density-ratio-route)).

### Revenue and other continuous outcomes

For an outcome measured on a scale, such as revenue, pass the lowest and highest values it can
take as `q_bounds=`. Revenue here is renewal (0 or 1) times the last price, which is at most 10, so
the fit takes `q_bounds=(0.0, 10.0)`. Use the values the outcome can take, not the smallest and
largest in your sample. The plan moves customers toward prices where few outcomes were recorded,
and the bounds keep the fit's predictions there inside a possible range. Under a dose plan the fit
refuses a continuous outcome without `q_bounds`, and it stops with an error, rather than trimming
the value, when an outcome falls outside them
([limits of the continuous-policy evidence](../technical-reference/longitudinal-tmle.md#limits-of-the-continuous-policy-evidence)).

### Other dose plans

If each time point records both whether a customer got a discount and how large it was, declare
both columns as one time point
([vector nodes with a continuous component](../technical-reference/longitudinal-tmle.md#vector-nodes-with-a-continuous-component)).
To set the cap from the data, such as the 90th percentile of observed prices, write
`Shift(0.5, cap=DoseQuantile(0.9), target="population")`, and read
[modified treatment policies](policies.md#modified-treatment-policies) for what `target=` means.
To see which larger rises the data can support before you pick one, the
[sequential pricing tutorial](../examples/sequential-pricing.ipynb) compares a 12% rise and a 15%
cut under the same band. To check a fit against a known answer, `price_rise(factor)` from
`cleverly.datasets` builds a rise that stops at the top of each band, `pricing_truth(factors=...)`
gives its exact effect, and `PRICE_BANDS` holds the band.

A policy's maps and bounds at a time point read one history frame that the fit builds once for
that node. Each call gets its own frame, so a column a map replaces or drops does not reach the
next call. On pandas 3 a write to existing values copies first; below pandas 3 it still reaches
the shared frame, so do not write into it.

### What the studies cover

The label (`supported` or `experimental`) checks the method, the number of time points, whether
the fit uses out-of-fold predictions, whether customers drop out, the outcome type, how the ratio
is learned and whether the cap comes from the data. It does not check your classifier or your
band. It checks your plan in some cases. For example, the studies of a cap that comes from the
data moved prices by adding a fixed amount, so such a plan that multiplies prices or changes them
piece by piece reads `experimental`
([limits of the continuous-policy evidence](../technical-reference/longitudinal-tmle.md#limits-of-the-continuous-policy-evidence)).
The price study learned the ratio with a logistic classifier on squares and products, like the
example's.

With the default way of learning the ratio, the
[price study](../technical-reference/method-evidence/mtp-pricing.md) covers two and three time
points, out-of-fold predictions at three, and revenue at three. The last two measured the average
under the new prices only, so the difference from current prices reads `experimental` there. At five time points, on a price
cut, its default interval covered the truth about 92% of the time instead of 95%. So a five-period
fit reads `experimental` unless it takes the policy-weighted interval below. Customers who drop
out between prices are covered only at three time points with out-of-fold predictions
([censored price study](../technical-reference/method-evidence/mtp-pricing-censored.md)).

When your plan differs from the price study's, the nearest evidence is in another study. The
[boundary study](../technical-reference/method-evidence/mtp-boundaries.md) covers plans that run
into a band that depends on the history, the
[tuned-cap study](../technical-reference/method-evidence/mtp-tuning.md) a cap set from the data at
two time points, the
[tuned-cap extensions study](../technical-reference/method-evidence/mtp-tuning-extensions.md) that
cap at a dose with atoms, a policy chosen on each fold, a stopping rule and repeated splits, and the
[vector study](../technical-reference/method-evidence/vector-modified-treatment-policies.md) a
dose recorded beside a yes-or-no treatment. The
[longitudinal policy study](../technical-reference/method-evidence/longitudinal-modified-treatment-policies.md)
checks that the fits match R's `lmtp` package.

### When few customers carry the interval

A dose plan can rest on a few customers with large density ratios, and `SparseInfluenceWarning`
then fires as it does for a sparse regimen. The refit bootstrap of
[Bootstrap for sparse regimens](inference.md#bootstrap-a-fit-over-time) does not help here. On the
five-period price cut of the pricing study, the bias-corrected bootstrap interval (BCa) covered
about 91% to 92% of the time, no better than the default interval
([the interval under heavy cumulative density ratios](../technical-reference/longitudinal-tmle.md#the-interval-under-heavy-cumulative-density-ratios)).

Pass `variance="policy_weighted"` instead. It needs `n_folds=1` (`cross_fit=False` on a study) and
`simultaneous=False`, which turns off the joint band across several estimates. The option also
works out the standard error from every row at the price the plan would set, and reports the
larger of that and the usual one. The interval is never narrower than the default, and it no
longer runs too narrow when a sample happens to miss the rare rows with extreme weights, but it
can be wider than it needs to be.

In large samples its coverage is close to 95% when either the density ratio is known exactly or
the outcome model is right. The option reads `supported` on the price plans at two and five time
points and `experimental` at three. At three time points, as in the example, the study covers the
default interval, so report that one. When the warning fires there, add the policy-weighted
interval beside it to show how much the rare heavy rows could widen it.
[The interval under heavy cumulative density ratios](../technical-reference/longitudinal-tmle.md#the-interval-under-heavy-cumulative-density-ratios)
states which fits it refuses and what it was validated against.

## Count the rows behind each plan

At each visit, count people still under observation who have received treatments the plan
could give them at every visit so far. Even a very small positive chance counts. A zero chance
rules that treatment out. If those people come from only a few clinics, the
[interval can widen](longitudinal.md#clustered-units-and-survey-weights).

Look at the spread of the outcome among followers too. If all the followers who contribute
to the last regression report the same cost, the estimate keeps its point but loses its interval.

By default each prediction comes from models that never saw that row, and this section
does not apply. With `n_folds=1` (`cross_fit=False` on a study) the outcome models are scored on
the rows that fitted them, and a model with many columns for its rows makes the interval too narrow.
So check two counts for each plan at its last time point:

- **Rows.** Count the people whose treatments match the plan at every time point so far and who are
  still observed. The outcome model needs at least 50 of them for every column it fits.
- **Events.** For a yes-or-no outcome, count the events among those people, or the non-events if
  they are rarer. The model needs at least 12.5 of them for every column.

The rows fall quickly. With 1,000 people and two treatment times that each go one way or the other
for half of them, about 250 people follow "always treat" to the end, enough for 5 columns. A
model over time usually has more, because it also adjusts for what was recorded at earlier visits.
If the model of an earlier time point has more columns than the last one, check it too. A hazard
model counts everyone still at risk, on any plan.

An estimate past either count reads `experimental`. Its reason names the plan, the time point and
both numbers:

> At visit 2 the outcome model of plan "always" fits 21 columns to 1,000 effective rows that follow
> the plan and are still observed (0.021 per row) and is evaluated on the same rows.

Estimates at earlier time points can stay `supported`, because more people still follow the plan
there. The fix is to cross-fit, with `n_folds` of five or more, or to adjust for fewer covariates that
you choose before you look at the outcomes. A few people whose outcome is uncertain, among many whose
outcome is almost settled, can narrow the interval even inside both counts. Cross-fit then too.

[Width of a longitudinal regression](../technical-reference/inference.md#width-of-a-longitudinal-regression)
gives the counts for weights, clusters, policies and hazard models.

## Estimate an incremental intervention over time

Pass `IncrementalEffect` to `identify()` and `method="ipsi"` to `estimate()`. Each
`Incremental(delta)` multiplies every unit's odds of treatment by `delta` at every node.
`Incremental(1.0)` is the natural course, and the example uses it as the reference. A node with
three or more levels takes one factor for each level, such as
`Incremental({"high": 2.0, "low": 0.5})`. A level that the mapping does not name keeps the
factor 1.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, IncrementalEffect, LongitudinalTreatment
from cleverly.datasets import make_longitudinal
from cleverly.interventions import Incremental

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
effect = study.identify(IncrementalEffect([Incremental(1.0), Incremental(2.0)]))
result = effect.estimate(
    method="ipsi",
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(),
    censoring_learner=LogisticRegression(),
    n_folds=5,
    random_state=0,
    simultaneous=False,
)
assert result.config.estimator == "ipsi"
assert list(result.estimates) == ["ate_regimen[odds x2 vs natural course]"]
print(result.summary())
```

The `ipsi` method fits the one-step estimator of Kennedy (2019), with the dropout weights of Kim,
Kennedy and Naimi (2021). It needs no treatment positivity at a tilt node. It is not doubly
robust, so give `treatment_learner` a learner that can fit the mechanism at every node.
`available_methods()` lists `tmle` and `sdr` as unavailable for an estimated tilt, with the
reason. The [weekly orders tutorial](../examples/weekly-outcomes.ipynb) fits the odds tilt,
doubling each customer's odds of a free-shipping code over three weeks.

| task | how |
| --- | --- |
| fit the engine directly | `IPSI([Incremental(1.0), Incremental(2.0)], ...)` from `cleverly.longitudinal` |
| use one tilt per node | `DynamicRegimen("ramp", (Incremental(1.5), Incremental(2.0)))` |
| tilt one node and fix another | `DynamicRegimen("tilt then stop", (Incremental(2.0), 0))` |
| tilt a node with three levels | `Incremental({"high": 2.0, "low": 0.5})`. A scalar there is refused before any learner, and so is a key that is not a level of the node |
| declare a known treatment mechanism | pass `treatment_probabilities=` to the design. The tilt is then a known policy. With varying weights, `LTMLE` reads it as one only with `mechanism_law="target"`, or when every declared chance is 0 or 1. Otherwise `"sample"` makes it refuse, and `IPSI` estimates the tilt. See [how to combine a tilt with a fitted rule](#change-the-odds-at-one-visit-and-learn-a-rule-at-another) |

A level can leave the outcome range, because the estimate is an average of influence-function
values. The fit then warns with `ParameterSpaceWarning`. A risk curve can also be non-monotone
across horizons. A mean of a non-absorbing outcome $Y_t$ is the end-of-study estimand on the panel
truncated after node $t$. Earlier $Y_s$ are covariates there (Kim et al. 2021, Theorem 3.1).

A fit with a node of three or more levels carries the label of the registered study
[categorical incremental policies](../technical-reference/method-evidence/categorical-incremental.md)
when it matches that study's rows. Any other such fit is labelled `experimental`. The studies
also bound the size of a tilt and [the number of folds](reading-output.md#read-the-support-label). Divide its largest factor by its smallest, counting 1 for a level
it leaves alone: the studies reach 2 on two-level nodes and 4 on three-level nodes, and a wider
tilt is labelled `experimental` with a reason that gives both numbers. The label checks each factor
too. On a yes-or-no treatment the studies checked no change and the factors 0.5 and 2, so an
estimate under another factor reads `experimental`.

`IPSI` fits Kennedy's odds tilt. The `ipsi` function of R's `lmtp` package fits a different plan,
`RiskRatioTilt(delta)` from `cleverly.interventions`. With `delta` below 1, each treated person
keeps their treatment with chance `delta` at each time point, and with `delta` above 1, each
untreated person stays untreated with chance `1 / delta`. Declare it as a node, as in
`DynamicRegimen("rr 0.5", (RiskRatioTilt(0.5),) * 2)`, and fit it with the default method. Its
study fitted `delta` 0.25, so an estimate reads `supported` at that `delta` and `experimental` at
any other, apart from 1, which changes nothing.
[Incremental interventions over time](../technical-reference/longitudinal-tmle.md#incremental-interventions-over-time)
states the contract.

## Summarize several plans with a trend line

Instead of one mean per plan, you can fit a straight line through the plans' means, such as the
mean outcome against how many time points a plan treats. You choose the line's form, called a
working model (`MSM`), and ask for its coefficients with `MSMProjection`. The coefficients estimate the best line through the true plan
means, with each plan weighted equally, whether or not those means fall on a line. Only when they
do is the slope the effect of one more treated time point. If the model lets the effect differ by a
trait that few people have, that coefficient's interval widens to match, and with fewer than 3 such
people it has none ([the rows behind a
coefficient](conditional-effects.md#a-modifier-value-that-few-rows-have)).

When you choose a [stopping rule](../technical-reference/longitudinal-tmle.md#targeting-options-at-each-node)
based on sample size, the fit counts each person with positive weight once across plans.
In clustered data it counts each cluster with positive weight once.

The coefficient also has no interval when too few of those people have an event to show how uncertain the
coefficient is. In a survival fit one visit without an event in the group can be enough. You can use
fewer visits or longer time intervals, join the group with a similar one, or report the estimate
without an interval. In an SDR or IPSI survival projection, `event_free_visits` identifies
the affected plan and visit when the regression used only zeros or only ones.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, MSMProjection
from cleverly.datasets import make_longitudinal
from cleverly.msm import MSM

trend_frame, trend_truth = make_longitudinal(n=2_000, seed=11)
trend_study = CausalStudy(
    trend_frame,
    design=LongitudinalTreatment(
        outcome="Y",
        treatment=("A1", "A2"),
        baseline=("W1", "W2"),
        time_varying=((), ("L2",)),
        censoring=("C1", "C2"),
    ),
)
treated_points = {"never": 0, "early": 1, "always": 2}


def duration(plan, horizon, covariates):
    n = len(covariates)
    return np.column_stack([np.ones(n), np.full(n, treated_points[plan])])


line = MSM(design=duration, terms=("intercept", "time points treated"), design_kind="known")
trend = trend_study.estimate(
    MSMProjection(line, regimens={"never": 0, "early": (1, 0), "always": 1}),
    outcome_learner=LogisticRegression(max_iter=1000),
    pseudo_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    censoring_learner=LogisticRegression(max_iter=1000),
    random_state=0,
)
print(trend.coefficients()[["estimand", "psi", "ci_lower", "ci_upper"]])
```

The three plans treat at neither time point, at the first only, and at both. The slope row,
`msm_regimen[time points treated]`, reads 0.171 (0.139 to 0.203): on this line, each extra time
point treated raises the chance of the outcome by about 17
percentage points. Only simulated data come with the
truth. Here the true plan means in `trend_truth` are 0.419, 0.644 and 0.780, and the
least-squares line through them has intercept 0.434 and slope 0.181, inside both intervals.

Check each coefficient's interval separately. If the bound on the probability of following
a plan hides too much of the uncertainty, you still get the fitted line. An interval for
the intercept does not guarantee one for the slope. See [the bound checks](longitudinal-estimators.md).

The design function receives each plan's name, the time point the mean is taken at, and the
covariates, and returns one column per term. `design_kind="known"` declares that you wrote it
without looking at the data. The fit refuses a design function without that declaration, because
a design computed from the sample could leave the standard error wrong. `MSM.linear()` is refused
over plans, because a plan's name is not a dose, so code each plan as a number yourself, as
`treated_points` does. A design whose columns repeat each other across the plans, such as two
constant columns, is refused too.
[MSM projections](../technical-reference/msm-projections.md#variations) lists the other options.

The fit cross-fits by default (`n_folds=10`), so each row's predictions come from models trained
without that row.
[The longitudinal projection](../technical-reference/msm-projections.md#the-longitudinal-projection)
states the construction, and two simulation studies check it,
[in sample](../technical-reference/method-evidence/ordinary-longitudinal-msm-projection.md) and
[cross-fitted](../technical-reference/method-evidence/cross-fitted-longitudinal-msm-projection.md),
so both coefficients here carry the `supported` label.
[Marginal structural models](estimands.md#marginal-structural-models) shows the same summary for
one treatment, and [a trend across three contact schedules](../examples/msm-projections.ipynb)
works a full example.
[Summarize the risk curves with a trend line](survival.md#summarize-the-risk-curves-with-a-trend-line)
fits such a line over risk curves.
