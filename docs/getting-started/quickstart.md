# Quickstart

A health plan wants to know whether offering patients a navigation program after hospital
discharge raises their 30-day transition score, where a higher score means a smoother return
home. On simulated data where the true effect is 1.5
points, this page estimates it at 1.51 points, with a 95% confidence interval from 1.42 to 1.60.
The answer is causal only if the recorded patient characteristics include everything that drove
both the offer and the score, and no data can check that. Because the data are simulated, you can
compare each number with the truth.

The page needs a data-frame library: install `cleverly[all]` or `cleverly[pandas]`
([installation](installation.md)).

## The situation

A regional health plan offers **care-transition navigation** to adults who leave hospital for home.
Discharge teams decide who receives the offer, and nobody randomizes it, so the offered and
other patients can differ before the offer. Each row of the data is one discharged adult. The
[examples index](../examples/index.md#the-shared-study-design) describes the program.

| column | role | measured |
| --- | --- | --- |
| `discharge_risk`, `prior_utilization`, `medication_burden`, `age` | patient characteristics (covariates) | before the offer |
| `transition_navigation` | the treatment: 1 if the team offered navigation, 0 for usual support | at discharge |
| `transition_score` | the outcome: a 30-day transition score, in simulated points | at day 30 |

Each patient has two possible scores: the score had the team offered navigation, and the score
under usual support. The data show only one of them for each patient, so the analysis has to
estimate the other from similar patients who got the other option.

A covariate that changes both the chance of an offer and the score is a confounder. Adjust only
for characteristics measured before the offer. Completed navigator contacts, for example, happen
after the offer and are part of how it works; adjusting for them would remove part of the effect.

:::{dropdown} Details: the causal graph and deaths
With $W$ the four covariates, $A$ the offer and $Y$ the score, the analysis assumes this graph:

```text
   W = (discharge_risk, prior_utilization, medication_burden, age)
          |                      |
          v                      v
          A  ------------------> Y
```

$W \to A$: the covariates change the chance of an offer (in this simulation `age` does not).
$W \to Y$: the covariates change the score. $A \to Y$: the effect the question asks about. No other
node: no unmeasured variable affects both $A$ and $Y$, and no variable measured after the offer is
in $W$. The two possible scores are written $Y^1$ (offer) and $Y^0$ (usual support).

The score has no worst value, so a death cannot be scored as the worst outcome. The page uses the
hypothetical strategy: the score the patient would have had had they not died. The simulation
draws no deaths, so the choice does not change any number here.
:::

## The question to answer

The program sponsor asks one question: how much would the mean 30-day score change if every
eligible adult received the offer, rather than usual support? That quantity is the average
treatment effect (ATE) in the discharged population. A simple difference between offered and
other patients does not answer it, because confounders make those groups differ before the offer.

Four conditions let the data answer the question. The code prints them under the names in the
first column; textbooks use the names in parentheses.

| condition | what it requires | how you check it |
| --- | --- | --- |
| well-defined treatment (consistency) | every offer means the same thing, so a patient's observed score is the score they would have under the offer they got. A phone call for some patients and a home visit for others would break it if the two work differently | judgment: one well-defined offer |
| no interference | one patient's offer does not change another patient's score | judgment: the program design |
| no hidden confounding (no unmeasured confounding) | among patients with the same covariates, who got the offer is unrelated to the scores they would have had | judgment; no test on these data can confirm it |
| overlap (positivity) | each kind of patient had some chance of each option | partly from the data: the fitted offer chances |

:::{dropdown} Details: the estimand and its identification
The estimand is $\psi = E[Y^1] - E[Y^0]$. Under the four conditions,
$\psi = E_W[E(Y \mid A=1, W) - E(Y \mid A=0, W)]$, so it can be computed from the observed data.
The average effect on the treated (ATT) answers another question, the effect among the patients
the teams chose. In this simulation the effect is the same for everyone, so the two are equal; on
real data they can differ.
:::

## Describe the data and the question

The code first describes the data: which column is the outcome, which is the treatment, and which
covariates to adjust for (`PointTreatment`, a design with one treatment given once, inside a
`CausalStudy`). It then names the question
(`ATE(reference=0)`, the offer compared with usual support, coded 0). `study.identify` checks that
the question fits the data's columns and roles, and lists the conditions the answer will rest on
and the methods that can estimate it. It fits no model.

```python
import numpy as np
from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_linear_ate
from sklearn.linear_model import LinearRegression, LogisticRegression

# With your own data, load your table here, such as pd.read_csv(...), skip the renaming,
# and put your column names in PointTreatment below.
frame, truth = make_linear_ate(n=2_000, seed=7)
columns = {
    "Y": "transition_score",
    "A": "transition_navigation",
    "W1": "discharge_risk",
    "W2": "prior_utilization",
    "W3": "medication_burden",
    "W4": "age",
}
frame = frame.rename(columns=columns)

study = CausalStudy(
    frame,
    design=PointTreatment(
        outcome="transition_score",
        treatment="transition_navigation",
        adjustment=("discharge_risk", "prior_utilization", "medication_burden", "age"),
    ),
)
effect = study.identify(ATE(reference=0))
print(effect.summary())
```

In the Conditions table, the `checkable` column marks three of the four conditions as uncheckable,
which is expected. A question the design cannot answer would stop here with an error,
before any fit. The Methods table lists the default method, TMLE, and four related estimators ([other methods for the same question](#other-methods-for-the-same-question)
compares them). [Data and study design](../user-guide/data-design.md) gives the rules for each
column role, including weights, clusters and missing outcomes.

## Why a simple comparison misleads

In the simulation, `discharge_risk` raises both the chance of an offer and the score, while
`prior_utilization` and `medication_burden` each raise one of the two and lower the other. The code
below compares the mean scores of offered and other patients in one million simulated patients, so
sampling noise cannot explain any gap.

```python
# A fresh draw of the simulated data, with its original column names (A: offer, Y: score).
population, _ = make_linear_ate(n=1_000_000, seed=8)
treated = population["A"] == 1
association = population.loc[treated, "Y"].mean() - population.loc[~treated, "Y"].mean()
print(f"population difference in means: {association:.2f}")
print(f"population ATE:                 {truth['ate']:.2f}")
```

The simple difference is 1.62 points, against a true effect of 1.50. The extra 0.12 points, about
8% of the effect, come from who got the offer, and more data would not remove them.

## Estimate the effect

The fit needs two helper models, which the package calls nuisance models: an outcome model, which
predicts the score from the offer and the covariates, and a treatment model, which predicts the
chance of an offer from the covariates. Targeted maximum likelihood estimation (TMLE), the default
method, fits the outcome model, then adjusts its predictions using the treatment model, giving more
weight to patients who got the option that was unlikely for patients like them. When the treatment
model is close to right, the adjustment removes most of the bias a slightly wrong outcome model
would leave. Here both models are simple, a linear regression and an unpenalized logistic regression
(`C=np.inf`), because that is how the data were simulated. Each model is fitted on every row
(`cross_fit=False`) instead of being cross-fitted, because for a score with no fixed range, like
this one, that is the only route the package offers. [On your own data](#on-your-own-data)
explains the alternative and what to change.

```python
result = effect.estimate(
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
    cross_fit=False,
    random_state=7,
)
print(result.summary())
estimate = result["ate"]  # psi is the estimate, ci its 95% interval
print(f"TMLE: {estimate.psi:.3f}, 95% CI [{estimate.ci[0]:.3f}, {estimate.ci[1]:.3f}]")
# Only simulated data has a known truth; drop this line on your own data.
print(f"population ATE: {truth['ate']:.3f}")
```

The `ate` row's interval contains the true 1.5. The header's probability limits are the bounds the package puts on
each predicted offer chance, so that no patient whose offer was almost certain or almost
impossible gets an extreme weight; the defaults suit most data. The interval is widened on the
side where a skewed score makes a miss more likely, and these data show almost no skew, so it is
centred on the estimate.
[Read cleverly's output](../user-guide/reading-output.md) explains each label and note.

:::{dropdown} Details: how the interval and the bounds are built
For a continuous outcome without clusters, the package uses a t distribution and widens the
interval on the side where a skewed outcome makes misses more likely. Here the two sides differ by
less than 0.0001, and with this many rows the t distribution is close to the normal one. For a
yes/no outcome, the interval of a mean or of the ATE is built differently, so that it stays inside
the possible range. [Small-sample scale](../technical-reference/inference.md#small-sample-scale)
gives both constructions. The probability limits are [0.01471, 0.9853]. The package also rescales
the score to between 0 and 1 for the adjustment step and maps the estimate back.
:::

The `support` column reads `experimental`. The score has no declared bounds, so the fit
raises `OutcomeTailWarning`. Even a sample with little skew can miss rare extremes.
Here we know how the scores were generated. On real data, check independent records for
[rare outcomes](../user-guide/inference.md#when-rare-outcomes-are-missing) before relying
on the interval.

```python
print(result.to_frame()[["estimand", "psi", "ci_lower", "ci_upper", "support"]])
```

The [support label](../user-guide/reading-output.md#read-the-support-label) explains which
study the fit matches and why the label can still read `experimental`.

## Check the fit and its sensitivity

`assess()` runs the standard checks on the fitted result: overlap, the two helper models, whether
the adjustment step did its job, and how strong a missing confounder would have to be. It refits no
model unless you ask.

```python
assessment = result.assess()
print(assessment.summary())
```

Nothing needs attention: the only pass-or-fail check, equations solved, passed. TMLE's adjustment
step is built to make its estimating equations hold. If they failed, the interval could
not be trusted. Passing cannot show that either model is correct.

The overlap row says no patient's offer chance reached a limit, so the
estimate does not lean on the bounds. The Not run table lists the checks the default call skips;
for each check deferred because it is slow or needs an argument, the first note gives the call.
On real data, run at least the refutation tests and the covariate benchmark (shown next) before
you report.
[Run every check at once](../user-guide/assessment.md#run-every-check-at-once)
explains the three tables.

The unmeasured-confounding row reports 0.514. A missing confounder has two strengths. On the score
side, it is the share of the score's variation left after adjustment that the confounder would
explain. On the offer side, it is how much the confounder would add to predicting who got the offer beyond
the recorded covariates, measured on the average squared weight TMLE gives each patient. A confounder with both strengths at
0.514 could, at worst, move the estimate to zero; one with both below 0.514 could not.
[Omitted-variable
bounds](../technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
give the exact definitions.

Whether 0.514 is large depends on your covariates. The benchmark measures how strong a missing
confounder would be if it mattered as much as one you recorded, and the bounds say how far it could
move the estimate:

```python
# Name a covariate you recorded and understand well.
benchmark = result.sensitivity.benchmark(covariates=["discharge_risk"])
print(benchmark.summary())
print(result.sensitivity.omitted_confounding(benchmark=benchmark).summary())
```

Leaving out `discharge_risk` would move the estimate from 1.51 to 1.78. It is strong on the score
side (0.870) but weak on the offer side (0.020): once the other covariates are known, it adds
little to predicting who got the offer. The bounds show that a missing
confounder like it could shift the estimate by at most about 0.28, so it could not erase the
effect; whether such a variable exists is a question about your data.

The E-value row asks the same question as a risk ratio. If a missing confounder were tied equally
strongly to the offer and the score, each tie would have to be about 3.5 to explain the effect away.
The number is approximate, because the package first converts the score's effect to a risk ratio,
about 2.05 here ([E-value](../technical-reference/validation-methods.md#e-value)).

The ties can also be unequal: 3 with one and about 4.3 with the other would do as well. So judge
the pair, not each tie alone. On this scale, a factor with both ties below 3.5, or with either tie
below 2.05, could not explain the effect away. For any other pair, look at the curve that
`result.sensitivity.evalue().plot()` draws. The interval gives way a little sooner: equal ties of
about 3.34 each would be enough to make it reach zero.

[Sensitivity analysis](../user-guide/sensitivity.md) covers the other checks, and [plot
results](../examples/plots.ipynb) draws the overlap, balance and sensitivity figures.

:::{dropdown} Details: what each check shows and what backs the interval
| check | what it shows | what it does not show |
| --- | --- | --- |
| the true effect of the simulation | this estimate is 0.013 from it | how the interval behaves over repeated samples |
| equations solved, `result.diagnostics.score_equations()` | the adjustment step solved the efficient influence-curve equation | that either helper model is correct |
| overlap, `result.diagnostics.support()` | no patient's fitted offer chance reaches a bound, and the effective sample size (what the weighted data are worth in equally weighted patients) is above 97% of each arm | overlap in the whole population |
| the [canonical point-treatment TMLE study](../technical-reference/method-evidence/canonical-point-treatment-tmle.md) | the ATE interval covers the true effect in 94.94% of draws on a bounded continuous outcome with a varying effect | coverage for this unbounded score |
| the [asymmetric interval study](../technical-reference/method-evidence/asymmetric-wald-intervals.md) | the skew-widened t interval keeps close to 95% coverage for subgroup estimates of skewed and symmetric continuous outcomes | coverage on this simulation |
| the omitted-variable sensitivity analysis | the confounder strength that would move the estimate to zero | whether such a confounder exists |

The bounds at the benchmark strengths are 1.237 to 1.788. The equal-strength E-values are 3.52
for the estimate and 3.34 for the interval's end nearest zero.
:::

## What the result means

If every eligible adult received the navigation offer, the mean 30-day score would rise by about
1.5 points compared with usual support, with a 95% interval of 1.42 to 1.60. The simulated score
has no real-world unit; 1.5 points is about 0.8 standard deviations of the score. On real data,
judge the size against a change that matters for the program. The estimate describes the
sampled population, and the offer, not completed navigation.

The four conditions hold here because the data were simulated that way; on real data each needs an
argument from how the program ran. The ATE is an average, so it says nothing about which patients
gain most, and it belongs to this population. One simulated sample also cannot show that the
interval covers the truth 95% of the time. The studies above measured other outcomes.
Report this interval as experimental because no bounds were declared.

## On your own data

On your own data the true models are unknown, so keep the default out-of-fold fitting
(cross-fitting: each row's prediction comes from models fitted without it) and use flexible
models. What else you need depends on the outcome.

- For a yes/no outcome, verify that only 0 and 1 are possible. The fit warns even when you
  specify this yourself because the sample alone cannot establish it.
- A continuous outcome with a range you can state from how it is measured needs that range, such
  as `q_bounds=(0, 100)` for a 0-to-100 score, passed to `estimate()`. Reading the range off the
  data instead would let the held-out rows shape the models that predict them, which breaks the
  separation cross-fitting relies on, so the package refuses cross-fitting without declared bounds
  ([fold and outcome-scale rules](../technical-reference/cv-tmle.md#fold-and-outcome-scale-rules)).
- A continuous outcome with no such range, like this page's score, has no cross-fitted route.
  For an in-sample fit, use simple models you can justify and check them with
  [the learner checks](../user-guide/methods-learners.md#choosing-and-checking-learners).
  Give the outcome model at most one column for every 50 rows, counting the treatment, each
  dummy variable and each product term. With more, the interval can be too narrow
  ([in-sample width](../technical-reference/inference.md#width-of-an-in-sample-outcome-model)),
  so choose fewer covariates before you look at the outcomes.
  Report the experimental label and check independent records for rare extremes.

A yes/no outcome, such as a successful transition, looks like this:

```python
from cleverly.datasets import make_binary_outcome
from sklearn.ensemble import HistGradientBoostingClassifier

transitions, _ = make_binary_outcome(n=2_000, seed=11)
binary_study = CausalStudy(
    transitions,
    # With your own data, put your outcome, treatment and covariate columns here.
    design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
)
binary_effect = binary_study.identify(ATE(reference=0))
print(binary_effect.planned_fits(random_state=7))
binary_result = binary_effect.estimate(
    outcome_learner=HistGradientBoostingClassifier(max_iter=50, random_state=0),
    treatment_learner=LogisticRegression(max_iter=1000),
    random_state=7,
)
print(binary_result.summary())
```

The summary's header says the predictions came from 10 folds, and the `ate` row says the offer
raises the chance of a successful transition by about 22 percentage points, with its interval. Both slots here need models that predict probabilities. When you leave out both learners, the package
combines three scikit-learn models (gradient boosting, a random forest and a lasso), weighted by
how well each predicts on held-out folds. The first print, `planned_fits`, counts that work before
you start: 360 candidate fits for this question, which often take half a minute to two minutes
([count the model fits](../user-guide/run-time-and-memory.md#count-the-model-fits-before-a-long-run)).

## Go deeper

### Why TMLE with these settings

TMLE fits the outcome model, then updates it with a term built from the treatment model, so that
the estimate solves the efficient influence-curve equation. Large-sample inference requires
overlap, sufficiently fast convergence of the helper models, control of overfitting and a
well-estimated, finite, positive variance.

Here the linear and logistic models match the
simulation and are simple enough to fit on every row. The simulated score has normal errors.
That knowledge comes from the simulation, independently of the sample. The score has no fixed
range, so the cross-fitted route, which needs `q_bounds`, is unavailable. See
[rare outcomes in point TMLE](../technical-reference/inference.md#rare-outcomes-in-point-tmle).

### Other methods for the same question

The Methods table lists five estimators of the same ATE; they differ in how they handle a hard
case. This page uses `tmle`. Collaborative TMLE (`collaborative_tmle`) chooses how much of the
treatment model to use, which helps when one covariate almost decides who gets the offer
([a strong predictor of treatment](../examples/collaborative-tmle.ipynb)). With its default search
it reports the estimate without an interval; the
[inference status](../technical-reference/inference.md#inference-status) table names the
settings that report one. DR-TMLE (`drtmle`) adds corrections meant to keep the interval valid
when one helper model is wrong; the package establishes this only in some cases, such as known
treatment probabilities, and in every case an analyst can name before a fit, the ordinary TMLE
interval holds wherever DR-TMLE's does
([DR-TMLE](../technical-reference/dr-tmle/index.md)). Adaptive-propensity weighting
(`adaptive_iptw`) fits no outcome model and reports an interval only when the treatment
probabilities are known, as in a trial
([adaptive-propensity IPTW](../technical-reference/adaptive-iptw.md)).
`effect.available_methods()` lists every method with the reason the others do not fit, and the
[methods and learners guide](../user-guide/methods-learners.md#one-treatment-outcome-measured-once) lists the
methods for this design and what each is for.

Riesz-representer TMLE (`riesz_tmle`) learns the weights for the correction directly, without
a treatment model. With one round of cross-fitting and no sampling weights or clusters, the
default fit for a yes/no outcome can match [a validation study](../technical-reference/riesz-tmle.md#catalog-refusals-and-evidence).
Both arm means, the ATE, the risk ratio and the odds ratio still read `experimental`
(`sparse_arm_plugin`), whether outcomes are complete or missing at random.
Without treatment probabilities, the fit cannot [check how many rows effectively support each treatment group](../user-guide/inference.md#treatment-groups-with-few-effective-rows).
It reports intervals without adjusting for the influence of those rows.

A [smooth treatment policy matching study row RZ03](../technical-reference/riesz-tmle.md#catalog-refusals-and-evidence)
for a continuous outcome with declared bounds reads `supported` (`influence_curve`).

## Choose the next path

- Read the [workflow](../workflow.md) before adapting the quickstart to real observational data. It
  also shows how to record a written study description (`StudyProtocol`).
- Read [data and study design](../user-guide/data-design.md) to map your columns to roles.
- Read [point-treatment TMLE](../examples/point-treatment-tmle.ipynb) for an analysis with nonlinear
  helper models and flexible learners.
- Use the [estimands guide](../user-guide/topics/estimands.md) to choose a question.
- Use the [methods and learners guide](../user-guide/methods-learners.md) before you change the
  default learners.
- Read [what cleverly can estimate](../user-guide/capabilities.md) for the questions the package answers,
  and why it refuses a request it cannot answer correctly.
- Consult the [technical reference](../technical-reference/index.md) for equations, assumptions,
  citations, implementation provenance, and correctness evidence.
