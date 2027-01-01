# Direct and indirect effects

A mediation analysis splits a treatment's effect into the part that runs through a later variable,
the mediator, and the rest. For example, a care program may lower readmissions partly because it
raises medication adherence (the indirect effect, through the mediator) and partly in other ways
(the direct effect). `cleverly` estimates these effects with `MediationTMLE`, the method of Díaz,
Hejazi, Rudolph and van der Laan (2021), for a treatment given once. It also estimates the effects
of making the treatment more or less likely, rather than of setting it, after Hejazi, Rudolph,
van der Laan and Díaz (2023).

## You choose and check the models

The estimate rests on six prediction models, and you choose all of them:

- `treatment_learner`: who gets the treatment, given the covariates;
- `intermediate_learner`: the mediator-outcome confounder, a later variable that the treatment
  changes and that affects both the mediator and the outcome, given the treatment and covariates;
- `outcome_learner`: the outcome, given the treatment, the confounder, the mediators and the
  covariates;
- `mediated_treatment_learner` and `mediated_intermediate_learner`: the treatment and the
  confounder given the mediators as well. `None` reuses the first two;
- `pseudo_learner`: two regressions of intermediate quantities the fit computes on the treatment
  and covariates, or four for the incremental effects below, two of them on the covariates
  alone. It must accept a real-valued target.

Checking those models is your job. The interval is right when each model is close enough to the
truth, as the [rate conditions](../technical-reference/mediation.md#rate-conditions) of Theorem 3
of Díaz et al. (2021) state, or for the incremental effects the
[conditions](../technical-reference/mediation.md#robustness-and-rate-conditions) of Theorem 4.1 of
Hejazi et al. (2023). The package cannot check that for you. `result.validate()`
checks the out-of-fold fits of the first five models, but not the `pseudo_learner` regressions or
the closeness condition. Validate every model as you would any
prediction model, on held-out data; [check the learners](#check-the-learners) shows what
`result.diagnostics.learners()` reads for you.

## Estimate the interventional effects

Declare the mediators, and the confounder if there is one, with `MediatedTreatment`. Then ask for
`InterventionalMediation()`. The example simulates visits where a program `A` changes an
adherence score `M`, both directly and through a follow-up call `Z`, and the outcome `Y` is a
readmission.

```python
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, InterventionalMediation, MediatedTreatment

rng = np.random.default_rng(0)
n = 2000
w1, w2 = rng.normal(size=n), rng.normal(size=n)
a = rng.binomial(1, expit(0.4 * w1 - 0.3 * w2))
z = rng.binomial(1, expit(-0.4 + a + 0.5 * w1))
m = 0.5 * a + 0.6 * z + 0.3 * w1 + rng.normal(size=n)
y = rng.binomial(1, expit(-0.8 + 0.5 * a + 0.4 * z + 0.5 * m + 0.3 * w2))
visits = pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Z": z, "M": m, "Y": y})

study = CausalStudy(
    visits,
    design=MediatedTreatment(
        outcome="Y",
        treatment="A",
        mediators=("M",),
        adjustment=("W1", "W2"),
        intermediate_confounder="Z",
    ),
)
result = study.estimate(
    InterventionalMediation(),
    outcome_learner=LogisticRegression(),
    treatment_learner=LogisticRegression(),
    intermediate_learner=LogisticRegression(),
    pseudo_learner=LinearRegression(),
    random_state=0,
)
print(result.summary())
```

The summary has six rows. `ey_med[a=1,m=0]` is the mean outcome if everyone were treated but their
mediators were drawn as if untreated, and the other two rows of that form read the same way. `ide`
(the direct effect) is `ey_med[a=1,m=0]` minus `ey_med[a=0,m=0]`, `iie` (the indirect effect) is
`ey_med[a=1,m=1]` minus `ey_med[a=1,m=0]`, and `ite` (the total) is their sum. Pass
`InterventionalMediation(scale="ratio")` for the same effects as risk ratios, reported as `ide_rr`,
`iie_rr` and `ite_rr`.

The fit splits the rows into ten folds by default, and each row's predictions come from models
trained without it. A continuous outcome needs its known range, `q_bounds=(lower, upper)`.

## Check the learners

`result.diagnostics.learners()` reads the six models through their effect on the estimate. The
calibration check tests the out-of-fold treatment, mediator and outcome models and the
pseudo-regressions in one family. It also checks the weights the estimate divides by: within
groups of rows with similar fitted probabilities, the weighted share of rows that took each treatment
or mediator value should match what the model predicts. `cleverly.validation.inverse_weight_calibration(result)`
prints that check alone, and
[reading a finding](assessment.md#read-an-inverse-weight-finding) says what it means. The history test asks whether the residuals of each binary
mechanism (`g`, `h`, `q` and `r`) still depend on the covariates the model was given.

```python
report = result.diagnostics.learners(checks=("calibration", "history"), random_state=0)
print(report.summary())
```

A flag says a model misses structure in its inputs. Its error reaches the estimate only multiplied
by the outcome regression's error, so a flag is not a biased estimate, and no flag does not
certify the model. Leave out `checks=` for the defaults, which add the overfit gap, the drift and
the learner swaps, each a refit of the fit. The swaps refit the main-terms GLM and the default
library in every role, and the library's refits take minutes where the GLM's take seconds, so run
`plan_only=True` first: it counts the refits and the library's fits inside them. The
[learner checks](../technical-reference/nuisance-learners.md#checks-of-one-fits-learners) page
lists what each check reads.

## Natural effects without a confounder

When no later variable affects both the mediator and the outcome, leave out
`intermediate_confounder` and ask for `NaturalMediation()`. It reports `nde`, `nie` and `nte`, and
needs no `intermediate_learner`. With a confounder declared, `NaturalMediation()` refuses, because
the natural effects are then not identified from the data.

## Effects of making treatment more or less likely

Setting everyone's treatment can be far from any policy you could run. An incremental intervention
instead multiplies each person's odds of treatment by a number $\delta$: `Incremental(2.0)`
doubles the odds, `Incremental(0.5)` halves them, and people who would almost never be treated
stay almost never treated. Ask for `IncrementalMediation()` with one or more of them, on the same
binary treatment and design.

```python
from cleverly import IncrementalMediation
from cleverly.interventions import Incremental

shifted = study.estimate(
    IncrementalMediation([Incremental(2.0)]),
    outcome_learner=LogisticRegression(),
    treatment_learner=LogisticRegression(),
    intermediate_learner=LogisticRegression(),
    pseudo_learner=LinearRegression(),
    random_state=0,
)
print(shifted.summary())
```

`ey_med_ipsi[natural]` is the mean outcome under the treatment pattern the data show.
`ey_med_ipsi[odds x2]` is the mean outcome if the odds of treatment doubled, with the confounder and
the mediators following the new treatment, and `ey_med_ipsi[odds x2|natural mediator]` is the same
with the mediators kept at their observed distribution. `de_ipsi[odds x2]` (the direct effect) is
the third mean minus the first, `ie_ipsi[odds x2]` (the indirect effect) is the second mean minus
the third, and `te_ipsi[odds x2]` is their sum, the change from doubling the odds. The source paper
reports the opposite sign, observed minus intervention. These effects need no cross-world
assumption, and they are reported as differences only.

If you supply `name=`, choose a name other than `natural`, which already labels the first
mean. The fit adds `|natural mediator` to each name for the third mean. For example,
you can use `up` and `up-other` together, but `up` and `up|natural mediator` would give
two means the same name.

## What the effects assume

Both kinds of effect need no unmeasured common cause, given the covariates, of the treatment and
the outcome, of the treatment and the mediators, and of the mediators and the outcome once the
treatment (and the confounder, if declared) is known. Every person must have had a real chance of
each treatment, and the mediators must be possible under either treatment. The natural effects
also need an assumption no experiment can check: that a person's outcome under one treatment does
not depend on what their mediator would have been under the other, beyond what the covariates
explain. The interventional effects do not need it, which is why they are the default when a
confounder exists.

## How much to trust the interval

For a binary outcome the indirect effect can have a wide interval when
few outcomes distinguish the two interventions. The same check applies to
incremental effects. It does not check for rare mediator events.

If every control has the same cost, a mean that uses control outcomes has no interval.
An indirect effect can still have one if both means use treated outcomes.

Each estimate carries a `supported` or `experimental` label. A fit with two treatment levels and
out-of-fold predictions from at least 10 folds, the default and the number the studies ran, reads `supported` for the interventional, natural and incremental effects of
a yes/no outcome, as differences. When you declare a confounder, so do the interventional effects of
a yes/no outcome as risk ratios, and those of a bounded continuous outcome as differences. For a
bounded continuous outcome the study checked the interval with correct models only. The label does
not look at your models: the registered study validates the interval with correct models, so the
claim holds only when yours are close enough.

An in-sample fit, a fit with fewer folds, a treatment with three or more levels, the natural and incremental effects of a
continuous outcome and the natural effects as ratios (`nde_rr` and its siblings) read
`experimental`. Without a confounder, so do the interventional effects as ratios (`ide_rr` and its
siblings) or of a continuous outcome, because no study measured them in that design. A fixed
`g_bounds` above the `"auto"` value reads `experimental` too, because it truncates the treatment
probabilities inside their range.

A quantity you derive from the estimates with `result.contrast()` reads `experimental`, and so
does a `result.ratio()` unless it equals a ratio a study calibrated. When many rows have a fitted
probability below the truncation bound, the fit warns `PositivityWarning`: the interval may then
miss the effect. The [technical reference](../technical-reference/mediation.md) gives the reasons.

The [validation study](../technical-reference/method-evidence/mediation-effects.md) found the
interval calibrated on every law it checked. On its hardest law, with a mediator whose distribution
shifts strongly with the confounder, the 95% interval of the indirect effect covered about 94% of
the time at 2,000 rows. With a wrong treatment model, or a wrong model of the confounder given the
mediators, the estimate stayed close to the truth but was up to 1.8 times as variable as with
correct models. With a wrong model of the treatment given the mediators
(`mediated_treatment_learner`), the estimate of the indirect effect stayed close to the truth, but
its reported standard error fell to between half and two-thirds of its real spread, and the 95%
interval covered 73% to 81% of the time (as little as 68% with a second model also wrong).

The [incremental study](../technical-reference/method-evidence/incremental-mediation-effects.md)
found the interval of the incremental effects calibrated on both of its laws, at odds multipliers
of 0.5 and 2 with 2,000 rows. The label reads `supported` for multipliers from 0.5 to 2 at any
number of rows, and `experimental` for a multiplier outside that range. Fewer rows were not
checked: at 500 rows a pilot found the standard error of the direct and indirect effects 6% to 10%
short of their real spread. On the law with the confounder, the reported standard error of the direct and indirect
effects was a few percent smaller than their real spread at 2,000 rows, and close to it at 8,000.

## What is not supported yet

`MediatedTreatment` refuses observation weights, clusters, declared missing values, strata and a
confounder with more than two values, before any model is fitted. Incremental effects need a
yes/no treatment. The other open requests are roadmap item
[X5](../roadmap.md#x5-natural-and-interventional-mediation-effects). Refutation and sensitivity
analysis do not yet run on a mediation fit, and each refusal names its roadmap item:
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part L, or
[X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (n) for simulated
confounding.

## Go deeper

- [The technical reference](../technical-reference/mediation.md) states the estimands, the
  efficient influence function, the remainder and which wrong models the estimate survives.
- The validation studies of the [set-treatment effects](../technical-reference/method-evidence/mediation-effects.md)
  and of the [incremental effects](../technical-reference/method-evidence/incremental-mediation-effects.md)
  give the laws, the robustness cells and the limits of the evidence.
- [The evidence manifest](../technical-reference/evidence.md) lists the exact checks of the
  formulas.
- [Settings reference](settings.md) gives every setting a mediation fit reads.
