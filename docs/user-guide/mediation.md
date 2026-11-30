# Direct and indirect effects

A mediation analysis splits a treatment's effect into the part that runs through a later variable,
the mediator, and the rest. For example, a care program may lower readmissions partly because it
raises medication adherence (the indirect effect, through the mediator) and partly in other ways
(the direct effect). `cleverly` estimates these effects with `MediationTMLE`, the method of Díaz,
Hejazi, Rudolph and van der Laan (2021), for a treatment given once.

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
  and covariates. It must accept a real-valued target.

Checking those models is your job. The interval is right when each model is close enough to the
truth, as the [rate conditions](../technical-reference/mediation.md#rate-conditions) of Theorem 3
of Díaz et al. (2021) state, and the package cannot check that for you. `result.validate()`
checks the out-of-fold fits of the first five models, but not the `pseudo_learner` regressions or
the closeness condition. Validate every model as you would any
prediction model, on held-out data; a tool that checks all six for you is planned.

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

## Natural effects without a confounder

When no later variable affects both the mediator and the outcome, leave out
`intermediate_confounder` and ask for `NaturalMediation()`. It reports `nde`, `nie` and `nte`, and
needs no `intermediate_learner`. With a confounder declared, `NaturalMediation()` refuses, because
the natural effects are then not identified from the data.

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

Each estimate carries a `supported` or `experimental` label. A fit with two treatment levels and
out-of-fold predictions reads `supported` for the interventional effects of a yes/no or bounded
continuous outcome and for the natural effects of a yes/no outcome, as differences. For a bounded
continuous outcome the study checked the interval with correct models only. The label does not
look at your models: the registered study validates the interval with correct models, so the claim
holds only when yours are close enough. An in-sample fit, a treatment with three or more levels,
the natural effects of a continuous outcome and the natural effects as ratios (`nde_rr` and its
siblings) read `experimental`; the [technical reference](../technical-reference/mediation.md)
gives the reasons.

The [validation study](../technical-reference/method-evidence/mediation-effects.md) found the
interval calibrated on every law it checked. On its hardest law, with a mediator whose distribution
shifts strongly with the confounder, the 95% interval of the indirect effect covered about 94% of
the time at 2,000 rows. With a wrong treatment model, or a wrong model of the confounder given the
mediators, the estimate stayed close to the truth but was up to 1.8 times as variable as with
correct models. With a wrong model of the treatment given the mediators
(`mediated_treatment_learner`), the estimate of the indirect effect stayed close to the truth, but
its reported standard error fell to between half and two-thirds of its real spread, and the 95%
interval covered 73% to 81% of the time (as little as 68% with a second model also wrong).

## What is not supported yet

`MediatedTreatment` refuses observation weights, clusters, declared missing values, strata and a
confounder with more than two values, before any model is fitted. Effects of a change in the odds of
treatment, rather than of setting it, are roadmap item
[X5](../roadmap.md#x5-natural-and-interventional-mediation-effects). Refutation and sensitivity
analysis do not yet run on a mediation fit, and each refusal names its roadmap item:
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator) part L, or
[X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (n) for simulated
confounding.

## Go deeper

- [The technical reference](../technical-reference/mediation.md) states the estimands, the
  efficient influence function, the remainder and which wrong models the estimate survives.
- [The validation study](../technical-reference/method-evidence/mediation-effects.md) gives the
  laws, the robustness cells and the limits of the evidence.
- [The evidence manifest](../technical-reference/evidence.md) lists the exact checks of the
  formulas.
- [Settings reference](settings.md) gives every setting a mediation fit reads.
