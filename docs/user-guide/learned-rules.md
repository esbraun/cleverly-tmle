# Learned treatment rules

If everyone the rule treats has the same outcome, the [interval can disappear](inference.md#when-one-treatment-group-has-just-one-outcome-value) even when other treated people have different outcomes.

Use `LearnedRuleValue` to estimate the value of a treatment rule that the fit learns from the data.
The fit learns one rule inside each training fold and reports an average of the values of those
rules, weighted by fold (equal weights in the example below). The interval can under-cover when the effect is zero or near zero for a share of units.
[Learned rules](../technical-reference/point-treatment-tmle.md#learned-rules) states the
conditions.

A registered study, [covariance between folds of a learned
rule](../technical-reference/method-evidence/learned-rule-fold-covariance.md), measures the 95%
interval in 2,000 rows with ten folds and an outcome model that fits the data. The table gives the share
of samples in which the interval holds the value.

| effect of the treatment | the rule's value | the rule compared with treating no one |
| --- | --- | --- |
| none for anyone | 0.938 | 0.935 |
| weak, up to 0.15 either way on the logit scale | 0.943 | 0.937 |
| the same small one for everyone, 0.05 on the logit scale | 0.939 | 0.930 |
| clear, and different between units | 0.949 | 0.947 |

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from cleverly import CrossFitting, LearnedRuleValue, ModelSpec, TMLEMethod

fold_evaluated = TMLEMethod(
    models=ModelSpec(
        outcome_learner=make_pipeline(
            PolynomialFeatures(2, interaction_only=True, include_bias=False),
            LogisticRegression(max_iter=1000),
        ),
        treatment_learner=LogisticRegression(max_iter=1000),
    ),
    cross_fitting=CrossFitting(n_folds=5, fold_evaluation=True),
)
learned = study.estimate(LearnedRuleValue(), method=fold_evaluated, random_state=3)
record = learned.extra["learned_rule"]
(split,) = record.splits  # one split into five folds
shares = split.arm_shares  # per fold: (share left untreated, share treated)
```

The rule of fold $v$ treats a unit when the outcome regression fitted on the other folds predicts
a higher outcome under treatment. A tie assigns control. The outcome learner therefore sets the
rule, so give it the treatment-by-covariate terms that the rule can depend on.

## What the interval allows for

A rule learned from data changes when the data change, most of all when the treatment barely
matters: then it is close to a coin toss whom the rule treats. Each fold's rule is learned from the
other folds' rows, so the folds' results move together, and a standard error that treats them as
unrelated comes out too small. To measure how much, the fit learns the rule again without each
pair of folds and adds the result to the standard error. A note under the results table says what the
standard error would be without that part.

The added part is an estimate too, and it cannot repair every fit. It works best when the outcome model
lets the effect differ between people, as the pipeline above does with its treatment-by-covariate
products. A model with no such terms, such as a plain `LogisticRegression` fitted to
both treatment groups together, gives everyone the same option. Whether that option is treatment then flips as a whole when the effect is small, and the
interval can still be too short. So can the interval of a model that first picks its own terms.
[Learned rules](../technical-reference/point-treatment-tmle.md#learned-rules) gives the formula and
what is proved about it.

The extra fits take time: 45 more fits of the outcome model with ten folds, 10 with five.
`LearnedRule(fold_covariance=False)` skips them and leaves that part out. A fit with two folds has no such part either,
because no rows are left outside a pair. With few rows, few
events or few treated people, the rows outside some pair can be too few to learn from. The fit then
leaves the part out too and warns. Read the reason below the table.

When the rule gives every row in the data the same treatment as the plan you compare it with, their
difference is 0 with an interval of 0 to 0, and a note says so. That is a fact about this fit, not evidence that the
rule and the plan have equal value in a new sample.

When a few people distinguish the rule from the other plan, the
[interval for the difference](inference.md#when-a-policy-difference-gets-a-flag)
can widen for a second reason. The fit allows for outcomes those people may
not have shown. If the fit averages several splits, it uses all of them to
calculate this increase.

## Why the result reads experimental

The [experimental caution](reading-output.md#cautions) applies to a learned rule's value
and every comparison with it. The [theory](../technical-reference/point-treatment-tmle.md#learned-rules)
leaves a gap when the effect can be small.
Where the effect was clear, the studies on this page found intervals that covered about as they
should. When the effect is small, the interval can cover less than it says, even with
the part above added. It depends on the
outcome model. In the study above, with 2,000 rows, two covariates and small effects, a 95% interval
covered:

| outcome model | rule's value | compared with treating no one | compared with treating everyone |
| --- | --- | --- | --- |
| logistic, with treatment-by-covariate products | about 94% | 93% to 94% | 93% to 94% |
| logistic, without such products | 89% to 93% | 86% to 90% | 92% to 97% |
| picks its own terms by BIC, a score for choosing among models | 90% to 94% | 91% to 96% | 88% to 90% |

The highest numbers in the last two columns are not good news: there the rule often equals the plan it is compared with, and the
difference is exactly 0.

It can cover less when few comparable people got one of the options. The package's simulations of that case,
with no effect, read 89% and 88%.

Your output cannot tell you that you are in one of these cases. A small effect looks like a larger one
in some samples, and those are the samples where the interval misses most. So the caution does not change with the
estimate or with how much the folds agree. Use outcome models with treatment-by-covariate products,
prefer the cross-fitted fit to the in-sample one below, and read the interval as approximate unless you know from
elsewhere that the effect is not small.
[The value of a learned rule](../technical-reference/point-treatment-tmle.md#the-label-of-a-learned-rules-value)
gives the reasons.

## More than two options

The treatment can also have three or more options. The rule then gives each unit the option with
the highest predicted outcome, and a tie goes to the first option in sorted order. A
[study](../technical-reference/method-evidence/learned-rule-arms.md) measured this with three
options, ten folds scored one at a time (`fold_evaluation=True`) and 2,000 rows, on data where
one option's predicted outcome was clearly the highest for almost every unit. Over 3,200 samples
its 95% interval covered the target 0.942 of the time. When one option's outcome model was
wrong, the lower end of the coverage interval fell just below the study's 0.92 floor. No study measured four or more options.

The three rule learners described
in [Learned rules](../technical-reference/point-treatment-tmle.md#learned-rules),
`loss="blip"`, `loss="weighted_classification"` and `loss="ep"`, compare two options only, so with more than
two they raise `CapabilityError` and name the default rule as the way out.

## A rule on the covariates you choose

A rule can also read only the covariates you choose, which makes it easier to apply and to
explain. Pass `LearnedRule(loss="ep", modifiers=...)` as the rule. Each fold then fits a curve of
the treatment effect against those covariates, with the EP learner of
[effects that differ between people](conditional-effects.md), and treats where the curve is
above zero. The curve corrects the outcome model's predictions with the treatment model. So
when the treatment model is right, the curve still approaches the closest curve that the
default shapes can draw, even if the outcome model is wrong. The default shapes are up to six
smooth waves for each numeric covariate and one step for each level of a categorical one,
added together, so with several covariates the curve is a sum of one curve per covariate.

```python
from cleverly.bases import Modifiers
from cleverly.interventions import LearnedRule

by_w1 = LearnedRule(loss="ep", modifiers=Modifiers(["W1"], domains={"W1": (-5, 5)}))
targeted = study.estimate(LearnedRuleValue(rule=by_w1), method=fold_evaluated, random_state=3)
```

The covariates must be ones the study adjusts for, and each continuous one needs a range that
holds every value. `OptimalRuleValue` with this rule needs all of the adjustment covariates,
because the best rule may use any of them. The curve also picks its own flexibility inside each
fold, so a fit takes noticeably longer than one with the default rule.

A [study](../technical-reference/method-evidence/learned-rule-ep.md) measured this rule with the
default shapes on two simulated datasets. With 16,000 rows its 95% interval covered the target
95% of the time, and with 2,000 rows 94% to 95% of the time. With 1,000 rows, on the dataset
where the outcome model was wrong, it covered 92% of the time, because the reported standard
error was about 9% too small. When the treatment has no effect for anyone, the curve has no
fixed sign, so the folds disagree on whom to treat, and the interval covered only 90% of the
time before the part above was added. With it the interval covers 95% in the
[study of that part](../technical-reference/method-evidence/learned-rule-fold-covariance.md). cleverly
cannot detect that case.

You can also pass your own shapes or final model (`sieve=` or `learner=`): a
[second study](../technical-reference/method-evidence/learned-rule-ep-declared.md) measured a
fixed number of spline shapes and a shallow boosted model. No study measured this rule with weights,
groups, several splits or a comparison with a fixed policy. `OptimalRuleValue` below is
experimental with every rule.

## What the result holds

The reported value is a data-adaptive target. It depends on the realized split and on the fitted
rules. It is not the value of one rule fitted on all rows (the in-sample fit below), and it is not
the value of the best possible rule, which `OptimalRuleValue` below asks for. The table gives
what the result holds.

| where | content |
| --- | --- |
| `learned.estimates` | one parameter, `ey_learned_rule[learned rule]` |
| `learned.extra["learned_rule"].splits` | for each split into folds, the fold sizes, the fold estimates, the share of each fold's rows that the rule gives each option (`arm_shares`, in the order of `record.arms`), and quantiles of the gap between the two highest predicted outcomes (`gap_quantiles`). Under the default `CrossFitting()` the fold estimates describe each fold's part of one pooled estimate, not separate estimates |
| `learned.nuisance.regimes.values[:, 1, 0]` | the rule of each row with two options, `1.0` for treat. With more options, column `a` is `1.0` for the option at position `a` of `record.arms`, and `cleverly.interventions.learned.realized_arms` returns those positions |
| `learned.summary()` | a line that states the target |

Use `CrossFitting(n_folds=5, fold_evaluation=True)`, as above. It scores each fold's rule on that
fold alone and gives every fold equal weight, and the studies above measure that setting. The
default `CrossFitting()` also runs: it scores all held-out rows together and weights each fold by
its share of the rows (of the total weight, when you pass `weights=`). A
[further study](../technical-reference/method-evidence/learned-rule-stacked.md) measures it with
ten folds at n = 2,000, on rows, with known weights and with clusters. Over 8,800 samples of each setting its 95% interval
covered the target 0.943 to 0.949 of the time. Prefer it when you pass `id=` and cluster sizes
vary with the outcome: there the fold-evaluated estimate carries a small bias, about 0.11
standard errors in that study.

## One rule from all the rows

`CrossFitting(enabled=False)` runs too, and it answers a different question. It learns one rule
from all the rows and reports the value of that one rule, scored on the same rows that chose it.
Its interval rests on two things: the rule settles as the data grow, and the models are simple
enough not to chase noise in the rows that chose the rule. A linear or logistic model on a fixed
set of terms is simple enough, even when a penalty is tuned. cleverly reads this from the model's
class: `LogisticRegression`, `LinearRegression`, `GLM`, the penalized linear models such as
`LassoCV` and `LogisticRegressionCV`, and a pipeline of fixed feature expansions before one of
them pass. Trees, boosting, forests, networks and the default library make the fit warn with
`InSampleLearnerWarning`. A class of your own can declare that it passes with
`cleverly_learner_family = "donsker"`, a statement cleverly does not test.

The size of the model matters too. The study below used an outcome model of 6 columns on
2,000 rows, counting product terms and the treatment. A wider model chooses the rule partly
from noise in the rows that then score it, so the reported value comes out too high: with 39 columns
on 2,000 rows, by more than one standard error.

The pipeline above passes the learner check. With two covariates it has exactly 6 columns; with the
three covariates and 200 rows of the study on this page it has 10, wider than any fit the study measured:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from cleverly import CrossFitting, LearnedRuleValue, ModelSpec, TMLEMethod

in_sample = TMLEMethod(
    models=ModelSpec(
        outcome_learner=Pipeline(
            [
                ("terms", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
                ("fit", LogisticRegression(max_iter=1000)),
            ]
        ),
        treatment_learner=LogisticRegression(max_iter=1000),
    ),
    cross_fitting=CrossFitting(enabled=False),
)
full_sample = study.estimate(LearnedRuleValue(), method=in_sample, random_state=3)
```

The fit gives no warning. An
[in-sample study](../technical-reference/method-evidence/learned-rule-in-sample.md) measures
this fit at n = 2,000. Over 14,400 samples of each of two settings, its 95% interval covered the
value of the chosen rule 0.947 to 0.950 of the time.

The in-sample fit chooses the rule and estimates its value on the same rows, so the estimate
leans optimistic. When the rule is stable this is small: about 0.16 to 0.21 of a standard error
at 2,000 rows in that study, the only size it measured, and theory expects more at smaller
sizes. When the estimated benefit of treatment is close to zero for many people, the rule can
change from sample to sample, and the lean grows: about 1.07 standard errors in the 19% of
samples where the rule changed. The interval still covered about 94% of the time in that case,
and cleverly cannot tell that it has happened. With no effect at all it covered 87%, and there are no
folds to measure the missing part from. The cross-fitted estimate (the default) scores
each rule on rows that did not choose it, and it does not lean this way.

## The best possible rule

To estimate the value of the best possible rule instead, ask for `OptimalRuleValue()` in place of
`LearnedRuleValue()`. The best rule gives every unit the option with the highest average outcome
among units with the same covariates. The fit, the estimate and its standard error are the same as
above, reported as `ey_optimal_rule[learned rule]`. The question changes, and so does the interval.
The answer is the best rule's value
only if the outcome model (or the rule learner) can learn the true pattern of benefit, the benefit is exactly zero for
almost no unit, and the learned rules settle on the best rule fast enough as the data grow. When
the outcome model misses the pattern, the fit estimates the value of a worse rule, which sits below
the best value, and its interval need not contain the best value.

An [optimal-value study](../technical-reference/method-evidence/learned-rule-optimal-value.md)
measures this fit when the treatment probabilities are known, as in a randomized trial, and
declared with `treatment_probabilities=` ([declare the design](data-design.md)). On one setting
with 2,000 rows and an outcome model that matched the truth, its 95% interval covered the best
rule's value 0.949 of the time over 13,200 samples, before the interval had the step below.

The estimate sits below the best value, because the learned rules are a little worse than the best
rule. The gap was about a tenth of a standard error in that study. It grows with the number of
covariates the rule can read and shrinks as the data grow. With two treatment options and
cross-fitting, `cleverly` estimates the gap from how much the folds disagree about each unit's
benefit, and adds it to the upper end of the interval. A note under the table gives the amount.

A registered study, [regret allowance of the optimal
rule](../technical-reference/method-evidence/learned-rule-optimal-regret.md), measures the 95%
interval on 2,000 rows with ten folds, where the effect is clear and the outcome model fits the
data. The table gives the share of samples in which the interval holds the best value.

| covariates | with the added amount | without it |
| --- | --- | --- |
| 2 | 0.957 | 0.949 |
| 20 | 0.963 | 0.889 |
| 30 | 0.964 | 0.840 |

`cleverly` always marks the value of the best rule experimental
([the theory](../technical-reference/point-treatment-tmle.md#the-value-of-the-optimal-rule)), because the
interval does not always do this well. In the same study with small effects and two covariates, a 95%
interval held:

| outcome model | best rule's value | compared with treating no one | compared with treating everyone |
| --- | --- | --- | --- |
| logistic, with treatment-by-covariate products | 94% to 96% | 91% to 95% | 92% to 98% |
| picks its own terms by BIC, 5 folds | 32% | 21% | 55% |

The two rows come from different simulated effects, so they show the size of the problem and not an
exact comparison. The second row is the case to avoid. The model often drops the treatment effect in every fold, so the
folds agree on the wrong rule, and the added amount, which reads how much they disagree, is far too
small. Give the outcome model a fixed set of terms, products of the treatment with the covariates
included. Trees, forests and boosting also choose their own terms, and no study measured the best rule's
interval with them. A penalty that shrinks the terms also makes the added amount too small: with a ridge
model, 20 covariates and a clear effect, the interval held the best value in 94% of samples, against
96% without the penalty.

No number in the output shows whether the interval is right. One sign of trouble is visible. A
comparison of exactly 0 with an interval from 0 to 0 means that every learned rule copied the option it
is compared with. That happened in 58% of the samples with the BIC model, and the interval missed the
best rule's gain in all of them. The note under the table also gives the share of unsettled
rows, where the rule could go either way. A large share is a reason for caution, and a small one is
no proof that the interval is right. With many covariates or small effects, `LearnedRuleValue()` asks
an easier question: how good are the rules these data can teach.

No setting tells cleverly whether the outcome model learned the true pattern of benefit, or whether
the benefit is zero for many people. In the optimal-value study, an outcome model that missed the pattern gave
an interval that contained the best value in 9% of samples, and a setting where the benefit was
zero for 60% of people gave 91%. The fit takes `weights=` (then the answer is the best rule's
value in the population the weights describe), `strata=` (the best rule's value inside each
group), the in-sample fit and an intermediate held at a value. An
[optimal-compositions study](../technical-reference/method-evidence/learned-rule-optimal-compositions.md)
measured each of these with known treatment probabilities, at settings where the benefit was
clear. The in-sample fit has one rule and no folds to compare, so its interval gets no added amount.

Two checks of hidden confounding run on this fit. The omitted-variable bound, the range the
estimate could move to under left-out common causes of a stated strength, reads that strength as
holding for every rule. Its range reaches further above the estimate than below it, because hidden
causes could also make another rule the best one. Its one-sided confidence limits add to each
end of the range the sampling uncertainty of the estimate and of that shift.

A [simulation study](../technical-reference/method-evidence/ovb-limit-default-level.md) measured
them at the default `level=0.95` and at 0.975 with known treatment probabilities, before the
interval had its added amount. The upper limit held a little less often than it says: in 93.4% of
samples at 95%. The limits of this value always print as descriptive, because the value itself is
experimental. The bound runs with every setting the fit takes, including a comparison with a fixed
policy.

When the treatment probabilities are estimated, `benchmark()` runs on this fit too. It reports the
largest strength that leaving out the named covariates shows over every rule of the remaining
covariates, and it assumes the worst alignment of the two strengths (`rho` of 1), since no single
rule defines one. Because it takes a largest value, random error in the fitted models pushes it up:
even a covariate unrelated to treatment shows a small positive strength. In the package's test
a pure-noise covariate read 0.06 at 400 rows, as much as a real one
(`tests/unit/test_optimal_rule_sensitivity.py`). Compare a benchmark with that floor before
reading it as a real confounder.

`simulated_confounding` learns the rule again in each simulated scenario, so the rule moves with
the confounding, also with `strata=`, beside fixed rules and with an intermediate held at a value.
The
[refusals of the value of the optimal rule](../technical-reference/scope-and-refusals.md#not-written-yet)
list the settings where it does not run.
[The value of the optimal rule](../technical-reference/point-treatment-tmle.md#learned-rules)
states the conditions.

## Compare the rule with a fixed plan

To compare the learned rule with a fixed policy, such as treating everyone, ask for
`LearnedRuleContrast(against=(Static(1),))`, where `Static(1)` treats everyone. The fit reports
three rows: the learned rule's value, the fixed policy's value `ey_known_regime[always 1]`, and
their difference `ate_learned_rule[learned rule vs always 1]`. The same `TMLE` call is
`TMLE(learned_rule=LearnedRule(), interventions=[Static(1)])`, with the same numbers.

Both values come from the same rows and the same fitted models, and the interval of the
difference uses the correlation between the two estimates, measured on those rows. No published
source proves that interval for a learned rule, so a
[study](../technical-reference/method-evidence/learned-rule-contrast.md) measured it instead.
With 2,000 rows, ten folds and fixed-term logistic models, beside always-treat and never-treat,
each 95% interval covered its target 0.946 to 0.956 of the time over 5,600 samples. When the
outcome model left out a term the treated outcomes needed, coverage stayed between 0.942 and
0.951. That study measured a correct treatment model only.

`against=` takes more than fixed policies. A `Stochastic` plan, such as offering treatment to
half of the eligible people at random, is compared the same way. `NaturalCourse()` compares the
learned rule with current practice: its row `ey_natural_course[natural course]` is the average
outcome under the treatment people actually got, and the difference reads as the gain from
switching to the rule. That interval is right when the outcome model is right or the treatment
chances are supplied. When the outcome model is wrong and the treatment chances are estimated,
no result says the interval errs on the safe side, so read it as approximate. A plain arm
estimand such as `ate` refuses beside a learned rule, and its message names these spellings.
`OptimalRuleContrast(against=(Static(1),))` compares the best rule's value with the fixed policy
instead, reported as `ate_optimal_rule[learned rule vs always 1]`.

Comparisons in `LearnedRuleContrast` and `OptimalRuleContrast` carry the
[same caution](#why-the-result-reads-experimental) as the values they compare
([the value of the optimal rule](../technical-reference/point-treatment-tmle.md#learned-rules)).
Comparisons with a random plan and with current practice have their own
[study](../technical-reference/method-evidence/learned-rule-contrast-comparators.md).
[Contrasts with known regimes](../technical-reference/point-treatment-tmle.md#learned-rules)
lists which settings were measured, and the
[refusal table](../technical-reference/scope-and-refusals.md#not-written-yet) lists the
comparisons that refuse.

## Hold an intermediate variable at a value

To learn a rule while holding a yes-or-no variable that the treatment affects (an intermediate,
such as whether a patient took a follow-up dose) at one of its values, declare the variable with
`PointTreatment(intermediate="Z")` and ask for `LearnedRuleValue(intermediate=0.0)` or
`LearnedRuleValue(intermediate=1.0)`. On a column coded other than 0/1, name the value itself, such
as `intermediate=2` or `intermediate="yes"`. The `TMLE` estimator gives both values at once:
`TMLE(learned_rule=LearnedRule()).fit(..., intermediate="Z")` returns one result per value $z$,
the same numbers as the study fit.

Each result estimates the average outcome if everyone followed the rule learned for $Z = z$
with $Z$ set to $z$. That rule is the best treatment for a unit given $Z = z$, not the best
choice of treatment and intermediate together. An
[intermediate study](../technical-reference/method-evidence/learned-rule-intermediate.md) measured
this with 2,000 rows, ten folds and correct logistic models for the outcome, the treatment and the
intermediate: each 95% interval covered its target 0.946 to 0.949 of the time over 20,000 samples
at each value. It scored each fold on its own held-out rows
(`CrossFitting(fold_evaluation=True)`).

## Limits and checks

Every one of these fits needs, among other things, a treatment with distinct options rather than
a continuous dose and complete outcomes, and a cross-fitted fit needs at least five folds. A fit
that lacks one of them refuses before any model is fitted. The refusal table under
[Learned rules](../technical-reference/point-treatment-tmle.md#learned-rules) lists the rest.

A refit that relearned the rules would estimate the value of other rules. So the `subset`,
`random_common_cause`, `bootstrap_stability` and `bootstrap_measurement_error` tests of `refute`,
and `simulated_confounding`, keep the outer folds and the rule of each row, and read the value of
the fit's own rules. The `placebo` test refits as the fit did: under random treatment every rule
has the value of the mean outcome, which is what it reads against. The generated-outcome tests
refuse, because a learned rule has no generated truth yet.

The omitted-variable bound runs for this target in every setting the fit takes: several splits,
groups, more than two treatments, an intermediate held at a value, and a comparison of the rule with
a fixed policy or with current practice. It gives its one-sided limits too, which add the
sampling uncertainty of the estimate and of the shift to each end of the range. Under
cross-fitting the shift they read scores each fold's rule only on the rows it was not learned
from. Simulation studies measured them at the default `level=0.95` and at 0.975
([learned-rule omitted-variable bound limits](../technical-reference/method-evidence/learned-rule-ovb-limits.md),
[limits at the default level](../technical-reference/method-evidence/ovb-limit-default-level.md)).
The output prints them as descriptive, because a limit cannot be trusted further than the estimate it
starts from, and that estimate has a gap in theory.

A benchmark refits without a covariate you did measure and reports how much its absence moves
the fit, as a yardstick for how strong a left-out cause would have to be. `benchmark()` keeps every
fold's rule fixed at every row in that refit, so it needs a covariate the rules do not use. A rule
learned with `loss="ep"` uses only its `modifiers`, and every other rule uses every covariate. Leaving out a
covariate the rules use would estimate something other than the value of these rules, so that
request refuses
([benchmarks of learned-rule values](../technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).
The E-value and the missingness tilt read `unavailable`. The support report and
`truncation_curve` run.

With an intermediate held at a value, `simulated_confounding` keeps the rules learned at that value, and the `placebo` test
compares against the average outcome at that value of the intermediate, adjusted for the
covariates, because shuffling the treatment leaves the intermediate's link to the outcome intact.
That comparison value is itself estimated, so the test reports how far the shuffled estimates sit
from it without a pass or fail.
[X11](../roadmap.md#x11-learned-policy-follow-ups) and
[F27](../roadmap.md#f27-learned-policy-value-outside-the-published-conditions) hold the refused
requests.

The [treatment-rules example](../examples/treatment-rules.ipynb) runs this fit end to end.
