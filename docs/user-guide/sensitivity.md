# Sensitivity analysis

A confounder is a variable that affects both the treatment and the outcome. An estimate is causal
only if the covariates you adjusted for (the adjustment set) include every confounder. No data can
check that: the fit sees only the columns you have, so a confounder you did not record cannot show
up in any check. A sensitivity analysis asks the next question instead: how strong would a missing
confounder have to be to change the conclusion? A robust result is one that only a strong missing
confounder could overturn. It does not show that no such confounder exists; whether one that strong
is plausible is your judgement about the subject.

Keep the interval's [outcome assumptions](../technical-reference/inference.md#rare-outcomes-in-point-tmle)
with any sensitivity result based on it. For example, a large E-value for an interval endpoint
cannot rule out missing a rare cost in the sample. Nor, with clusters, can it rule out
[a kind of cluster the sample missed](inference.md#kinds-of-clusters-the-sample-can-miss). Read both
conditions in the E-value summary notes. The full summary lists any further reasons for an experimental label
under Settings.

A sensitivity analysis differs from a [refutation](refutation.md) test, which checks that the analysis recovers a known answer on changed
data and says nothing about a variable the data do not hold.

`result.sensitivity` offers four analyses, and each measures strength in its own way:

- `omitted_confounding()` gives the range of estimates that a missing confounder of declared
  strength allows, and `robustness_value()` the strength that would move the estimate to 0.
  `benchmark()` measures the strength of a covariate you did record, as a yardstick.
- `evalue()` gives how strongly a missing confounder would need to be linked to both the treatment
  and the outcome, if the two links were equally strong, to explain the effect away. It measures
  the links as risk ratios: the chance of something in one group divided by the chance in another.
- `marginal_bounds()` gives the range of effects when a missing confounder can multiply each row's
  odds of treatment by at most a factor `gamma`, with no limit on its link to the outcome.
- `simulated_confounding()` plants a confounder of chosen strengths in the data and refits.

The robustness value and the E-value each answer "how strong would a missing confounder have to be
to explain the effect away?" with one number, on different scales: shares of explained variation and
risk ratios. Each number assumes that the confounder's two strengths are equal. `gamma` is a third
scale, and the package converts none into another. For a manager, the clearest sentence compares a
missing confounder with a covariate you recorded ([Compare with a covariate you
recorded](#compare-with-a-covariate-you-recorded)); report the robustness value and the E-value
beside it.

A truncation curve cannot change a probability you declared for a guarded DR-TMLE projection
or for an arm mean that DR-TMLE fitted with ordinary TMLE. After changing the treatment
probabilities or the extra models, fit again before drawing the curve.
Choose limits that leave every declared probability unchanged.

## Run the quick analyses

The examples on this page use one small simulated fit of an average treatment effect, the change in
the mean outcome `Y` if every row got the treatment `A` compared with none. The fit uses two models:
the outcome model predicts `Y` from `A` and the covariates, and the treatment model predicts each
row's chance of getting `A`. It fits both on every row (`cross_fit=False`). The package's default,
cross-fitting, predicts each row from models trained without it, and on a continuous outcome it
needs a declared range of values, which this simulated `Y` lacks. If you have your own fitted
result, skip the fit and use your result, with its own settings, in place of `linear_fit`.

You choose the two models and are responsible for validating them on your data.
For example, on a fit with cross-fitting, use the
[model checks](methods-learners.md#choosing-and-checking-learners) in
`result.diagnostics.learners()` to compare predictions with what you observed on
rows held out of training.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_linear_ate

linear_frame, _ = make_linear_ate(1000, seed=1)
linear_study = CausalStudy(
    linear_frame,
    design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
)
linear_fit = linear_study.estimate(
    ATE(),
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    cross_fit=False,
    random_state=1,
)
effect = linear_fit["ate"]
print(f"effect {effect.psi:.3f}, 95% CI [{effect.ci[0]:.3f}, {effect.ci[1]:.3f}]")
quick = linear_fit.sensitivity.run_all()
print(quick.summary())
```

```text
effect 1.463, 95% CI [1.336, 1.590]
```

`run_all()` runs every analysis that needs no new model fit, and lists the rest under `on request`.
Shortened, the report reads:

```text
check                        result           finding
------------------------------------------------------------------------------
unmeasured confounding       done             Left-out variables with both
                                              strengths at 0.509 could, at
                                              worst, move the estimate to 0;
                                              weaker ones, with both strengths
                                              below 0.509, could not.
covariate benchmark          on request       needs an explicit covariates
                                              argument, which a combined
                                              report has no basis to choose
simulated confounder         on request       needs an explicit grid argument,
                                              which a combined report has no
                                              basis to choose
E-value                      done             With equal links to the
                                              treatment and the outcome, an
                                              unmeasured confounder would need
                                              a risk ratio of 3.41 with each
                                              (approximate, because the effect
                                              was converted to a risk ratio),
                                              beyond the measured covariates,
                                              to explain away the estimate,
                                              and 3.17 to move the interval to
                                              the null; a weaker link to one
                                              needs a stronger link to the
                                              other, and
                                              sensitivity.evalue(...).plot()
                                              draws the pairs.
worst-case bounds            on request       not run by default because it
                                              refits the models
```

The `unmeasured confounding` and `E-value` rows answer the main question. A missing confounder would
need strengths of about half (0.509) on both sides, or equal risk ratios of about 3.4 with the
treatment and the outcome, to erase an effect of 1.46. If one link is weaker, the other must be
stronger. The benchmark and the planted confounder need an argument you choose, and the worst-case
bounds (`marginal_bounds()`) fit extra models, so `run_all()` runs them only with
`include_refits=True` or when you call them.

## How far could a missing confounder move the estimate?

`omitted_confounding()` describes a missing confounder by two strengths, each a share between 0
and 1. The outcome-side strength (`cf_y`) is the share of the outcome's variation, left after
adjusting for your covariates, that the confounder would explain. The treatment-side strength
(`cf_d`) says how much knowing the confounder would sharpen the prediction of who got the treatment.

The estimate weights each row by one over its predicted chance of its own treatment, so that the
treated and the untreated rows each stand in for everyone. Sharper predictions push chances toward 0
or 1 and make the weights larger, and larger weights leave more room for bias. At a `cf_d` of 0.05
the average squared weight would be about 5% larger (1 / (1 - 0.05) times). The bound reports the
range of estimates such a confounder allows, when its two links line up in the way that moves the
estimate most (the worst alignment).

```python
bounds = linear_fit.sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05)
print(bounds.summary())
```

```text
      estimate            range   95% one-sided limits
------------------------------------------------------------------------------
ate      1.463   [1.359, 1.566]         [1.253, 1.673]
==============================================================================
Robustness value
            robustness value
------------------------------------------------------------------------------
estimate               0.509
95% limit              0.480
```

A confounder with both strengths at 0.05 could move the estimate anywhere in the `range`, 1.36 to
1.57. The `95% one-sided limits` add sampling uncertainty: a 95% lower limit for the low end and a
95% upper limit for the high end. The range excludes 0, so such a confounder cannot erase the
effect. There is no standard strength to declare: try the strengths of a covariate you recorded, as
the next section does.

For the share of people with a yes-or-no outcome in one group, such as `ey1`, a strong confounder can
push the range and its limits below 0 or above 1. Read that part as "anywhere up to the edge". When
a group has only a handful of outcomes, these limits are rough: in
[simulations](../technical-reference/inference.md#small-sample-scale) with 4 or more in each
group, a 95% limit held in at least 91% of samples. With only 1 or 2 in one group, it held in as few as
87%, for either group.

The robustness value needs no choice. It is the strength, equal on both sides, that would move the
estimate to 0: here 0.51, or 0.48 for the 95% limit nearest 0 (`robustness_value()` returns it
alone). A value near 0 means a weak confounder could erase the
effect; a value near 1 means only one that explains almost all the remaining variation on both sides
could.

To check the estimate's two-sided 95% interval, set both strengths to zero and leave
2.5% in each tail. The two one-sided limits then match the interval endpoints.

```python
zero = linear_fit.sensitivity.omitted_confounding(cf_y=0, cf_d=0, level=0.975)
print(zero.ci_lower, zero.ci_upper)
```

For this fit, the two numbers should round to 1.336 and 1.590, the endpoints printed
above. At positive strengths the limits account for how much each row moves both the
estimate and the possible bias.

If you average estimates across held-out groups and take the median over repeated
splits, a declared stopping rule leaves you with the range and the estimate's
robustness value. The fit widens its interval for the correction left unfinished in
the middle split or pair. A different split can move to the middle as the assumed
strength changes, and it may need a wider margin. In this case
[the bound omits the limits](../technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
even at zero strength.

:::{dropdown} Details
For one split, the calculation uses how much each row moves the bound to choose
the shape of its interval. A treatment rule learned from the data can average results
over splits. That average counts as one estimate here.

For a median with limits, each split contributes its own uncertainty and its distance
from the median bound. The calculation keeps the original middle split or pair for
the interval shape and keeps the fit's degrees of freedom. Repeating the split adds
no new observations.
:::

The bound also assumes that the treatment model gets each row's chance of treatment right, at least
approximately, and more closely as the data grow. If it does not, the average squared weight comes
out too small and the bounds too narrow. No check proves this, but the treatment-model and balance
checks on [Diagnostics](assessment.md) look for signs of a poor treatment model.

### Compare with a covariate you recorded

Choose a covariate you know well that matters for both treatment and outcome. The benchmark
refits both models without it and uses the change in each model to set the strengths of a
hypothetical missing confounder.

```python
w1_strength = linear_fit.sensitivity.benchmark(covariates=("W1",), random_state=1)
as_strong_as_w1 = linear_fit.sensitivity.omitted_confounding(benchmark=w1_strength)
print(as_strong_as_w1.summary())
```

```text
Question:   how far left-out            Outcome-side strength:    0.995 (cf_y)
            confounders could move ate  Treatment-side strength:  0.016 (cf_d)
...
      estimate            range   95% one-sided limits
------------------------------------------------------------------------------
ate      1.463   [1.205, 1.721]         [1.097, 1.829]
```

`W1` explains about half the outcome variation left after accounting for treatment and the other
covariates. The benchmark asks what would happen if a missing factor reduced the remaining
variation by the same amount again. That would explain almost all the variation left **after**
including `W1` (`cf_y` of 0.995), while the treatment-side strength is small (`cf_d` of 0.016).

You could tell a manager, "We tested a missing factor that explains almost all the remaining
outcome variation but adds little to predicting treatment. Under those assumptions, the estimated
effect could fall from 1.463 to 1.205. Even the one-sided 95% lower limit of 1.097 stays above
zero."

The limits treat the two strengths as fixed numbers. The benchmark estimated them from the same data,
and the limits leave out the error of that estimate. So report the two numbers with the limits. Do not
claim 95% confidence for "a factor as strong as `W1`".

:::{dropdown} Details
Adding `W1` reduces the residual variance from 1.969323 (`w1_strength.sigma2_short`) to
0.986889 (`w1_strength.sigma2_long`), a drop of 0.982434. As a share of the variance **before**
adding `W1`, that drop is $0.982434 / 1.969323 \approx 0.498869$. The bound uses the same drop
as a share of the variance **after** adding `W1`, so $0.982434 / 0.986889 \approx 0.995486$.
:::

## The E-value: link strength that explains the effect away

`evalue()` gives how strongly a missing confounder would need to be linked to both the treatment and
the outcome, as risk ratios beyond the measured covariates, to explain the effect away when the two
links are equally strong. It also gives a second value for the interval: the equal strength that
would move the interval limit nearest no effect all the way to no effect.

```python
evalue = linear_fit.sensitivity.evalue()
print(evalue.summary())
```

```text
                             risk ratio    E-value
------------------------------------------------------------------------------
estimate                          1.998       3.41
95% limit nearest the null        1.882       3.17
```

The `risk ratio` column is the effect itself on the risk-ratio scale. On a continuous outcome, as
here, the summary divides the mean difference of 1.46 by the outcome's standard deviation and turns
that into a risk ratio of about 2.0 with a standard formula for a roughly normal outcome. Read it as
roughly how much more likely the treated would be to land in the upper part of the outcome; it is an
approximation.

An E-value of 1 means no confounding at all is needed, so larger means more robust. There is no
fixed cutoff, and the package does not compute your covariates' risk ratios. Judge the two links as
a pair, because a weaker link to one can be offset by a stronger link to the other. On this scale, a
factor with both links below 3.4, or with either link below about 2.0 (the risk ratio itself), could not
explain the estimate away. For any other pair, read the curve that `evalue.plot()` draws. The
interval gives way sooner: two links of 3.17 each are enough to move its limit to no effect.

Some setups have no simulation study for their interval-limit E-value yet, and the studies that
exist measured only 95% intervals. An outcome model with too many columns for the rows it was both
fitted and evaluated on can also make the interval too narrow. In each case a note calls the value
descriptive and gives the reason, and `EValue.limit_descriptive` is true. The [E-value
reference](../technical-reference/validation-methods.md#e-value) lists those setups.
`evalue.plot()` draws the trade-off: each curve holds the weakest pairs of links that could explain
the estimate, or its interval limit, away, and the E-value is the point where the two links are
equal.

## Worst-case bounds on treatment odds

`marginal_bounds()` asks a different question. Suppose a missing confounder could change each row's
odds of treatment by at most a factor `gamma`, in either direction, with no limit on its link to the
outcome: what range of effects is then possible?

```python
odds_bounds = linear_fit.sensitivity.marginal_bounds(gamma=(1.0, 1.5, 2.0))
print(odds_bounds.summary())
```

```text
gamma      lower      upper   95% interval for the range
------------------------------------------------------------------------------
1          1.463      1.463               [1.337, 1.588]
1.5        1.133      1.790               [1.004, 1.917]
2          0.907      2.013               [0.776, 2.144]
...
Warnings:
[1] No validation study licenses the interval for the range for this kind of
    fit, so read it as descriptive.
```

Read the `lower` and `upper` columns at each `gamma`. At `gamma=1`, no missing confounder, the range
shrinks to one value, the bound's own estimate, which is close to the fit's. Here even a confounder
that doubles or halves the odds of treatment leaves the range above 0. `odds_bounds.breakdown` is
the smallest grid `gamma` whose range contains 0, or `None` when no grid value reaches it; try
larger values to find it. The warning means no simulation study has checked how often this interval
holds the true range for this kind of fit. You may report it, but say so, for example "an interval
of 0.78 to 2.14, which no simulation study has checked for this kind of analysis". [Marginal
sensitivity model
bounds](../technical-reference/validation-methods.md#marginal-sensitivity-model-bounds) gives the
fits it covers, its conditions and each refusal.

The bounds stop with an error when the fit's estimate carries a warning that its weights rest on
few effective rows of one arm. The fit counts those rows at a [calibrated treatment
probability](../technical-reference/inference.md#calibrated-variance-propensity), which can put an
arm under the limit when the fitted probability would not. So a small fit can refuse these bounds
although its overlap table looks acceptable. More rows in the thin arm, or a population where both
treatments are common, removes the refusal.

On a continuous outcome the bounds fit a quantile regression for each arm and each `gamma`, so on
large data they take many times as long as the fit. To control that cost, pass a
`quantile_learner=` that suits your data, for example
`lambda tau: HistGradientBoostingRegressor(loss="quantile", quantile=tau)`. A yes/no outcome needs
no quantile regression.

## Plant a confounder and refit

`simulated_confounding()` adds a made-up confounder of chosen strengths to the data, refits the
whole analysis at each pair of strengths, and reports how far the estimate moves. It draws one
hidden value per row from a standard normal distribution. The treatment strength is a share of rows:
on a yes/no treatment of strength 0.05, it switches the treatment of the 5% of rows with the highest
hidden values. The outcome strength is in the outcome's own units: on a continuous outcome it
subtracts the strength times the hidden value, so 0.25 lowers the outcome by 0.25 for each standard
deviation of the hidden value. A yes/no outcome is switched in the same tail instead ([how the
confounder is
planted](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface)).

```python
from cleverly.sensitivity import ConfounderStrengthGrid

grid = ConfounderStrengthGrid(
    treatment=(0.0, 0.05, 0.10),
    outcome=(0.0, 0.25, 0.50),
)
surface = linear_fit.sensitivity.simulated_confounding(
    grid=grid,
    benchmark_covariates=("W1", "W2"),
    random_state=1,
)
print(surface.summary())
movements = surface.to_frame()
covariate_strengths = surface.calibration_frame()
```

```text
Movement
cell   treatment strength   outcome strength   estimate   movement
------------------------------------------------------------------------------
1                       0                  0      1.463     +0.000
...
4                    0.05                  0      1.374     -0.089
5                    0.05               0.25      1.402     -0.061
...
7                     0.1                  0      1.244     -0.218
...
9                     0.1                0.5      1.297     -0.166
==============================================================================
Associations
cell   treatment
------------------------------------------------------------------------------
...
9         -0.055
==============================================================================
Observed covariates on the same scale
covariate   role        strength
------------------------------------------------------------------------------
W1          treatment      0.261
W1          outcome        1.097
W2          treatment      0.155
W2          outcome        0.456
```

Each cell's `movement` is its estimate minus the original one; in `surface.to_frame()` it is the
`displacement` column. The last table puts the covariates you named in `benchmark_covariates` on the
grid's scales: on the treatment axis, the share of rows whose predicted treatment changes when that
covariate is set to its average, and on the outcome axis, the covariate's association with the
outcome per standard deviation of the covariate, read from the covariate and the outcome alone. That
association counts every path from the covariate to the outcome, the one through the treatment
among them, so it can exceed the covariate's own effect. A planted cause has no path through the
treatment, because the refit switches treatments without changing outcomes, so on a continuous
outcome with no declared bounds, as here, its strength is its whole association with the outcome.
Yes/no and bounded outcomes use other scales, which the
[technical reference](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface)
gives.

Here `W1` sits at 0.26 on the treatment axis and 1.10 on the outcome axis, beyond the largest values
of this grid, so to ask whether a confounder as strong as `W1` would matter,
widen the grid to reach it, such as `treatment=(0.0, 0.15, 0.3)` and `outcome=(0.0, 0.6, 1.2)`; each
cell is one more refit. Read the surface as a stress test: it shows how far the estimate moves, and
gives no corrected estimate, bound, interval or pass or fail.

Check the `Associations` table before you read a movement along the treatment axis as confounding.
It gives, for each cell, the correlation between the hidden value and the switched treatment. On a
yes/no treatment that association depends on the treated share, and it is zero when half the rows
are treated. Here it is about -0.05, near zero, so switching treatments mostly mislabelled rows
instead of tying the treatment to the hidden value.

Cells 4 and 7 show this: with no outcome strength they carry no confounding path at all, yet move
the estimate by up to -0.22. On this fit, then, the treatment-axis movements measure the damage of
mislabelled treatments rather than the bias a real confounder would cause. Each cell reports its own
association in `induced_treatment_association`. Run the planted confounder when you want to watch
the whole analysis rerun under a confounder as strong as a recorded covariate. Pass the seed of the
original fit as `random_state`, and see [More on the planted
confounder](#more-on-the-planted-confounder) for why and for the reading rules on a continuous
treatment.

## Go deeper

When few people respond, the interval for attributable risk or fraction can be
very wide. The table now gives limits where you used to see “Missing limits”.
With independent observations, the limits also allow for sampling error
when nobody in a group responds. At a nonzero shift, clustered data and
replicate weights receive no such allowance.
The estimate stays the same. An interval can still be too narrow if some groups
have little chance of receiving a treatment or responding.

Even one success and one failure can hide this problem. Check how many people
responded in each group and how well your regressions predict on held-out data.
See [how the limits are calculated](../technical-reference/validation-methods.md#targeted-missingness-tilt).

### The weight term of the bound

The bound needs one more number from the fit, a term that grows as the weights get more extreme (the
average squared weight, $\nu^2$, set by `nu2_estimator`). The default estimator of it is doubly
robust in a narrow sense: its error is second order in the treatment model's error, so small errors
in the fitted treatment model move it only slightly, and it gives one-sided limits for any treatment
learner (the model you pass as `treatment_learner`). It reads only the treatment model, so the
condition under the bound still applies: a treatment model that is wrong even in large samples makes
the term too small and the bounds too narrow ([omitted-variable
bounds](../technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)).
The plug-in estimator below is the alternative.

A benchmark record from another fit or another estimand is refused, and so are explicit `cf_y=` or
`cf_d=` beside it. A treatment-side strength of 1 or more calibrates no finite bound and raises
`ValueError`. [The
benchmark](../technical-reference/validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
defines the two strengths.

### The plug-in estimator of the weight term

The plug-in estimator (`nu2_estimator="plugin"`) gives the bound's one-sided limits for a declared
known treatment model and for a scikit-learn `LogisticRegression`, with no penalty or a fixed L2
penalty, fitted in sample or cross-fitted. The example fit uses one, with the default `C=1`:

```python
plugin_bounds = linear_fit.sensitivity.omitted_confounding(
    cf_y=0.05, cf_d=0.05, nu2_estimator="plugin"
)
print(plugin_bounds.summary())
print(plugin_bounds.ci_lower, plugin_bounds.robustness_value_ci)
```

`ci_lower` is the 95% one-sided limit of the lower end of the range, and `robustness_value_ci` the
robustness value of that limit. `plugin_bounds.summary(detail="full")` names, under Settings, the
treatment model whose score the standard error carries. A treatment learner outside that list, such
as a random forest, makes `ci_lower`, `ci_upper` and `robustness_value_ci` raise `CapabilityError`
with the roadmap item F26, and `robustness_value` omits `rva`, the robustness value of the limit.
The bounds and the rest of `robustness_value` stay available.

:::{dropdown} Details

The plug-in estimate of that term, $\nu^2$, has a bias of order $1/n$, and its constant grows with
$g^{-2}$. The bound subtracts a second-order estimate of that bias. A fixed L2 penalty adds to the
bias, and the same correction covers it. The correction needs a smooth mechanism. The standard error
of the limits is the influence variance of the uncorrected curve, because the subtraction does not
change the curve.

:::

A `method="riesz_tmle"` fit that learned its weights directly has no treatment model, so it
refuses the plug-in estimator and runs the default, doubly robust one.

The summary prints a note when no simulation study checked limits like yours. The example's limits
carry it: its models are fitted and evaluated on the same rows, and with a continuous outcome no
study covers that. The studies cover a complete-data effect from cross-fitted models, and with a
yes/no outcome from models fitted on all rows too, given at least 2,000 rows, few enough
covariates and few enough terms built from them ([the exact
limits](../technical-reference/validation-methods.md#omitted-variable-limits-and-their-coverage-evidence)).
With more covariates, or more such terms, for the number of rows, the limits can miss the truth more
often than their level says, so the summary calls them descriptive.

The same holds when the model of who gets treated is a tree, a random forest, boosting, a neural
network, the default library or a model calibrated by isotonic regression. With such a model the
limits can be too short. In [one simulation](../technical-reference/validation-methods.md#learners-with-no-column-count) with
boosting at 2,000 rows and small trees, 95% limits for the effect on the untreated held in 85% to
92% of samples. Boosting with scikit-learn's default settings did much worse. The error of these
models cannot be read from their size, as it can for a regression, so the summary prints a note and
leaves the numbers as they are.

Such a model of the outcome alone does not raise this note, except for the value of the best rule,
where it is the outcome model that counts. A model whose terms `cleverly` cannot count, such as a
bagged or stacked one or a class of your own, does raise it, whichever model it is. You choose the
models and [check how well they predict](assessment.md).

The studies checked one-sided limits at 95%, the default, and at 97.5%, so at any other `level=` the
summary calls the limits descriptive. Where a study did check them, `summary(detail="full")` says how often the
simulated limits held at worst: a 95% limit held in 93.4% to 95.1% of samples, by the kind of fit.
The note also names a confounder stronger than the studies tried, and an outcome model with too many
columns for the rows it was both fitted and evaluated on, which can make any fit's limits too narrow.

The bound withholds its limits when a cap on extreme weights binds or nearly binds, when its bias
correction is unstable, or when the corrected term is not positive. More rows, or a cap on the
predicted chances (`g_bounds`) that the fitted treatment model does not approach, can clear the
refusal. The [learner
rule](../technical-reference/validation-methods.md#plug-in-limits-and-the-learner-rule) lists every
key.

When a difference between two means uses a widened t interval, each end of
the bound keeps the [extra variance](inference.md#when-a-policy-difference-gets-a-flag)
of the original difference. The fit makes that decision once, even when the
standard error changes with the strength you choose.

### Which fits the worst-case bounds cover

A [simulation study](../technical-reference/method-evidence/marginal-bound-limit-coverage.md) backs
the interval for the range for the average effect of a two-arm `TMLE` fit cross-fitted on five
folds with at least 8,000 unweighted rows; an arm is one treatment group. It backs the default
targeting and probability limits only, so a declared `g_bounds=` makes the interval descriptive. It
measured `gamma=1.5`, so it backs the interval up to that value only, and at the default
`level=0.95` only. The summary marks the interval at a larger `gamma` or another level as
descriptive, meaning no study checked its coverage there. The study ran its own regression
models, and it covers yours under the usual condition that they predict well enough as the
sample grows, which no simulation checked.

The bounds cover fits of one treatment given once with `TMLE` (the default method), `DRTMLE` (a
variant whose interval aims to stay valid when one of the two models is wrong) and `CTMLE`
(collaborative TMLE, which builds the treatment model step by step), with two or more arms and a
continuous or yes/no outcome. Fits of a treatment over time and `method="riesz_tmle"` fits refuse
them. Without `estimand=` they
bound the estimate the fit reported, so a fit with more than two arms needs `estimand=` to name its
contrast. At `gamma=1` the range is the bound's own doubly robust estimate, one that stays on target
if either model is right.

### Other methods and the combined report

`run_all()` here and `result.assess()` on [Diagnostics](assessment.md) report the same
sensitivity rows. The other point-treatment methods are `elements()`, the inputs of the bound,
`contour()`, the bound over a grid of strengths, and `missingness()` and `tipping_gamma()`, below.
The overlap check and the weight-cap curve live under `result.diagnostics`.

On a survey fit with replicate weights (`replicates=`), the bounds' limits read the same
replicate standard error as the estimate. A fit that refits once per replicate column
(`replicate_variance="refit"`) keeps the point bounds but has no limits, weight-cap curve or
tilt, because each point would need its own refit per column
([scope and refusals](../technical-reference/scope-and-refusals.md)).

The unmeasured-confounding row says "at the default strengths" when you omit both strength
arguments. It names the omitted strength when you supply only one. The arguments the row keeps hold
both numbers.

The E-value row records the estimate it read, such as `estimand="ate"`, so the call can be run
again. When the E-value comes from a ratio the package derived, the row may record that ratio's
name, such as `rr`. When it comes from an odds ratio by default, the row keeps `estimand=None`,
because naming the odds ratio would switch the E-value to an approximate conversion. Either way, the
returned E-value names the estimate it read in `source_estimand`.

On a `TimeToEvent` fit, name two
reported risks at one time point, numerator first: `result.sensitivity.evalue(("risk_regimen[a1 @
t=2]", "risk_regimen[a0 @ t=2]"))`. Called with no name, it lists pairs of that fit you can use. A
fit that reports only the difference of two plans has no risks to name, so estimate `RegimeMean`
for both plans first.

### When outcomes are missing

When some outcomes are missing, `missingness()` asks how far the result moves if the missing
outcomes differ from the observed ones, by shifting their predicted log-odds by `gamma` (a tilt),
and `tipping_gamma()` searches for the `gamma` at which the conclusion changes. They perturb the
mean outcome of each treatment group (arm) and their contrasts and ratios, `ey_obs` (the mean
outcome under the treatments people actually got), the population attributable risk and fraction
(PAR and PAF), the means under treatment rules (regime parameters), and the coefficients of a
working model across treatment levels (MSM, a trend line across the levels). Away from $\gamma = 0$
on an ordinary `TMLE` fit, the arm means, their contrasts and ratios, `ey_obs`, PAR and PAF are
re-estimated at each $\gamma$, each with its own confidence interval, and
`tipping_gamma(use_ci=True)` finds where an interval limit reaches the null.

For a yes/no outcome, the fitted interval at zero can be wider than the intervals
on either side of zero. At zero the fit checks what could happen if a group with
few responses had a different risk. The estimates at other shifts use their own
intervals. Check the limits at zero and at the shifts you consider plausible before
interpreting a [crossing near zero](../technical-reference/validation-methods.md#targeted-missingness-tilt).

The search uses the estimate's own null: 0 for a difference and 1 for a risk or odds ratio. A
mean, such as `ey1` or `ey_obs`, has no natural null, so `tipping_gamma()` asks you for one with
`null_hypothesis=` (for example, the risk level that would change a decision).

A [simulation study](../technical-reference/method-evidence/missingness-tilt.md) backs those
intervals for a yes/no outcome with two arms and at least 1,000 rows. The study fitted correctly
specified logistic regressions. Another model of treatment or of missingness is covered only when it
predicts well enough as the sample grows, which no simulation checked. A tree, a random forest,
boosting, a neural network or the default library as the outcome model is not covered, because its
error can shift the tilted answer by an amount the interval leaves out. A wrong outcome model moves
that answer itself.

The summary and the figure call the
intervals of every other fit descriptive. That includes a continuous outcome, a declared
`g_bounds=`, and a weighted fit that is cross-fitted.

It also includes a fit with many covariates
for its rows, or a model with many terms built from them: the study backs 2 covariates at 1,000 rows
and 6 at 10,000 ([the exact
limits](../technical-reference/validation-methods.md#targeted-missingness-tilt)). Beyond that the
shifted estimate can drift by a large part of its standard error.

The study checked 95% intervals at `gamma` -1, 1 and 2. An interval at any other nonzero `gamma`
between -1 and 2 is covered only when the estimate itself is labelled `supported`. Outside that
range, or at another confidence level, the numbers still print and the summary says why they are
descriptive. The default grid runs from -2 to 2, so its rows at -2 and -1.5 are descriptive.
Giving the arms different tilts with `arm_gamma=` makes every shifted interval descriptive too.
So does an outcome model with too many columns for the rows it was both fitted and evaluated on,
because the shifted intervals can then be too narrow, as the main analysis's own interval can.

Read the last column of `tilt.to_frame()`, `interval_status`, alongside each row's bounds.

| Value | What the bounds mean |
| --- | --- |
| `original` | The original fit's interval at zero shift. |
| `targeted` | The interval was calculated again for this shift and the evidence covers it. |
| `targeted_descriptive` | The interval was calculated again, but the evidence does not cover this case. |
| `diagnostic` | The spread uses the original fit's uncertainty and gives no confidence interval. |

`tilt.descriptive` lists the pairs of estimate name and shift marked `targeted_descriptive`.

`tipping_gamma(use_ci=True)` searches from -8 to 8 unless you pass `search=`, and its answer also
says that nothing nearer zero, on either side, changes the conclusion. When that claim reaches
past what the study checked, the combined report calls the answer descriptive and says why.

A regime parameter, an MSM coefficient, and every parameter of a `DRTMLE` or `CTMLE` fit get no
interval off $\gamma = 0$. Their spread there is the main analysis's standard error placed around
the moved estimate, reported under the `plugin_` column names, and it is a diagnostic: the moved
estimate has its own sampling error, which can be much larger. For those,
`tipping_gamma(use_ci=True)` refuses and the default point search answers. [The targeted
tilt](../technical-reference/validation-methods.md#targeted-missingness-tilt) gives the reason for
each.

Two missing-outcome fits get neither method. A shift fit gets neither because whether the tilted
parameter is still the shift parameter has not been derived. An incremental fit gets neither because
its correction step also adjusts the treatment model, and no derivation covers the tilt of that
joint adjustment.

One collaborative fit needs care. With `CTMLE(strategy="oat")`, its model of who has an outcome
recorded reads only the outcome model's predictions, not the covariates. On that fit both methods
read a separate model of who has an outcome recorded, one that uses every covariate
(`nuisance.tilt_missingness`) and that no correction step reads.

Where a fit gets neither method, its rows in `result.sensitivity.capability(...)` read `unavailable`
before any call, with the sentence that the call raises. A fit with no missing outcome reads
`not_applicable`. The combined report shows the same row instead of substituting an armwise
analysis. A completed `tipping_gamma` search can return `None` when its interval contains no tipping
point.

### More on the planted confounder

Pass the seed of the original fit, or pass no `random_state` at all: on a cross-fitted fit, the
surface reproduces the fit's split of the rows into folds only under its seed. A different seed
gives every cell but the zero cell (the anchor) new folds, and a fit that declared no seed has the
same effect. The anchor keeps the original folds, so movement near the anchor can carry an artifact
of the new folds. The call refits the complete estimator at each nonzero strength pair, and the zero
cell equals the original estimate exactly. Additive surfaces record
`movement_scale="estimate_difference"`.

On a continuous treatment, the hidden value changes the dose by construction, so the association
grows with the treatment strength. A confounding path also needs the hidden value to enter the
outcome, and only a nonzero outcome strength puts it there. A cell in the zero outcome-strength
column therefore carries no confounding path, whatever its association, and its movement reports the
dose change alone. The technical reference states the same [reading
rule](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface).

The zero treatment-strength column carries no confounding path either; its movement reports the
outcome change alone. On a continuous outcome the change subtracts a level from every row, and a
policy contrast (`ate_policy[...]`) removes most of that level. A policy mean (`ey_policy[...]`)
keeps it, so read the zero treatment-strength column of a policy-mean surface as an artifact of the
simulated outcome.

The calibration table describes each covariate on the surface's scale, by a rule that depends on the
model behind it for a numeric covariate. It does not change the grid you declared.

Inspect `result.sensitivity.capability("simulated_confounding")` before a combined run. Its
`available`, `status`, and `reason` fields read the same fit-wide check as a direct call. The check
stops at the first limit your fit meets and names it in the same words a direct call raises, and
each refusal comes before the hidden-value draw or any refit. A fit whose adjustment set was not
declared as an explicit list of covariates is one example. Its row reports `available=False`, with a
reason that states this requirement in the package's own terms (`"simulated_confounding needs
registered explicit-adjustment backdoor provenance"`). The [stress
surface](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface) lists
every limit.

### A continuous dose

A continuous-dose fit uses signed treatment strengths. Pass one exact name of a modified-policy mean
or contrast, because a continuous result has no bare `ate` estimate.

```python
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, ModifiedTreatmentPolicyEffect, PointTreatment
from cleverly.datasets import make_shift_dose
from cleverly.interventions import Shift
from cleverly.sensitivity import ConfounderStrengthGrid

shift_frame, _ = make_shift_dose(n=200, seed=21)
shift_study = CausalStudy(
    shift_frame,
    design=PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        treatment_kind="continuous",
    ),
)
shift_result = shift_study.estimate(
    ModifiedTreatmentPolicyEffect(
        policies=(
            Shift(0.0, cap=3.0, name="natural course"),
            Shift(0.5, cap=3.0, name="up half"),
        )
    ),
    outcome_learner=LinearRegression(),
    treatment_learner=LogisticRegression(max_iter=1000),
    cross_fit=False,
    learner_folds=2,
    random_state=21,
    simultaneous=False,
)
shift_alias = "ate_policy[up half vs natural course]"
shift_surface = shift_result.sensitivity.simulated_confounding(
    estimand=shift_alias,
    grid=ConfounderStrengthGrid(
        treatment=(-0.25, 0.0, 0.25),
        outcome=(0.0, 0.25, 0.50),
    ),
    benchmark_covariates=("W1", "W2"),
    random_state=21,
)
```

A `ModifiedTreatmentPolicy` fit reports policy means instead. Select one mean with a name such as
`ey_policy[up half]`. The surface reports that mean and its signed displacement in each cell.

Select a policy whose `delta` is nonzero. A zero-delta shift assigns every unit its own dose, so its
mean is $E[Y]$ and no common cause can move it through the treatment. The surface refuses that mean
by name. It still accepts an `ate_policy[...]` contrast that uses the zero-delta policy as its
reference, because the contrast keeps its treatment dependence.

The planted confounder moves a continuous treatment by $A'=A+k_AU$. It keeps the declared modified
treatment policies fixed during each ordinary-TMLE refit. The outcome changes and the shared random
draws stay the same as on the yes/no surface.
A [tuned cap or a `FittedPolicy`](policies.md) stays at the cap or policy the original fit chose
on each fold, so a cell does not tune or fit it again.

### The planted confounder on other fits

[The stress
surface](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface) states
how the planted confounder moves each kind of fit, and every limit.

| fit | what to pass | how to read a cell |
| --- | --- | --- |
| `CounterfactualMean()`, which reports both arms | one exact name through `estimand=`, such as `"ey[1]"`. A `CounterfactualMean(treatment=1)` fit needs only the grid | the arm the question sets stays fixed while the observed treatment and outcome move |
| a regime mean or contrast of a yes/no treatment, fitted with ordinary `TMLE` or `AdaptiveIPTW`; a working-model (MSM) coefficient of a yes/no treatment or a continuous dose, fitted with ordinary `TMLE` | the name, when the fit reports more than one | the declared policy at each row, or the link, grid and coefficient names, stay fixed. A log or logit MSM reports coefficient differences, not ratios |
| an incremental target of a yes/no treatment, which multiplies each row's odds of treatment, fitted with ordinary `TMLE` | the name | each cell rebuilds the intervention from its refitted treatment model, so movement includes the change in intervention probabilities. A multiplier-one mean is refused; a contrast against it runs |
| the effect among the treated or the untreated (`ATT()` or `ATC()`), without baseline strata | the grid only | the treated or untreated group changes with the switched treatments. Read `surface.conditioning_arm` and each cell's `target_population_fraction`; the battery warns when the group keeps under half its share. A cell moves through confounding, mislabelling and the change of group; an association near zero rules out only the first, as `summary()` notes |
| `RiskRatio` or `OddsRatio` of a yes/no treatment, without baseline strata | the grid only | the displacement is the refitted log ratio minus the original log ratio (`movement_scale="log_ratio"`); exponentiate it for the ratio of the two ratios |
| `PopulationAttributableRisk` or `PopulationAttributableFraction` of a yes/no treatment, fitted with ordinary `TMLE` | the grid only | each cell recomputes both means with the reference arm fixed. A PAF displacement is a difference of two fractions |
| a fit with baseline `strata=` | the complete name from `result.estimates`, which `key.stratum` in `result.parameter_keys` selects | the stratum stays fixed and every row is refitted. Calibration describes the full fitted population |
| three or more treatment arms | a contrast name such as `ate[high vs low]`, or `arm_pair=("high", "low")` | the two arms of the pair swap rows; other arms keep theirs |
| a clustered fit | `latent_level="row"`, `"cluster"`, or `"mixed"` with `latent_rho` | a treatment constant within every cluster accepts only `"cluster"` when a cell moves the treatment |
| a missing outcome or a missing treatment | `observation_reads=`, the covariates every missingness model reads, for a cell that moves the treatment | only recorded values move, and every missingness indicator stays. The report states the declaration, which the surface cannot verify |
| a controlled direct effect | `ConfounderStrengthGrid(intermediate=(0.0, 0.2))` | the treatment is held and the intermediate switches; a nonzero treatment strength is refused |
| a continuous outcome fitted with a declared range (`q_bounds`) | `bounded_outcome_law="logit"` (the default) or `"normal_score"` | moved outcomes stay inside the bounds, so the outcome strength is not in the outcome's own units; compare `induced_outcome_association` across fits |
| observation weights | nothing | each weight stays on its row, and the replay does not regenerate estimated weights. `surface.target_measure` and `surface.weight_report` describe the weights |
| a treatment over time, fitted with `LTMLE`, `SDR`, `SequentialGComputation`, `SequentialIPW` or `ParametricGFormula`, on a panel with no covariate measured after the first node: an uncensored end-of-study outcome, or a survival outcome with the treatment held from baseline ([survival](#sensitivity-analysis-of-a-time-to-event-fit)) | `estimand=`, such as `"ate_regimen[never vs always]"`. `treatment={"A2": (0.0, 0.1)}` moves one node | one hidden value per person is shared by every node and the outcome. Each cell reports one association per node, and a later node's includes the path through the earlier ones |

### Sensitivity analysis of a mediation fit

No sensitivity analysis runs on a [mediation fit](mediation.md) yet. Its effects rest on three
separate no-confounding conditions, and on a fourth that no experiment can check for the natural
effects, so a bound for one missing confounder does not carry over. Each analysis reports
`unavailable` with its reason: the bounds and the E-value name roadmap item
[X82](../roadmap.md#x82-refutation-and-sensitivity-checks-for-every-estimator), and the planted
confounder names [X66](../roadmap.md#x66-simulated-confounding-beyond-x82-part-f) part (n).

### Sensitivity analysis of a fit over time

`result.sensitivity.simulated_confounding()` covers panels with no covariate measured after
the first node, as [the planted confounder on other fits](#the-planted-confounder-on-other-fits) shows. An
end-of-study outcome must be uncensored. A censored `TimeToEvent` fit is covered too, as the
[next section](#sensitivity-analysis-of-a-time-to-event-fit) describes.

`result.sensitivity.evalue()` reads the risk ratio of two static plans at one horizon of a
`TimeToEvent` fit. The other sensitivity analyses, such as the omitted-variable bound, have no
longitudinal estimator and report `unavailable`. Tan (2025) derives population bounds for binary,
static longitudinal strategies, but no sample estimator for them. The
[roadmap](../roadmap.md#f16-longitudinal-sensitivity-bound-estimation) records that boundary.

### Sensitivity analysis of a time-to-event fit

Two sensitivity analyses run on a `TimeToEvent` fit. Each asks how a confounder that the data do
not record could change the answer.

| call | what it does | where it runs |
| --- | --- | --- |
| `result.sensitivity.evalue((numerator, denominator))` | reads the risk ratio of two reported risks at one time and says how strongly a missing confounder would need to be tied to both treatment and event, if the two ties were equally strong, to explain it away | two static plans at one horizon. Name the risks, numerator first, such as `("risk_regimen[arm1 @ t=4]", "risk_regimen[arm0 @ t=4]")`. On a fit with exact times, name the two arms' risks of one event at one target time, such as `("cif_regimen[treated, relapse @ t=2]", "cif_regimen[control, relapse @ t=2]")` |
| `result.sensitivity.simulated_confounding(...)` | plants a made-up confounder of chosen strengths and refits. It is a stress test, not a bound | a survival or competing-risk fit whose treatment is one baseline decision held over follow-up, censored or not, and a fit with exact times |

`simulated_confounding` returns a surface: one estimate for each pair of confounder strengths in
the grid you pass. To read it, find the weakest confounder at which the estimate crosses zero, and judge
whether an unrecorded factor that strong is plausible in your setting. Each cell also reports
which share of the replayed rows came from the fitted models; a high share means the replay leans
on the models more than on the data.

:::{dropdown} Details: how the replay works
On a censored fit, the simulated confounder raises or lowers each person's chance of the event at
every time point, and the follow-up is replayed. Censoring is drawn again where the treatment
changed, and a person whose event the confounder removes stays in follow-up on fitted models. A
grid cell with both strengths at zero gives the original estimate.
[The stress surface](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface)
gives the replay and its checks.

With exact times, the analysis fits its own models and checks once per grid that zero strengths
reproduce the recorded times and event types. Even a grid containing only that pair needs this
preparation. The zero pair returns the original estimate. Other pairs can change treatment,
scale event rates or do both. If a person's treatment stays the same, the model keeps their
potential censoring time fixed. If the event moves past that time, the replay records the
person as censored.

When at least one strength is nonzero, a successful replay leads to one refit without the
bootstrap. A successful 3 by 3 grid that includes the zero pair costs eight refits.
You judge the movement in the estimates yourself.

Preparation needs working space for each person and event type. Resolving ties takes more work
when several types have a positive chance of occurring at the same recorded time for that person.
A smaller grid saves refits but leaves the [preparation cost](../technical-reference/validation-methods.md#simulated-common-cause-stress-surface)
unchanged. If preparation exceeds the memory budget and the machine has enough free memory,
refit the original analysis with `max_memory_bytes` at least as large as the error recommends.
:::

Both analyses, and the checks that generate new outcomes (`dummy_outcome`, `simulated_outcome`,
`plasmode`), refuse a fit with `eliminate=` or a separable effect; the E-value reads only two ordinary arms. The
placebo, subset and random-common-cause checks of [refutation](refutation.md#refutation-of-a-fit-over-time) run
on these fits.

### The analyses in the tutorials

| tutorial | what it runs |
| --- | --- |
| [One treatment, one outcome](../examples/point-treatment-tmle.ipynb) | the missing-confounder bound with a recorded covariate for comparison, the E-value, the worst-case bounds and the planted confounder |
| [Smoking and twins' birth weight](../examples/twins-causal-inference.ipynb) | the bound, the E-value and the planted confounder for the effect on the treated |
| [Missing survey answers](../examples/survey-nonresponse.ipynb), [Gain over current practice](../examples/population-impact.ipynb) | the bound and the E-value, and the analyses for missing outcomes |
| [An interview of a sample of patients](../examples/sampling-weights.ipynb) | the bound on a fit with sampling weights, with recorded covariates for comparison |
| [A strong predictor of treatment](../examples/collaborative-tmle.ipynb) | the bound and the planted confounder on a collaborative TMLE fit |
| [Three offer policies](../examples/interventions.ipynb) | the planted confounder on policy effects |
| [More contacts and more service time](../examples/schedules-and-intensity.ipynb) | the planted confounder on policy effects, moving only the recorded treatment, so it tests recording errors rather than confounding |
