# Policy ratio intervals

This study asks whether a nominal 95% interval covers the truth when two
policies share observations and one group has few outcomes of one kind.
Every check passes. The lower 99% confidence limit for coverage is at
least 93.9% in each gated reading, against a floor of 92%.

## Missing outcomes in point estimates

The study on this page predates the [missing-outcome allowance](inference.md#binary-risks-with-missing-outcomes).
In the independent review, each setting used 150 fits. Each pair gives
the median and 95th percentile of interval width divided by width before
the allowance. The last column leaves out the extra sampling noise for
differences on empty prefixes.

| People, event rate, overlap | Treated risk | Risk difference | Difference without extra noise |
| --- | ---: | ---: | ---: |
| 500, 10%, good | 1.00, 1.37 | 1.00, 1.34 | 1.00, 1.20 |
| 2,000, 2%, good | 1.08, 1.64 | 1.08, 1.46 | 1.04, 1.31 |
| 1,000, 10%, poor | 1.35, 2.26 | 1.30, 2.02 | 1.12, 1.75 |
| 2,000, 2%, poor | 2.92, 6.41 | 2.14, 3.24 | 2.03, 3.14 |

With rare events and poor overlap the median treated-risk interval
was nearly three times as wide. These exploratory fits used the
review trial, which omitted the repair for linear means.

With a wrong response model, coverage can stay below 90% without a caution.
The response model omitted the interaction between treatment and a binary covariate.
The difference interval covered in 93 of 110 samples with few treated responses
(`few`) and 88 of 110 with few reference responses (`ref_p2`). Nothing in the
fit shows this coverage failure. These are exploratory results, separate from
the planned `mar_hidden` study.

## What changed for the population attributable fraction

The five PAF rows below describe the earlier interval. At zero tilt the binary
PAF now [replaces the risk](inference.md) of a group with unanimous or absent
responses in both fitted means. Single-fit limits can widen. That favors the
coverage and tail checks here, which impose no PAF width ceiling. The points
stay fixed. No evidence indicates a change of verdict for the repeated fits.

For clustered binary PAR and PAF, count responding clusters in each
treatment and covariate group. When nobody in a group responds,
both intervals allow for sampling error beyond the change in fitted risk.
PAF intervals can widen severalfold because moving the risks can also
increase the sampling error. The [cluster calculation](inference.md#clustered-attributable-intervals)
uses the same two fitted risks. The [evidence](evidence.md#clustered-attributable-effects)
separates samples with both outcomes from those with missing or unanimous responses.

In the independent review's exploratory fits with 500 clusters of four,
the median PAR interval was 1.31 times as wide as before the clustered
allowance on `small12` (300 fits), 1.70 times on `small20` (250 fits)
and 1.14 times on `small8` (300 fits). With 200 clusters of ten and 5%
reference risk, the median ratio was 1.00 under good overlap and 1.30
under poor overlap (100 fits each).

A second study measured the interval before the
[independent empty-group allowance](inference.md#independent-attributable-intervals).
The wider limits preserve its five production coverage floors. With this
extra width the `initial` control no longer reliably separates the wrong
calculation. Its historical result applies to the earlier implementation.
Direct enumeration now checks each of the four inputs separately.

The study's
[declaration](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/x424.md)
fixes the laws and checks before any draw. Each cell has 4,000 samples of 2,000 rows
with missing outcomes. In one group 0.2% to 1% of the outcomes are seen, except in
`ordinary`. Three controls switch off a part of the rule on samples of their own.

| cell | fit | coverage | lower limit |
| --- | --- | ---: | ---: |
| `ordinary`: 65% of the group responds | in sample | 95.2% | 94.2% |
| `few`: about two treated responders | in sample | 98.6% | 98.0% |
| `reference`: about two untreated responders | in sample | 99.7% | 99.4% |
| `extrap`: about one responder, and the group carries little of the risk | in sample | 97.0% | 96.2% |
| `fold5`: the same | five stacked folds | 95.6% | 94.6% |
| control `few_slope`: `few` with the linear bound alone | in sample | 92.2% | 91.1% |
| control `extrap_slope`: `extrap` with the linear bound alone | in sample | 64.5% | 62.5% |
| control `initial`: `fold5` with predictions from before targeting, and treatment chances in place of the treatment received | five stacked folds | 87.1% | 85.7% |

The lower limit is the 99% confidence limit for coverage. It must reach 92% in the first
five rows and stay below 92% in the controls. All eight checks pass.

The coverage is an average over samples that differ a lot. In the two `extrap` laws it
depends on what the small group shows. These counts are descriptive and have no check:

| outcomes seen in the group | `extrap` | `fold5` |
| --- | ---: | ---: |
| only zeros | 2,538 of 2,538 | 2,478 of 2,478 |
| none | 1,335 of 1,436 (93.0%) | 1,333 of 1,480 (90.1%) |
| only ones | 6 of 11 | 3 of 13 |
| both | 0 of 15 | 8 of 29 |
| both, exactly one of each | 0 of 9 | 1 of 20 |

With no outcome at all, a fixed risk change counted as variance leaves too little room for
sampling error. In `fold5` the mean width of these intervals is
2.31, and all 147 misses lie above the truth. With the linear bound alone (control `extrap_slope`) 52 of 1,432 such
samples covered.

A group with one success and one failure gets no addition. It is the weakest case: nearly
every such interval missed.

Two small examples outside the study, run while the rule was designed, point the same way.
With unequal weights 39 of 46 samples without an outcome in the group covered. With an
additive outcome model that missed an interaction, three of nine samples with both outcomes
covered.

Read the event and response counts together, and look for the overlap caution
`poor_overlap`. Validate the interval with the learners and weights you use.

## What the first study compares

The [study module](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/policy_ratio_interval.py)
specifies 27 laws and 4,000 independent samples per law. It compares limits on
the same sample. Controls remove the added variance, restore the earlier
interval or change which shared observations count. There is no external
comparator.

The laws vary the frequency of events and the chance of following a policy.
They include an empty shared level, an event before policies diverge,
stochastic interventions, a separable effect, mediation and attributable
fractions with missing outcomes. Repeated splits use the same observations.

The separate `tilt_few` case measured an earlier withholding rule. Its shown-only
coverage and paired control are historical. Both now use the same set of fits.
The [current tilt](validation-methods.md#targeted-missingness-tilt) can widen
the other PAR limits, which favors their coverage and tail checks. Tilted PAF
was descriptive. A [later study](validation-methods.md#targeted-missingness-tilt) measures
the coverage of the current tilt.

The four mediation laws use ten folds. Each pair measures the indirect
ratio and difference under static treatment and the direct, indirect and
total differences when treatment odds double. The rare pair uses 2,000
observations, treatment probability 0.3 and risks 0.005 and 0.02 by
mediator value. The plain pair uses 4,000 observations, probability 0.5
and risks 0.004 and 0.016.

In both pairs the mediator probabilities are
0.3 and 0.5 by treatment. Every effect has coverage and tail checks.
The plain pair has no negative control. Counts and coverage by support
label are descriptive.

## Results

| law | quantity | coverage | lower limit | earlier interval, lower limit |
| --- | --- | ---: | ---: | ---: |
| `skewed`: few treated events in the group, risk ratio | ratio | 98.0% | 97.3% | 89.4% |
| `skewed_or`: the same, odds ratio | ratio | 98.1% | 97.5% | 89.3% |
| `hidden_side`: two expected treated events in the group | ratio | 99.5% | 99.1% | 83.6% |
| `empty_side`: a group side that is often empty | ratio | 99.2% | 98.8% | 69.5% |
| `shared_rare`: rare events among the shared observations | ratio | 98.3% | 97.7% | not a gate |
| `two_parts`: a group of two unlike parts | ratio | 99.5% | 99.1% | 84.0% |
| `natural`: a policy against the natural course | ratio | 97.0% | 96.2% | 84.8% |
| `tilt`: doubled treatment odds against the natural course | ratio | 99.0% | 98.5% | not a gate |
| `large`: many events on both sides | ratio | 95.0% | 94.0% | not a gate |
| `two_ways`: policies that part in both directions | ratio | 95.7% | 94.8% | not a gate |
| `part_first`: policies that part at the first of two decisions | ratio | 96.7% | 95.9% | 83.7% |
| `early_event`: the same, with events between decisions | ratio | 97.3% | 96.6% | 86.1% |
| `shared_event`: the same, with rare shared events | ratio | 98.2% | 97.6% | 84.8% |
| `regimens`: policies that part at the last decision | ratio | 98.2% | 97.5% | not a gate |
| `empty_shared`: a shared level with few followers | ratio | 97.5% | 96.8% | not a gate |
| `two_stochastic`: two stochastic policies | ratio | 100.0% | 99.9% | not a gate |
| `separable_ratio`: a separable effect on relapse | ratio | 96.5% | 95.7% | 79.1% |
| `mediation_rare`: mediation, rare events | ratio | 99.1% | 98.7% | 74.8% |
| `mediation_rare`: mediation, rare events | difference | 99.4% | 99.0% | not a gate |
| `incremental_rare`: incremental mediation, rare events | direct | 100.0% | 99.8% | 88.3% |
| `incremental_rare`: incremental mediation, rare events | indirect | 99.4% | 99.0% | not a gate |
| `incremental_rare`: incremental mediation, rare events | total | 97.3% | 96.5% | not a gate |
| `paf_hidden`: 2% treated, equal risks | PAF | 99.8% | 99.5% | 84.7% |
| `paf_hidden`: 2% treated, equal risks | PAR | 99.8% | 99.5% | 84.7% |
| `paf_median`: the same, three repeated splits | PAF | 99.9% | 99.7% | 84.3% |
| `paf_median`: the same, three repeated splits | PAR | 100.0% | 99.8% | 84.3% |
| `paf_rare`: 2% treated | PAF | 97.2% | 96.5% | not a gate |
| `paf_rare`: 2% treated | PAR | 97.4% | 96.6% | not a gate |
| `paf_missing`: missing outcomes, 4% treated | PAF | 99.5% | 99.1% | 87.1% |
| `paf_missing`: missing outcomes, 4% treated | PAR | 99.7% | 99.3% | 87.4% |
| `paf_missing`: missing outcomes, 4% treated | PAR, tilt -1 | 99.6% | 99.2% | 88.5% |
| `paf_missing`: missing outcomes, 4% treated | PAR, tilt 1 | 99.3% | 98.9% | 86.3% |
| `paf_missing`: missing outcomes, 4% treated | PAR, tilt 2 | 99.1% | 98.6% | 84.2% |
| `paf_missing_plain`: missing outcomes, 30% treated | PAF | 95.2% | 94.3% | not a gate |
| `paf_missing_plain`: missing outcomes, 30% treated | PAR | 95.6% | 94.7% | not a gate |
| `paf_missing_plain`: missing outcomes, 30% treated | PAR, tilt -1 | 95.5% | 94.6% | not a gate |
| `paf_missing_plain`: missing outcomes, 30% treated | PAR, tilt 1 | 95.5% | 94.6% | not a gate |
| `paf_missing_plain`: missing outcomes, 30% treated | PAR, tilt 2 | 95.0% | 94.0% | not a gate |
| `tilt_few`: tilted bound, few responders | PAR, tilt 2 | 97.3% among 3,168 shown bounds | 96.5% | not a gate |
| `mediation_plain`: mediation, more events | ratio | 98.2% | 97.6% | not a gate |
| `mediation_plain`: mediation, more events | difference | 96.4% | 95.5% | not a gate |
| `incremental_plain`: incremental mediation, more events | direct | 97.9% | 97.2% | not a gate |
| `incremental_plain`: incremental mediation, more events | indirect | 95.7% | 94.8% | not a gate |
| `incremental_plain`: incremental mediation, more events | total | 95.2% | 94.3% | not a gate |

The last column gives the interval before shared observations were counted,
on the same samples. Where the design gates it, its limit has to stay below
92%, and it does. For the indirect mediation ratio with rare events that
interval covered so rarely that its limit was 74.8%.

In `hidden_side`, the new interval covered the true ratio in 3,979 of 4,000
samples. With many events its length is 1.003 times the earlier one (`large`),
and 1.024 times when the policies part in both directions (`two_ways`).
In `tilt_few` the bound was withheld in 20.8% of the samples.

Of the 108,000 samples 153 were lost, 97 of them in `natural`, 37 in
`separable_ratio` and 16 in `empty_side`. Every ratio of two policies outside
the mediation laws carries the label `experimental`. The verdicts count the
labels of the mediation and attributable-risk laws.

The [committed results](https://github.com/esbraun/cleverly-tmle/tree/main/tests/canonical/policy_ratio_interval)
hold every sample, the verdicts and the record of the run.
`tests/unit/test_policy_ratio_interval_design.py` recomputes the verdicts. The second
study's [results](https://github.com/esbraun/cleverly-tmle/tree/main/tests/canonical/x424)
are checked the same way in `tests/unit/test_x424_design.py`.

## How to read a result

The readings of the first study predate the [full allowance for a constant treatment
level](inference.md#a-difference-with-a-constant-treatment-level).
The net weight of a shared row depends on both risks. The new interval can
therefore be wider even for a rule that differs from its reference on very
few rows.

The samples of the ten laws that the allowance can reach were read again with
it, and every check of their intervals holds. Of 7,025 ratios in which a mean has
a constant level, 26 have no interval now. Each of those had covered its truth,
and the checks count it as a miss. Three laws change visibly:

| Law | Coverage before | Coverage now | Mean log length before | Mean log length now |
| --- | ---: | ---: | ---: | ---: |
| `empty_shared` | 0.975 | 0.985 | 0.919 | 1.023 |
| `shared_event` | 0.982 | 0.981 | 4.350 | 5.070 |
| `early_event` | 0.973 | 0.967 | 2.760 | 2.733 |

Lengths are on the log scale, over the intervals shown. `early_event` loses 24
intervals and `shared_event` two. Odds ratios were not
part of this reading.

In both studies the lower confidence limit for coverage must reach 92% in a
gated interval. The rest of this section describes the first study. Each tail
has its own 4% check. The two precision checks for common
outcomes also cap the upper confidence limit for coverage at 98% and
compare mean relative length. The hidden-side case checks the size of
the increase in length. The module gives the paired comparisons and
negative controls for each law.

A lost fit counts as a miss. Only the historical few-responder case assessed
coverage among reported bounds and checked withholding separately. Coverage
in that case cannot establish coverage over all samples. The longitudinal
results also separate fits by the variance flag. An earlier treatment level
that both policies require and nobody took can still go unseen.

