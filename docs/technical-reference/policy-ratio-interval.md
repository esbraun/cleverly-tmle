# Policy ratio intervals

This study asks whether a nominal 95% interval covers the truth when two
policies share observations and one group has few outcomes of one kind.
Every check passes. The lower 99% confidence limit for coverage is at
least 93.9% in each gated reading, against a floor of 92%.

## Missing outcomes in point estimates

The study on this page predates the [missing-outcome allowance](inference.md#binary-risks-with-missing-outcomes).
In exploratory checks, median interval widths changed by the following
factors relative to the earlier calculation.

| People, event rate, overlap | Treated risk | Risk difference | Risk ratio |
| --- | ---: | ---: | ---: |
| 2,000, 2%, good | 1.15 | 1.10 | 1.03 |
| 500, 10%, good | 1.00 | 1.00 | 1.00 |
| 1,000, 10%, poor | 1.26 | 1.21 | 1.14 |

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

In an exploratory example with very low response and five stacked folds, 481
of 500 intervals covered the truth, compared with 298 before the change.
Among the 213 samples with no response in the focal group, 196 covered
(92%). In a separate example with unequal weights, 39 of 46 such samples
covered. Treating a fixed risk change as a variance contribution can leave too
little room for sampling error. These conditional counts give no coverage guarantee.

A group with one success and one failure can still have poor coverage. With
an additive outcome model that missed an interaction, only three of nine
samples with mixed responses covered, including zero of six with exactly
one response of each kind. The overlap caution in the review was
`poor_overlap`. Check the event and response counts together and validate
the interval with the learners and weights you use. The registered results
below do not validate the revised interval on these examples.

## What the study compares

The [study module](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/policy_ratio_interval.py)
specifies 27 laws and 4,000 independent samples per law. It compares limits on
the same sample. Controls remove the added variance, restore the earlier
interval or change which shared observations count. There is no external
comparator.

The laws vary the frequency of events and the chance of following a policy.
They include an empty shared level, an event before policies diverge,
stochastic interventions, a separable effect, mediation and attributable
fractions with missing outcomes. Repeated splits use the same observations.
A separate tilt case checks how often a limit must be withheld.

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
`tests/unit/test_policy_ratio_interval_design.py` recomputes the verdicts.

## How to read a result

For a gated interval the lower confidence limit for coverage must reach
92%. Each tail has its own 4% check. The two precision checks for common
outcomes also cap the upper confidence limit for coverage at 98% and
compare mean relative length. The hidden-side case checks the size of
the increase in length. The module gives the paired comparisons and
negative controls for each law.

A lost fit counts as a miss. Only the few-responder tilt case assesses
coverage among reported bounds and checks withholding separately. Coverage
in that case cannot establish coverage over all samples. The longitudinal
results also separate fits by the variance flag. An earlier treatment level
that both policies require and nobody took can still go unseen.

