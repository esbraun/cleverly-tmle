# Policy ratio intervals

This study asks whether a nominal 95% interval covers the truth when two
policies share observations and one group has few outcomes of one kind.
The design awaits review. No coverage results are available.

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

