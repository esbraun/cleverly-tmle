# Policy ratio intervals

This study asks whether a nominal 95% interval covers the truth when two
policies share observations and one group has few outcomes of one kind.
The design awaits review. No coverage results are available.

## What the study compares

The [study module](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/policy_ratio_interval.py)
specifies 25 laws and 4,000 independent samples per law. It compares limits on
the same sample. Controls remove the added variance, restore the earlier
interval or change which shared observations count. There is no external
comparator.

The laws vary the frequency of events and the chance of following a policy.
They include an empty shared level, an event before policies diverge,
stochastic interventions, a separable effect, mediation and attributable
fractions with missing outcomes. Repeated splits use the same observations.
A separate tilt case checks how often a limit must be withheld.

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

