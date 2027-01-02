# Hidden outcomes in signed risk contrasts

This prospective check measures marginal coverage of public 95% intervals for
four contrasts. It makes no claim about conditional coverage, standard error
calibration, arbitrary nonlinear functions or learner performance. No external
comparator was identified for this allowance. Check the independent prefix
enumeration and finite-law derivatives in test_policy_ratio_interval before running.

## Sampling and truth

Draw 2,000 independent rows with NumPy default_rng([1844529787, law+1, i, role]).
Draw W by choice with probabilities (1-p,p), then A, R and Y by binomial, in order.
A is independent of W. R and Y are independent given A and W. R has probability .9
outside A=W=1. Hide Y when R=0. Each risk pair below is ordered by W=0,1.

| Cell | Law | Role | p | Pr(A=1) | Pr(R=1 given A=W=1) | Untreated | Treated |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 0 | 0 ordinary | 1 | .25 | .4 | .65 | .05,.05 | .05,.22 |
| 1 | 2 extrapolation | 1 | .5 | .5 | .002 | .01,.30 | .05,.01 |
| 2 | 6 small12 | 1 | .012 | .5 | .02 | .05,.05 | .05,.90 |
| 3 | 6 small12 | 2 | .012 | .5 | .02 | .05,.05 | .05,.90 |
| 4 | 7 small8 | 1 | .008 | .5 | .02 | .05,.05 | .05,.90 |

Average the two entries of each pair with weights 1-p,p for risks b,u.
Fit in sample with production targeting, random state 1 and no simultaneous band.
Use logistic_regression with C=1e6 and max_iter=500 for treatment, adding degree-two
interaction-only polynomial features for outcome and response. Fit the binary risks
once and call contrast with analytic slopes on ey1,ey0. Relabel controls at even
zero-based indices as arm 2, refit ey on the same frame and use arms 1,0,2.
The relabeling is independent of the law, so each control arm still has risk b.

| Output | Slopes | Truth | Same-frame descriptive comparison |
| --- | --- | --- | --- |
| mean | .5,.5 | (u+b)/2 | disable general replay |
| near | 1,-.99 | u-.99b | disable general replay |
| dominant | 1,.1 | u+.1b | omit only the uncredited empty-prefix radius |
| three | 1,-.5,-.5 | u-b | disable general replay |

Only the mean runs on role 2. Disable its general replay and retain its ordinary
policy and node payments. Record the production interval for comparison.

## Decision and accounting

Use i=0 through 3999 in each cell. Order by law, role and i. Each of 200 shards
owns 100 consecutive frames and all children of each frame. Use a single attempt,
no replacement. Smoke uses root 1844529803, two keys per cell, five shards and
no decisions. Do not combine smoke with declared data.

Each of 16 production outputs needs at least 3,724 delivered intervals containing
truth, inclusive. The independent control must miss this same floor. Count lost,
withheld and nonfinite results as misses. Preserve the paired comparison as
would_cover separately. Require all requested keys, unique children, valid intervals
and zero unexpected failures. Reject an incomplete or inconsistent merge.
Report bias, empirical spread, mean standard error, paired widths, caution counts,
reasons and exact 99% binomial intervals. A missing caution interface is recorded
as unavailable. Paired comparisons have no gate.

For a true coverage p the probability of reaching the floor is
binom.sf(3723,4000,p). At .92 it is below .005 and at .94 it exceeds .99.
Check the .95 probability and the union bound across 16 outcomes in the design test.
A red production output or a control reaching the floor blocks shipment.
Check code and truth first. Correct a defective run under a new declaration.
Keep the margins and sample size fixed. Confirm apparent undercoverage separately
on at least 3,000 disjoint exploratory draws before describing it.
