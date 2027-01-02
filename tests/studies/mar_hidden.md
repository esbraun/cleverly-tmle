# Binary point estimates with missing outcomes

This declaration awaits independent review. Test coverage of the public 95% intervals,
without a claim about standard error calibration. No external comparator is required.
Each of 16 cells uses 16,000 independent draws with key [42682139, j+1, i, 38, 17], i from 0
through 15,999. Smoke uses 42682137 and i from 0 through 5. Run eight shards.
The six columns are RR, risk at 0 divided by natural risk, OR, risk at 0, risk at 1,
and risk difference. Use the native estimates and the later natural ratio.

Draw 2,000 rows. Draw W and A independently, then response and outcome independently
given W and A. Mask the outcome when response is zero. Risks in each arm are ordered
by W=0,1. Response is .9 outside the focal group. Average each arm over W and mix
the arm risks by the probability of A for the natural risk.

| j | Law | P(W=1), P(A=1) | Risks at A=0, A=1 | Focal A,W | Response |
| --- | --- | --- | --- | --- | --- |
| 0 | ordinary | .25, .4 | (.05,.05), (.05,.22) | 1,1 | .65 |
| 1 | few | .25, .4 | (.05,.05), (.05,.22) | 1,1 | .01 |
| 2 | extrap | .5, .5 | (.01,.30), (.05,.01) | 1,1 | .002 |
| 3 | reference | .25, .4 | (.05,.22), (.10,.10) | 0,1 | .007 |

Fit TMLE in sample using logistic main effects for A and pairwise interactions
for response and outcome, C=1000000 and at most 500 iterations. Use fit seed 71
and no simultaneous bands. Pair every draw with the supplement disabled. Cell 4
groups consecutive sets of four extrap rows. Cells 5, 6 and 7 disable only this
supplement on few, extrap and grouped extrap. Cell 8 uses five stacked folds on extrap.

Cells 9 through 13 are descriptive. In 9 and 10 draw independent standard normals W,V,T.
Use logistic main effects throughout. Treatment, response and outcome logits are
−.3+bW−.3T, c+dV−.3A and −3.2+.6W+.4V+.5A with (b,c,d) equal to (.4,1.6,.3)
and (.9,.9,.8) respectively. Check 40 against 60 nodes per dimension in Gaussian
quadrature. Cell 11 uses extrap with the slope floor everywhere for RR. Cell 12
draws 500 few rows, repeating each four times within its own cluster. Cell 13 uses
few with main effects only for response. Report coverage by empty, zeros only, ones
only and mixed focal responses. No criterion judges a learner.

Cells 14 and 15 use small12. Draw W with probability .012 and A with probability .5.
In the treated group with W=1 use risk .9 and response probability .02. Elsewhere
use risk .05 and response probability .9. The true difference is .0102. Use the
same in-sample learners as in cell 0. Cell 14 uses the shipped interval. Cell 15
restores the squared move without added sampling noise at empty prefixes for
means and differences only. Both keep the slope floor and the ratio rule.

Require complete, finite, ordered rows with positive standard errors. Require the lower
two-sided 99% exact coverage limit to reach .925 in each ordinary output (14,886 hits)
and .92 in every output of 1 through 4 and 8 (14,809 hits). Require fewer than 14,809
hits for RR, OR, treated risk and difference in 5 and natural ratios in 6 and 7.
Require at least 14,809 hits for the difference in 14 and strictly fewer in 15.
Report the other five outputs in both cells without gates. At .95 for the six
ordinary checks, .94 for 30 thin checks, .84 for six omission checks and .952
and .88 for the two new difference checks, the union bound on joint power
exceeds .99999999999.
Report bias, both tails, mean and median widths, paired median relative widths,
standard errors against spread, statuses, warnings and available caution subsets.
Widths and spread for ratios use logs. No silent parity check applies.

Cells 11 and 15 change a step that runs only when some group of rows qualifies.
Require that step to run in exactly the draws with such a group. The first run
of this declaration, at b97d6ed5, required it in every draw and stopped in cell 11,
where 10 of 800 draws had no such group. It reached no verdict and no cell was
read. Only this check changed. All cells run again with the same keys, and the
1,764 blocks saved by the first run must equal the new ones byte for byte.

Stop on any failure. Preserve all outputs, diagnose defects and use a fresh declaration
after a repair. Confirm a shortfall on at least 3,000 independent draws before interpreting
it. No tuning, optional stopping or conservative exception.
