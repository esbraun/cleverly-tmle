# How every method reports uncertainty

Large-sample interval validity requires more than an asymptotically linear estimator. For
independent rows the usual argument needs a nondegenerate, square-integrable influence curve
and consistent variance estimation. Even then the normal approximation can be poor at the
observed sample size.

A [DR-TMLE difference projection](conditional-effects.md#the-dr-tmle-projection) with declared
probabilities uses the corrected coefficient in the projection residual. Its additive correction
is fixed for the leverage calculation. Estimated probabilities still give a point alone under
a nonempty guard.

## Rare outcomes in point TMLE

For ordinary point `TMLE` with binary treatment, the following conditions apply to arm means
and their contrasts, including ATT, ATC and population attributable effects (families P1 to P4).
They apply with weights, clustering or known assignment probabilities. They affect the support
of an interval, including a bootstrap interval or band, without changing the estimate, standard
error, interval, p-value or inference status.

- For continuous outcomes without declared bounds, the interval reads `experimental` even on
  a matching study row. The padded sample range sets the numerical scale. Cross-fitting requires
  declared bounds. The `gaussian` family specifies how to fit the outcome and cannot establish
  normality.
- With declared `q_bounds`, support requires true finite population bounds fixed independently
  of the data, a matching study row for the interval and all its other conditions. Even a true
  upper bound can leave a sample too small to include a rare cost.
- Binary support assumes the population outcome takes only 0 and 1. This applies whether the
  analyst declared the family or the fit inferred it. If any other value is possible, neither
  the binary interval nor its label applies.

Consider a randomized treatment with an effect of $-0.75$ and Gaussian errors. Independently
add 1,000 to each treated outcome with probability 0.001. The effect is now $+0.25$. Given
$m$ treated units, with probability $0.999^m$ (about 0.368 at $m=1000$) the observations are
identical to those before the addition. The estimated skew and every bootstrap sample then
lack the very observations that change the sign.

Starting instead with binary risks 0.65
under control and 0.40 under treatment changes the effect from $-0.25$ to $+0.75$ and can
still leave only zeros and ones in the data. See `tests/unit/test_outcome_tail.py`.

The [canonical study](method-evidence/canonical-point-treatment-tmle.md) used a bounded Beta
outcome fitted without declared bounds (`T01.continuous`). The
[asymmetric interval study](method-evidence/asymmetric-wald-intervals.md) checked particular
skewed distributions, including a lognormal arm mean. Neither experiment establishes coverage
for unseen extremes. A known assignment probability can eliminate the product remainder of
the ATE estimator while leaving this sampling problem intact.

## Influence-curve variance

For an estimate with influence values $D_i$ and independent observations, the default rule is

$$
\widehat{\operatorname{Var}}(\hat\psi)=\frac{1}{n}\cdot\frac{1}{n-1}\sum_{i=1}^n(D_i-\bar D)^2 ,
$$

with the corresponding covariance matrix when a fit reports several parameters.

The curve is centered rather than assumed to be centered. Targeting drives $\bar D$ to
approximately zero. Reading the mean off the sample, instead of substituting zero, is what makes
the reported variance a statement about the curve that was actually computed.

A fit on data that declares its treatment mechanism reads the same rule. Its curve is evaluated at
the declared $g_0$. When every mechanism the fit divides by is declared, as for a complete-data
`TMLE`, the curve is the estimator's exact influence curve for any outcome regression. The
interval is therefore not conservative.

A fit that still estimates a second mechanism, such as
the missingness mechanism of `delta=`, needs that mechanism and the outcome regression both
consistent. Under the effective `"Q"` guard, `DRTMLE` reports the curve at its fluctuated mechanism
([DR-TMLE contract](dr-tmle/theorem.md#a-known-treatment-mechanism)). An estimated mechanism
gives the ordinary curve at
$\hat g$ instead. That curve is conservative when a correct parametric mechanism model meets a
wrong outcome regression. The
[known-treatment-mechanism contract](point-treatment-tmle.md#known-treatment-mechanism) gives the
sources and the choice between the two.

The [complete arm rule](dr-tmle/index.md#which-guard-runs) can leave the effective
guard empty. The ordinary curve then conditions on estimated weights. With estimated
probabilities, a flexible in-sample or pooled reduction keeps the guarded curve and
existing withholding rules. Treat any displayed interval as experimental.

## Small-sample scale

The property `reads_skew_t` identifies skew widening on any inference scale.
The variance source `split_hidden_variance` means that at least one split
included an allowance for unseen outcomes. The median can stay unchanged.

An unclustered estimate of a mean of a yes/no outcome, with `bounds` $(0, 1)$, the `"level"`
scale and no `transform`, forms its interval and test on the logit scale. Let $q$ be the
$1-\alpha/2$ quantile of the reference distribution. The default is normal. An
[arm leverage correction](#arm-leverage-correction) or a curve-based $t$ reference
uses a Student $t$ quantile instead. With $f = \operatorname{logit}$ and $\widehat{se}$
the reported standard error, the interval is

$$
\left[f^{-1}\!\left(f(\hat\psi) - q\,\widehat{se}\,f'(\hat\psi)\right),\;
f^{-1}\!\left(f(\hat\psi) + q\,\widehat{se}\,f'(\hat\psi)\right)\right],
$$

which lies inside $(0, 1)$ and is not symmetric about $\hat\psi$. It is the map of the default
simultaneous band, `band_scale="logit"` ([The band scale](#the-band-scale)), so that band's slice
contains the pointwise interval whenever its critical value is at least $q$. A band
with `band_scale="identity"` is symmetric and need not contain it. The test of a null $h$
maps $h$ through $f$, and a null on or outside $(0, 1)$ has p-value 0; the default null 0 of a
level is such a null. `interval_scale` is `"range_logit"` on these estimates, the frame carries it,
and `summary()` adds a note. The standard error, the point estimate and the influence curve do not
change. Brown, Cai and DasGupta (2001) show that the symmetric Wald interval of a proportion
under-covers erratically at moderate counts and near the boundary
([references](../references.md#intervals-for-a-proportion)); the logit interval cannot leave the
range.

A restricted mean of a continuous-time survival fit, which lies in $(0, \tau)$, opts in to the
same rule through `range_interval`: $f$ is then the logit of $\hat\psi / \tau$, and its
standard error and curve stay in time units
([continuous-time survival](continuous-time-survival.md)). Every other estimate with bounds
other than $(0, 1)$ keeps the identity interval.

A bounded difference of two such means of one fit, $\hat d = \hat\psi_1 - \hat\psi_0$ with
`bounds` $(-1, 1)$, unclustered, uses correlated MOVER for disjoint arms with $r \le 0.3$. It combines their logit
intervals $(l_j, u_j)$. With $r$ the correlation of the two estimates,
$r = (\widehat{se}_1^2 + \widehat{se}_0^2 - \widehat{se}_d^2) / (2\,\widehat{se}_1\widehat{se}_0)$,

$$
\hat d - \sqrt{(\hat\psi_1 - l_1)^2 + (u_0 - \hat\psi_0)^2 - 2r(\hat\psi_1 - l_1)(u_0 - \hat\psi_0)},
\quad
\hat d + \sqrt{(u_1 - \hat\psi_1)^2 + (\hat\psi_0 - l_0)^2 - 2r(u_1 - \hat\psi_1)(\hat\psi_0 - l_0)}.
$$

With $r = 0$ it is the MOVER interval of Tang (2021, display 1) for independent groups, and with
symmetric arm intervals it is the difference's own Wald interval for every $r$
([references](../references.md#asymmetric-intervals)). The correlation is exact where the
difference's influence curve is the difference of the two means' curves, so the fit records the
two means as `components` only after it checks that identity in the estimate and in the curve
(`cleverly.inference.with_components`). The point-treatment TMLE family records them for an
arm-mean difference such as `ate` and a stratum effect, the longitudinal estimators for a
contrast of two bounded levels, and `result.contrast()` for a difference of two bounded level
means of one result. This rule reports `"mover"`. A
difference without recorded components keeps the identity normal interval and says so with
`interval_scale == "identity"`: an `att` or `atc`, a contrast that reads more than two arms, and a risk difference of a survival fit (`ate_regimen` of `cleverly.survival`),
whose builder records no components.

For a [restricted mean difference](longitudinal-tmle.md#restricted-means-declared-on-the-estimand)
equal to a known spacing $h>0$ times a risk difference, the same identities apply after
dividing the point and curve by $h$. The components remain unscaled and the bounds are
$(-h,h)$. The rule uses the variance of the unit difference so that rounding after a change
of units cannot move the correlation across the cutoff.

When both means give positive weight to the same row at any node, or $r>0.3$, the
difference uses the skew-widened $t$ below (`"skew_t"`). The two marginal intervals
and their correlation cannot recover the mixed third moments of the curves. When
the curves nearly coincide, even a small error on the scale of one mean can dominate
their difference. The cutoff preserves the sparse-arm performance measured in
[Asymmetric Wald intervals](method-evidence/asymmetric-wald-intervals.md).
If no row distinguishes the policies, the interval keeps MOVER and the estimate
reads `experimental`. Its p-value gives no evidence of no effect.

**Variance hidden in a policy contrast**

For a ratio of two policies sharing rows, use the skew-widened $t$ on the log scale
at every correlation. Exponentiate both limits. The two-sided test inverts that interval.
For a smooth contrast of two means, work on the requested inference scale and sort the
limits after applying the inverse transform. An untransformed contrast keeps its own
interval.

A contrast of derived estimates, such as `paf` and `par`, has no further check
for hidden outcomes. Neither does a ratio across times or populations, even when shared
rows allow the skew correction. For separate static arms see
[the risk ratio rule](#risk-ratios-of-static-arms).

Let $b_1,b_0$ be the signed derivatives on the inference scale. For a log risk ratio they
are $1/\psi_1,-1/\psi_0$. For log odds replace each denominator by $\psi_j(1-\psi_j)$.
The final decision uses mass $|b_1p_1+b_0p_0|$ times the observation weight and the
preceding common path weight. Earlier gaps take the slope of the policy with the larger
probability of that level. Group by the sign of $p_1-p_0$.

At a tie the shared mass is
$p|b_1+b_0|$. With several visits take the larger of the sum over shared final levels and
the variance from following the common path through the last observed visit, including
early events. Count it once with the last node. A shared level nobody took at an earlier
node stays unseen.

With only a handful of shared followers the linear approximation can
understate uncertainty. For separable effects the signed derivatives multiply the two
numerators for each hazard factor before grouping by sign.

The same flag and limits apply to ratios. At every decision count the median
uses each split's own complete variance. Transform each split before pooling
on the inference scale. A cluster reference, replicate weights or an explicit
$t$ reference keeps its own rule.

For `par` and `paf` the signed derivatives on the reference and observed means are
$(-1,1)$ and $(-1/\psi_{obs},\psi_0/\psi_{obs}^2)$. The natural course uses the
treatment probability before bounding. Its residual divides only by the response
probability. Add the two signed residual terms before squaring them for variance credit.

For the binary population attributable fraction at zero tilt, let $B$ be the
reference risk and $O$ the natural risk. The estimate is $1-B/O$. A small
change in $O$ near zero can have a much larger effect than its derivative
suggests. The following check uses the two fitted means. For clustered
data, use the independent units and additional noise calculation below.

For each arm, keep the existing orders by residual coefficient, raw weight
and initial prediction in both directions. Consider prefixes ending at whole
ties. Among observed followers, replace all zeros by
$q=1-(\alpha/2)^{1/m}$ for $m$ responses, or all ones by $1-q$.
The low prediction order tests zeros and the high order tests ones. With
no responses try both endpoints. Mixed outcomes give no replacement.

Within a fit let $u$ be weights normalized to sum to one. For the current
arm let $J$ indicate the reference arm and $K$ indicate rows that received
this arm. For replacement risk $T$ form

$$
B'=\operatorname{clip}_{[0,1]}(B+\sum_{cut}uJ(T-F)),\qquad
O'=O+\sum_{cut}uK(T-D).
$$

Here $F$ is the targeted reference prediction and $D$ the separate natural
prediction at received treatment, or the observed outcome for complete
data. AdaptiveIPTW holds its correction fixed and uses the regression of
the reported form. For fold evaluation use one pooled cut and direction,
normalize within fold and average the signed changes $B/O-B'/O'$ across
folds before taking the absolute value. An untouched fold contributes zero.

Skip a direction if any affected denominator is at most eight floating-point
steps at the largest of the original, removed and inserted natural risks,
or if the change or its variance contribution overflows. Keep the largest
absolute change or the original linear bound, whichever is larger.
Divide by the reference quantile, square and subtract the variance credit
once per arm, retaining only positive differences. A small positive denominator
can give a very low lower limit. The interval offers no protection at a pole.
The [coverage study and exploratory examples](policy-ratio-interval.md)
describe what remains uncertain.

For eligible independent rows at nonzero
[missingness tilts](validation-methods.md#targeted-missingness-tilt),
both PAR and PAF use separate targeted response probabilities when replacing
risks. PAR remains defined at zero natural risk. A missing or unanimous group
can widen an interval that was previously shown or restore a missing interval.

### Independent attributable intervals

An empty prefix can shift both fitted risks while sampling error acts
in the same direction. For independent binary PAR and PAF with two
targeted fits, use the following allowance when the weighted surfaces
recover the fitted means. An empty prefix has no observed follower with
positive mass. An observed zero counts. A larger group with both outcomes
can contain an empty prefix.

Try a common endpoint of zero or one across folds. At either endpoint the
tilted risk equals the endpoint. For PAR use the signed change
$(O'-B')-(O-B)$, including when $O'=0$. For PAF use the fraction change
and denominator check above. Let $d$ be the absolute average signed
change across $k$ folds. Use $k=1$ in sample and for stacked fitting.

Let $I_i,N_i$ be the weighted reference and natural influence curves
divided by the size of the local fit. For a row in fold $f$, use
$(N_i-I_i)/k$ for PAR and $(-I_i/O_f+B_f N_i/O_f^2)/k$ for PAF.
The norm $S$ of these coefficients uses every row, preserving covariance
within each person. Compute $S'$ with the same curves and the moved means.
For PAR, $S'=S$.

With normal quantile $z$, include the larger of $d^2$ and
$(d+zS')^2-(zS)^2$ in the candidates for squared reach. Ignore a
nonfinite extra term. Keep the linear and tilted endpoint bounds and the
existing calculation for groups with responses. Take the largest reach
per arm, divide by $z$, square and subtract the signed residual variance
credit once. Sum positive deficits and take the node credit once.

For fixed arms and folds, bounded weights and slopes, fold mass of order
$n$, empty mass uniformly $O_p(\log n)$ and curve norms $O_p(n^{-1/2})$,
the added squared reach is $o_p(1/n)$ away from zero natural risk.
This sensitivity allowance gives no coverage guarantee for a selected
prefix. Check widths and both tails under plausible response patterns
and your own fitted models. Groups with disagreeing outcomes can still
give narrow intervals.

### Clustered attributable intervals

For binary point TMLE with both substitution estimates, the population is
weighted by row. Assume independent sampled clusters, no interference,
consistency, exchangeability for the reference treatment, response independent
of the outcome given treatment and covariates, positivity and fixed weights.

For arm $a$, write $H$ for the reference indicator, $G$ for its fitted
treatment probability and $P$ for its response probability. With derivatives
$b,c$ above, each row contributes mass $M=w|bH+cG|$. Use positive masses.
Rank by the absolute sum of the two residual coefficients, by mass divided by
the raw observation chance (use one when $G=0$), and by prediction in both
directions. Keep ties together. A zero raw chance gives infinite priority.

Count distinct responding units among followers in each prefix. Use replicate
groups when supplied, then cluster IDs, otherwise rows. A cluster showing both
outcomes breaks agreement. With common opposite risk $x$, agreement at a
specified endpoint in a fixed group of $m$ independent units has probability
at most $(1-x)^m$, even for exact copies within a cluster. This motivates
$q$ above, with $q=1$ for an empty group. Selection of the group and unequal
risks preclude an exact coverage claim.

For both targets, keep the largest $q\sum_{cut}M/\sum w$ as a minimum
reach. With responders, PAR uses only this bound. PAF also considers the
absolute signed-average change in the fraction described above.

On a cut with no responders, replace risks at each endpoint, 0 and 1,
using the same endpoint across folds. Allow sampling error to act in the
same direction as the displacement. For each of $k$ folds, sum the
reference and natural curves within unit $j$ and divide by that fold's
row count to obtain $I_{jf},N_{jf}$. A pooled solve has one fold.
Use the normal quantile $z$ even under a $t$ reference.

For PAR, also consider squared reach $(d+zs)^2-(zs)^2$, where

$$
d=\left|\frac1k\sum_f [(O'_f-B'_f)-(O_f-B_f)]\right|,\qquad
s^2=\sum_j\left[\frac1k\sum_f(N_{jf}-I_{jf})\right]^2.
$$

Average signed changes before taking the absolute value. The difference
has the same slopes at either endpoint, including at zero natural risk.

For PAF use the fraction's change $d$ and also consider squared reach
$(d+zs')^2-(zs)^2$, where

$$
s^2=\sum_j\left[\frac1k\sum_f
(-I_{jf}/O_f+B_f N_{jf}/O_f^2)\right]^2.
$$

Use the moved means with the same curves for $s'$. A nonfinite extra
reach contributes nothing.

Divide each arm's largest squared reach by $z^2$. Credit all responding
followers of that arm once, including those outside the cut. Combine their
signed weighted residual contributions from the two solves, divide by total
weight, sum within unit, then square and sum over units. Sum positive deficits
over arms and subtract the existing node contribution once, keeping the
positive part. Add this amount to the variance for the interval and test.

The curve, reference distribution, degrees of freedom and eligibility stay
fixed. Combine independent strata with squared weights after local credit.
Apply the adjustment within each split before the usual median calculation.

With $C$ independent units, suppose fold weight is of order $C$, slopes
are bounded, natural risks stay above zero and the usual curve and design
central limit conditions hold. If cut weights are uniformly $O_p(m+\log C)$
and weighted deviations of the replaced surfaces from agreeing endpoints
are $o_p(\sqrt C)$, the addition is $o_p(1/C)$ since $mq$ is bounded.
These conditions require more than missingness at random. There is no
guarantee for a fixed small number of clusters.

The grouped adjustment excludes generic functions of means, one-step
estimates, fits without both policy records and bootstrap resampling.
At zero tilt each split reuses its grouped interval record. At nonzero tilt,
clustered and replicate fits receive neither attributable allowance.

### Policy differences across decisions

At each decision, split each treatment level by the sign of the difference in
policy probabilities. Weight each absolute gap by the observation weight and
the common probability of the preceding path divided by its bounded mechanism.
For each group, order these masses divided by the treatment and observation
probabilities, once before bounding the treatment mechanism and once after.
The observation probability is evaluated at the group's treatment level for
every row.

For a categorical modified treatment policy at a single decision,
evaluate the initial outcome prediction, response probability and intermediate
density at that level even for a person whose observed treatment maps elsewhere.
If the fit supplies retention only at the observed treatment, omit that
factor from both orderings and scan followers by full weight even at the last
decision. The full weights and residuals still use observed retention.

Keep ties together. A prefix with $m$ followers who all show the same outcome
$v$ has reach $(1-(\alpha/2)^{1/m})\max(v,1-v)$ times its mass divided by
the total observation weight. With no followers, use the entire mass fraction.
Also scan low initial predictions for zeros and high predictions for ones.
With later decisions, repeat the scan among followers with full path weights
and final predictions. An event that ends follow-up counts as a known outcome.

For group $g$ take the largest reach $R_g$. Write $e_{ig}$ for its unsigned
weighted residual contribution from that decision onward. Credit its square
times $f_i=\min(1,(\sum_g s_g e_{ig})^2/\sum_g e_{ig}^2)$, where $s_g$ is the
gap sign and a zero denominator gives one. Subtract the total credit divided
by $n^2$ from $(R_g/z)^2$ and keep the positive part. Sum within each node,
then sum the node standard deviations and square. Subtract any existing
[boundary-node supplement](longitudinal-tmle.md#a-node-with-no-event) and take the positive part
so that the same uncertainty enters at most once.
The [correlated contrast study](method-evidence/correlated-contrast-interval.md) tests this construction.
For a learned rule averaged over splits, compute the supplement on each
split, average the square roots and square the average. A shared row in any
split counts. The policies are indistinguishable only if they agree in every
split. A median has no component means.
For eligible disjoint static arms and regimens, a correlation above .3 in
every split gives the median a skew-widened $t$ interval. At or below .3
a split uses MOVER and prevents that implicit widening of the median.
A supported repeated `ate` can therefore have a wider interval and a different
p-value at unchanged estimate, standard error and support. Shared followers
can also trigger skew widening when the variance addition is zero.

For [AdaptiveIPTW](adaptive-iptw.md#validation), subtract two fitted policy
levels with `contrast()` to check their difference in each split. Subtracting
two differences that use a common reference gives the same point per split
but uses the delta curve and loses their allowances. The support reason
reports this loss.

For a policy averaged over $V$ folds, each person follows only the map
fitted outside their fold. Let $W$ be the total observation weight for
the estimate and $W_k$ the weight in fold $k$, both within the stratum
for a stratum estimate. To give each fold equal weight, multiply the
first decision's policy probabilities or dose ratio by $W/(V W_k)$
before computing the residual contributions and cuts. Later decisions
inherit this factor through the preceding weights. Use the original
probabilities or ratios to decide whether the policies share a row or
differ on it.

For a direct Riesz fit, order each arm's people once, by the size of the
observation weight times the fitted representer, which already holds the
observation probability. A representer can be negative. That person still
follows the arm, and the residual contribution keeps the sign. With
`calibrate_propensity=True`, read the calibrated propensity, as the
influence curve does.

For a separable effect, a trial is one person's hazard of one cause at one
visit. Treat a static comparator at level $a$ as the pair $(a,a)$. Group
trials by cause, level and sign of the difference between the two signed
hazard covariate numerators. A plan contributes zero at levels it does not
use for that cause. Two plans that use the same level can still give the
hazard different weights.

Multiply the absolute difference by the observation weight. Order this mass
divided by $g(a)G_k(a)S(k-1 \mid a)$, using both the raw and bounded
$g(a)G_k(a)$. For the second cause, also include the probability of escaping
the first cause at that visit in the denominator. Count only trials at risk
at that level and, for the second cause, free of the first. Scan the initial
hazard against the event at that visit. Each trial ends there, so there is
no full-path scan. Divide reach by total weight over people. Sum weighted
residuals over each person's visits before computing credit. Add group
variances within each cause, then add the two standard deviations and square.

The supplement stays fixed at the fitted confidence level. It changes neither
correlation nor skewness. A difference of differences has no such supplement.
A transform or a further contrast inherits the flag of any flagged input, including
an input median. Its reason states that it carries no added variance.

The large-sample argument requires uniformly positive probabilities, bounded
weights and density ratios, positive curve variance and an ordering learned on
other folds or of bounded complexity. The follower count ignores unequal weights.
A part that neither weights nor predictions distinguish can escape the check.
For continuous treatment only follower cuts are available, so empty groups are
invisible. Fewer than about 25 distinguishing rows can give unreliable limits.
So can frequent binding of the treatment bound, even with a supplement.
The limits can extend beyond $(-1,1)$.

### Binary risks with missing outcomes

A group can have substantial weight under treatment even if almost nobody in
it has a recorded outcome. For one discrete treatment and a binary outcome
with missing values, TMLE checks fixed arm and regime means, differences,
risk ratios and odds ratios. This includes disjoint arms and either ratio
orientation against the natural course. The natural mean alone, PAR, PAF,
learned rules and nonzero sensitivity tilts retain their own rules.

For each treatment level let $H,J$ be the two policy probabilities and
$s,t$ the derivatives of the reported function on its inference scale.
An absent second term is zero. Keep positive mass $M=w|sH+tJ|$ with
normalized evaluation weights $w$. Order rows separately by decreasing
absolute residual coefficient, decreasing mass divided by the raw joint
probability, and increasing and decreasing initial outcome predictions.

A zero raw probability comes first. Keep ties together. A low prediction
prefix tests zeros, a high one tests ones, and the other two test either.
A group with both outcomes among a few responders receives no extra
allowance from that cut and can still miss.

Count distinct responding units in each prefix. With $m>0$ and only zeros
try risk $1-(\alpha/2)^{1/m}$, and with only ones try its complement.
With no responders try both zero and one. Subtract the targeted contribution
on the prefix from each mean and add the trial risk times its policy mass.

For the natural course use fitted treatment chances for ordering and actual
treatment received for replacement, including rows with missing outcomes.
Use each solve's own predictions. A change that takes a log argument within
eight units of floating-point precision of zero is skipped. The odds ratio
also checks the complement. A finite interval can therefore omit an
unbounded change.

For each direction let $D$ be the absolute change on the inference scale.
Average signed changes across validation folds for a fold average. For a
ratio of reported averages, average the risks before applying the link.
For means and differences keep at least the squared product of the
replacement probability of the opposite outcome and the total prefix mass.

Let $S,S'$ be the root sums of squares of unit contributions with the
original and moved gradients. Freeze the component curves. Combine them
with signed slopes and sum within clusters across folds before squaring.
Use the weights already in the curves and omit variance corrections and
node allowances. For a difference or a linear mean use the absolute linear
move and $S'=S$.

For a range-logit mean changing from $x$ to $x'$, average risks across
folds first. On an empty prefix use
$D=x(1-x)|\operatorname{logit}(x')-\operatorname{logit}(x)|$ and
$S'=S x(1-x)/[x'(1-x')]$. If the original mean is at a boundary or
the moved risk fails the logit guard in any fold, use the linear move
and $S'=S$. With responders keep the larger of the linear move and
the valid rescaled logit move.

An empty prefix can put the truth at the endpoint. Allow for sampling
noise beyond that endpoint. With normal critical value $z$, the squared
reach is $(D+zS')^2-z^2S^2$ for every empty prefix. The subtraction
removes the noise already counted. With responders use $D^2$ for means
and differences and $D^2+z^2\max(0,S'^2-S^2)$ for ratios.

For each level divide the largest
squared reach by $z^2$, subtract the sum of squared unit totals of the
combined signed residual contributions of all followers, and keep the
positive part. Call this level's allowance $A$.

For a fixed arm or regime mean, an empty prefix also gives a second candidate.
Its original noise $S$ already counts observed followers outside the prefix.
Subtracting their residual variance again can leave the interval too narrow.
At each empty endpoint solve for the radius $r$ of a symmetric normal interval
at absolute shift $D$ and noise $S'$:

$$
\Phi((D-r)/S') + \Phi((-D-r)/S') = \alpha.
$$

Use $r=D$ for zero noise and $r=zS'$ for zero shift. This is the critical
value $cv_\alpha(D/S')$ times $S'$ from Armstrong and Kolesár (2018),
“Optimal Inference in a Class of Regression Models”, *Econometrica*.
Only the normal calculation carries over. The tail probability increases
with absolute shift at fixed noise, so the endpoint covers all smaller
shifts in that calculation.

Keep the larger of $A$ and the largest $(r/z)^2-S^2$ over those endpoints
at this level. Sum the allowances over levels. If two levels both lack
responders, their shifts can add in the same direction. Adding squared
allowances can then fall short. There is no conditional coverage guarantee
for the selected groups.

Deduct any variance already assigned to
boundary nodes and keep the larger of this allowance and the existing one.
The [constant-level check](#a-difference-with-a-constant-treatment-level)
runs first. If it restores a difference or ratio, the missing-outcome
allowance can widen that interval. It cannot restore a withheld interval.

Each split uses its own allowance before median pooling. When the allowance
increases, the MOVER interval also includes the normal interval at the
revised standard error. Its test inverts the union. Selection of the group
and estimation of its risks prevent a finite-sample coverage guarantee.
See [observed widths and misses](policy-ratio-interval.md#missing-outcomes-in-point-estimates).

### The flag for several treatment decisions

Write $T$ for the remaining supplement and $V$ for the reported variance before
adding it, including any boundary-node contribution and using the policy-weighted
variance where reported. Count treatment decisions through the outcome, including
ones where both plans agree. Visits that hold a baseline assignment add no decision.
Separable effects have one baseline decision.

Outside the [constant-level exception](#a-difference-with-a-constant-treatment-level),
with one decision, add $T$ without changing the support label. With several,
add $T$ and mark the contrast `experimental` only if $\sqrt{1+T/V}>1.3$
with relative tolerance $10^{-9}$. A positive $T$ triggers the flag for $V\leq0$.
Otherwise add zero.

Replaying the fit at another truncation bound repeats the check.
Reading another confidence level or evaluating a sensitivity bound keeps the fitted
decision. A simultaneous band carries the flag if it contains a flagged member.

For a mean over splits, check $(\operatorname{mean}_m\sqrt{T_m})^2$ once against the
variance of the mean. For a fixed number of repeated splits use
$\operatorname{median}_j[V_j+T_j+(x_j-\operatorname{median}_k x_k)^2]$
on the inference scale, with $T_j$ zero when the split declines the addition.
Use the midpoint for even counts. The splits reuse observations, so there
is no division by their count. The median of the pre-decision multipliers
above 1.3 with the same tolerance marks a several-decision report
`experimental`. This label never gates the variance again. Withholding
takes precedence.

For curve resampling, compute the same median without $T_j$. Leverage
scales this base alone. A direct simultaneous band standardizes by the
base after undoing leverage and uses the full SE for width. A repeated
fit's band still combines split critical values.
The joint covariance matrix multiplies the complete median by leverage, so
its diagonal can differ from the reported variance.

In 100 development draws per fault example, the median length ratio
to the first split was 1.00 for both laws. The benchmark is 3.92 times the
true first-order SE. Ratios give the median and range across draws.

| Example | Relative to the first split | Relative to the benchmark | Relative to the old median |
| --- | --- | --- | --- |
| One decision, `hidden_side` | 1.00 (.67 to 1.45) | 1.64 (1.14 to 2.44) | 1.59 (1.18 to 5.16) |
| Two decisions, `two_stochastic` | 1.00 (.53 to 1.85) | 4.31 (2.52 to 9.47) | 6.14 (1.86 to 298) |

These examples measure the cost of guarding against unseen outcomes.
A paired screen fitted 1,000 fresh draws of each law and read the old and the new
interval from the same fit. The old one has neither the added variance nor the skew
widening. This is a screen of these laws, not a registered study.
The differences keep their `experimental` label. With few followers the new interval
covers more than 95% because it is wide.

| Laws | Comparisons | Coverage, new interval | Coverage, old interval |
| --- | --- | --- | --- |
| Few outcomes decide, such as the two above | 10 | .995 to 1.000 | .685 to .853 |
| In between | 10 | .966 to .975 | .927 to .951 |
| Policies with broad overlap | 10 | .952 to .971 | .941 to .966 |

With broad overlap the mean standard error was .985 to 1.023 times the spread of the
estimates. Four of those ten comparisons were unclear on the first 1,000 draws (1.027 to
1.040), and the range gives their reading on 3,000 further draws.

The checks below used simulated data. Coverage is the share of intervals that included
the true difference when the analysis was repeated. A law specifies how to draw a new
sample, including the chances of treatment and of each outcome.

1. The cutoff of 1.3, chosen on 27,247 laws, failed two of four checks on 22,118
   fresh laws. At 20,773 of those laws at least 10% of fits escaped the flag. A screen
   estimated that their 95% intervals covered at least 94.5% of the time at 99.2% of
   those laws. Coverage fell below 93% at 17 laws, down to 88%. There is no guaranteed
   minimum. Laws designed to expose failures gave coverage as low as 73%.
2. Coverage can be poor when few people follow the treatment paths that distinguish the
   policies. It can also be poor at any sample size when almost every fit gets a flag.
3. The flag depends on the outcomes. Keeping only unflagged fits can shift the estimates
   and put every miss on one side. Do not use one end alone for a one-sided conclusion.
4. At ordinary risks, flagged intervals can be too long. No coverage claim applies to them.
5. Even with well-estimated risks, 63% of fits of one contrast in
   `hazard-time-varying-multinode` got a flag. Two almost identical samples can fall on
   opposite sides of the cutoff, making one standard error 1.3 times as large. With
   `variance="policy_weighted"` the interval can grow by less.
6. With one treatment decision, even a `supported` interval can be long. In one simulation
   with few events, the standard error averaged 1.4 times the original size, the interval
   averaged 1.5 times the length of a normal interval and coverage was 99.4%.
   When variance is added, `estimate.variance_source` reads `"hidden_variance"` and
   `estimate.to_dict()["hidden_std_err"]` gives the square root of the added amount.

### A binary rule mean with a constant final level

A rule may assign both treatment levels while the people who followed it at one level
all had the same outcome. Check the count at that visit and the overlap of treatment and
observation probabilities. The widened interval can still miss, especially if the people
who did not follow the rule have higher risk of the unseen outcome.

The interval applies to a known deterministic rule in point `TMLE` or iterated `LTMLE`
with one or two binary decisions. It requires one constant level at the final visit,
variation across the scored followers as a whole, and an otherwise available range-logit
interval for an interior binary mean. Fixed nonnegative weights, censoring and pooled
cross-fitting in a single split are allowed. It excludes clusters, estimated weights,
replicate designs, fold averages, repeated splits, survival curves, projections, stochastic
or learned policies and transformed responses. A failed solve, an entire constant arm or
another reason to withhold the interval still takes precedence.

Let $m$ count the positive-weight scored followers at that level, once across folds.
For each such person divide the absolute final residual coefficient, already weighted,
by the sum of all observation weights to obtain $x_i$. With fit significance level
$α$, set $L=\log(2/α)$ and $h=1-\exp(-L/m)$. For independent people with conditional
probabilities $p_i$ of the missing value, the observed constant result on a specified side
has probability $\prod_i(1-p_i)$. Among risks giving it probability at least $α/2$,
maximize $\sum_i x_i p_i$ by setting $p_i=\max(0,1-λ/x_i)$, choosing $λ$ to spend
$\sum_i -\log(1-p_i)=L$. This equalizes marginal gains on positive allocations of the
log probability budget. Concavity gives the maximum $B$.

The plan mass $P$ averages the indicator that the rule assigns the level, using all
baseline weights in the denominator. At visit two multiply the indicator by the first
clever covariate, zero outside observed first-visit followers and otherwise the reciprocal
bounded treatment and retention probability. No final treatment or retention factor enters
$P$. The allowance $Ph$ assumes that the plan-weighted mean risk of the missing value
is at most the scored followers' unweighted mean. Their mean risk is at most $h$ by the
arithmetic-geometric mean inequality on the same probability set.

Let $V$ be the ordinary variance, after the [arm leverage correction](#arm-leverage-correction)
in point `TMLE`. With normal critical value $z$, the standard error is
$\sqrt V+\max(B,Ph)/z$. The estimate also keeps the ordinary `sparse_arm_plugin` label. A shift and the sampling error can have the same sign. The
range-logit interval therefore contains the ordinary one. This containment preserves
an unconditional bound on misses under the ordinary estimator's assumptions. It gives
no conditional guarantee after selection. The standard error uses the **fit alpha**.
Other confidence levels reuse it and change only the critical value, as does test
inversion. Refit at the desired alpha to recalculate the follower allowance.

The allowance does not change the curve or $V$. A fitted point mean records its arm
correction. When you replace fields on the estimate or load a saved result, the
interval is withheld if the correction is missing, differs from the recorded one,
or fails to scale the variance as recorded.

The frame shows the additional spread in
`hidden_std_err`. A bootstrap range remains diagnostic. Bands and later functions of
the mean use the original refusal, including the separate checks for differences and
ratios. See the [study design and width cost](method-evidence/level-means.md).

### A difference with a constant treatment level

For binary outcomes a direct difference, risk ratio or odds ratio can have
an interval even if a treatment level has just one outcome among the scored
followers of a plan. The fit checks both means with just that refusal set
aside. Other refusals still apply. The means keep their own statuses. A hazard risk can
qualify separately when the [hazard supplement](longitudinal-tmle.md#a-node-with-no-event)
covers every affected level.

For each constant level of either plan, take the rows with a nonzero final
outcome coefficient under that plan and a nonzero net coefficient in the
contrast. At an event horizon count only followers still at risk and observed
then. Use the absolute net coefficients as weights for the same cuts at the
fit's confidence level. Take no residual credit for this group. Equal sets of
rows with the same value count once. Exact cancellation costs nothing.

For risks $a,b$ the multipliers are $1,-1$ for subtraction, $1/a,-1/b$ for log
risk ratios and $1/[a(1-a)],-1/[b(1-b)]$ for log odds ratios.

For a direct difference $d(a-b)$ with a constant level, the fit checks the point
and influence curve in risk units. The sign of $d$ determines which risk comes
first. The added variance scales by $d^2$. For example, if the risk difference
has limits $[L,U]$, twice that difference has limits $[2L,2U]$. On a grid
with one contributing risk per plan and spacing $h>0$, the difference in time
lost has limits $[hL,hU]$ and the difference in survival time has limits
$[-hU,-hL]$. Unequal absolute weights do not give this identity.

Subtract the original risks from one fit. Rebuilding them through identity
contrasts can lose a refusal, and combining derived pairs can give conflicting
decisions. A tiny offset or a slight difference in the absolute weights can
round away or cause the fit to withhold the interval. A nonlinear function
with the same value and slopes as subtraction at the fitted risks can inherit
the subtraction interval.

For a non-unit scale, supply the opposite slopes with `gradient=` in `result.contrast()`
or give the weights to `linear_functional`. Without declared slopes a scaled difference with
a constant level is withheld. If stored differences that account for a constant level
disagree on the variance in risk units or on the leverage correction, the fit withholds both
orders. A separate reason to withhold a stored pair still applies. A `transform=` given with
the contrast and one applied to the finished difference give the same answer.

Assign each last-visit group or shared entry wholly inside a level to that
level once. Use the smallest containing level, breaking ties by row order.
Take the larger of the full level variance and the sum assigned after credit.
Keep other groups and earlier visits. Compare complete shared views as above.

When the plans first differ before the last visit, adding the visit standard
deviations can count the same followers twice and make the interval wider
than needed. In a separate screen of event risks, among pairs that regained
an interval, the median ratio of the reported standard error to the one
using only the larger allowance was 1.45.

Taking only the larger allowance can leave out uncertainty. The same
scored followers can represent different people at the two visits.
In the eight-row example in `test_early_group_and_last_level_overlap`,
one follower represents three people at each visit, with five distinct
people in all. With no events in that one follower, the 95% calculation
allows a common risk of 0.975. On the scale of eight times the risk
difference, the larger allowance reaches only 2.925 of the possible 4.875.

The allowance for a level uses the absolute net coefficients of its eligible followers.
If fewer people follow a plan than expected, their weights can add up to less than the
number of people they represent. The allowance can then be smaller than an error that
the sample does not rule out. This is a statement about one assignment of treatment.
In 18 simulated settings with two independent treatment decisions, each with known
probability ½, 4,201 of 10,800 pairs regained an interval. Of these, 4,169 covered.
The lowest observed coverage was 117 of 121 (96.7%, exact 95% interval 91.8–99.1%).
With very unequal groups, check how few people followed each plan. These results do
not guarantee adequate coverage.

Add the entire excess over the node variance already included, even below
the 1.3 cutoff. With several decisions a positive addition gives an
`experimental` interval. A sparse level can still make it
[too narrow](method-evidence/correlated-contrast-interval.md#limitations).

For targeted means use one independent, single-split categorical `TMLE`
or `LTMLE` fit with matching records, rows and horizon. Differences use the
skew-widened t. They can include known stochastic plans, individual event
risks under either engine and a single longitudinal decision with complete
fold maps and equal-fold weights. Ratios use the log skew-widened t for
interior means with shared paths and unit weights. They cover a known point
rule against another rule, fixed assignment or known stochastic policy,
and fixed or known deterministic plans with one or two binary longitudinal
decisions and a final binary outcome or iterated event risk.

Natural-course comparisons, unreadable records, MOVER, repeated splits,
clusters, competing causes, projections, learned rules, replicate inference
and policy-weighted variance stay outside this exception. A later direct
comparison needs the same evidence. Further functions inherit the refusal.
The adjustment supplies no joint covariance. Automatic bands omit the
pair, explicit bands requiring it fail and bootstrap results are diagnostic.

A direct [AdaptiveIPTW difference](adaptive-iptw.md#validation) has its own
route for distinct policies sharing followers, with known probabilities,
independent rows and complete outcomes. It uses the net outcome coefficient
from the two fitted mechanisms. A repeated fit checks each split before
forming the median. If any split needed the constant-level exception, the
median keeps its interval but a subsequent transformation or ratio of that
median has none. The affected means remain unavailable for inference.

### Risk ratios of static arms

For two distinct levels of a point treatment with a binary outcome, the registered
risk ratio and `result.ratio()` use the log influence curve $D_1/p_1-D_0/p_0$.
Let $s$ be its reported standard error after corrections. For the terms $u$ on the
rows carrying the curve, with the variance rule's centering, set
$a=\sum u^3/[6(\sum u^2)^{3/2}]$. A repeat median uses its central curve and
its full variance including displacement on the log scale. A sensitivity endpoint
with a different curve or spread makes its own comparison.

For a positive finite estimate with finite log, supplied inference, finite $a$ and
finite $s>0$, widen only if $2|a|>s$. Equality keeps the base interval. A declared
cluster, even singleton IDs, replicate weights, a separate t reference or a transform
excludes this rule. So do an odds ratio, a ratio of continuous means and a custom
function, even when the function returns the same ratio.

With $e=\log(\hat p_1/\hat p_0)$, $z$ the two-sided normal critical value,
$K=2z^2+1$, $t$ the existing critical value (normal when degrees of freedom are
absent) and $m$ the score or caller margin, exponentiate the two limits

$$
e-s[t+\max(0,-aK)]-m,\qquad e+s[t+\max(0,aK)]+m.
$$

For a variance union the comparison uses the reported spread but the formula uses
the curve spread, retaining the entire base interval in the union. Final allowances
stay on the reported scale. The test inverts the nested intervals at the log null.
Reversing the arms negates $e$ and $a$ and exchanges the two sides. No variance
for shared followers enters this calculation.

Few rows of one arm without the outcome can skew the log risk ratio. At a fixed law
with positive variance and consistent absolute third moments, $a$ tends to zero.
The additional width is at most $|a|Ks$ on the log scale. This first-order argument
does not give equal tails or a second-order repair. The rule omits the log curvature
term $-z^2(s_1^2-s_0^2)/(2s)$, where the two variances are those of the relative
arm errors.

A single Bernoulli mean gives $6a/s=(1-2p)/(1-p)$ in population
moments, motivating the cutoff above .8. That interpretation is approximate for two arms.

In paired exploratory simulations with 8,000 rows, treatment probability .0125
and risks .95 versus .99, coverage over 3,000 attempts including losses rose from
.902 to .958. Shown log intervals were 16.7% longer on average. Across eight
ordinary designs the increase averaged .76%. These comparisons informed selection
of the rule.

In conditional binomial sums with 25 versus 475 observations and
risks .60 versus .99, the rule applied only .95% of the time and coverage stayed
at .9282. Sparse strata can still give unreliable inference.

The registered `static-arm-rr-interval` study fits four laws, 4,000 samples each, and
every check passes. A sample without an interval counts as a miss. The base interval is
read on the same fits.

| law | coverage | lower 99% limit | base interval | added log length | samples without an interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,000 rows, 1.25% treated, risks .95 and .99 | 96.4% | 95.5% | 91.5% | 16.6% | 32 |
| the same, three repeated splits | 96.0% | 95.1% | 90.3% | 16.7% | 28 |
| 4,000 rows, 50 of them treated, risks .936 and .99, 15 folds | 96.4% | 95.6% | 84.4% | 20.0% | 138 |
| 1,000 rows, 10% treated, risks .05 and .10 | 96.6% | 95.8% | 96.6% | 0 | 26 |

The rule applied to all but five intervals of the first three laws and to none of the fourth.
With 50 treated rows, 3,857 of the 3,862 intervals shown cover the ratio, and most misses
are samples without an interval. The misses of the first two laws stay uneven. The interval lies above the
ratio in 101 and 119 samples and below it in 13 and 14. A second set of 4,000 samples of
each law holds the controls. The learners contain the truth in every law, so the study
does not test the choice of learners. The
[committed results](https://github.com/esbraun/cleverly-tmle/tree/main/tests/canonical/static_arm_rr_interval)
hold every sample, and `tests/unit/test_static_arm_rr_interval_design.py` recomputes the
verdicts.

### The skew-widened t interval

An unclustered estimate of a continuous outcome (`outcome_family == "gaussian"`) takes the
skew-widened t, and so does every pair of a [smoothed dose-response curve](dose-response.md), whose
outcome can also be binary (`ParameterEstimate.skew_interval`). With $\nu$ the moment degrees of freedom of its influence curve (Fay and
Graubard's Appendix A, `small_sample_df`), $t = t_{1-\alpha/2,\,\max(\nu, 5)}$, $a$ the curve's
acceleration (DiCiccio and Efron's display 6.6, `curve_acceleration()`) and $K = 2z^2 + 1$,

$$
\left[\hat\psi - \widehat{se}\,\max(t,\ t - aK),\;\; \hat\psi + \widehat{se}\,\max(t,\ t + aK)\right].
$$

$\nu$ counts the rows that carry the curve, those above $10^{-12}$ of its largest absolute value. A curve that
is 0 by algebra on some rows holds rounding noise there, and counting that noise would let the order of the rows move
$\nu$ (`cleverly.inference.cluster.carrying_rows`).

It contains the t interval on every sample and widens only the side the curve's skewness points
to, by $|a| K\,\widehat{se}$; on a curve whose sample skewness is zero it is the t interval. On a
symmetric law the sample skewness is not zero, so the interval still widens a little (2.7% and
2.2% on law C3, below). `effective_df` reports
$\max(\nu, 5)$ (`to_frame()` and `to_dict()` carry it as `effective_df`), `interval_scale` is
`"skew_t"`, and `summary()` adds a df column when an estimate's df is below 250, printing `250+`
above that. A working-model coefficient, the working model's level means and an effect-curve row
of a continuous outcome take it too, from the curve of each.

**The allowance for regret.** An estimate that reads the
[value of the optimal rule](point-treatment-tmle.md#learned-rules) moves one end of its interval
out by an estimate of the regret of its fold rules, after the rules above and on the reported scale.
The end stays in the parameter's range. `ParameterEstimate.regret` holds the amounts, and
`interval_scale`, `std_error` and `effective_df` do not change. The p-value is the one without the
allowance at the value of $[h - \hat R_{\rm above},\ h + \hat R_{\rm below}]$ nearest
$\hat\psi$, with $h$ the null, so it is below $\alpha$ exactly when $h$ lies outside the interval,
wherever the interval without the allowance grows with its level. With an allowance above 0, a null
outside the parameter's range has p-value 0.
The statistic is the one at that value, and 0 when the range holds $\hat\psi$. `to_dict()` and
`to_frame()` add `regret_below`, `regret_above` and `unsettled_share`. The median over repeated
splits refuses such an estimate, because a learned-rule fit combines its splits by the mean.

What the evidence covers differs by target. The containment of the t interval holds for every one of them, on every sample. The tail
clause below was measured on stratified TMLE level means and stratum effects, with one
identity-MSM coefficient reported, and $K$ is the polynomial of a studentized mean; for a
Z-estimator coefficient and for a dose-response pair the standard-error term of the expansion
differs. IPTW, ATMLE, the
g-formula, structural nested mean model coefficients and effect-curve rows carry the containment
only.

On both asymmetric intervals the test inverts the interval. The p-value is the largest
$\alpha$ at which the null still lies inside the level-$(1 - \alpha)$ interval, found on a grid of
$\alpha$ and refined by bisection to $10^{-12}$, with a floor of $10^{-15}$; the statistic is
$\Phi^{-1}(1 - p/2)$ with the sign of $\hat\psi - h$. The floor caps the statistic at about 8.03:
an estimate hundreds of standard errors from the null reports 8.03, so read the p-value, not the
statistic, far from the null. Where the limits widen as $\alpha$ falls,
the p-value is at most $\alpha$ exactly when the null lies outside the level-$(1 - \alpha)$
interval. The skew-widened limits widen with confidence level. MOVER limits can turn,
even at low correlation with large logit standard errors. A p-value below $\alpha$
still puts the null outside. The small correlations measured in the asymmetric Wald
study do not describe policy pairs in general.

A sensitivity bound forms its limits about its own end point with its own standard error, under
the rule of the estimate it bounds. `cleverly.inference.interval_reference` reads that rule at a
given point, standard error, influence curve and level, and returns the two limits, their
half-widths and the reference (normal, or t with its degrees of freedom). At no
confounding, on one split, the omitted-variable limits at `level` $1-\alpha/2$ are the estimate's `ci`. The helper gives no limits for a withheld interval. A bound of
such an estimate keeps identity-scale plug-in limits as a diagnostic, which its accessors refuse.

The two bounds of an unclustered bounded mean read the logit scale at different points:

- **Marginal sensitivity bound.** Its end is itself a mean in $[0, 1]$, so its standard error shrinks
  near 0 and 1 as that of a mean does. The limit reads the logit scale at the end.
- **Omitted-variable bound.** Its end is $\hat\psi \pm \hat b$, the mean moved by a bias term
  $\hat b = S\hat\sigma\hat\nu$. The sampling error of that end does not shrink near 0 or 1, and the end can lie past them.
  So the logit scale is read at $\hat\psi$ alone, and the bias term moves on the log scale.

Let $z$ be the one-sided quantile of the estimate's reference. Move $\operatorname{logit}\hat\psi$ by $x$ and
$\log\hat b$ by $y$ standard errors, over the ellipse
$x^2 - 2\rho xy + y^2 \le z^2(1-\rho^2)$ with $|x| \le z$, where $\rho$ is the correlation of the two estimates:

$$
\rho = \pm\frac{\widehat{se}_{\rm end}^2 - \widehat{se}_\psi^2 - \widehat{se}_b^2}
              {2\, \widehat{se}_\psi\, \widehat{se}_b}.
$$

The half-width of the limit is the farthest that the end $\hat\psi \pm \hat b$ moves outward over the ellipse,
with two safeguards:

- **Offsets.** One part can move inward and offset the other. On a skewed scale the inward side can be the
  longer one, so an offset is at most the part's shorter side.
- **Floor.** The half-width is at least $d\,\widehat{se}_{\rm end}/\widehat{se}_\psi$, with $d$ the distance from
  $\hat\psi$ to its own limit on that side.

Where $z\, \widehat{se}_b / \hat b$ exceeds 1, the data hardly determine the bias term. There the exponential of
its log scale continues along its tangent, so an outlying $\widehat{se}_b$ cannot blow up the limit.

For a mean inside its range and an end whose variance does not vanish, both distances are
$z\, \widehat{se}_{\rm end}$ to first order. So the limit has the asymptotic coverage of the
[published one](validation-methods.md#standard-error-of-the-omitted-variable-bound). With no bias term
it is the estimate's own limit. On one split without a stopping rule, a higher level or a stronger
confounder always moves it outward. It moves without a jump as the end passes 0 or 1, and it can lie
outside $[0, 1]$, as the bound can.

The margin of a stopping rule is added to the half-width. [Repeated splits](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
combine each part by the median rule. Where the errors
imply a $\rho$ outside $[-1, 1]$, it is cut there. Where the two parts offset each other, the cut makes the limit longer
than the first-order one. Where the end's error exceeds the sum of the other two, the distance grows by that ratio.

Few outcomes make the limits less accurate. `tests/diagnostics/x326_moved_mean_limits` simulated the limits of
the two arm means of seven laws at seven strengths, with in-sample logistic models that hold the law.
Outcomes are counted as the rarer of the two values. Each coverage is the lowest over the strengths
and both ends, so the two columns can take theirs from different cells:

| $n$ | outcomes in this arm, on average | in the other arm | lowest coverage of a 95% limit | with the logit scale at the end |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 418 | 375 | 0.941 | 0.917 |
| 2,000 | 375 | 418 | 0.950 | 0.929 |
| 5,000 | 98 | 4 | 0.927 | 0.590 |
| 2,000 | 85 | 37 | 0.945 | 0.904 |
| 1,000 | 83 | 38 | 0.943 | 0.634 |
| 1,000 | 71 | 7 | 0.939 | 0.832 |
| 1,000 | 38 | 83 | 0.942 | 0.865 |
| 2,000 | 37 | 85 | 0.949 | 0.848 |
| 1,000 | 14 | 6 | 0.914 | 0.901 |
| 1,000 | 10 | 1 | 0.878 | 0.653 |
| 1,000 | 7 | 71 | 0.948 | 0.890 |
| 1,000 | 6 | 14 | 0.936 | 0.927 |
| 5,000 | 5 | 98 | 0.944 | 0.902 |
| 1,000 | 2 | 10 | 0.872 | 0.832 |

With 4 outcomes or more in each arm, a 95% limit covers at least 91%. Where one arm has about 1, the limits
of both means can cover near 87%, also in the arm with 10. An arm whose outcome is constant withholds its
interval, and the table leaves those draws out.

Other interval scales apply to a working-model coefficient of a binary outcome, a ratio
or a transformed contrast outside the shared-policy rule, an estimate whose outcome family is
not recorded, and every clustered estimate, whose reference is [Few clusters](#few-clusters). The
point-treatment TMLE family (`TMLE`, `DRTMLE`, `CTMLE` and the composite missing-data fit) and the
longitudinal estimators attach `bounds` to their means; `IPTW` and `ATMLE` attach none, so for a
binary outcome their intervals stay on the identity scale. `StructuralNestedMean` attaches none either.
On an independent binary outcome its estimates read a Student $t$ at $\max(\nu, 5)$ on the identity scale,
or at the degrees of freedom of [the rows that decide them](structural-dynamic-effects.md#deciding-rows-and-clusters)
when those are fewer.

Three cases report no interval, no p-value and no standard error
([Inference status](#inference-status)):

- `"constant_arm_cell_plugin"`: a treatment arm the estimate reads holds a single observed outcome
  value in its stratum, among rows of positive weight. The arm's term of the curve is then close
  to zero although the true outcome variance there can be positive, so the plug-in standard error
  leaves that arm's variance out. No interval built on that standard error, on any scale, can
  repair it. Apart from [a fully adjusted pair](#a-difference-with-a-constant-treatment-level),
  a difference or ratio takes the status, `rr`, `or` and `paf` included. The fit then builds
  no simultaneous band.
- `"separated_score_plugin"`: the estimate's own score column has no finite solution in the
  targeting step, although every arm the estimate reads has two outcome values or more. Some combination of arms, strata or design columns
  separates the outcomes, the fitted values of its rows run to an end of the range, and the
  plug-in standard error leaves their variance out. The solver tests whether a solution
  exists ([the outcome floor](point-treatment-tmle.md#the-outcome-floor)). The estimates whose own score
  column the separation leaves open take the status, with every contrast that reads one, and the
  fit builds no simultaneous band.
- `"out_of_range_plugin"`: the estimate lies on or outside its range in float arithmetic. There
  the logit of an unclustered mean is not defined, and the identity interval of a difference or of
  a clustered estimate would reach past the range. A contrast or ratio of such a mean takes the
  status too, and a constant arm cell takes precedence when both apply.

A constant cost gives the same problem as a treatment arm with no events. Values are equal
within numerical tolerance when their spread is at most $8\varepsilon M$, where $\varepsilon$
is machine precision and $M$ is the largest absolute outcome on the scored rows across all arms and strata.
The check uses the original units. Multiplying by 100 leaves the comparison unchanged, but
adding $10^{15}$ can make 0 and 1 count as equal. For a controlled direct effect only rows
at the fixed intermediate level count. A custom target without recorded reads counts every arm.

The check also applies to adaptive IPTW, mediation blocks, the trial rows of adaptive TMLE
and [score assessment](conditional-effects.md). The diagnostic for a withheld point estimate
uses the influence curve before arm leverage correction or replacement by a refit covariance.
An ordinary bootstrap can still use a refit's point estimate.

On a point-treatment TMLE-family fit the constant-cell check covers the arm means and, for a
discrete treatment, the means under a regime, a learned rule, an IPSI tilt, a policy or a
risk-ratio tilt. Such a mean reads every arm whose residual term it weights on a row of positive
weight: every arm its regime or tilt gives positive probability, or its policy ratio leaves
nonzero, on a row that received the arm. The natural course (a tilt by one factor, or a policy
that preserves every level at all positive-weight histories) reads no arm, because its curve is $Y - \hat\psi$ exactly, as for `ey_obs`.
Within an arm only the rows with nonzero density or ratio count for that code, and the
tolerance uses the largest absolute outcome over the rows it scores. Design refits
keep the whole-arm check. The full sample decides the additional level check.
Any positive weight counts: the share of the arm's residual variance a mean leaves out grows with
its weight on the arm, and no theory read gives a weight below which the plug-in interval keeps
its level. The [binary rule mean](#a-binary-rule-mean-with-a-constant-final-level) has a separate allowance for a loss confined to one level.

A working-model (`msm`) or projection (`cate_projection`) coefficient of a discrete treatment reads
every arm on the rows the estimate reads. When the model is saturated over its cells, one arm at one
modifier pattern each (a working model's design and weight at every arm, or a projection's basis),
with as many cells of positive weight as terms, the coefficients are the inverse of the cell design
times the cell means on the link scale. A coefficient then also reads each cell its row of that
inverse weights, so `msm[a:V]` with a binary `V` reads the treated cell at `V = 1`, as `ate[V=1]`
does. A model with more cells than terms pools them, as a continuous modifier does, and its
coefficients take the check on the whole rows alone; F41 records that limit. Policies of a
continuous treatment have no arm cells, and a longitudinal fit outside the reach of the
node-variance supplement has its own constant-outcome status, `"constant_node_plugin"`.

Under either status `plugin_std_error` still returns the plug-in number, while `plugin_interval`
is `(nan, nan)` and the plug-in p-value is `nan`: a constant cell's plug-in standard error is near
zero, so its interval would read as a near-certain statement. The check runs on the rows the
estimate reads, the stratum's rows for a stratum estimate and every row otherwise; a
fold-evaluated estimate takes the status of the estimate built on those rows.

**What is claimed.** Asymptotic validity is unchanged. The registered study
[small-sample-wald](method-evidence/small-sample-wald-intervals.md) measures finite-sample
coverage of the logit interval, conditional on an interval being shown: 0.951 for the treated mean
of the sparse stratum of `canonical-stratified-tmle` at n = 2,000, where the identity interval
covered 0.917 on the same law, 0.952 at n = 8,000, and 0.9595 on held-out law H1. On that law at
n of 500 and 1,000 an interval is withheld in 191 and 17 of 2,000 samples (about 10% and 1%),
when the stratum's treated rows hold no non-event, and no sample is withheld for the range alone.
The plug-in interval covered the truth in none of those 191 samples. The withholding reads the
data, so it is itself random; the coverage claim is conditional on an interval being shown.
F41 in the [roadmap](../roadmap.md#f41-intervals-for-a-constant-arm-cell-or-an-estimate-on-its-bound)
holds the route to an interval in both withheld cases.

The registered study [asymmetric-wald](method-evidence/asymmetric-wald-intervals.md) measures the
two asymmetric intervals on held-out laws declared before any fit on them (D1 and D2, sparse arms
near a bound; C1 to C3, skewed and symmetric continuous errors) and on the cells that refuted
the earlier rule. Each gated cell passes a coverage clause and a tail clause: no one-sided miss
rate shown above 0.040, by its 99% lower bound, on 4,000 fits. That is what the study tests; no
per-tail rate is claimed, because the skew-widened t removes the skewness term of the
studentized statistic's expansion and leaves its median-bias term. The lognormal law of
skewness 2.3 keeps a heavy-side residue of 175 misses in 4,000 against a nominal 100.

MOVER over-corrects: on D1 it misses 50 times below and 135 above, where the identity interval
missed 258 times below and 56 above. The side the identity interval missed on becomes the
conservative one, and the other side carries more than its nominal 100 misses, inside the tail
clause. The lognormal law of skewness 11.2 covers 0.922, a stated limit of the measured range: a
very heavy right tail makes the curve's sample skewness noisy at this stratum size.

D1 and D2 are new laws in mechanism classes already known to the study, a sparse arm near a bound,
not new mechanisms. On the symmetric law C3 the skew-widened interval is 2.7% and 2.2% wider than
the t interval, the price of the widening where no skew is present.

## Arm leverage correction

`TMLE.retarget` corrects the interval and checks for sparse arms on the split you supply.
It counts rows at the bounds used for that call, including any replacement probabilities
of observing the outcome. Use `g_bounds_conditional` for ATT and ATC and `g_bounds` for
population means. A sweep such as `truncation_curve()` applies the correction once,
after combining the splits.

For replicate weights, the call uses the linearized variance even if the original fit
refitted each replicate. The correction can cap the degrees of freedom but leaves that
variance unchanged. Retargeting does not repeat a bootstrap.

A point-treatment `TMLE` estimate that divides by a propensity, an arm mean $E[Y(a)]$, a
difference, risk ratio or odds ratio of two arms, an ATT or an ATC, corrects its influence-curve
variance for the leverage of the rows that carry the arm. For an arm mean with weights $w_i$ and
bounded propensity $\hat g_a$, the arm's weight is $h_i = w_i/\hat g_a(W_i)$ on the rows with
$A_i = a$. The ATT of $a$ against $r$ reads $h_i = w_i\,\hat g_a(W_i)/\hat g_r(W_i)$ on the rows
with $A_i = r$, and the ATC the mirror. The arm-variance count is

$$
c = \frac{\left(\sum_i h_i^2\right)^2}{\sum_i h_i^4},
$$

the reciprocal of the summed squared leverage of the fluctuation, whose targeted residual is
shrunk by that leverage. The plug-in variance is therefore biased low by about $1/c$. An estimate
that reads two arms takes the smaller count.

The ATT and the ATC fit one fluctuation on one
contrast column, which carries the flat weight $w_i$ on the arm they do not reweight, so their
label and degrees of freedom read the count of $h$ pooled over both arms. Unweighted, with
$S = \sum h_i^2$ and $Q = \sum h_i^4$ over the reweighted arm and $n$ rows on the other, that count
is $(n + S)^2/(n + Q)$.

Before release 0.2.12 the variance factor was the first-order $m = 1 + (2 + b)/c$ at the smaller
count over the estimate's arms, with no further degrees-of-freedom cap. Release 0.2.12 ships a
factor derived from the fluctuation itself, under the switch `ARM_LEVERAGE_EXACT`, which is on.
With it off the first-order factor returns. The derived factor, the count floor, the residual
shares and the cap below are what the switch turns on.

The 0.2.12 selection (X151-F5) chose its constants under a rule corrected after the draws were
read, with six post-hoc departures. The registered rule's own fallback picked the same constants.
[F44](../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor) says where the
departures are listed.

For an arm with clever covariate $h_i$ (such as $1/\hat g_a(W_i)$) and observation weights $w_i$,
write
$S = \sum w_i h_i^2$, $T = \sum w_i^2 h_i^2$, the leverage mass $\ell_i = w_i h_i^2/S$ and the
variance share $q_i = w_i^2 h_i^2/T$, and set $A = \sum \ell_i q_i$, $B = \sum \ell_i^2$ and
$c_S = 1/\sum q_i^2$. Under homoskedastic residuals the plug-in variance has expectation
$(1 - 2A + B)$ times the variance of the fluctuation, exactly, so the factor is

$$
m = \frac{1 + (1 + b)\,B}{1 - 2A + B}.
$$

At $b = -1$ it is the unbiased level; at $b = 0$, the shipped allowance
(`ARM_LEVERAGE_ALLOWANCE`), it is the delete-one jackknife (HC3) to first order and covers the
negative correlation of the variance estimate with the error. At unit weights $A = B = 1/c$, the
count $c$ above, and $m = (c + 1 + b)/(c - 1)$. `tests/unit/test_arm_leverage_derived.py` checks
the factor against exact trace expectations of HC3, the refit jackknife and the unbiased level.
A clustered fit reads its own rule, [Clustered arm estimates](#clustered-arm-estimates).

A contrast combines its arms by their residual shares: $m = 1 + \sum_a s_a (m_a - 1)$ with
$s_a = \gamma_a^2 R_a/\sum_{a'} \gamma_{a'}^2 R_{a'}$, where $R_a = \sum w_i^2 h_i^2 \hat e_i^2$
over the arm's rows is the arm's leverage-shrunk part of the
variance and $\gamma_a$ the gradient on the interval scale: $\pm 1$ for a difference,
$\pm 1/\mu_a$ for a log risk ratio, $\pm 1/(\mu_a(1 - \mu_a))$ for a log odds ratio. The ATT and
the ATC are contrasts of the flat arm and the reweighted one. The plug-in outcome term and the
ATT's share term are not leverage-shrunk and stay out of $R_a$; the factor still applies to the
whole variance, a conservative bound by that term's share.

Where $1 - 2A + B < 1/2$ ($c < 2$ at unit weights) one row or cluster holds more than half an
arm's variance share: as $1 - 2A + B = 1 - 1/c_S + \sum (\ell_i - q_i)^2$, $c_S$ is below 2 at any
weights. The estimate then takes the `sparse_arm_plugin` label. On independent rows its factor is
held at $3 + b$ and its degrees of freedom at the floor of 5. On a clustered fit $A$ and $B$ sum the
clusters' totals of $\ell$ and $q$, and only the label reads them.

The interval and the test read a Student $t$ with $\max(c - 1, 1)$ degrees of freedom,
or with the smaller of that and the estimate's own small-sample degrees of freedom, floored at 5
on a fit without `id=`. Under the derived factor, on an unclustered fit with observation weights that are
not all equal the degrees of freedom are also capped at $c_S - 1$, the Satterthwaite count of the weighted plug-in
variance (the smallest over a contrast's arms); weights that are all equal read as unweighted. The interval keeps its scale: the range-logit interval, MOVER and the
skew-widened interval read the $t$ on the scale they already use, and the components of a MOVER
difference take the difference's factor, unless a component already carries its own correction,
as the corrected means of a user contrast do. As $c$ grows, $m$ tends to 1 and the $t$ to the normal,
so the plain influence-curve interval is the limit.

The factor assumes one fluctuation over all rows of the arm. Under `targeting_scheme="fold"` each
validation fold fits its own, and with few rows of an arm in a fold the corrected interval is
[still too narrow](cv-tmle.md#fold-targeting-with-few-rows-in-a-fold).

For a symmetric 95% interval at unit weights with the same count $c$ for variance and
reference on independent rows, no other degrees-of-freedom constraint and $b=0$, the half-width
relative to the uncorrected normal interval is $\sqrt{(c + 1)/(c - 1)}\,t_{c-1,0.975}/z_{0.975}$ for $c\ge 6$.
`to_frame()` carries `leverage_multiplier`,
`leverage_df` and `arm_count`, and the point estimate does not change.

A cluster jackknife or a replicate refit already reads the leverage, so it takes the
degrees-of-freedom cap and not the factor. On an arm mean or contrast a linearized replicate variance takes the cap and not
the factor either. It reads a Student $t$ at the design's degrees of freedom, and in the
replicate-weight study it was calibrated without the factor, which widened its intervals by 12% to
29%.

An estimate whose row count is below `ARM_SUPPORT_FLOOR` (20) takes the `sparse_arm_plugin`
status: its corrected interval is shown, labelled experimental. A fit without cross-fitting
(`cross_fit=False`) reads `ARM_SUPPORT_FLOOR_IN_SAMPLE` (160) instead, because its nuisance fits
read the rows they divide by and overfit a sparse arm, which the leverage does not capture. A
cross-fitted ATT or ATC reads `ATT_ARM_FLOOR` (24) on its pooled count: on simulated laws, ATT
fits with a count just above 20 covered under the per-cell bar, and a development selection
chose 24, the smallest of 20, 24, 28, 32 and 40 at which it and every larger candidate met the
per-cell bar and a pooled bar of 0.945. The ATC is the ATT
with the arms swapped: under symmetric propensity bounds, its counts and label on a fit equal the
ATT's on the arm-flipped fit (`tests/unit/test_arm_leverage.py`),
and the selection, which reads ATT laws, sets one floor for both. A clustered ATT or ATC
inherits the same floor; no selection measured it there.

For release 0.2.11, development selections on simulated laws with declared learners chose the
smallest allowance and cross-fitted floor whose corrected intervals met the per-cell and pooled
coverage bars, the smallest in-sample rung of $20 \times 2^k$ that met them in sample, and the ATT
and ATC floor. The 0.2.12 selection kept all four on the derived factor and the calibrated
propensity. Its rule returned 40 in sample and 20 for the ATT, and the higher values stay as
declared calls. In the measured laws a parsimonious, correctly
specified propensity learner, or an unpenalized one, restored coverage on its own; that is a hint,
not a guarantee for another law.

The registered `sparse-arm-support` study measures the interval as it ships, and its tests hold
the recorded constants to the library's. Its revision X313 has 215,600 replicates over 51 cells. The
[clustered rule](#clustered-arm-estimates) changed 11 cells and the propensity that `DRTMLE` reads
changed one, so those 12 ran again on fresh seeds. The other 39 hold no clusters. Their replicates
come from revision F18, and 798 of them refitted at the commit of the new run agree in every
stored field that the study reads.

- **Gated:** calibration and coverage on supported fits, pooled coverage in the bands just above
  each floor and on the clustered stratum, the ATT pooled and per cell on eight ATT laws, the share
  of fits without a label on two equal-size cluster designs with the treatment assigned by row, and,
  with the treatment assigned by cluster, the label fit by fit, its share and the interval on both
  sides of a count of 2. The gated cells include cross-fitted
  and in-sample fits, a law with 120 sparse covariate strata at n = 8,000 (unclustered, clustered,
  with an outcome model that omits the strata, and with 30 noise covariates in the propensity), and
  a 60-stratum law at n = 4,000.
- **Reported, not gated:** the default learner library, the in-sample n = 8,000 cell, n = 32,000,
  `DRTMLE` on the 120-stratum law ([reading](#why-dr-tmle-does-not-calibrate)), and the ATT with
  three arms.
- **Mutation controls:** each counted control must fire, among them the interval
  with neither the factor nor the calibration, the interval at the fitted propensity, an identity
  calibration, the label without its count rule, and the clustered interval without its factor and
  degrees of freedom.

**Revision F18 failed, and this revision changed two of its rules.** F18 read the label against the
row count alone and found 488 mismatches, all from the second label rule. This revision states both
rules. F18 also asked that at least 99% of the fits carry no label, on an average that included the law
with the treatment assigned by cluster. Read on both label rules, the ATE and the ATT missed that bar
(98.3% and 96.5%), and by the same average they still miss it here (98.3% and 96.6%).

The bar now
covers only the two laws with the treatment assigned by row. On the law assigned by cluster the label
is right about each fit that takes it, because one cluster does hold more than half of an arm's
variance share. There the study gates the label itself, its share and the interval instead.

Under the revised rules every gate passes and every counted control fires. The label equals its two rules, a count below the
floor or $1 - 2A + B < 1/2$, on all 792,400 readings. On the clustered cells it also equals the label
recomputed from the fitted propensity by a separate function.

**Treatment assigned by cluster.** On the law with 100 clusters of 20 rows, a few fits have
$1 - 2A + B < 1/2$ at a count above the floor, so only the second rule labels them. One cluster then
holds more than half of an arm's variance share, which alone does not suffice. The width, the
uncorrected coverage and the shipped coverage are of those fits:

| estimand | labelled share | fits labelled by the second rule alone | width over uncorrected, median | uncorrected coverage | shipped coverage | coverage of fits without a label |
| --- | --- | --- | --- | --- | --- | --- |
| ATE | 3.1% | 369 | 1.74 | 0.889 | 0.992 | 0.956 |
| treated mean | 1.5% | 181 | 3.15 | 0.906 | 1.000 | 0.955 |
| control mean | 1.7% | 200 | 3.30 | 0.845 | 1.000 | 0.957 |
| ATT | 5.8% | 691 | 2.20 | 0.883 | 0.990 | 0.957 |

The uncorrected interval runs short on these fits: pooled over the two arm means it covers 0.874
(99% interval 0.824 to 0.914). The shipped one covers more than 95%. It is wide because one to four degrees of freedom are left.

The width does not jump at the count of 2. On the
treated mean, the 19 fits with a count from 2.0 to 2.1 have a median of 2.2 degrees of freedom and
2.67 times the uncorrected width, and the 29 fits with a count from 1.9 to 2.0 have 2.2 and 2.69.
The earlier rule held such a fit at one degree of freedom, at 7 to 11 times the uncorrected width.
The hold stays on independent rows, where [F45](../roadmap.md#f45-a-softer-hold-at-the-arm-count-floor)
is the follow-up.

On the gated calibration cells, supported intervals cover 0.945 to 0.971, with an SE ratio of 0.983
to 1.079. On the 120-stratum law they cover 0.950 to 0.971, with an SE ratio of 1.004 to 1.055. The
reported three-arm ATT contrasts cover 0.948 to 0.953, with an SE ratio of 0.992 to 0.995.

The record is `tests/canonical/sparse_arm_support/`. Its `provenance.json` names the run of each cell.

The study leaves these limits, which the declaration states before the run:

- **The ATT with three arms.** On 3,000 development draws the contrast of one arm against the
  control read an SE ratio of 0.976 with coverage 0.944, and an earlier block of 600 read 0.971.
  Read a three-arm ATT interval as about 2% to 3% short in its standard error.
- **In-sample fits.** The floor stays at 160. A floor of 40 passed one development block and failed
  the held-out one, where three-arm in-sample means read an SE ratio of 0.874. No fit of the
  in-sample n = 8,000 cell reaches 160 in development, so those fits are labelled.
- **Few clusters.** Every clustered law here has 100 clusters or more.
  [Clustered arm estimates](#clustered-arm-estimates) names the study with fewer.
- **Outcome-adaptive per-arm C-TMLE.** The rerun of the parametric pair on the U-shaped mechanism
  clears the ATE, whose SE ratio falls from 1.068 to 1.043. The arm-0 mean is over-wide at 1.071,
  because the factor is held at 3 on its labelled fits. `X313-held-factor` keeps that cell in the
  [red-cell ledger](method-evidence/red-cells.md).
- **Width on well-supported fits.** The calibration adds about 2 percent to the standard errors of
  the ordinary multi-arm study at n = 1,500, and about 1 percent to the two unbalanced ATC bounds of
  the omitted-variable bound study at n = 1,000. The two bounds pass at n = 4,000.
  These six rows, three design-I case-control cells and three augmented case-cohort cells
  stay red as an [accepted limit](method-evidence/red-cells.md) of the calibrated variance
  (X315). Their observed coverage ranged from 0.957 to 0.973.
- **The factor alone.** With the calibration in place, removing only the leverage factor is
  no longer expected to fail a coverage gate, so the study reports that reading and gates on none. The factor's own evidence is exact: the trace expectations in
  `tests/unit/test_arm_leverage_derived.py`.

The record that revision F18 replaces ran the release 0.2.11 interval. In it, fits just above a
floor covered under the bar in some law families: the ATT (and so the ATC) in the steep-tail and
mixture families (X151-F15, X151-F16), and the ATE and treated mean on the steepest tails, at 0.906
to 0.915 (X151-F16). The cells at the floor itself are reported only (X151-F17).

At n = 8,000 on the 120-stratum law, supported ATE and treated-mean intervals of that release, with
counts well above 20, covered 0.913 to 0.919, with an SE ratio near 0.87 (X151-F18). The shortfall
comes from the propensity fit where a small, fixed number of treated rows (about 36 here) sits in a
large low-propensity region. A penalized propensity model (here scikit-learn's default L2 penalty)
overstates the propensity there, and out-of-fold noise in the fitted propensity can add to the
shortfall. An influence-curve variance at the fitted propensity inherits both errors.

With the true propensity, the same fits covered 0.940 to 0.948. The count behind the support label
was computed from the same fitted propensity and could not detect this.
[Calibrated variance propensity](#calibrated-variance-propensity) is the remedy that `TMLE` applies
by default. A method or estimand that section lists as reading the fitted mechanism
can still give a short interval when few treated rows inform a large low-propensity region.

The clustered ATT stays experimental on every estimand, and the correction does not change that
label. [`clustered-arm-reference`](method-evidence/clustered-arm-reference.md) measures it with the
treatment assigned by cluster and by row, and finds two gaps
([F44](../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor), part (d)).

The registered studies regenerated for release 0.2.11 measured the first-order correction as
conservative in two places. At few clusters the cluster count's factor widened a variance that the
centring had already leveraged, so a clustered arm interval was too wide: its standard error exceeded the spread of the estimates by a factor of about 1.3 at 8
clusters and 1.09 at 30, and coverage read 0.96 to 0.98. A few unclustered cells read the same kind
of excess, an SE ratio up to 1.2 on the case-control design and in the learner-assessment study.

Release 0.2.12 replaced the two conservative bounds with the derived factor, its residual
shares and the weighted count, and removed the clustered term. The reruns ran at commit `4940e26b`,
before the version number changed from 0.2.11. In them fewer cells are red, and the
learner-assessment study passes. The exact leverage factor of independent rows, read on clusters,
still made a few-cluster interval wider than it needs to be. The rule of
[Clustered arm estimates](#clustered-arm-estimates) replaced it for clustered fits.

The [rerun ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
identifies which studies still report earlier runs.

In the 0.2.12 [case-control rerun at 2,000 cases](method-evidence/case-control-known-prevalence.md),
all four matched calibration cells passed. In design I the untreated mean at one and three
controls per case and the risk ratio at one failed the upper SE-ratio check
(an accepted limit under X315). The [500-case record](method-evidence/case-control-known-prevalence-small.md)
passed all 12 primary checks and had no calibration cells.

The correction runs where `TMLE` assembles a point-treatment report, so `DRTMLE`, `CTMLE`,
`AdaptiveIPTW` and `RieszTMLE`, which report through it, take it too, and so do stratified,
weighted and two-phase fits, whose weights enter $h$. A missing-outcome fit divides $h$ by the
bounded observation probability on the observed rows. A fit of repeated fold draws reads the
smallest count over its draws, so the label reads every draw. The factor, and the hold of a
concentrated arm, read the draw with the largest factor. The other estimates of a report follow from the corrected ones:

- A post-fit contrast or ratio combines the input arms by residual shares at its gradient,
  with the smallest label count and applicable cap. A common transform slope cancels from
  the shares. With both arms available, `ey1 - ey0` takes the fitted ATE's variance factor.
  The component intervals can still differ because the post-fit means already carry their
  own corrections. The [label of the contrast](#transformed-parameters) requires separate
  evidence. A first-order record instead gives the first-order factor at the smallest count.
- On a clustered fit a post-fit contrast takes the clustered rule over its inputs' arms, each at
  its own centring.
- After repeated splits a post-fit contrast is built in every draw at that draw's records. The
  median takes the largest multiplier and the smallest degrees of freedom, as a fitted estimate
  does.
- For a single draw with curve-based covariance, let $V$ be the covariance of the input
  curves before leverage correction, including the sample size divisor in the
  [covariance rule](#covariance-rules). For corrections that scale variance, let $m_i$
  be the marginal variance factors. Use $m_i=1$ for an uncorrected input.
  Let $h_i$ be the variance added for hidden outcomes, zero where none applies.
  Then `result.covariance()` reports $C_{ij}=V_{ij}\sqrt{m_i m_j}+\mathbf{1}_{i=j}h_i$.
  Subtract $h_i$ from each diagonal before undoing the leverage scaling. A smooth
  contrast has variance $m\,\gamma^\top V\gamma+h$ with its own factor $m$ and
  addition $h$. Differentiate the contrast on its inference scale with respect to each
  input on the scale of its stored curve to obtain $\gamma$.
  Read a fitted difference's own standard error. A custom `result.contrast()` checks
  for hidden outcomes only where supported, for example when subtracting two eligible
  arm means. A difference of derived estimates gets no such check.
- The [cluster jackknife](#cluster-jackknife) and [refitted replicate weights](#replicate-weights)
  use the covariance of the refits projected through the estimates' gradients. A leverage
  record with `scales_variance=False` leaves that covariance unchanged.
- A simultaneous band standardizes each curve by its uncorrected standard error, so its critical
  value is the uncorrected fit's, and each half-width takes the factor once. A band over repeated
  fold draws reads each draw's curves the same way.
- A truncation sweep, and the risk-ratio sweep derived from it, applies the correction at the
  counts of each bound it reads, so the sweep at the fit's own bound reproduces the estimate.
- The marginal sensitivity bounds and the targeted missingness tilt take the bounded
  estimate's factor and its capped degrees of freedom at the fit's counts. The tilt also reads
  the fit's [calibrated variance propensity](#calibrated-variance-propensity), so at $\gamma = 0$
  it reproduces the reported interval. The tilt moves the response probabilities those counts
  read, and the counts are not recomputed off zero. The marginal bounds at $\Gamma = 1$ give the
  interval of the AIPW estimate, which reads the fitted propensity.
- The omitted-variable bounds read the uncorrected standard error and the reported estimate's
  interval rule, the Student $t$ at its capped degrees of freedom.
- The summary prints a capped degrees of freedom to one decimal.

A `TMLE` method without an arm propensity, such as a Riesz representer, takes the
`sparse_arm_plugin` label with the reason that the fit has no count to compare with the floor,
and keeps its variance. A deterministic regime's clever covariate is an arm indicator over a
propensity, so a regime mean takes the correction on the rows that follow the regime, and a
contrast of regimes that no row follows both of takes the contrast factor. A contrast of regimes
that share rows has no derived cross-term. The correction is not derived either for a learned rule,
a stochastic regime or policy, an incremental effect, a working model, an effect modifier, a missing
treatment or an intermediate level. Those estimates keep their variance and take the
`sparse_arm_plugin` label, with that reason, where their row count is under the fit's floor:
`ARM_SUPPORT_FLOOR` when it is cross-fitted and `ARM_SUPPORT_FLOOR_IN_SAMPLE` when it is not. The
counts of a stratum's estimate, and the correction of a regime mean in it, read the rows of that
stratum only.

What the row count reads depends on the estimate:

| estimate | count |
| --- | --- |
| the value of a learned rule, of the optimal rule, or of a known deterministic rule beside them, beside a stochastic regime or at an intermediate level, on a cross-fitted fit | all rows that follow the rule, in whichever arm, as one weight. On a fold-evaluated report the weight also divides by the weight mass of the row's fold, and stratum, as the estimate does. With clusters, the count is over clusters |
| the same values on an in-sample fit | the smaller of the arms' counts, among the rows that follow some rule of the fit |
| a contrast of a learned rule | the smaller of the arms' counts, among the rows that follow some rule of the fit |
| a contrast of two known rules that share rows, with no other composition | the smaller of the two rules' counts, each over all its followers |
| every other composition | the smallest count among the arms the clever covariate divides by |

The value of a rule $d$ has one clever covariate, $1\{A = d(W)\}\,w/g$, so a rule that sends few rows
to one arm does not by that rest on few rows. Refitting such rules as known ones on fresh samples
($n = 2000$, 1 to 20 followers in one arm at a level of an intermediate, 896 fits) gave coverage
0.959 ([S5 of the limit
study](method-evidence/learned-rule-ovb-limits.md#draws-whose-rule-sends-few-rows-to-one-arm)). The in-sample count stays by arm because that floor guards against nuisances that overfit a
sparse arm, which a count of weights does not see.

A learned rule that gives nearly every row the same treatment raises another concern. In S5 the
samples that learned such a rule tended to overstate its value, although the standard error was not
short in the simulations. On a cross-fitted fit the value of such a rule keeps its label and carries
a condition, which `summary()` prints: the warning `one_sided_rule` when at most 5% of the rows, by
weight, get another treatment than the most common one in at least one sample split, and the note
`one_treatment_rule` when none does. The bounds and the robustness value of omitted confounding read
that estimate, so they repeat it (`SensitivityBounds.rule_conditions`). The rule's contrasts and
in-sample fits carry no condition. The linked section gives the measured coverage.

The count reads the weights and not the residuals. When the outcome varies far more in the arm that
few followers take, the variance can rest on those followers while the count stays large. The count
of a known regime has the same limit. The counts of arm means, contrasts and fits
of known regimes alone read the observation weights, without the fold masses.

`LTMLE`, SDR and longitudinal `IPSI` fits are
labelled the same way where the rows that follow a treatment history through every time,
weighted by $w/\prod g$ and, for `IPSI`, by the incremental shift (the regimen's effective sample
size), are under the floor; the correction is not derived for a sequential recursion.

`ContinuousLongitudinalTMLE` is exempt: its clever covariate weights each unit at each grid time
by $1/\max(\prod \pi \cdot S_c(u-), \delta)$, which moves with the censoring survival inside a
node, so no single count of a regime's rows is defined. Its support rule already reads
`experimental` where a regime has fewer followers at risk at the last target time than the
registered study saw. A continuous treatment has no arm and no row count, so a
density-ratio estimand is outside the correction's scope and is neither corrected nor labelled.

A custom registered target, the repeated fold draws one by one and the cross-validated
targeting detail are unchanged. An estimate whose status withholds its interval, such as a
`CTMLE` fit that selects its mechanism or an `AdaptiveIPTW` fit on an estimated mechanism, has no
interval to correct and keeps that status. `AdaptiveTMLE` is outside the correction: its
estimates are already experimental under `working_model_projection`, and its working-model
projection is not the per-arm fluctuation the factor is derived for. Under `sparse_arm_plugin` on
one arm, `result.inference_status` keeps the fit's status, as for any parameter status.

### Clustered arm estimates

A clustered variance is a sum of squares of one term per cluster, and the leverage that shrinks an
arm's part of it is the clusters' leverage. The mass-share centring of
[Unequal cluster sizes](#unequal-cluster-sizes) already lengthens each term. The correction reads
what that centring leaves short, arm by arm.

Write the vector of the $J$ variance terms as

$$
Z = \sum_a \gamma_a H T_a + H P,\qquad V_0 = \lVert Z\rVert^2/n^2 ,
$$

where $T_a$ holds arm $a$'s residual totals by cluster, on the scale of the curve, $P$ the cluster
totals of the rest of the curve, and $H$ the centring and leveraging of the table above. For a
fold-evaluated estimate $H$ centres inside each fold. With
independent rows of equal residual variance, the totals $T_a$ of a fluctuation have covariance
proportional to

$$
C_a = \operatorname{diag}(q) - q\ell^\top - \ell q^\top + \Big(\sum_g q_g\Big)\,\ell\ell^\top ,
$$

with $\ell$ and $q$ the clusters' totals of the shares above. On a fold-evaluated estimate $C_a$ is
multiplied on both sides by the diagonal matrix of the clusters' fold weights, $1/V$ over the share
of the mass that the arm's residual part divides by in the cluster's fold. The attributable
fraction $1-\mu_0/E[Y]$ averages the folds' own fractions, so its slope $-1/E_v[Y]$ differs by fold. The
weight of fold $v$ then carries that slope over the mean of the slopes, in the totals, in $C_a$
and in the plug-in part.

The arm's level is
$E_a = \operatorname{tr}(H C_a H^\top)$: the expectation of its part of the variance over the
truth. Its factor is $m_a = \min(\max(1/E_a, 1), 2)$, which never narrows an interval. The
corrected variance is

$$
V = \min\Big(V_0 + \sum_a (m_a - 1)\,\gamma_a^2\lVert H T_a\rVert^2/n^2,\;
\max_a m_a\, V_0\Big).
$$

The factor therefore reaches an arm's own part and not the plug-in part. The bound matters for a
contrast whose inputs share rows, such as an ATT minus an ATE: their arm parts nearly cancel in
$V_0$ and not in the added term.

The interval reads a Student $t$ at the smallest of four counts, held at 1 or more:

- the cluster reference of the estimate ([Few clusters](#few-clusters)) and $c - 1$ on the rows;
- $d_1$, the Bell-McCaffrey (Satterthwaite) degrees of freedom of $V$ under the covariance above. The
  plug-in part takes a covariance proportional to the clusters' squared mass shares, at the size read off the fit;
- $d_2$, the degrees of freedom of the clusters that decide the estimate. It reads the share of the
  estimate's variance that each cluster holds, so it falls where a few clusters hold an arm even
  when $V$ itself is a sum over many.

At equal clusters with every cluster in the arm, $d_1$ is $K - 1$. A fitted estimate and the same
contrast built from its arm means take the same $d_1$ and $d_2$. A cluster jackknife and a replicate
variance take these degrees of freedom at $m_a = 1$ and keep their variance. After repeated splits
the estimate takes the largest multiplier and the smallest degrees of freedom over the draws, once,
on the median, and the label of any draw. `tests/unit/test_cluster_form.py` and `tests/unit/test_clustered_leverage.py` check
the rule against a dense calculation for each estimand, with weights, strata and fold evaluation.

[`clustered-arm-reference`](method-evidence/clustered-arm-reference.md) measures the rule on eight laws
where few clusters hold an arm. The root-mean-square SE ratio is 0.974 to 1.032 on every law. The rule
of 0.2.12 reads 1.118 to 1.227 on the same fits of its three laws with the treatment assigned by
cluster.

Limits of the rule:

- The working covariance is of independent rows. Under strong within-cluster correlation and
  unequal sizes the variance can still be short. The degrees of freedom widen the interval and do
  not repair its standard error.
- Where one cluster holds nearly all of an ATT's reference arm (a cluster count under about 1.3),
  that cluster's own residual total is close to 0 by construction. No factor recovers it, and the
  interval can be short: it covers 0.911 in the study at 24 clusters and 0.924 at 80 unequal ones.
  The estimate is experimental there, with a reason that says one row or cluster holds most of the arm.
- Where the treatment is assigned by cluster, an ATT at a cluster count of 3 or more covers 0.929 and
  0.935 on two of the study's laws, while its average over all counts is close to 0.95. A clustered ATT
  is experimental at every count. At counts of 8 or more the arm means cover 0.936 to 0.940 on those
  laws, 0.5 to 0.9 points less than under the rule of 0.2.12, and no label warns of it.
- At few clusters the interval is a little short. The ATE intervals of the floor studies cover 0.927 to
  0.956 of all draws from each family's floor to 10 clusters, and the arm means 0.915 to 0.954 from
  theirs up. At 11 to 20 clusters some fits still cover 0.93 to 0.94. The bound the studies declare is
  0.90.
- $d_1$ matches the moments of the form before the bound $\max_a m_a V_0$ applies, and it reads the
  arms as independent. Two arms of a contrast that share rows, such as an ATT and an ATE, are not.
- The covariance $C_a$ is exact for a linear fluctuation of independent rows at one residual variance.
  A logistic fluctuation has leverage weights with $Q(1-Q)$, and a curve can read a calibrated
  propensity that the fluctuation did not use. For both it is an approximation.
- One row in each cluster is not the unclustered rule. The base variance is the same up to
  rounding, but the factor of independent rows carries the allowance $1 + b$ for the variance
  estimate's correlation with the error, which the clustered rule leaves to the degrees of freedom.

The rule replaced a factor $(c + 1)/(c - 1)$ on the whole variance, at the cluster count, with one
degree of freedom below a count of 2. That form priced the shortfall again after the centring had
repaired most of it. The studies whose verdicts that form decided ran again under the new rule. The
[ledger of moved results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
lists the studies that the rule only moves.

## Leverage of a projection coefficient

A coefficient of a projection or a working model rests on the rows where its feature varies. The
fluctuation and the projection each solve one score equation for every term, so both pull their
fit toward those rows and shrink their residuals. With few such rows the plug-in variance is too
small, and a normal reference is too narrow. The rule below corrects the influence curve and
reads the interval on the units that decide the estimate. A unit is a row, or a cluster on a fit
with `id=`.

| fit | what is corrected |
| --- | --- |
| a conditional contrast's projection and `effect_modification=`, on the difference or the log-ratio scale | the outcome residual and the projection residual |
| `TMLE(msm=)` over arms | the same two |
| `TMLE(msm=)` over a continuous dose | the projection residual. Its curve reads the initial residual, which no fluctuation shrinks |
| `LTMLE(msm=)` with iterated means | the residual of each node, and the projection residual |
| `LTMLE(msm=)` on the hazard | the residual of the whole walk over nodes and causes, and the projection residuals of every cause together |
| `SDR(msm=)` and `IPSI(msm=)` | the projection residual. Nothing is fluctuated |
| `BlipProjection` | the residual of each later node, and the projection residual |
| the calibration coefficients of a [score assessment](conditional-effects.md) | the outcome residual and the projection residual |

Point estimates do not change. The rule depends on how the fit computes its variance:

| variance | the curve | the units that decide an estimate |
| --- | --- | --- |
| the influence-curve variance, on rows or clusters | corrected as below | the count $K$ below |
| linearized replicate weights | [corrected for the replicate design](#leverage-of-a-projection-coefficient) | the degrees of freedom of that design's variance of the estimate |
| `replicate_variance="refit"` | not corrected, because the refits already read the leverage | the same as for linearized replicate weights |
| `cluster_variance="jackknife"` | not corrected, for the same reason | the count $K$ below |

Under every one of them an estimate that fewer than 3 units decide has no interval, and one that
fewer than 40 decide reads a Student $t$. A refit bootstrap's percentile interval reads neither.
A fit whose status withholds the interval gets no correction. `StructuralNestedMean` has
[its own form](structural-dynamic-effects.md#the-leverage-correction), because one row there has a residual
at every node.

The registered [study of few deciding rows](method-evidence/projection-thin-cells.md) measures the
resulting intervals, curve points and joint tests on 25 gated and 17 reported sets of fits, each read
against the same fits without the correction. The [study of replicate
weights](method-evidence/replicate-thin-projections.md) does the same on seven gated and two reported
sets of fits, where six to nine of 80 sampling units hold the feature.

**The pieces.** With the nuisance fits held fixed, the curve of the coefficient vector is a sum
over pieces $k$,

$$
\mathrm{IC}_i = J^{-1}\sum_k K_k s_{ki}, \qquad s_{ki} = U_{ki}^\top r_{ki},
$$

where $J$ is the projection's Jacobian, $r_{ki}$ a vector of residuals of row $i$, $U_{ki}$ the
score design with every weight inside, and $K_k$ the map from the solved scores to the
coefficients. Solving $\sum_i s_{ki} = 0$ moves the residuals along a pull design $D_{ki}$:

$$
\hat r_{ki} = r_{ki} - D_{ki}B_k^{-1}\sum_j s_{kj}, \qquad B_k = \sum_i U_{ki}^\top D_{ki}.
$$

$D$ is the covariate of the fluctuation times the slope of its mean, $Q^*(1-Q^*)$ on the logistic
path, and the basis times the slope of the link for a projection. A fit that solves its equations
within folds or strata has one $B$ for each of them.

**The linear correction.** Give the residuals of a piece a working covariance $\Sigma_{ki}$, independent
over rows. For unit $g$ let $V_g = \sum_{i\in g}U_i^\top\Sigma_iU_i$ be the variance of its true
score, $V = \sum_g V_g$, and $L_g = \sum_{i\in g}U_i^\top D_iB^{-1}$ its pull. Its fitted score
has the variance

$$
W_g = V_g - L_gV_g - V_gL_g^\top + L_gVL_g^\top ,
$$

and the corrected score is $A_g\hat s_g$ with $A_g = (V_gW_g^{-1})^{1/2}$, the principal root.
Because $V_gW_g^{-1}W_g$ is symmetric, $A_gW_gA_g^\top = V_g$. On the full-rank range under the working covariance,
the sum of squares of the corrected scores is unbiased for the variance of every linear
combination of the coefficients, with unequal weights and unequal clusters included. Recoding the
basis, such as centring a modifier or changing the reference level of a factor, moves the
linear correction as it moves the coefficients, provided the numerical rank stays fixed. A
symmetric root around $V_g^{1/2}$ is also unbiased but depends on the coding.
`tests/unit/test_projection_leverage.py` checks both properties against explicit residual-maker
matrices, and `tests/unit/test_longitudinal_projection_pieces.py` checks each pull against small
changes of the outcome put through the shipped solver.

The working covariance is $\operatorname{diag}(c_i)\,S\,\operatorname{diag}(c_i)$. The scale $c_i$
is $\sqrt{m_i(1-m_i)}$ for a yes/no outcome with fitted mean $m_i$ and 1 otherwise, and $S$ is the
pooled second moment of the standardized residuals. A hazard walk takes the binomial or
multinomial covariance of the event at each node. The working covariance sets the correction and
the counts below. The reported variance is the robust variance of the corrected curve.

On a clustered fit every row of a cluster takes the matrix of its cluster. Under `strata=` it takes
the matrix of the part of its cluster in its stratum, because each stratum solves its own
equations. The count $K$ below still reads whole clusters. The clustered variance
already divides a cluster total by $1-s_c$ ([Clusters](#clusters)), so the corrected curve carries
the factor $(1-s_c)\sqrt{J/(J-1)}$ in place of that division.

**Replicate weights.** A replicate variance is a quadratic form in the totals of the sampling units.
Let $m_{gr}$ be the multiplier of unit $g$ in replicate $r$, the mean over its rows where they differ,
and let $c_g$ be the center of the design. With $L_{gr} = \sqrt{\text{scale}\cdot\text{rscale}_r}\,(m_{gr}-c_g)$
and $A = LL^\top$, the variance is $n^{-2}\sum_{gh}A_{gh}t_gt_h^\top$ for fitted unit totals $t_g$. This
and the expectations below are exact when all rows of a unit have the same multipliers, as in a
jackknife, BRR or bootstrap of whole units, and approximate otherwise ([limits](#leverage-of-a-projection-coefficient)). A form
that subtracts stratum means already pays for part of the leverage of units that share a stratum. The
correction above would count that part twice, so the curve takes one matrix for the whole fit instead.

On the true residuals the totals are independent, and the form has the expectation
$V_A = \sum_g A_{gg}V_g$. That is what the design would report without a fit. On the fitted residuals
its expectation is $E_1 = \sum_{gh}A_{gh}\operatorname{Cov}(t_g,t_h)$, with the covariances that the pulls
$L_g$ above give. The curve of the coefficient vector is multiplied by

$$
C = V_A^{1/2}\left(V_A^{-1/2}E_1V_A^{-1/2}\right)^{-1/2}V_A^{-1/2},
\qquad\text{so that}\qquad CE_1C^\top = V_A .
$$

At this linear stage the variance of every combination has the working expectation on the
resolved range. The degrees of freedom of a
combination are $\nu = (\operatorname{tr}S)^2/\operatorname{tr}S^2$, where $S = L^\top\Sigma L$ and
$\Sigma$ holds the covariances of the corrected unit totals of that combination. They count the strata:
8 units that fill 4 strata of two give 4.9. The rule for $K$ below reads $\nu + 1$ in its place, and the
interval also never exceeds the design's own degrees of freedom.

A design that never deletes some units gives a combination decided by those units alone no
variance. That combination is withheld: it is one whose $V_A$ is at most $10^{-4}$ of the largest
$A_{gg}$ times its working variance. `tests/unit/test_replicate_projection_leverage.py` checks the
expectation and the degrees of freedom against the matrices written out, and
`tests/unit/test_replicate_projection_fits.py` checks which variance reads which rule.

**A bound for every contrast.** A unit's correction can move a large residual into a
coefficient nearly orthogonal to it. Call the curve after the linear correction $Y$, including
the replicate map where applicable, and the original estimating curve $X$. Let $B$ and $F$
be their robust covariance matrices under the same reporting rule. Let $T$ be the sum of the
working covariances of the true unit scores in coefficient units, including fixed and free
terms, divided by $n^2$. For replicate weights multiply each unit's contribution to $T$ by
$A_{gg}$ and use the actual row multipliers in $B$ and $F$.

For one direction with variance share $p$ and pull $l$, the fitted share is
$p(1-p)+(l-p)^2$. The variance correction factor is at most $1/(1-p)$. In the scalar
unrounded deciding rule, two degrees of freedom require $p\le 1/\sqrt 2$. Use
$k=1/(1-1/\sqrt 2)$ as a benchmark across directions. Large cluster shares make this
benchmark more generous because $F$ retains the division by $1-s_c$ that the correction cancels.

Take the largest $a\in[0,1]$ with $a(B-kF)\preceq T$ and report uncertainty from
$Z=aY+(1-a)\sqrt k X$. One weight applies to every column in the solve, before combining
splits or selecting contrasts. For a common linear reporting map, convexity of squared
length bounds the variance of any contrast $c$ by $c^\top(kF+T)c$. The direct contribution
of $Y$ scales as $a^2$. Either $F$ or $T$ can still allow a large error.

The calculation scales $B+F+T$ to unit diagonal where positive and keeps eigenvalues above
$10^{-12}$ times the largest. Recoding preserves the bound on a common resolved range.
A nearly singular recoding can lose a direction and remove the protection. The deciding
counts and joint reference still use the working law. Joint Wald statistics use the reported
covariance, and the share for [rows of one outcome value](#rows-of-one-outcome-value)
divides their missing variance by that variance plus the reported variance.

The random weight costs exact working moments. In the eight independent signs of
`tests/unit/test_projection_guard.py`,
the expected uncentred sum of squares for a disjoint coefficient rises from .2500 to .3074
after division by $n^2$. In six exploratory designs with few clusters, 10% to 54% of fits
changed. In five designs the other coefficients on those fits had median standard errors
1.31 to 1.38 times the linear ones, reaching about 1.9 times, and missed the truth in
0.5% to 1.2% of intervals versus 2.3% to 3.1% before the change (X380 paired checks).
Separate checks at 11 and 30 clusters changed 1% to 2% of fits.

**The units that decide an estimate.** Let $a$ be the row of $J^{-1}$ of a coefficient, or the
combination of rows that a contrast, a curve point or a fitted level reads. The working variance
that unit $g$ gives the estimate is $\gamma_g = \sum_k a^\top K_kV_{kg}K_k^\top a$. The count $K$ is one plus the
[degrees of freedom of the deciding units](structural-dynamic-effects.md#deciding-rows-and-clusters), computed
from these $\gamma_g$ with rows or clusters as the units. That closed form leaves out the
correlation of the corrected totals. Where several directions decide an estimate it is up to 7%
above the exact matrix value, on the exact designs computed when the rule was written. That is 0.5%
to 2% of the width of an interval.

| $K$ | what is reported |
| --- | --- |
| below 3 | no interval: `few_deciding_units_plugin`, for this estimate alone |
| 3 or more, and rounding below 40 | a Student $t$ at $K-1$ degrees of freedom, or at the fit's own degrees of freedom when those are fewer. It can go below the floor of 5 of the [small-sample scale](#small-sample-scale), which guards a noisy moment that $K$ does not read |
| otherwise | the reference of the fit |

An estimate whose deciding rows all show one outcome value is withheld as well, whatever $K$ is
([rows of one outcome value](#rows-of-one-outcome-value)).

A direction that one unit alone sets, such as a factor level with one row, has a fitted residual
of 0 whatever the outcome was, so its variance cannot be read. An estimate with more than 1% of
its working variance in such directions is withheld under the same status. A smaller share is
dropped, which costs at most 0.5% of the standard error. The other coefficients of the fit keep
their intervals.

An arm or regimen without a row among the rows that hold a feature leaves a cell empty. Nothing then
shows how far the fitted mean of that cell is from the truth. That error is a bias, and it does not
shrink as the sample grows, so no small share of it is let through. An estimate whose loading on such
a cell is more than rounding error is withheld. The bound is 1e-8 of the size of the estimate's terms.
In a longitudinal model the error of the solve is added, at the condition number of its Gram matrix and
at most 1e-4.

Two limits follow. First, a contrast takes its slopes by finite differences unless you give
`gradient=`. When one coefficient is about 1,000 times another, or a modifier takes values near 0.001,
those slopes can be less accurate than the bound. A contrast at a level that both arms hold is then
withheld. Give `gradient=`, or read the point from `effect_curve()`, whose slopes are exact.

Second, the joint test checks each tested coefficient and not every combination of them. On a design
at the edge of the rank check, with terms whose sizes differ by about 1e8, a combination of
coefficients that pass can still read the empty cell.

For a modifier with two levels that is centred at its mean, the intercept reads both levels, and one
empty cell withholds it. The curve at a level that both arms hold keeps its interval. A longitudinal
working model has an equation for each regimen, so a direction that only the empty cell informs has
no row, and the estimates that read it are withheld. A point-treatment `msm=` with such a direction is
refused before any learner
([the rule](msm-projections.md#rows-that-identify-a-point-treatment-model)), so what follows on empty
cells reads a longitudinal model or a projection of a contrast. The directions are read from the designs of the rows themselves,
so a modifier far from 0, such as a temperature, does not hide one.

A projection of a contrast pools the two arms in one equation. Its empty cells are found
on a saturated basis, which has one term for each pattern of the modifiers. The coefficients,
contrasts and curve points that read one are withheld under the same status. A basis with fewer terms
than patterns, such as a line over three levels, is not checked: its curve at a level that one arm
lacks rests on the outcome model, and it keeps its interval.

A cell counts only the rows that inform the fluctuation:
those with an outcome, and at its own level of the intermediate for a controlled direct effect. A fit
that solves its equations in each stratum looks for empty cells in each of them. Under
`targeting_scheme="fold"` a projection counts the folds together, because an arm that one random fold
lacks is missing by chance. A point-treatment `msm=` on that scheme has equations for each arm in each
fold, so a fold in which one arm lacks a thin feature is refused although both arms hold it in the sample.

A longitudinal working model has a second kind of cell that shows no variance: one that is silent,
because every outcome observed in it is the same, such as one with no event of the cause. A cell is one
regimen and horizon at one pattern of the modifiers. When the model can follow such a cell freely, the
fitted mean runs to that value and the residuals to 0, so the curve holds no variance of the cell. In
20,000 simulated competing-risk fits whose modifier held 60 rows, 10 had no event of one cause among
its treated rows. The coefficient was then between -5.2 and -6.7, its standard error between 0.39
and 0.55, and no interval covered.

The model follows a silent cell freely in two cases. Either no other cell reads some direction that it
reads. Or the outcome has two values, and one direction of the coefficients moves the means of a set of
silent cells towards their own value and no other mean. The set is then separated, and a coefficient
under a logit link has no finite solution ([references](../references.md)). Silent cells at both values
that no direction separates pull against each other, and count as any other cell. This holds for a
continuous modifier too, where each row is a cell.

An outcome counts as one with two values when no cell shows a lowest or a highest value other than
those two. A score from 1 to 5 whose other cells all span the scale is an example. Silent cells at 1
that are separated, or that alone read some direction, are then withheld under every link.

An outcome with more than two values, such as a count or a proportion, has a third case. It concerns
the silent cells whose value is an end of the link's range: 0 under a log link, 0 or 1 under a logit
link. When one direction moves the means of such cells towards that end and no other mean, no finite
coefficient fits them.

An estimate that reads a direction which only separated or lone silent cells set is withheld under the
same status. For an outcome with two values the rule does not depend on the link of the working model.
Under the identity link the coefficient is finite, but the fluctuation that targets the means is
logistic under every link, so the residuals of those cells still show no variance. An `SDR` fit has no
fluctuation, and its residuals there show too little. A point fit withholds the case of a saturated model as
[`constant_arm_cell_plugin`](#inference-status).

`estimate.reference_df` holds the degrees of freedom of a clustered estimate and
`estimate.deciding_df` those of an unclustered one that few rows decide. `estimate.stamped_df`
returns whichever applies, and `estimate.design_df` the value of the clusters of the fit before
this rule. `estimate.design_status` holds the status that a withheld estimate had before it.

A contrast reads its own units and not the smallest count of its inputs. Two withheld coefficients
can therefore give a contrast with an interval, at the status and the reference of the fit. The one
exception is a contrast of coefficients of two blip nodes, which have no joint record: it reads the
smaller count.

A repeated fit takes the smallest count of its splits. There, on rows without
clusters, the limits of a `contrast()` and of the same point of `effect_curve()` can differ, because
the two read the skewness of different summaries of the split curves. The gap grows with the
skewness. It was 0.0007 of a standard error in a draw with normal noise, and up to 0.2 in 12 draws of
400 rows with lognormal noise of log standard deviation 1.3. The standard error and the degrees of
freedom agree.

**The label.** An estimate takes [`sparse_arm_plugin`](#inference-status) when the rows that decide it, counted
as rows on a clustered fit too, number below 24 on a cross-fitted fit (`ATT_ARM_FLOOR`) or round
below 40 on an in-sample one. A coefficient's fluctuation has one contrast column that pools the
arms, as the ATT's does, so it reads the ATT's floor. The label sits beside the arm counts of the
fit, which keep their own floors. A status of the whole design, such as a count of clusters below a
[floor](#inference-status), takes precedence and is then the one shown.

**Limits.**

- Under replicate weights a unit that no replicate deletes adds nothing to the variance. An estimate
  that rests on such units in part keeps the variance that the design declares.
- Replicate multipliers that differ within a unit, as calibrated weights do, enter $C$ and $\nu$ at the
  unit's mean. The variance itself reads each row's own.
- The nuisance fits are held fixed. An outcome model fitted in sample also absorbs the thin rows,
  and the correction does not price that. Hence the wider label range without cross-fitting.
- A projection of a contrast on a basis with fewer terms than modifier patterns, such as one with a
  continuous modifier, does not look for empty cells. When almost every row that holds a feature
  received one arm, the fluctuation extrapolates to the other arm. The interval can then cover far
  less than its level, and the count can be large, so no label warns of it. In a simulation with 60
  such rows, all treated, on a saturated basis before the check, the standard error was 0.069 against a
  spread of 0.173. Read the arm counts among the rows that hold the feature.
- A cell with one to about five rows of an arm is not empty, and its interval can cover far below its
  level on any basis. In simulations with 60 rows that held the feature and an estimated propensity,
  the interval covered 0.60 with one control among them, 0.80 with two and 0.86 with five. Those
  estimates carried the label. With a declared propensity the count can be large and no label warns.
- Correlated residuals within a cluster leave the working covariance. The reported variance stays
  robust to them, but the count can be too high.
- The interval of a log-ratio coefficient on few rows runs wide, before and after the correction,
  because its standard error grows with its own error.
- Pieces with unequal designs can make the corrected variance of one estimate slightly smaller
  than the first-order one. This is rare.
- The fluctuation also moves the projection's residual where $\varphi/(g_1g_0)$ is not in the span of
  the basis $\varphi$, as when the propensity depends on more than the modifiers, or on the modifiers
  in a way the basis does not hold. That term is left out. It is of the order of the correction itself.
- The linear stage's working moment precedes the bound and the reporting factors. On rows it has
  the factor $n/(n-1)$. On clusters it recentres the cluster totals, which moved the standard error by
  at most 0.3% on designs of about 55 clusters and by 2% on 20 clusters of very unequal size.
- `DRTMLE` is corrected in part. Its reduced corrections enter as they are.
- A regression after a pre-node stage of a blip is treated as fixed.
- An outcome without noise leaves no residual to read, and can withhold a coefficient.
- For an outcome that is not binary, the share of the variance in directions that one unit alone sets
  is read on the scale of the fitted residuals. With few residual degrees of freedom left that scale
  is too small, so the share is understated. Fold targeting with [few rows for each
  term](msm-projections.md#fold-targeting-with-few-rows-for-each-term) is such a case.

If a coefficient is withheld or labelled, merge the rare level of its feature with another, drop
the feature, or turn cross-fitting on where the fit is in sample.

### Rows of one outcome value

A group of 24 rows without an event sets the coefficient of its indicator as firmly as a group with
events does. The fit follows the group to 0, its residuals nearly vanish, and the variance leaves the
group out. The interval is then short, and nothing in the data shows by how much. So no factor on
the standard error repairs it. The same happens with a few high doses, with a cost that is 0 in
the whole group, and with any other outcome value that all deciding rows share.

An estimate therefore loses its interval when more than a tenth of its variance would lie in such rows.
The rule covers every fit in the table at the head of [this section](#leverage-of-a-projection-coefficient),
every link and outcome type, and contrasts, curve points and groups of the coefficients.

A group can meet two rules. When it has its own column in the model and all its rows have the lowest or the highest
outcome, such as no event or no cost, the logistic targeting step has no finite solution. Its coefficient then reads
[`separated_score_plugin`](#inference-status), which comes before the status of this section. A dose, a hazard, a sequentially doubly robust fit and a linear targeting step have no such
separation, and there this rule alone withholds the interval.

**The loading.** At a node $t$ the influence curve of an estimate holds $\eta_{it}r_{it}$, with $r_{it}$ the
outcome residual of row $i$. The *loading* $\eta_{it}$ holds the row's weights, its clever covariate and the
estimate's combination of the coefficients. For the hazard walk it is a linear map of all causes'
coefficients, and each cause at each node has residuals of its own. The *plain loading*
$\ell_{it}$ is $\eta_{it}$ without the observation weight and the inverse probabilities. An event shows
that the outcome varies whatever its weight is. Rows with $\ell > 0$ and rows with $\ell < 0$ are read
apart, as two *sides*.

**Silent rows.** At each node, and for each cause of a hazard fit, the rows of a side that share one outcome
value are found in three ways:

| set | definition |
| --- | --- |
| leading set | the fewest largest $\lvert\ell\rvert$ that hold 0.9 of the side's $\sum\ell^2$, and every row with at least 0.8 of the smallest of them. It has one value, and at least three rows. One or two rows count when two or more rows of the node, and at least 5% of them, hold that value |
| separated top group | when the leading set varies: the rows above the first gap at which $\lvert\ell\rvert$ falls to half or less, where at least three rows lie above the gap and hold half of $\sum\ell^2$. They have one value |
| silent directions | the part of $\eta$ along the directions of the design that only rows of one outcome value read. This finds the empty cells of an average over many cells |

**Their variance.** A silent set $G$ adds $\sigma_G^2\sum_G\eta_{it}^2$, where

$$
\sigma_G^2 = \min\Bigl(\hat\sigma_t^2,\ \frac{3}{m_G}\,\overline{(Y-y)^2}\Bigr), \qquad
m_G = \frac{(\sum_G\ell_{it}^2)^2}{\sum_G\ell_{it}^4}.
$$

$\hat\sigma_t^2$ is the mean squared outcome residual at the node, and the average runs over the rows there with
a value other than $y$. The factor $3/m_G$ is the rule of three, which is close to the upper 95% limit of a rate that
$m_G$ equal and independent rows did not show once. A silent group of 500 rows so counts for little, and one of 12 for much. For silent directions
the part of $\eta$ takes the place of $\eta$ and of $\ell$.

With many nodes some are silent by chance while others show more events than their share. So the silent
variances of a side are summed over the nodes to $S$, and what chance explains is taken off. The leading sets that
vary show it. Let $d_{it}^2$ be the squared deviation of a row there, and $v_t$ the variance of the node:

$$
E = \sum\eta_{it}^2(d_{it}^2 - v_t), \qquad D = \Bigl(\sum\eta_{it}^4d_{it}^4\Bigr)^{1/2}, \qquad
B = \max(0,\ \min(E, D) + D).
$$

$B$ is formed three times, and the smallest one counts.

- *Outcomes.* $d$ is the outcome less its mean in the leading set, and $v_t$ the variance of the outcome at the node.
- *Residuals.* $d$ is the residual, and $v_t$ the mean of the squared residuals over the rows. A row that several
  regimens or horizons read has the mean of their squares, also in a contrast that reads one horizon alone.
- *Outcomes beside the silent part.* As the first, with $\eta$ less its part along a silent direction, because a row
  that shows only a level apart shows no variation.

The outcomes hold a fitted difference between two cells, which is no noise, and the residuals leave it out. At a node
before the last horizon the residuals of a thin group can exceed those of the other rows although it had no more events
than its share. There the outcomes give the smaller $B$. The variance of the silent rows is

$$
\hat V^s = \frac{1}{n^2}\sum_{\text{sides}}\max(0,\ S - B), \qquad
s = \frac{\hat V^s}{\hat V^s + \hat V},
$$

with $\hat V$ the reported variance. Under a cluster jackknife or refitted replicates it is the linearized variance of
the same fit. $S$ and $B$ are formed for each cause of a hazard fit.

| $s$ | what is reported |
| --- | --- |
| above 0.10 | no interval: `few_deciding_units_plugin`, for this estimate alone |
| above 0.01 and at most 0.10 | the interval, under [`sparse_arm_plugin`](#inference-status) |
| at most 0.01 | nothing changes |

If a share $s$ of the variance is missing, a nominal 95% interval covers 0.944 at $s = 0.05$ and 0.937 at
$s = 0.10$. $\hat V^s$ is an allowance for what the data do not show. It is no estimate and no confidence limit: it can
be too small when a value that no row of the node had is far from all the others, such as one very large cost. The rows
are counted as rows on a clustered fit and under replicate weights too. A repeated fit is withheld when one of its
splits is. A contrast reads its own share, but one that reads a labelled coefficient keeps the label even when its own
share is under 0.01, as with the label of few rows. `src/cleverly/inference/_silent_outcomes.py` holds the rule, and `tests/unit/test_silent_outcomes.py` and
`tests/unit/test_silent_outcome_routes.py` check it on each kind of fit.

**Evidence.** The registered, gated [study of such rows](method-evidence/working-model-few-events.md) passes all of its
gates. On 18 laws with 24 to 60 deciding rows the intervals that the rule keeps cover 0.980 to 0.999, where the same
fits without the rule cover 0.795 to 0.921. The run predates `separated_score_plugin`, which now withholds the samples
without an event or a cost in some of its cells with a rare group before this rule does. No interval was lost among the samples of these laws whose outcomes vary.

**What it costs.** The rule sees that no variation was observed, and not whether the interval misses. Good
intervals are lost with the bad ones. The figures below come from simulations of 100 to 3,000 fits for each law,
made while the rule was built. No committed artifact holds them.

| fit | intervals that the rule withholds | their coverage before |
| --- | --- | --- |
| a group of 12 with an event probability of 0.1 | 44% to 54% | 0.56 to 0.78 |
| a survival fit, 24 to 40 high doses, two nodes | 35% to 61%, because one node without an event is mostly enough | 0.63 to 0.90 |
| a projection of an effect on a group of 24 | 31% to 49%, because one arm without an event is enough | 0.88 to 0.97 |
| a hazard fit over four visits, a group of 60 with the risk of the others, 24 of them treated | 8% of the intervals of the group's product with treatment | 0.87 |
| the same with a log odds of -0.8 in the group | 41% of them | 0.93 |
| the coefficients of the regimen and of a modifier, in a model with ten rare modifiers and 15 followers with an event | 4% to 6% | 0.72 to 1.00 |

A group that cannot have the event is not told from one that had none by chance. With 24 such rows
among 600 the rule withheld the coefficient of the group in all of 100 fits, and 92 of those intervals covered. It also
happens in a cell of 150 rows when the other outcomes vary little: with costs of 0 by design in one cell and near one level in the
others, the rule withheld all of 1,000 intervals, which covered 0.935.
The same holds for rare small values. With a cost of 0.01 in one of 200 rows of a cell and costs near 0.1 elsewhere, a
cell of 150 rows had no cost in 299 of 600 fits. The rule withheld all 299 intervals, and 298 of them covered.

The cost is highest in a hazard fit over several visits. There every interval of the group's
coefficients together covers 0.95 before the rule, and the withheld ones do not have a short standard error.
They are the samples with few events, and the data do not tell them from the samples of the other laws.
On that law 140 rows in the group with one cause, or 200 with two, bring the loss under 1% when the group has
the risk of the others, and 140 still lose 2.6% when its risk is lower. Neither number is a safe minimum for
other data, because the events of the group at each visit decide, and not its rows.

**If a coefficient is withheld**, merge the group with another, use fewer visits or wider intervals, or report the
point estimate without an interval. The other coefficients keep theirs.

**Known misses.** In each of these cases the interval is shown, although it can be too short.

- A silent group that could have had a value far from all the others. The rule takes the spread of the other rows
  as the most that the group can hide, and a value that nobody has seen can be any size. In a law with four cells of 150 rows,
  costs that vary by half their mean, and in one cell a cost of 150 times the usual one with probability 1/150, all of
  407 samples without that cost kept the interval and none of these covered. They had the label.
- One event among many deciding rows. The variance is then read from that event.
- A direction that a cell with no event and a cell of events alone read together.
- High doses among doses spread evenly below them, with no gap of a factor of two, or that hold less than
  half of their side.
- A few rows with loadings just below those of a silent group and with another risk: an event there speaks for the
  group.
- A silent late node after early nodes with events in the group. The netting can leave a missing share of up
  to 0.44 unseen after nine early events, and of 0.24 after 100.
- A silent cell beside cells whose outcomes vary much more, or both differ in level and vary more. The netting can then
  take off the whole variance of the silent cell, and the interval can be far too short without any label. In 600
  samples with a rare cost in one cell of 150 rows, 249 showed no such cost. With nine times the noise in the cell beside
  it, all 249 intervals were shown and none covered.
- A contrast of two separate fits, or of two blip nodes. It has no joint record and takes the worse status of its
  inputs.

After the rule, a group of 24 or more rows had shown intervals that covered 0.93 to 1.00 on most of the
laws. The exceptions are 0.85 to 0.92 with 24 high doses and a cost, 0.90 with 80 rows over four nodes, 0.91 with 200
of 1,000 rows at a risk of 0.5%, and 4 of 7 with 24 rows over eight nodes of a hazard fit. A group of 12 covered
0.80 to 0.95. Those with few deciding rows carry the label. What is left is the skewness of a few rows, which [F44](../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor) keeps.

## Joint test of projection coefficients

`heterogeneity_test()` tests $q$ coefficients together with $T^2 = b^\top S^{-1}b$, where $S$ is
the reported covariance. A chi-square reference takes $S$ as known. The error grows with $q$,
because the smallest directions of an estimated matrix are the ones that inflate $T^2$. The test
therefore reads $T^2$ against its own law under the working covariance of the
[leverage correction](#leverage-of-a-projection-coefficient).

Let $\Gamma_g$ be the working variance of unit $g$ for all the coefficients of the fit,
$\Gamma = \sum_g\Gamma_g$ and $G_g = \Gamma^{-1/2}\Gamma_g\Gamma^{-1/2}$. Draw unit totals
$u_g \sim N(0, G_g)$ with sum $t$, and form the corrected totals $(I-G_g)^{-1/2}(u_g - G_gt)$. The
tested terms are $At$, where $A$ has orthonormal rows, and $S$ is the sum of the squares of $A$ times
the corrected totals. The draws hold every fitted coefficient because one that is not tested, such as
the intercept, also takes a share of each unit's residual. In this law $S$ does not depend on $t$.
With $w$ uniform on the unit sphere of the tested terms, the p-value is

$$
P = E\left[\Pr\left\{\chi^2_q > T^2/(w^\top S^{-1}w)\right\}\right].
$$

| case | the reference, as `test.reference` names it |
| --- | --- |
| one tested coefficient | `"coefficient"`: the coefficient's own p-value |
| every unit has $\operatorname{tr}(AG_gA^\top) \le 0.004$ | `"chi-square"`: $S$ is then $I$, and nothing is drawn |
| some unit does | `"simulated covariance"`: the mean above over the draws |
| fewer than 40 effective clusters | `"Hotelling F"` at the fit's degrees of freedom, when its p-value is the larger of the two. More terms than degrees of freedom are refused |

- **Draws.** The seed is fixed, so a test repeats to the bit. It draws 20,000 matrices when at most
  250 units exceed the bound and 5,000 otherwise. That takes up to about two CPU-seconds with 8
  terms and up to 17 with 20 terms on 5,000 rows, times the splits of a repeated fit. The extra draws
  for a small p-value, below, can raise the last figure to about 4.5 minutes.
- **Small p-values.** The draws resolve a p-value when its simulation error is at most 20% of it.
  Otherwise they double, up to four times. A value that stays unresolved is replaced by an upper
  bound that holds with probability 0.99 over the draws (the empirical Bernstein bound of
  [Maurer and Pontil, 2009](../references.md#conditional-effects)), printed as `p <` with `test.p_value_is_bound` set. So a test that draws reads a
  very small p-value as about "p < 0.001" and not its size.
- **Terms on few units.** A tested coefficient that fewer than three units decide refuses the test.
  Drop its feature from the basis to test the others. The degrees of freedom of a thin
  coefficient do not enter the test: its units act through $\Gamma_g$.
- **Repeats.** The statistic reads the median coefficients and their covariance, and the p-value is
  the largest over the splits' references.
- **Unequal weights.** $(I-G_g)^{-1/2}$ is the form of the correction at equal weights. With unequal
  weights the test is conservative. At 0.05 it rejects 3.8% and 1.5% of simulated samples with
  lognormal row weights of log standard deviation 0.5 and 1 and thin terms, and 4.1% and 2.2% with
  cluster-level weights of the same spreads, dense terms and 60 clusters. The chi-square test
  rejects 19% and 21% on those clustered designs.
- **Blocks.** The reference removes one fitted total. A fit with `strata=` or fold targeting removes
  one for each stratum or fold. With about two rows of a level in each block, the test can then
  reject up to 10% at 0.05 under the working law. In simulated fits with 8 to 40 rows a level it
  rejected 2% to 4%.
- **A stopping rule.** The test reads $\max(0, T-m)^2$, with $m$ the margin of
  [stopping rules](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate).

A fit with replicate weights reads the same law through its own design. It draws $b$ apart from $S$,
which is right when a unit's pull is proportional to its working variance, as with equal weights, and
an approximation with unequal weights. In simulated fits with 40 units, lognormal unit weights of log
standard deviation 0.6 and a level in 8 units, the test rejected 4.5% and 5.4% of samples at 0.05. The
unit totals are drawn as above, and $S$ is the replicate variance of the corrected totals, scaled to its expectation $V_A$. The
p-value is the largest of that law's, the chi-square's and Hotelling's at the design's degrees of
freedom. A refit variance reads the law of its design, and a jackknife the law of its clusters. `tests/unit/test_joint_reference.py`
checks the size at 0.05 and 0.01 on exact finite designs, dense and thin, on rows and on clusters,
with a factor set by the cluster beside an untested intercept, and that the chi-square fails there.

## Width of an in-sample outcome model

An in-sample fit (`cross_fit=False`) evaluates its outcome regression on the rows it was fitted to.
A linear or GLM class is Donsker because its dimension is fixed, so its large-sample argument needs
the number of columns $d$ to stay small beside the number of effective units $m$. The package reads
both counts, and an interval past the limit reads `experimental`. The estimate, its standard error
and its interval do not change.

**Size of the loss.** Take least squares of $Y$ on $(A, W)$ with an intercept, a constant effect,
constant error variance, independent units and a treatment randomized with a constant fitted
mechanism. The targeted ATE is then the coefficient of $A$.

- Removing $W$ from $A$ leaves about $m-d$ degrees of freedom, so the variance of the coefficient
  grows by about $1/(1-d/m)$.
- The influence curve reads the training residuals, whose mean square shrinks by $1-d/m$.

So the reported standard error over the sampling SD is about $1-d/m$, and a nominal 95% interval
covers about $2\Phi\{1.96(1-d/m)\}-1$:

| $d/m$ | .01 | .02 | .05 | .10 | .25 | .50 |
| --- | --- | --- | --- | --- | --- | --- |
| coverage | .948 | .945 | .937 | .922 | .858 | .673 |

The formula is a guide to scale under those assumptions, not a bound. Heteroskedastic errors can lose
more: in Table 1 of Cattaneo, Jansson and Newey (2018), the uncorrected
heteroskedasticity-robust interval covers .885 at $d/n=.101$. Their Theorem 3 shows that this
variance is biased downward unless $d/n \to 0$. A fitted treatment mechanism can
hide part of the loss, and every clustered design at a limit in the study fits one.

**The limit.** An interval stays supported up to $d/m = .02$, one column per 50 effective units. At
.02 the formula loses half a percentage point of coverage. The limit is a tolerance and not a
theorem. The bias theorem of Cattaneo, Jansson and Ma (2019) for a first step with many covariates
takes $d=O(\sqrt n)$, so at a fixed ratio the claim rests on the sizes that were measured.

**The effective units.** The regression's rows are those with an observed outcome and a positive
weight, and every count is the Kish size $(\sum w)^2/\sum w^2$ of its weights.

| fit | $m$ |
| --- | --- |
| independent rows | the rows |
| clusters whose treatment shares differ (the chi-square test of [few clusters](#few-clusters), at .001), or a continuous dose with clusters | the clusters |
| clusters whose treatment shares do not differ | the rows, and also at most .20 columns per cluster |
| replicate weights | as for clusters, with the sampling units |
| `outcome_by_arm=True`, or a model with treatment-by-covariate terms | also the units of the smallest treatment group, against the columns that vary within it |

The .20 cap is the size that the study ran, 20 columns on 100 clusters, and not a derived limit.

**Events.** The leverage of a logistic regression follows $v = p(1-p)$. The share of the residual
variance that the fit absorbs is about $d/K_v$, with $K_v$ the Kish size of $wv$. For a rare outcome
$K_v$ is about $4E$ or more, where $E = (\sum wy)^2/\sum w^2y$ is the effective number of events. So
the regression of a binary outcome must also keep $d \le .02 \cdot 4E$, one column per 12.5 events,
and the count is of non-events where those are fewer. With `outcome_by_arm=True` the count is taken
within each treatment group, and with treatment-by-covariate terms over all rows and within each
group. It reads the outcome and none of the fitted risks, and it goes by row whatever the clusters.

The bound on $K_v$ needs a residual variance that is spread over many rows. When a few uncertain
rows hold most of it, the loss can be larger than the count says ([three such
designs](#width-of-a-longitudinal-regression)), so cross-fit such an outcome.

When several ratios apply, the one furthest past its limit gives the reason.

**The columns.** $d$ counts the encoded covariates and treatment columns after any fixed basis is
expanded, such as `PolynomialFeatures`, `SplineTransformer` or `GLM(interactions=2)`. It counts the
columns a learner is offered, not those a penalty keeps. A `SuperLearner` counts its widest
candidate.

A class that declares its own family states its width with a
`cleverly_design_columns(self, inputs)` method, which is also called with the count of the inputs
without the treatment columns. Its number holds one column for the treatment, or one for each group
beyond the first, also when the class fits products of the treatment and leaves the treatment itself
out. If it raises, the label reads experimental and names the error. Without one the package counts
the input columns as a lower bound, and it cannot see terms that the class adds itself. The mechanisms are not counted:
a wide mechanism spreads the weights, which the standard error and the
[sparse-arm floor](#arm-leverage-correction) already read.

**Studied designs past the limit.** `T11.in_sample` and `T12` also cover 3 columns on 40 clusters
whose treatment shares differ, and `T11.in_sample` covers 3 columns on 10 clusters whose shares do
not. A pair answers for fits with no more columns and no fewer clusters, not for other fits at the
same ratio. In the first study below, the fits on 40 clusters treated whole read `T11.in_sample`, with
a *t* reference. The study of few effective clusters measured the pair of `T12`, with a normal
reference.

**What the study measured.** The [in-sample width study](method-evidence/in-sample-design-width.md)
fitted 22 designs inside or at a limit, 19 of them at or near one, with 20,000 samples each.
Every ATE interval covered between .945 and .957,
and the SE over the sampling SD lay between .976 and 1.010. Past the limit, 100 columns on 1,000
rows covered .921 to .925, and 250 columns .817 to .856.

For 3 columns on few effective clusters, the [study of
clusters](method-evidence/in-sample-design-width-clusters.md) fitted five designs that read `T12`,
from 40 clusters with nearly equal treatment shares to 110 clusters with 41 treated whole. The
intervals of both arm means, the ATE and both ratios covered between .946 and .952, and the ratios of
SE to SD lay between .986 and 1.002. With 21 columns and a constant treatment model on 68 clusters
the ATE interval covered .886.

For rare outcomes, the [study of
events](method-evidence/in-sample-design-width-events.md) fitted four designs at one column per 12.5
events. Their ATE intervals covered between .944 and .954, and the ratios lay between .976 and 1.004.
At 80 columns on 4,000 rows, inside the limit on rows but past the one on events, the ratios were .921
and .939.

The package applies the same limits to every other point estimand, by the same argument about the
training residuals. These uses were not measured:

- an outcome regression that is misspecified
- the calibration of ATT and ATC intervals, and of arm means and ratios outside the five designs of
  the study of clusters
- clusters of unequal size or with weights: every clustered design of these studies has equal
  clusters
- the smallest treatment group's clusters, replicate-weight units, and a continuous dose with
  clusters
- a declared treatment mechanism with clusters, inside a limit
- the .20 cap away from 100 clusters
- fits of more than 8,000 rows

**Learned rules.** A rule that is chosen and scored on the same rows has a value that reads too
high, and the formula says nothing about bias. Every such fit, and the in-sample value of the optimal
rule, reads experimental at every size. A fit past the size that the studies ran, 6 columns on at
least 2,000 rows, says so beside that label. A yes-or-no outcome
must also have the 12.5 events per column.

**Other intervals.** A bootstrap interval, or a replicate variance that refits the learners, does not
read training residuals. No study measured those routes past the limit, so they also read
`experimental` there, without a stated direction. The intervals of the
[targeted missingness tilt](validation-methods.md#targeted-missingness-tilt) read the same residuals,
so on a fit past the limit they read descriptive at every nonzero $\gamma$, unless their own study ran
that width.

The limits of the
[omitted-variable bounds](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
read training residuals too, and those of the [E-value](validation-methods.md#e-value) do when the interval behind
them does. On a fit past the limit both read descriptive and name the width. The limits of an
in-sample learned rule are descriptive at any width, because no registry row covers them. The
regressions of a longitudinal fit are read [separately](#width-of-a-longitudinal-regression).

## Width of a longitudinal regression

An in-sample longitudinal fit (`n_folds=1`) runs several regressions, each on its own rows, and the
rows shrink as people leave a plan or drop out. So the [limit of .02](#width-of-an-in-sample-outcome-model)
applies to each regression that an estimate reads, on the rows that fitted it. An estimate past the
limit without a matching studied design reads `experimental`, and the reason names the visit, the plan and both counts. The estimate
and its interval do not change.

**Three-arm survival.** For the visit-3 Wald risk difference between the third and first treatment
levels (arms 2 and 0), in either direction, each separate visit-3 outcome regression for that
horizon can have up to 31 columns with at least 348 effective plan rows and 41 effective events
or non-events, whichever is fewer. Visit 1 has no exception. At visit 2 a regression past the
ordinary limit still needs at most 15 columns, 448 rows and 432.61 event units (about 108.2
effective minority events). See the [measured limits](method-evidence/point-treatment-survival.md#three-arm-width-limits).

**Size of the loss.** Take least squares at each node $t$ with $d_t$ columns on the $m_t$ rows that
still follow the plan, baseline covariates, known constant mechanisms and constant error variance
$\sigma^2$ at the last node $K$. Write $m_0 = n$.

- The coefficient error at node $K$ adds about $\frac{\sigma^2}{m_K}(1 - \frac{m_K}{n})\frac{r}{1-r}$ to
  the variance $\sigma^2/m_K$, with $r = d_K/m_K$.
- The influence curve reads training residuals whose mean square is $\sigma^2(1 - r)$. Part of what
  they lose returns through the spread of the first node's predictions.
- To first order the reported standard error over the sampling SD is
  $1 - \sum_t d_t(1/m_t - 1/m_{t-1})$, which is at least $1 - \max_t(d_t)/m_K$.

The losses therefore do not compound over nodes. `SDR` regresses a transformed outcome and has the
same sum. `tests/unit/test_design_width_longitudinal.py` computes both sides exactly in the errors
for `LTMLE` and `SDR` and matches the formula within .01 up to .10 column a row, and within .013 at .20.

**Events.** A regression of a binary target must also keep one column per
[12.5 effective events](#width-of-an-in-sample-outcome-model), or non-events where those are fewer.
At a node before the last the target is a later prediction, and $E$ sums those predictions.

A continuous outcome counts no events, because its scaled values would move with `q_bounds`. Nor
does an `SDR` node before the last, whose transformed target leaves $[0, 1]$. A categorical target
takes its rarest class. $E$ is read before a declared node bound rescales the target, so for a bound
with a positive lower end the count can be too large.

**The effective units.** Each entry is a Kish size of the observation weights.

| regression | $m$ |
| --- | --- |
| node $t$ of `LTMLE`, `SDR` or `SequentialGComputation` | the rows that follow the plan and stay observed through $t$. At a node with a policy, the rows whose treatment the policy can draw |
| node $t$ of `IPSI` | every row observed through $t$ |
| hazard at a visit | the rows at risk and observed there, over all plans. A later cause leaves out the rows that had an earlier cause's event |
| pooled hazard | the people, not the person-visits, because one person's residuals share one leverage |
| later hazards given an earlier history, in a hazard fit with covariates after baseline | the people on the plan who enter the next visit |
| each model of `ParametricGFormula` whose score enters its curve | the rows that fitted it, or the people when it pools visits |
| a learner with treatment-by-covariate terms | also the rows on the plan in its smallest combination of treatment levels, against the columns that vary within it |
| clusters | the clusters of those rows when the share that follows the plan and stays observed differs between clusters, or the plan is a policy. Otherwise the rows, and at most .20 columns per cluster |

An iterated mean of one cause reads that cause alone, and a hazard fit reads every cause. An
estimate at horizon $h$ reads visits $1$ to $h$, and the later hazards given an earlier history of
visits $1$ to $h - 1$. A contrast, a restricted mean, a working-model
coefficient and a band read every regression of their members, and the reason names the worst.
The counts of columns follow the rules above. The mechanisms, a cross-fitted fit, `SequentialIPW`
and a learner that is not a linear or GLM class are not counted.

**Studied designs past the limit.** Some registered cells ran and passed past the limit. Each such
design answers for fits of its support row with no more columns and no fewer units, for the kind of
interval the cell measured, at the cell's visit and horizon or later. It answers for nothing else: a
restricted mean that passed does not license the risks it averages, and a Wald interval that passed
does not license a percentile interval or a band. The row's `limits` say where a design for an early
or a shared regression rests on the calibration of a later estimate.

**What the study measured.** The [longitudinal width
study](method-evidence/in-sample-design-width-longitudinal.md) fitted 34 designs inside or at a limit,
with 20,000 or 40,000 samples each. Their intervals covered between .944 and .951, and the SE over the
sampling SD lay between .973 and 1.003. At .20 columns per person who follows the plan the ratio was
.818 to .857, lowest with three visits, and at .40 it was .576.

Ten of the designs were also fitted with 1 to 4 columns. Against those fits the estimated loss in the
SE over the sampling SD was at most 2.1%, and the joint 99% intervals reach 3.7%. No design read past
the loss declared for it before the run: 2% for eight designs, and 4% for the two whose residual
variance sits in few rows. Bands, percentile intervals and restricted means take the same limits by
the same argument, unmeasured.

**What the count does not see.** The bound on $K_v$ assumes that the residual variance is spread over
many rows. When a few uncertain rows hold most of it, theory puts the loss above what the count says.
Three kinds of design do this: covariates that nearly determine a common outcome, heavy weights on a
stratum of risk .6, and a state that most people keep from visit to visit. The study fitted one of
each at the edge of the rule. Against their fits with few columns they read .981, .979 and .991, and
no interval excludes the 2% that the count allows. Cross-fit such an outcome.

## Calibrated variance propensity

A point `TMLE` fit with `calibrate_propensity=True`, the default, reads its influence curve and its
arm counts at a calibrated propensity, and its point estimate does not change (X151-F18). For each arm $a$ the routine sorts the rows by the fitted $\hat g_a$ and fits a
weighted isotonic regression of $1(A = a)$ on that order. Adjacent blocks are pooled until each
holds at least `PROPENSITY_CALIBRATION_MIN_TREATED` rows with $A = a$ and positive weight (distinct
clusters on a clustered fit). On each level set $L$ the variance uses
$g^v_a = \tilde g_a \sum_{i \in L, A_i = a} (w_i/\tilde g_{a,i}) / \sum_{i \in L} w_i$, where
$\tilde g_a$ is the bounded fit that targeting reads. So $\sum_{i \in L} w_i 1(A_i = a)/g^v_{a,i}$
equals $\sum_{i \in L} w_i$: the inverse weights balance on every level set, and inside a level set
they keep the shape of $1/\tilde g_a$. The balance property of level sets is that of
[van der Laan et al.](../references.md#calibration-of-prediction-models); their estimator, which
targets with the calibrated weights, is a different one, and no theorem of theirs covers this
interval.

The reason is the shortfall above. In a large low-propensity region with few treated rows the
targeted estimate reweights those rows among themselves, so it reads the shape of $\hat g_a$ there
and not its level. The plug-in curve at $\hat g_a$ reads the level, which a penalized fit or the
`"auto"` bound pushes up, and the standard error falls short. The calibrated level is the one the
treated share in the level set supports.

Under `g_bounds="auto"` the calibrated values are not
clipped, apart from a cap just below one; a numeric bound clips them at its bounds as it clips
$\hat g_a$. The rescaling can lift a row whose fit is high in its level set to one or above, in a
level set whose rows are all in the arm and in a mixed one whose arm rows sit near one. The cap
gives such a row a smaller inverse weight than balance asks, so that level set's weights sum to
more than its weight mass and the curve is wider there, never narrower. A stratified fit
calibrates each stratum on its own rows, so the level sets balance inside every stratum whose
estimate the fit reports, and their union balances the whole sample.

The ATT and ATC calibrate a share of the pair on the rows of its two arms, $a$ and the reference
$r$. The share is that of the arm whose rows carry the weight: for the ATT of $a$ against $r$ it is
$\rho = \hat g_r / (\hat g_a + \hat g_r)$ against $1(A = r)$, with the minimum counted on the
reference rows, and for the ATC it is $\hat g_a / (\hat g_a + \hat g_r)$ against $1(A = a)$, with
the minimum counted on the rows of $a$. The carrying rows read the odds weight $1/\rho^v - 1$, which
sums over them, on every level set, to the other arm's weight mass.

No score was solved along the calibrated covariate, so its curve is shifted, by a constant times
each row's weight, to the sample mean of the curve at the fitted mechanism, which targeting solved.
On a fold-targeted fit the shift is made within each targeting fold, so the curve keeps the fold means
the canonical cross-validated curve carries.

A target registered in the `mean`,
`att` or `atc` group that builds its own curve from the context's submodel reads the calibrated
covariate before this shift; the built-in targets apply it, and a custom one applies it through
`TargetContext.aligned`.

`ParameterEstimate.propensity_calibration` records the calibration an estimate read, and
`to_frame()` carries `propensity_calibration_shift`, the variance at the calibrated propensity over
the variance at the fitted one, and `propensity_calibration_max_weight`, the largest calibrated
inverse weight on a row of its own arm times the `"auto"` bound, which is above one when the
weight passes the ceiling the auto bound allowed the fitted mechanism. A repeated fit records the
median ratio and the largest weight over its repeats.

A declared mechanism (`treatment_probabilities=`), a regime, policy, shift, incremental,
working-model, effect-modification, learned-rule or intermediate estimand, a continuous treatment,
the composite missing-data route, `DRTMLE`, `CTMLE`, `AdaptiveIPTW`, `RieszTMLE` and the marginal
sensitivity bounds, an AIPW estimator, read the fitted mechanism. The
marginal bounds still take the leverage factor and reference df of the reported estimate, which
read the calibrated counts. They also refuse an estimate that carries the `sparse_arm_plugin`
label, so a fit whose calibrated count falls under the floor has no marginal bounds, even where its
count at the fitted mechanism is above it.

### Where the interval gets narrower

The calibration can also shorten an interval. Out-of-fold noise in a fitted propensity scatters the
inverse weights, and the standard error at the fitted propensity is then far too long. The level
sets average that noise out. One unregistered simulation has n = 600 and 30 covariates, of which 28
are noise:

| propensity learner | SE over SD, fitted | SE over SD, calibrated | coverage, fitted | coverage, calibrated |
| --- | --- | --- | --- | --- |
| logistic regression | 1.22 | 0.95 | 0.975 | 0.934 |
| boosting | 2.01 | 0.93 | 1.000 | 0.921 |

So the calibrated standard error is about 5% to 7% short there. The probe behind the
[learner-choice example](../examples/learner-choice.ipynb) reads 0.92 and 0.93 of the SD for two
boosted fits with 20 noise covariates. No registered study measures this shortfall, which runs from
about 2% to 8% over the designs read so far. The registered study gates one law with 30 noise
covariates at n = 8,000, and none at a sample this small.

### Why DR-TMLE does not calibrate

The influence curve of [DR-TMLE](dr-tmle/theorem.md#the-objects) subtracts a mechanism correction
with weight $\hat g_{r,2}/\hat g_{r,1}$. Where $\hat g$ varies with $\bar Q$ alone,
$1/\hat g - g_{r,2}/g_{r,1} = 1/g_{r,1}$, so that correction already repairs the level of a wrong
propensity. A calibrated main term would repair it a second time. With a wrong propensity and a
right outcome model on an exact law, the standard deviation of the curve equals that of the
efficient influence function at the fitted propensity. At the calibrated one it is 1.010 of it for
the treated mean, 0.884 for the control mean and 0.956 for the ATE. An unregistered simulation of
another law with a wrong propensity, at n = 2,000 with a five-level covariate, covers the treated
mean 0.945 at the fitted propensity and 0.914 at the calibrated one.
`tests/unit/test_influence_gateaux_drtmle.py` holds the identity at the library default.

This holds for every guard: `DRTMLE(guard=())`, which solves the plain TMLE's equations, does not
calibrate either, and equals `TMLE` with `calibrate_propensity=False`. `DRTMLE` keeps the arm
leverage factor, the floors and the labels, all read at its own propensity.
So the shortfall that the calibration answers in `TMLE` still occurs in a `DRTMLE` fit with few
treated rows in a large low-propensity region.

The reported `DRTMLE` cell of `sparse-arm-support` has 800 fits on the 120-stratum law. The interval
covers 0.935 for the treated mean (99% binomial interval 0.909 to 0.955) and 0.956 for the ATE
(0.934 to 0.973). The median standard error is 0.84 and 0.87 of the spread of the estimates. The
mean one is 1.11 and 1.34, because the largest are four to five times the median.

At its own propensity the arm's count is high, so the
`sparse_arm_plugin` label marked only 1 of the 800 fits. A `DRTMLE` interval on such data can
therefore run short without a label. Roadmap item
[F44](../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor) holds the
open work.

### Settings and evidence

The missingness tilt and the truncation sweep read the calibrated propensity, so each reproduces
the reported interval at the fit's own setting. The minimum row count is 20. A development
selection chose it from 1, 5, 10 and 20: every candidate met its coverage and SE/SD
bars, and 20 gave the narrowest interval. The registered `sparse-arm-support` study runs at 20
([Arm leverage correction](#arm-leverage-correction)).

## Covariance rules

Each `ParameterEstimate` declares a `covariance_rule`. `result.covariance()` and
`result.contrast()` apply that rule to the influence curves at every selection size. A contrast
inherits the rule of its inputs.

| rule | declared by | covariance entry $(j,k)$ | stored `variance` |
| --- | --- | --- | --- |
| `"centered"` | every estimate except the ones below. This is the default | the sample covariance of the curves above, at the observation or cluster unit | the same centered value, except on a repeated fit |
| `"second_moment"` | the stacked cross-fitted missing-outcome `NaturalCourseMean`, requested alone, and the adaptive TMLE with `form="pooled"` | $n^{-2}\sum_i D_{ij}D_{ik}$, the raw second moment | the same raw second moment |
| `"fold_evaluated"` | every fold-evaluated estimate (`cv_evaluation=True`, the stratum mixtures of a stratified fold-evaluated fit) and the adaptive TMLE with `form="cv"` | rows: $n^{-2}\sum_i \phi_{ij}\phi_{ik}$ on the stored curves $\phi$, which carry the $n/(Vn_v)$ fold weights; clusters: the leveraged matrix of [unequal cluster sizes](#unequal-cluster-sizes) in each validation fold, summed over the folds, which is $n^{-2}\sum_v J_v\widehat{\mathrm{cov}}(S_{v\cdot})$ at equal cluster masses; adaptive TMLE: $n^{-1}V^{-1}\sum_v\widehat{\mathrm{cov}}_v(D_v)$, centered within each fold | the same cross-validated value |

The stacked natural-course estimator reports $P_nD^2/n$ as its variance. Its curve has mean zero to
targeting tolerance, for two reasons:

| step | what it gives |
| --- | --- |
| the pooled fluctuation solves $P_n[\Delta\{Y-m^\star(X)\}/\pi(X)]=0$ | the residual term of $D$ has sample mean zero |
| the point estimate is $\hat\psi=P_n m^\star(X)$ | the plug-in term $m^\star(X)-\hat\psi$ has sample mean zero |

Here $m^\star$ is the targeted outcome prediction and $\pi$ is the response prediction, each from
the fold that holds the row. The centered rule gives the variance
$\{n(n-1)\}^{-1}\sum_i(D_i-\bar D)^2$. On a mean-zero curve, $P_nD^2/n$ equals that variance
times $(n-1)/n$. The two rules therefore have the same limit and differ only by that factor. The
registered [stacked study](method-evidence/stacked-missing-outcome-natural-course-cvtmle.md)
validates the second-moment rule, and its R `tmle` comparator reports the centered rule.
`tests/unit/test_natural_course_crossfit.py::test_the_stacked_curve_is_mean_zero_so_the_rules_differ_by_n_minus_one_over_n`
checks the zero mean and the factor at two and three folds. A stacked fit that reports
`ey_obs` beside arm targets declares the centered rule for every estimate, so one fit never mixes
the two rules ([CV-TMLE](cv-tmle.md#missing-outcome-natural-course-mean)).

The [point-treatment reference](point-treatment-tmle.md#missing-outcomes-and-controlled-direct-effects)
defines the curve. The estimator is scalar, so its rule applies to a one-name `covariance()` and
to a one-input smooth contrast.

A [learned regimen](longitudinal-tmle.md#learned-regimens) uses the same
`fold_covariance` record with fold weights $n_v/n$. It refits the mechanism and the
recursion along with the rules. A smooth contrast multiplies its addition by the
squared derivative. Score tolerances use only the curve variance.

A cross-fitted [learned rule](point-treatment-tmle.md#learned-rules) adds the covariance between the
folds to each rule of the table. The joint matrix adds the positive part (negative eigenvalues set
to 0) of

$$
C_{jk} = \sum_{u \ne v} \omega_v T^j_{vu}\,\omega_u T^k_{uv},
$$

averaged over the splits first. For one estimate, also beside known regimes, that is $\max(0, C)$,
and the diagonal is the stored variance. With several learned values, such as two strata or two
levels of an intermediate, a diagonal entry can exceed the stored variance and depends on which
estimates are selected, so read `std_error` for one estimate.

A variance read from the matrix is
never below the one that `contrast()` reports, because `contrast()` combines the $T$ first and
clips once. One selection is an exception. Where the learned rule gave every row the arm of a known
regime, their difference is 0 and the matrix holds no covariance for it. The sum of that difference
and the known regime's value is the learned value again, and `contrast()` reports that value's own,
larger variance.

The MOVER interval of a difference reads the full variance of both means and of the
difference. Estimates whose rules come from different folds are refused.
`tests/unit/test_learned_rule_fold_covariance.py` checks each statement.

Result methods pass the fit's cluster codes to the helpers in `cleverly.inference.results`.
When calling a covariance, contrast, transform, median or derived bootstrap helper directly,
pass `cluster=result.data.cluster` if any selected estimate records `n_clusters < n`.
The count alone cannot identify which rows to sum within each cluster. Omitting the codes
raises `ValueError` even for a stored scalar variance or a percentile interval. The check
includes each draw's inputs and callback result in `median_derived` and any supplied
`derived` estimate in `derived_bootstrap`.

Seven selections are refused. The six helper selections raise `ValueError`, and
`simultaneous_bands` raises `CapabilityError`. No fit's own operations produce any of these
inputs. The only
`"second_moment"` estimate is scalar, its fit refuses clusters and `repeats` above one, and a fit
builds bands only
over two or more estimates. A direct call to `simultaneous_bands` can still receive that estimate.

| function | selection | reason |
| --- | --- | --- |
| `covariance()`, `contrast()`, and the helpers in `cleverly.inference.results` | estimates that declare different rules | no derivation here supplies the cross-covariance between a centered curve and a raw second moment |
| the same helpers | a `"second_moment"` estimate on a clustered result | the raw second-moment rule is defined for independent rows only |
| the same helpers, and `make_estimate` | `"fold_evaluated"` estimates on a clustered result without their validation partition, or on different partitions | the clustered matrix sums each validation fold's cluster covariance, so it needs the one partition of the fit |
| `make_estimate` in `cleverly.inference.influence` | `covariance_rule="second_moment"` with clusters | the same reason |
| `median_estimates` in `cleverly.inference.influence` | repeats whose estimates declare different rules | a median over draws needs one rule |
| `median_estimates` in `cleverly.inference.influence` | repeats whose estimates declare different transforms | a median over draws needs one inference scale |
| `simultaneous_bands` | any `"second_moment"` estimate | the multiplier draws center each influence curve. Centering matches the raw second moment only on a mean-zero curve, and `simultaneous_bands` does not check the mean |

A fold-evaluated fit, with `cv_evaluation=True`, stores the cross-validated variance from
uncentered fold second moments, or from centered fold cluster variances with `id=`
([CV-TMLE](cv-tmle.md#the-algorithm-as-implemented)), and declares `"fold_evaluated"`, so the
covariance diagonal and the variance of a contrast are read from the same matrix. On a clustered
fit each estimate carries the fit's validation partition (`ParameterEstimate.partition`), which
the cluster form reads.

Inside each validation fold, a clustered estimate reads its own centring mass on the fold's rows
([unequal cluster sizes](#unequal-cluster-sizes)). Its stored variance, `covariance()` and a contrast
share the per-cluster terms this gives. The [cluster mass check](cv-tmle.md#clusters-of-unequal-mass)
covers both conditional forms, including the declared probabilities under `"known_score"`.
Unequal masses can still occur for a learned rule or in the fold-evaluated diagnostic
of a stacked fit with `targeting_scheme="fold"`.
`tests/unit/test_cluster_centring.py` checks each against a jackknife inside each fold.

The skew-widened t of an unclustered fold-evaluated estimate reads its
curve uncentered, as for `"second_moment"`; the stored curves have mean zero to rounding. The
adaptive TMLE's cv form reads the terms its variance sums: each row's deviation from its fold's
mean, scaled by $\sqrt{n/(V n_v)}$.
`tests/unit/test_cv_targeting.py::TestTheFoldEvaluatedCovarianceRule` and
`TestTheClusteredFoldEvaluatedCovariance` check the diagonal against the stored variance, and a
difference of the arm means against the stored effect, with and without clusters.
`tests/unit/test_inference.py::TestTheCovarianceRule` checks the rules, contrast inheritance, and
the refusals.

A simultaneous band over fold-evaluated estimates scales each one by its stored standard error and
draws its multipliers over the curves centered at their overall mean (over cluster sums with
`id=`). The fold means of those sums vanish only asymptotically, so on a clustered fit the band's
joint correlation is the centered one, not the fold-wise matrix, as it was before the
fold-evaluated rule. A learned-rule fit of several splits stores the mean of the split curves, so both
read that curve under its split's rule, as on one split
([the mean over splits](point-treatment-tmle.md#learned-rules)).

A repeated fit, point-treatment or longitudinal, keeps each draw's estimates and gives both.
`contrast()` runs in every draw and then takes the median
rule on its inference scale. `covariance(names)` returns the matrix rule of Chernozhukov et al.
(2018, equation (3.14)) for the selected names. The draw that this rule picks depends on the
selection. So an entry can differ between two selections that share a name, and from the reported
variance. A one-name call equals the reported variance exactly. The table states which number each
consumer reads.

| consumer | variance it reads |
| --- | --- |
| `result[name]`, `ci`, `summary()`, `to_frame()` | the per-name median rule |
| in-fit contrasts, `contrast()`, `ratio()`, `rmst()`, `rmtl()`, `incidence_total()` | the per-name median rule on the derived value, computed per draw |
| the simultaneous band | the per-name standard error, times the median of the per-draw critical values |
| a Wald test over several names | `covariance(names)` |

[Repeated fold draws](longitudinal-tmle.md#repeated-fold-draws) gives the rule and its argument.

## Inference status

Each `ParameterEstimate` declares an `inference` status. The status says whether `cleverly`
supplies inference for the estimate. Every status except `"influence_curve"` is a labelled status.
A record in `cleverly._inference_status.STATUS_RECORDS` sets the `interval` of a labelled status to
`"shown"` or `"withheld"`. `supplies_inference` is `True` for `"influence_curve"` and for a shown
status. A shown status returns the plug-in interval and the estimate carries the label
`experimental`. A withheld status raises `CapabilityError`, and the estimate keeps its point value.

| status | declared by | `std_error`, `ci`, and `pvalue` | `summary()` column | reopened by |
| --- | --- | --- | --- | --- |
| `"influence_curve"` | every estimate except the ones below. This is the constructor default. It includes a per-arm `CTMLE` fit that `per_arm_parametric_support` admits | return the values on this page | `std. error` | not applicable |
| `"working_mechanism_plugin"` | a `CTMLE` fit with `strategy="greedy"`, `"ordered"`, `"discrete"`, `"lasso"`, or `"learners"`. A `discrete` fit with one declared candidate, equal to the set the treatment mechanism reads, takes the TMLE status instead. That set is the full adjustment set, or the `treatment_adjustment=` subset. `patience=` leaves the status unchanged. A `learners` fit with an empty declared list does the same. A `"derivative"` fit (C-TMLE0) selects nothing and takes the TMLE status. [Collaborative TMLE](collaborative-tmle.md) gives the reason | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F18](../roadmap.md#f18-selector-path-c-tmle-inference) |
| `"generated_design_plugin"` | every `CTMLE` fit with `strategy="oat"` that `per_arm_parametric_support` refuses, of either `oat_design=`. This includes a fit with `strata=`, `delta=` or `treatment_delta=`, a fit with a scikit-learn learner, and a fit that requests one arm mean outside the admitted set. [Collaborative TMLE](collaborative-tmle.md#the-applied-revert) gives the reason | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F19](../roadmap.md#f19-outcome-adaptive-c-tmle-generated-design-inference) |
| `"estimated_mechanism_plugin"` | an `AdaptiveIPTW` fit with an estimated treatment or missingness mechanism in any reported key. A key has a known mechanism only on complete data that declares the treatment probabilities. A complete-data natural-course mean alone reads no key and keeps `"influence_curve"`. Theorem 1 of van der Laan (2012), WP302, then needs a term that is linear in the mechanism error to vanish, and no fit can check it. [When an interval is reported](adaptive-iptw.md#when-an-interval-is-reported) gives the derivation, and a user fits the known-mechanism keys on their own to get their intervals | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [X36](../roadmap.md#x36-projected-variance-for-adaptiveiptw-with-a-declared-parametric-mechanism) |
| `"reduced_regression_plugin"` | a `DRTMLE` fit of a conditional contrast's projection, or of any target of a replicate design (`replicates=`), with a non-empty `guard` and an estimated treatment mechanism. For each basis term the remainder keeps the conditioning term of the reduced regressions, which is linear in the mechanism error and which no fit can check. A declared mechanism (`treatment_probabilities=`) removes it, and that fit keeps `"influence_curve"`. [The conditioning terms are linear in one error](dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error) gives the scalar term, which holds per basis term with the weight inside | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F5](../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions) |
| `"estimated_weight_plugin"` | a `DRTMLE` fit with a non-empty effective guard and varying weights declared estimated (`weights_estimated=True`). A fit with `guard=()` keeps `"influence_curve"`. Constant weights fit the unweighted estimator, so they keep it too. A per-arm `CTMLE` fit that `per_arm_parametric_support` admits takes it too with weights declared estimated, because its stacked curve conditions on the weights. That curve equals the fixed-weight curve, and no registered cell measures estimated weights. A `SequentialGComputation` or `SequentialIPW` fit with weights declared estimated takes it too, for the same reason. A `StructuralNestedMean` fit with weights declared estimated takes it too. An `AdaptiveIPTW` fit with a known treatment mechanism and weights declared estimated takes it too, because its curve rests on the reduced regression of the weighted law and holds the weights fixed. [DR-TMLE supported estimands](dr-tmle/supported-estimands.md#refused-by-name) gives the reason | shown: return the plug-in values under the experimental label. The interval conditions on the weights | `std. error` |  [X50](../roadmap.md#x50-further-dr-tmle-compositions) |
| `"unseen_history_plugin"` | a longitudinal estimate whose policy or odds tilt sends units to a treatment level that no unit following the plan received after the same earlier treatments, where an error of one outcome standard deviation in those histories could move it by at least half its standard error (where a node had no event, a standard error [without the whole supplement](longitudinal-tmle.md#histories-that-no-unit-has)). Each mean, contrast, ratio, restricted mean and working-model coefficient is judged by its own shift. The other parameters of the fit keep their status. [Histories that no unit has](longitudinal-tmle.md#histories-that-no-unit-has) gives the rule | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F46](../roadmap.md#f46-inference-for-histories-that-no-unit-has) |
| `"trimmed_ratio_plugin"` | an `LTMLE` or `SDR` fit with `ratio_trim=`, on either survival model, whose trim moves a positive per-node density ratio of any regimen. A trim that moves no ratio keeps the fit status. [Ratio trimming](longitudinal-tmle.md#ratio-trimming) gives the reason | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F30](../roadmap.md#f30-inference-after-quantile-ratio-trimming) |
| `"truncated_cumulative_plugin"` | an `LTMLE` or `SDR` fit, on either survival model, or a `SurvivalDRTMLE(guard=())` fit, whose bound ratio (`estimate.bound_ratio`) is below 0.95 while its omission reach (`estimate.omission_reach`) is at least 0.65, so that the cumulative bound (`g_bounds=`) leaves too much out, or a plan estimate which, under `g_bounds="auto"`, admits a cumulative probability below 0.01 while a few rows carry the influence curve (relative SD of the variance above 0.125). A contrast has its own ratio and reach and also takes the status of a regimen it reads. [Finite-sample choices](longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm) gives the reason | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F33](../roadmap.md#f33-other-intervention-and-design-compositions) |
| `"adaptive_baseline_plugin"` | a `SequentialGComputation`, `SequentialIPW` or `ParametricGFormula` fit that reads a model fitted by a learner other than `GLM`. A g-computation fit reads its outcome regressions, an IPW fit reads its treatment and censoring models, and a parametric g-formula fit reads its covariate, outcome, hazard and natural-treatment models. [Sequential baselines](sequential-baselines.md#inference) and [parametric g-formula](parametric-gformula.md#status) give the reason. A `StructuralNestedMean` fit with `n_folds=1` and a learner other than `GLM` takes it too. [Structural dynamic effects](structural-dynamic-effects.md#status) gives the reason | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | none; fit `LTMLE` or `SDR` |
| `"no_cluster_variance_plugin"` | a `TMLE`, `DRTMLE`, `AdaptiveIPTW` or `CTMLE(strategy="derivative")` fit with `id=` and fewer than 3 effective clusters $K$ in the fit or one reported baseline stratum, or an `LTMLE` fit with fewer than 3. A Student t reference with $K - 2$ degrees of freedom has none left. [Clusters](#clusters) gives the reason | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"few_deciding_units_plugin"` | an estimate that fewer than 3 clusters decide (rows, on data without clusters, and sampling units under replicate weights), although the fit holds more: a coefficient, contrast, curve point or fitted level of a projection or a working model, such as one whose feature is on in two rows, and an estimate of a `StructuralNestedMean` fit. An estimate with more than 1% of its variance in directions that one unit alone sets takes it too, and so does one that reads a cell where no row received one of the arms, or a risk row of a [score assessment](conditional-effects.md#external-scores) that such a cell could move by more than 0.25 standard errors, or one of a longitudinal working model that only cells with one outcome value set. Under `targeting_scheme="fold"` a working model takes it for every coefficient when a [validation fold holds no row of positive weight](msm-projections.md#a-validation-fold-without-the-feature). An estimate of a projection or a working model takes it when rows of [one outcome value](#rows-of-one-outcome-value) would hold more than 10% of its variance. An estimate of a `StructuralNestedMean` fit takes it with fewer than half an event behind it, or with more than 10% of its variance in cells whose outcome never varies ([rare events](structural-dynamic-effects.md#rare-events-and-constant-cells)). A parameter status: the other estimates of the fit keep their status and their intervals. [Leverage of a projection coefficient](#leverage-of-a-projection-coefficient) and [deciding units of a structural model](structural-dynamic-effects.md#deciding-rows-and-clusters) give the counts | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"few_cluster_plugin"` | a `TMLE`, `DRTMLE`, `AdaptiveIPTW` or `CTMLE(strategy="derivative")` fit with `id=`, or a longitudinal fit, with 3 effective clusters $K$ (rounded), in the fit or one reported baseline stratum, up to one below the fit's interval floor, or above it where one cluster dominates ($I>1.07$). A measured family's floor is the count from which its measured contrast passes. Every other fit takes 10 (point treatment) or 20 (longitudinal). [Clusters](#clusters) gives the floors and the reason | shown: return the plug-in values on the Student t reference of [Clusters](#clusters), with at most $\max(K_{df}-2,1)$ degrees of freedom, under the experimental label | `std. error` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"unmeasured_estimand_plugin"` | an estimate of a measured fit family for which no study sets an interval floor below 40 clusters, on a fit whose rounded effective count of clusters is at least the family's floor and below 40: its kind has no entry, its entry was measured before a change of its interval, its magnitude, follow share or panel lies outside the measured ones, or it was derived after the fit. A study at one cluster count sets no floor. The estimate records the reason in `estimand_floor_reasons`. [Clusters](#clusters) gives the rule | shown: return the plug-in values on the Student t reference of [Clusters](#clusters), with at most $\max(K_{df}-2,1)$ degrees of freedom, under the experimental label | `std. error` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"few_cluster_estimand_plugin"` | an estimate of a measured fit family, on a fit that reads at least the family's floor but fewer than the estimate's own floor: the entry of its kind in `POINT_ESTIMAND_FLOORS` or `LONGITUDINAL_ESTIMAND_FLOORS`. A parameter status: the measured contrast of the same fit keeps the ordinary status. [Clusters](#clusters) gives the reason | shown: return the plug-in values on the Student t reference of [Clusters](#clusters), with at most $\max(K_{df}-2,1)$ degrees of freedom, under the experimental label | `std. error` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"low_dose_support_plugin"` | a `DoseResponseTMLE` pair whose clever covariate has a node Kish effective size below the declaration's `support_floor` (default 60). The pair stays in the simultaneous band. [Support](dose-response.md#support) gives the reason | shown: return the influence-curve values under the experimental label | `std. error` | [X95](../roadmap.md#x95-dose-response-intervals-below-the-support-floor) |
| `"sparse_arm_plugin"` | an estimate of an unclustered or clustered cross-fitted `TMLE` arm mean or contrast whose arm-variance count $c_{\mathrm{lab}}$, the Kish count of the squared inverse-propensity weights of an arm it reads, is below `ARM_SUPPORT_FLOOR` (20), or below `ARM_SUPPORT_FLOOR_IN_SAMPLE` (160) for a fit without cross-fitting. The estimate keeps the leverage-corrected interval of [Arm leverage correction](#arm-leverage-correction). An estimate at or above the floor takes the label too when one row or cluster holds more than half an arm's variance share. An estimate that is not an arm mean or contrast takes the label below its fit's floor, where the value of a treatment rule on a cross-fitted fit counts all rows that follow the rule, and a longitudinal estimate below 20. Of these only the coefficients of a projection or a working model carry a correction. Such a coefficient also takes the label when fewer than 24 rows decide it on a cross-fitted fit, or a count that rounds below 40 on an in-sample one ([its count](#leverage-of-a-projection-coefficient)). So does an estimate of a `StructuralNestedMean` fit with a binary outcome or unequal weights, and one with 1% to 10% of its variance in cells whose outcome never varies ([rare events](structural-dynamic-effects.md#rare-events-and-constant-cells)). A fit without an arm propensity takes it with no count. The estimate stays in the simultaneous band, which then takes the label too | shown: return the reported values, leverage-corrected where the correction applies, under the experimental label | `std. error` | [F44](../roadmap.md#f44-inverse-propensity-arm-intervals-below-the-support-floor) |
| `"constant_node_plugin"` | a single outcome within a scored treatment level of a varying node without full zero-event path coverage, unresolved coefficient support, or a longitudinal parameter that reads a constant final outcome or whose recursion read a constant 0 or 1 on the fitted rows with positive observation weight, such as a horizon at a grid node with no event among the regimen's followers at risk, on a fit outside the reach of the boundary-node supplement (SDR, IPSI, the IPW and g-formula baselines, repeated fold draws, `variance="policy_weighted"` and the other kinds [A node with no event](longitudinal-tmle.md#a-node-with-no-event) lists), and every contrast or restricted mean that reads it except [a fully adjusted pair](#a-difference-with-a-constant-treatment-level). An `LTMLE` iterated-mean or hazard fit, or a `SurvivalDRTMLE(guard=())` fit, inside the reach keeps its status and adds a variance that bounds the error the node can hide. The simultaneous band leaves it out. The other parameters of the fit keep their status. Outside the supplement's reach this includes a hazard risk at a follower limit. | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F31](../roadmap.md#f31-inference-at-a-boundary-node-estimate) |
| `"stack_failure_plugin"` | an estimate of an admitted per-arm `CTMLE` fit whose arm stack failed on the sample. The arm mean of a sound arm keeps its status. The fit emits a `DataWarning` that names the arm and the failed condition. [Parametric per-arm intervals](collaborative-tmle.md#parametric-per-arm-intervals) gives the three conditions | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [X58](../roadmap.md#x58-per-arm-outcome-adaptive-c-tmle-intervals-with-a-parametric-outcome) |
| `"jackknife_refit_plugin"` | an estimate of a fit with `cluster_variance="jackknife"` whose leave-one-cluster-out refit raised or withheld that estimate's interval on at least one cluster. The fit emits a `DataWarning` that names each cluster and what happened, and the estimate's jackknife record lists them. The other estimates keep their status. [Cluster jackknife](#cluster-jackknife) gives the construction | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"replicate_refit_plugin"` | an estimate of a fit with `replicate_variance="refit"` whose refit under at least one replicate column raised or withheld that estimate's interval. No replicate is dropped, because dropping one breaks the balance of BRR and Fay and the one-deletion-per-PSU structure of a jackknife. The fit emits a `DataWarning` that names each column. [Replicate weights](#replicate-weights) gives the construction | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"replicate_refit_floor_plugin"` | an estimate of an in-sample `TMLE` fit with `replicate_variance="refit"` whose own design df, over the rows its curve reads, is below `REPLICATE_DF_FLOOR` (15). The data preflight refuses a design or baseline stratum below the floor, so this is the backstop for an estimate on fewer rows | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"concentrated_psu_plugin"` | an estimate of a replicate-weight fit (`replicates=`) whose PSUs, among the rows its curve reads, differ in weight mass and amount to fewer effective PSUs $\lfloor K+0.5\rfloor$ than the default interval floor of the fit's kind (10 point, 20 longitudinal). [Replicate weights](replicate-weights.md#conditions) gives the reason | shown: return the replicate values on the design degrees of freedom, under the experimental label | `std. error` | [F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) |
| `"constant_arm_cell_plugin"` | an estimate of any outcome from `TMLE`, `DRTMLE`, `CTMLE` or another point-treatment TMLE-family fit with a discrete treatment, an arm mean or a mean under a regime, learned rule, IPSI tilt, policy or risk-ratio tilt, that reads a treatment arm holding a single observed outcome value (among positive-weight rows with nonzero density or ratio for that code) in the stratum the estimate reads, and every contrast or ratio that reads it except [a fully adjusted pair](#a-difference-with-a-constant-treatment-level), `rr`, `or` and `paf` included. A working-model or projection coefficient of such a fit reads every arm and takes it too, and a coefficient of a model saturated over its arm-by-modifier cells also takes it when a cell it reads holds one outcome value. The fit builds no simultaneous band. The other estimates keep their status. [Small-sample scale](#small-sample-scale) gives the reason | raise `CapabilityError` with the reason of the status. `plugin_interval` is `(nan, nan)` and no p-value is computed | `plug-in SE (diagnostic)` | [F41](../roadmap.md#f41-intervals-for-a-constant-arm-cell-or-an-estimate-on-its-bound) |
| `"separated_score_plugin"` | an estimate whose own score column has no finite solution in a logistic targeting step, and every contrast or ratio that reads it. The rows that a combination of arms, strata or design columns separates leave the coefficient of that column open. With fold-specific steps, one such fold is enough. An estimate whose column the other rows fix keeps its status, and the result reads experimental. The fit builds no simultaneous band. [Small-sample scale](#small-sample-scale) gives the reason. A declared hazard bound that excludes the follower limit also gives this status, unless a higher-priority status applies. | raise `CapabilityError` with the reason of the status. `plugin_interval` is `(nan, nan)` and no p-value is computed | `plug-in SE (diagnostic)` | [F41](../roadmap.md#f41-intervals-for-a-constant-arm-cell-or-an-estimate-on-its-bound) |
| `"out_of_range_plugin"` | an estimate of a mean or a difference of a yes/no outcome, clustered or not, whose value lies on or outside the range the parameter can take, `(0, 1)` or `(-1, 1)` in float arithmetic, and every contrast or ratio that reads it. A constant arm cell takes precedence. The estimate stays in a band with `band_scale="identity"`. [Small-sample scale](#small-sample-scale) gives the reason. This includes a hazard risk of zero or one at a follower limit within the supplement's reach. | raise `CapabilityError` with the reason of the status. `plugin_interval` is `(nan, nan)` and no p-value is computed | `plug-in SE (diagnostic)` | [F41](../roadmap.md#f41-intervals-for-a-constant-arm-cell-or-an-estimate-on-its-bound) |
| `"riesz_fixed_dictionary_plugin"` | a solved `RieszTMLEMethod` fit with a `fixed` dictionary at any `DirectRiesz` stage. This includes every user `Sieve`, since the basis limits cap even a growing schedule. The dictionary may fail to approximate the required weights, leaving a term linear in the outcome regression error. The point estimate remains available. Use `plugin_std_error` and `plugin_interval` only as diagnostics. See the [projection argument](riesz-tmle.md#remainder-and-the-support-condition) | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [R2](../roadmap.md#r2-evidence-gated-riesz-catalog-expansion) |
| `"riesz_score_unsolved"` | a `RieszTMLEMethod` fit whose fluctuation stopped before it solved a stage's score equation, or whose `DirectRiesz` minimum-distance solve at the chosen penalty reached its sweep limit (a penalty-search solve at the limit only warns). The stored curve then has a nonzero mean, or reads a representer that is not the minimizer, and the estimate is not the solved one. The fit's warning names the stage and the solver's failure | raise `CapabilityError` with the reason of the status | `plug-in SE (diagnostic)` | [R2](../roadmap.md#r2-evidence-gated-riesz-catalog-expansion) |
| `"working_model_projection"` | every `AdaptiveTMLEMethod` fit (`method="atmle"`) of `TrialATE` on a `TrialWithExternalData` design. The interval covers the projection of the trial effect onto the working models the fit selected. It covers the trial effect itself only under the oracle-approximation condition of arXiv:2405.07186v2, Theorem 1, which no data check confirms | shown: return the values from the influence curve of the projection, under the experimental label | `std. error` | [F40](../roadmap.md#f40-adaptive-tmle-the-oracle-approximation-condition-and-the-underived-scope) |

A `TMLE` or `DRTMLE` fit with `treatment_adjustment=` keeps `"influence_curve"`. The interval is
claimed only under the declared restriction, and every fit on the design prints it. A declared
`stopping=` rule keeps the status too. It leaves a score residual $r_n$, and the interval adds
$\lvert r_n\rvert$ to its half-width on the scale it is built on, so it keeps its level whatever
the residual's dependence on the error. The p-value inverts that interval.
"The interval under a declared rule" in [stopping rules](point-treatment-tmle.md#stopping-rules-step-bound-and-best-iterate)
gives the derivation.

At every status, `plugin_std_error` and `plugin_interval` return the plug-in spread of the
reported curve. On `"influence_curve"` they return the numbers of `std_error` and `ci` under names
that claim no coverage, the widening of a declared stopping rule included. On a non-inferential
status they return a diagnostic.

One table in `cleverly._inference_status`, `STATUS_RECORDS`, holds the texts of each
non-inferential status. The refusal, the `summary()` paragraph, the assessment note, and the
E-value row each read that table. `tests/unit/test_inference_status_registry.py` checks that the
table, the `InferenceStatus` type, and the rows above list the same statuses.

A fit has one fit status. `TMLEResult.inference_status` and `LongitudinalResult.inference_status`
return it. The estimator decides the fit status from its configuration and the prepared data. The
one fitted quantity it reads is the trimmed share of a `ratio_trim=` fit.

When more than one labelled status applies, `precedent_status` in `cleverly._inference_status`
picks one in two tiers. The first withheld status in table order wins. When none is withheld, the
first shown status wins. A fit that loses its interval for one reason therefore never regains it for another.
`tests/unit/test_inference_status_registry.py` pins the table order and the two tiers.

A [sum of longitudinal incidences](longitudinal-tmle.md#when-every-follower-has-had-an-event)
can take `constant_node_plugin` even if every cause supplies inference. The point, curve
and diagnostic spread remain available. The decision uses the reported function's slopes
before any change of inference scale.

For an SDR or IPSI [survival projection](longitudinal-tmle.md#a-node-with-no-event),
a coefficient that uses a regression fixed at either endpoint takes `constant_node_plugin`
unless another withholding reason takes precedence. The optional `event_free_visits`
column records both endpoints. A target of one before the horizon can come from a later
visit at which everyone still following the plan had the event.
The estimate keeps its variance and diagnostic reference. Read `plugin_std_err`,
`plugin_interval_lower` and `plugin_interval_upper` as diagnostics only. The exception
for an adjusted pair of means cannot restore a coefficient interval.

A parameter status can sit beside the fit status on some estimates.
`cleverly._inference_status.PARAMETER_STATUSES` lists them. A longitudinal fit outside the reach of the boundary-node supplement stamps
`"constant_node_plugin"` on a parameter whose recursion read a constant node regression, which is
a fitted quantity. `CTMLE` stamps `"stack_failure_plugin"` on each
estimate that reads a failed arm stack. The point estimate builder stamps
`"constant_arm_cell_plugin"` or `"out_of_range_plugin"`, and a fit whose targeting step has no finite
solution stamps `"separated_score_plugin"` ([Small-sample scale](#small-sample-scale)).
A `TMLE` report stamps `"sparse_arm_plugin"` on an arm estimate below the arm support floor
([Arm leverage correction](#arm-leverage-correction)), and `TMLE`, `LTMLE`, `SDR`, `IPSI` and
`BlipProjection` stamp `"sparse_arm_plugin"` or `"few_deciding_units_plugin"` on a coefficient that
few units or [rows of one outcome value](#rows-of-one-outcome-value) decide.
`StructuralNestedMean` stamps either on an estimate that few units or
[rare events](structural-dynamic-effects.md#rare-events-and-constant-cells) decide.
The other estimates keep the fit status, so read each
estimate's `supplies_inference` before its `std_error`, `ci` or `pvalue`. The result's
`inference_status` stays the fit status unless every estimate carries the parameter status.

`summary()` prints a row with a withheld status with a `*` after its name, its estimate, and a
`-` in the `std. error`, interval and `p-value` cells. A note below the table names those rows,
gives the plain reason of their status, and lists each row's `plug-in SE (diagnostic)`. When no
row supplies inference, the table prints the plug-in spread in a `plug-in SE (diagnostic)` column
and no interval or p-value column.

A report that publishes a spread names its columns through `spread_name` in
`cleverly.inference.influence`. On a non-inferential status, `to_frame()` emits `inference`,
`plugin_std_err`, `plugin_interval_lower`, and `plugin_interval_upper` in place of `std_err`,
`ci_lower`, and `ci_upper`. It emits no `p_value`. `ParameterEstimate.spread_columns()` returns
those columns under the name that fits the status. The table below gives the other reports that
rename a number on a non-inferential status.

| report | inferential name | name on a non-inferential status |
| --- | --- | --- |
| `result.cv_targeting.to_frame()` | `cv_std_err`, `pooled_std_err` | `cv_plugin_std_err`, `pooled_plugin_std_err`, and an `inference` column. At every status, `fold_evaluated_support` and `pooled_support` hold the evidence label of each report |
| `result.cv_targeting.std_error` | the property | refused. `plugin_std_error` returns the same numbers |
| `omitted_variable_bounds(...).to_dict()` | `ci_lower`, `ci_upper`, `robustness_value_ci` | `plugin_interval_lower`, `plugin_interval_upper`, `robustness_value_plugin_interval`, and an `inference` key |
| `robustness_value(...)` | `rva` | `rv_plugin_interval`, and an `inference` key |
| `LongitudinalResult.curve()` | `std_err`, `ci_lower`, `ci_upper` | `plugin_std_err`, `plugin_interval_lower`, `plugin_interval_upper`, and an `inference` column |
| `LongitudinalResult.incidence_total()` | `std_err` | `plugin_std_err` |
| `to_frame()` of a fit with `n_bootstrap` | `bootstrap_std_err`, `bootstrap_ci_lower`, `bootstrap_ci_upper` | `bootstrap_sd`, `bootstrap_range_lower`, `bootstrap_range_upper` |
| the bootstrap table of `summary()` | `bootstrap SE`, `percentile <level> CI` | `bootstrap SD (diagnostic)`, `percentile range (diagnostic)` |

In a mixed `incidence_total()` table, read `inference` on each row. A withheld total has
`NaN` under `std_err`. An inferential total keeps its standard error even if its status
differs from the fit's.

The bootstrap spread is the sample standard deviation of the replicate estimates. A standard error
is an inference claim, so a non-inferential status publishes that number as `bootstrap_sd`, which
`summary()` labels `bootstrap SD (diagnostic)`.

`BootstrapSummary.diagnostic` is `True` when the bootstrap columns take the diagnostic names. A
bootstrap is a diagnostic when its estimate supplies no inference, when the fit reads fewer
clusters than the fit's interval floor ([Clusters](#clusters)), or when the summary says so. The cluster
count decides the second case, so a fit with estimated weights and few clusters is a diagnostic
too. `BootstrapSummary.below_floor` records it. `bootstrap_is_diagnostic` in
`inference/influence.py` applies the rule, and `bootstrap_column` names the column. A C-TMLE
bootstrap sets the field, because no reviewed theorem covers a selector path.

`BootstrapSummary.support` records the decision for the bootstrap interval. A matching row
must cover the `bootstrap` kind for the requested parameter families. The `to_dict()` key
`bootstrap_support` gives the label. The point TMLE summary names experimental bootstrap
intervals in a note. An `experimental` interval can still report a standard error and limits.
The diagnostic rule above decides independently whether those names apply.

For a percentile interval, `to_dict()` and `to_frame()` also report `bootstrap_support_reason`,
`bootstrap_n_requested`, `bootstrap_n_usable`, `bootstrap_n_failed` and `bootstrap_level`.
On `BootstrapSummary` these are `support.reason`, `n_requested`, `n_replicates`,
`n_failed_refits` and `level` (a fraction). The usable count is specific to the estimate.
Subtract it and the failed refits from the requested count to find how many successful refits
lacked a finite value for that estimate.

For a direct estimate, `n_failed` counts refits that raised. For a derived estimate it counts
every requested draw without a usable derived value, including failed refits, incomplete
inputs and nonfinite results on complete inputs. For example, a ratio can lose a draw with a
zero denominator even when both inputs are finite. Its percentile interval needs both the
combined support of its inputs and its own complete set of [bootstrap draws](#bootstrap).

`BootstrapSummary` keeps the field names `std_error` and `ci` at every status. Its fields describe
the replicate distribution, and the status decides only the published name.
`TestTheBootstrapPublishesUnderTheStatusName` in
`tests/unit/test_summary_and_message_accuracy.py` checks both names on a selector fit and an
ordinary fit.

Under `nu2_estimator="plugin"` an omitted-variable bound follows the rules above in two cases.
The first case is a declared known treatment mechanism. The second case is a scikit-learn
`LogisticRegression`, binary or multinomial, with no penalty or a fixed L2 penalty, fitted bare or
after `StandardScaler` steps, fitted in sample or cross-fitted. The limits subtract a second-order bias of
$\nu^2$ and keep the influence variance of its curve.

Every other fit refuses its limits at every status, for a different
reason. No source this package cites gives their standard error for another learner. A qualifying fit also refuses
when the correction does not hold, with the key `truncation_active`, `correction_unstable` or `corrected_nonpositive`.
Then `to_dict()` omits the three limit keys and carries `nu2_estimator` and `limit_refusal`. `robustness_value()`
omits `rva` under every name. The
[plug-in learner rule](validation-methods.md#plug-in-limits-and-the-learner-rule) gives the rule,
the reason codes, and the checks on each fold.

`CVTargeting.inference` reads the status from the two fold-level reports. The fit stamps those
reports where it stamps its own estimates. `SensitivityBounds.inference` carries the status of the
estimate that the bound adjusts.

The file `tests/unit/test_inference_status_reach.py` forces each non-inferential status on a
clustered point-treatment fit and checks its reports in this section. The file
`tests/unit/test_longitudinal_cluster_status.py` checks the `LongitudinalResult` reports on a fit
with 39 clusters.

A contrast inherits its inputs' status except for a
[direct pair with a complete variance bound](#a-difference-with-a-constant-treatment-level).
A call to `simultaneous_bands()` requiring that difference or a withheld mean raises
`CapabilityError`. The automatic longitudinal band can still cover the remaining eligible
estimates when at least two remain.

The band of a fit carries `support`, which combines the estimates' support with the `band` kind of the
matching row. The summary header prints `[experimental]` when that support is experimental. When a
refusal applies to the whole family, `TMLE` and `LTMLE` skip the band, so the default (`None` on `TMLE`, `True` on
`LTMLE`) does not raise. An explicit `simultaneous=True` has the same behavior. Neither case emits a
warning; `summary()` states the omission on a fit with two or more estimates. A repeated point fit
is the exception: the default skips its band, and an explicit `simultaneous=True` refuses before
any learner.

A selection that mixes statuses either takes the parameter status or raises `ValueError`.

| function | selection | result |
| --- | --- | --- |
| `contrast()`, `ratio()`, `rmst()`, `rmtl()`, and `smooth_contrast` in `cleverly.inference.results` | a fit status and the parameter status, such as an inferential risk and a constant-node risk | apart from [a fully adjusted pair](#a-difference-with-a-constant-treatment-level), the derived estimate takes the status `precedent_status` picks. `"constant_node_plugin"` withholds its interval, so it wins over any fit status, and the derived estimate reports no interval |
| the same functions | inputs that carry the node-variance supplement ([a node with no event](longitudinal-tmle.md#a-node-with-no-event)) | the derived estimate adds the supplement at its own gradient over the fit's shared loadings. Inputs whose loadings come from different fits raise `CapabilityError` |
| the same functions | two different fit statuses | `ValueError`. An inferential status would give the refused input an interval. No fit produces this input, because the estimator stamps one fit status on every estimate |
| `median_estimates` in `cleverly.inference.influence` | repeats whose estimates declare different statuses, of any kind | `ValueError`. The median would report one draw's refusal under the other draw's name |
| a longitudinal fit with `repeats` above 1, and its `contrast()`, `ratio()`, `rmst()`, `rmtl()`, `incidence_total()`, `covariance()` and band | one name with different statuses in different draws | each draw's estimate first takes the precedent status of the name's draws (`with_precedent_status`), so `median_estimates` sees one status. A `constant_node_plugin` in one draw withholds the interval of the report |

A support row can declare the targets its studies measured
([point fits](point-treatment-tmle.md#which-estimates-a-study-scored),
[longitudinal fits](longitudinal-tmle.md#which-estimates-a-support-row-covers)). The result methods
check the derived estimate against that list. A direct call of `smooth_contrast`,
`ratio_contrast`, `linear_functional` or `derived_bootstrap` sees the estimates and not what they
estimate, so on such a row its result reads `experimental`.

`tests/unit/test_inference.py::TestTheInferenceStatus` checks the inheritance, both `ValueError`
selections, and the band refusal.

## Clusters

With $m$ independent clusters, the influence values are summed inside each cluster first. Each
cluster total is re-centred on its share $s_c$ of the centring mass and divided by $1-s_c$:

$$
\widehat{\operatorname{Var}}(\hat\psi)=\frac{m-1}{m\,n^2}\sum_{c=1}^m
\left(\frac{S_c-s_c\sum_{d}S_d}{1-s_c}\right)^2,
\qquad S_c=\sum_{i\in c}D_i .
$$

At equal shares, $s_c=1/m$, this is the centred cluster variance
$\frac{m}{n^2}\frac{1}{m-1}\sum_c(S_c-\bar S)^2$, and the code computes that form exactly.
[Unequal cluster sizes](#unequal-cluster-sizes) gives the shares and the reason for the leverage
factor.

The independent unit is then the cluster and not the row. `cluster=` changes the unit for the
covariance and for fold construction. It does not change the estimand. A composite-indicator fit
with a missing treatment follows the same rule: its point estimate does not move with `id=`, and
its variance comes from the cluster sums of its curve
(`tests/unit/test_composite_missing_data.py::test_e20_clusters_move_the_variance_and_not_the_estimate`).

A cluster stays intact in every split. `random_partition` permutes the distinct cluster labels and
cuts them into near-equal parts. Splitting a cluster across folds to buy more folds is
refused under the package's fold contract. Such a split can couple nuisance training to the
evaluation rows. No derivation here covers its interval. Balkus, Laith and Hejazi (2026) show that
split correlated units can still remove an empirical-process term under their conditions. Their
result does not establish the variance of this package's estimators.

Collaborative TMLE refuses `cluster=` at every `strategy` except `"derivative"` (C-TMLE0), whose
clustered fit takes the cluster statuses above. The refusal (`CTMLE.fit` in
`src/cleverly/estimators/ctmle.py`) names roadmap items X51 and F22, and the
[fold and outcome-scale rules](cv-tmle.md#fold-and-outcome-scale-rules) give the audit. Longitudinal TMLE draws whole-cluster folds, and
[longitudinal clusters](longitudinal-tmle.md#clusters) states its step.

The estimand is the row-weighted mean $\mu_I$ of Wang, Park, Small and Li (2024), Section 2,
with every row of a cluster in the analysed population. A row-level treatment keeps row-level
exchangeability given `W`. The cluster size enters only when it confounds, and then it must be a
covariate. To estimate the cluster-average mean $\mu_C$, pass `weights` equal to one over the
cluster size.

### A population of clusters

A clustered interval treats the clusters as independent draws from a population of clusters, and
its limit theory is in the number of clusters. The variance formula reads the spread between the
sampled cluster totals. When a kind of cluster that responds differently is rare, two things can go
wrong at a finite number of clusters. The sample can hold none of the kind, and then no statistic of
the sample shows the omission. Or it can hold too few of them for the spread to be estimated well.
Either way the interval can miss the population average far more often than its level says.

`CLUSTER_POPULATION` in `src/cleverly/_support.py` states the condition on every record of a
clustered interval, band and p-value, supported or experimental. A fit with replicate weights is the
exception, because its survey design defines the population and the variance. The condition is a
standing assumption, as the known bounds of an outcome are. It moves no label, reference, degrees of
freedom or interval, and it raises no Python warning.

A kind with share $p$ of the population is absent from $J$ independent clusters with probability
$(1-p)^J$. The summary's `cluster_population` note reports
$p^*=1-0.05^{1/J}$ (`absent_cluster_share` in `cleverly.inference.cluster`), the share at which a
kind is absent from 1 in 20 samples. $J$ is a count of the design (`sampled_clusters`), not the
effective number of clusters below.

| estimate | the clusters $J$ counts |
| --- | --- |
| the mean of one treatment arm | those with positive weight and an observed outcome in the arm |
| a contrast or ratio of arms, ATT, ATC, a population-attributable or natural-course estimate, a coefficient of a marginal structural model, or a two-arm projection | the smallest such count over the arms it reads |
| a baseline stratum | the same, among the stratum's rows |
| a longitudinal regimen with fixed or rule-assigned treatments | those with a row that follows the regimen to an observed outcome. An event seen before censoring counts as observed |
| a continuous treatment, or a policy over continuous nodes | those with an observed outcome |
| any other point-treatment rule, a projection on three or more arms, a stochastic plan, a policy over categorical nodes, a structural or blip coefficient | none. The note states the condition with no number |

`ParameterEstimate.sampled_clusters` holds the count. A derived estimate takes the smallest count of
its inputs, and no count when an input has none.

No cluster count and no rule on the cluster totals changes the label. $p^*$ falls slowly with $J$, so
no count removes the failure: a kind with a 1.5% share is absent from 1 in 20 samples of 200
clusters. A rule on the totals cannot tell the bad samples from the good ones in general. A sample
with one or two responding clusters has a few dominant totals, and a sample with none looks like a
constant effect. Which of the two makes up most of the bad samples depends on the number and sizes of
the clusters.

`tests/unit/test_cluster_population.py` checks the counts, the formula against simulated absence,
and that the condition moves no interval. The study
[`clustered-site-composition`](method-evidence/clustered-site-composition.md) measures the interval
where a tenth of the clusters respond to treatment. Coverage of the average effect and the treated
mean is 0.8662 to 0.9133 at 26 clusters, 0.9005 to 0.9349 at 52 and 0.9125 to 0.9394 at 104. Where half or
all of the clusters of the same sizes respond, it is 0.9467 or more.

### Unequal cluster sizes

Every target builder writes the curve as $D_i=\phi_i-c_i\hat\psi$, with $c_i$ the row's centring
mass. Each estimate reads its own:

| estimate | centring mass $c_i$ |
| --- | --- |
| a mean over all rows, or a contrast of such means | the row's weight $w_i$ (1 unweighted) |
| `att`, and `att[a]` on more than two arms | $w_i$ on the rows of that arm, and 0 elsewhere |
| `atc` | $w_i$ on the rows of the reference arm |
| `att` or `atc` of a fit that uses a known propensity $g_0$ in its curve | $w_i\,g_0(a\mid W_i)$, with $a$ the arm conditioned on |
| any of these in a baseline stratum $s$ | the mass above on the rows of $s$, and 0 elsewhere |
| `LTMLE` | the subject weight |
| working-model, structural and blip coefficients | the row's weight |

The cluster total is $S_j=A_j-s_j\sum_h A_h$ at the truth, with $s_j$ the
cluster's share of the centring mass. The point estimate is a ratio of cluster totals, and the
variance is the delta-method variance of that ratio at $\mu_I$.

With independent clusters, $v_j=\operatorname{Var}(A_j)$, $V=\sum_j v_j$ and $t_j=v_j/V$, the
centring bias is exact: $E\,\hat S_j^2=v_j(1-2s_j)+s_j^2V$. At equal shares the sum is
$V(m-1)/m$, so the classical factor $m/(m-1)$ is exact there and only there. A large cluster
removes most of its own variance through the centring: with one cluster holding half the mass the
classical SE is about 0.87 of the truth.

The variance above divides each re-centred total by
$1-s_j$. For a ratio of cluster totals with the curve held fixed, the delete-one-cluster estimate
is exactly $-\hat S_j/(M(1-s_j))$, so the variance is the CV3 jackknife of MacKinnon, Nielsen and
Webb (2023, eq. 18) on the linearised ratio. Its expectation under independent rows is at least
$V$. The code re-centres every curve's totals, so the identity holds on cross-fitted curves that
do not sum to zero. `tests/unit/test_effective_clusters.py` checks the formula against a
brute-force jackknife, with a mutation that restores the classical variance.

A TMLE curve is also centred along its targeting direction, whose leverage is the cluster's share
of $\sum H^2Q(1-Q)$. Using the mass shares there is a convention. So is the mass-share leverage of
working-model coefficients, whose exact leverage is a matrix.

The count $m$ holds the clusters the estimate reads: those with positive centring mass or a nonzero
curve. A cluster outside a baseline stratum, or with weight 0 on every row, is in neither, and
deleting it does not move the estimate. It therefore leaves $m$, and the stratum's variance equals
that of the same curve on the stratum's clusters alone. A cluster of zero centring mass whose curve
is not zero, such as a cluster of controls for `att`, has $s_j=0$, stays in $m$, and enters with its
total unchanged. One cluster holding all the centring mass leaves no variance, which is `nan`.

A derived estimate can combine estimates of different masses, such as the difference of two strata,
or an ATT minus an ATE. Each input's cluster totals are re-centred and leveraged on that input's
mass first, and the gradient then combines them:

$$
\widehat{\operatorname{Var}}(g^\top\hat\psi)=g^\top\widehat\Sigma g,\qquad
\widehat\Sigma_{kl}=\frac{1}{n^2}\sum_j T_{jk}T_{jl},\qquad
T_{jk}=\sqrt{\frac{m_k-1}{m_k}}\,\frac{S_{jk}-s_{jk}\sum_h S_{hk}}{1-s_{jk}} .
$$

$\widehat\Sigma$ is the matrix before the [arm leverage correction](#arm-leverage-correction).
`covariance()` scales row and column $k$ by the square root of estimate $k$'s correction factor, so its
diagonal is the reported variance. A contrast takes one factor of its own, so the identity holds
before the factors.

`tests/unit/test_cluster_centring.py` checks each mass against the curve it centres, each stratum
against a fit of its clusters' curve alone, and each contrast against the quadratic form. Its
mutation controls restore the marginal mass, the full cluster count and the first input's mass.

### The effective number of clusters

The label, the reference and the band read $K$, the effective number of clusters, in place of
the raw count $J$ of clusters with positive mass. `effective_clusters` in
`cleverly.inference.cluster` computes it from the design alone, over the clusters with positive
mass in the rows an estimate reads, and takes the smallest value over baseline strata.

| quantity | definition | read by |
| --- | --- | --- |
| $K_0$ | the Kish count $(\sum_j q_j)^2/\sum_j q_j^2$ with $q_j=\sum_{i\in j}w_i^2$, snapped to $J$ at equal masses | the label, unless the arm gate fires |
| arm count | the Kish count of each treatment arm's $q_j$, debiased, and the smallest over arms. It is the Welch bound $\min(J_1,J_0)-1$ as a count | the label, when a chi-square test of equal arm shares over the clusters of two or more rows rejects at 0.001 (`ARM_TEST_LEVEL`), or fewer than two such clusters exist |
| $I$ | $I^2=\frac{J-1}{J}\sum_j\frac{t_j(1-2s_j)+s_j^2}{(1-s_j)^2}$, with $t_j$ the share of $\sum w^2$: the variance's expectation relative to $V$ under independent rows | the label: above 1.07 (`DOMINANCE_INFLATION`) one cluster dominates |
| $T_w$ | $\sum_j\hat S_j^2$ over the clusters of two or more rows, against its expectation under independent rows, referred by Satterthwaite to $c\chi^2_\nu$ | the reference only, at level 0.001 (`WITHIN_TEST_LEVEL`) |
| $K_{df}$ | $\min(K, K_{\rho})$ when $T_w$ rejects, else $K$. $K_\rho$ is the Satterthwaite df of the variance plus one, on $q_j+\hat\rho(m_j^2-q_j)$ with $\hat\rho$ the curve's truncated one-way ANOVA ICC (Imbens and Kolesár, 2016) | the reference only |

The label compares $\lfloor K+0.5\rfloor$ with the floors of [Few clusters](#few-clusters), and
the fit is `"supported"` only when $I\le1.07$ too. Below 3 effective clusters the fit takes
`"no_cluster_variance_plugin"` and withholds its interval. The reference is $t$ with
$\max(K_{df}-2,1)$ degrees of freedom, and the normal reference only when $\lfloor K+0.5\rfloor$ and
$\lfloor K_{df}+0.5\rfloor$ are both at least 40. With equal cluster sizes and constant weights,
$K_0=K_\rho=J$ for any ICC. An arm concentrated in few clusters can still reduce $K$, and
[arm leverage](#arm-leverage-correction) can widen the interval. The rule is the lead of the
development study of roadmap item X151-F1.

| design | what moves |
| --- | --- |
| one cluster with half the mass among singletons | $K_0=4$, $I>1.07$, so the fit is labelled experimental; the variance rises by the leverage factor |
| few large clusters with a correlated curve | $K_{df}<K$: the reference df falls below $K-2$, so the interval is wider while the label stays on $K$. At a curve ICC of 0.25 a design with $K_0=10.9$ has $K_\rho=4.5$ |
| one dominant cluster with a correlated curve | $K_\rho$ has a floor near 2, so the reference falls to $t_1$ and the interval is very wide. In the development study it covered 0.993 at a half-width of 10.7 Monte Carlo SDs. It is not withheld, because withholding on $K_{df}$ would make the label read the correlation test |
| few treated clusters under cluster-level treatment | the arm count sets $K$: 4 treated clusters of 40 read about 4 effective clusters, where the raw count gave $t_{38}$ and covered 0.895 |

The label never reads $T_w$ or $K_\rho$. $T_w$ and the variance are nearly the same quadratic form
in the cluster totals, so a label that fell where $T_w$ rejects would keep `"supported"` on the
draws whose variance is small. In the development study's oracle such a rule's supported draws
covered 0.83. A gate on the df alone cannot lower coverage: the interval contains the one with
$K_{df}=K$ on every draw, and the two share the label. $K_0$ ignores within-cluster correlation;
the safety under correlation is carried by the variance's conservativeness and by $K_{df}$.

Several choices are conventions with no theorem behind them: comparing $\lfloor K+0.5\rfloor$
with floors measured at equal sizes (a half-cluster slack on every floor), $t(K_{df}-2)$ as
Nugent et al.'s $J-2$ carried to $K$, the 1.07 bound, the tests' level 0.001, the arm count on row
masses, $\hat\rho$ truncated at 0, and the floor $t_1$. A continuous exposure concentrated in a
few clusters is not seen by $K$, which counts arms only for a binary or categorical treatment.
For a vector estimate each coordinate reads its own curve, and a band takes the smallest $K_{df}$.

Each estimate also reads its own $K$, on the rows, arms and centring mass it reads, and that count
can lie below the design count its fit's status read. A longitudinal estimate's arms are the
[follow indicators](longitudinal-tmle.md#clusters) of its contributing regimens. The joint
test of arm shares includes every visit through the reported horizon for each plan that
restricts treatment. If the test rejects, the smallest of the design and corrected arm counts
sets $K$. An unrestricted plan adds no indicators and leaves the other plans' indicators in place. Below 3 such an estimate is withheld (`"no_cluster_variance_plugin"`), and below
its floor, or where one cluster dominates, an `"influence_curve"` estimate takes
`"few_cluster_plugin"`; a status that already says more stands. A point-treatment fit reads the
conservative count over its baseline strata and arms, so no estimate's own count lies below it.
Two longitudinal paths read the design-only count for every estimate, without the regimens' arms:
`variance="policy_weighted"` and the working-model (`msm`) coefficients. Their curves weight
every subject, so no follow indicator restricts the clusters they read.

Three limits measured beside this rule belong to other items. The clustered ATT is experimental
and can cover far below nominal (X151-F4). An arm whose inverse-propensity mass sits on a few
dozen rows gives a short SE with or without clusters (X151-F5).

The cluster mass concentration study at library commit `a8e33bfe5456` used stacked TMLE with fixed allocation among 40 equal
clusters. For the control mean with 20 treated clusters (`ctk20_equal40`), the root mean
square reported SE divided by the empirical SD of estimates was 1.073. For the ATE with
12 treated clusters (`ctk12_equal40`) it was 1.175. Both readings use that commit's
equal-mass variance, the sum of squared centred cluster influence totals times $J/(J-1)$
divided by the squared sample size. These are examples of the excess behind
X151-F6.

The X151-F6 follow-up comparison at library commit `e42b72ba` used joint stacked TMLE fits on
40 equal clusters. For the experimental ATT, the same ratio under reconstructed
equal-mass variance and under that commit's treated-mass variance with arm leverage
was 1.144 and 1.280 respectively with 20 clusters assigned treatment. With assignment
conditional on a cluster covariate the ratios were 1.038 and 1.356 respectively.
These descriptive ratios say nothing about coverage of the separately assessed supported control mean.

Today the ATT with estimated propensity centres on [treated mass](#unequal-cluster-sizes),
retains nonzero control totals and corrects the [remaining arm leverage](#clustered-arm-estimates).
Median interval widening also depends on the critical value and cannot be read from an RMS SE ratio.

| path | variance at unequal sizes |
| --- | --- |
| in sample, and the stacked cross-fitted report | the leveraged cluster variance above |
| `cv_evaluation=True` | refused, with a redirection to the stacked report, when the clusters differ in a requested estimand's denominator mass; a learned-rule fit is exempt ([CV-TMLE](cv-tmle.md#clusters-of-unequal-mass)). Where it runs, the centered cluster variance inside each validation fold, with 2 clusters of positive weight mass in each fold. At unequal masses in a fold ([covariance rules](#covariance-rules)), the leveraged form on the estimate's mass |
| `targeting_scheme="fold"`, `DRTMLE` cross-fitted, and `repeats` above 1 | the variance of the shipped construction. Each sums the curve within clusters |
| baseline strata | the leveraged cluster variance of the stratum curve, embedded at $n/n_s$, on the stratum's own centring mass and over the clusters the stratum reads |
| longitudinal node and policy estimates in a weighted fit | the leveraged cluster variance at row shares, a convention |

The variance holds at any sizes, but the support label reads how unequal the clusters are
against what the studies measured. Cluster-robust variance is consistent as the largest
cluster's share of the information vanishes; at a given cluster count its accuracy depends on
how unequal the clusters are, not on how many rows each holds. A clustered fit's support key
holds its cluster imbalance: the largest cluster over the mean cluster, by rows with positive
weight and by weight mass, each to two decimals, and the largest over the whole fit and each
baseline stratum.

Each clustered row declares the largest imbalance its licensing cells drew,
rounded up, and covers a fit only up to it. A row measured on equal clusters covers only equal
clusters. The two decimals keep a fit of about 200 rows or more with one row dropped in
cleaning on such a row; a smaller one, such as 40 clusters of 5 with one row dropped (1.01),
reads experimental. The in-sample rows `T11.in_sample` and `T12`
([the in-sample study](method-evidence/clustered-in-sample-tmle.md)) drew sizes uniform on 2
to 18, with largest clusters up to 3.33 and 2.61 times the mean. A fit past its row's
imbalance reads experimental, and the reason names the cluster sizes and both imbalances.

A clustered row also covers only fits with at least as many clusters as its licensing cells drew.
At a fixed imbalance the largest cluster's share of the information grows as the cluster count
falls, so a row measured only at 200 clusters says nothing about a fit at 40. The fit's key holds
its fewest clusters with positive weight mass, over the whole fit and each baseline stratum
(`fewest_clusters`), and each row declares the fewest clusters any registered draw of its cells
held (`CLUSTER_COUNTS` in `cleverly._support_rows`, recomputed from the draws by
`tests/unit/test_cluster_limits.py`). This bound sits on top of the library-wide floors: 40
effective clusters for the `clustered` tier and the few-cluster $t$ rules below it. Rows measured
only at large counts, such as `T10.unweighted` at 200 clusters or `T49.clustered`
and `G44.law_c` at 800, cover no fit with fewer. A fit with fewer clusters than its nearest row's
study drew reads experimental, and the reason names both counts.

The pinned comparators aggregate a clustered curve in two ways. Only the cluster sum agrees with
this package at unequal sizes.

| implementation | cluster aggregation | agrees at unequal sizes | reference distribution |
| --- | --- | --- | --- |
| R `ltmle` 1.3-0 | the cluster sum times $J/n$ (`HouseholdIC`, `R/ltmle.R` lines 1025 to 1032) | yes. The variance is the same | Student $t$ with $J-1$ degrees of freedom below 100 clusters |
| R `tmle` 2.1.1 | the cluster mean (`R/tmle.R` lines 1566 to 1568) | no | normal |
| R `tmle3` at `ed72f8a` | the cluster mean (`R/utils.R` lines 44 to 48) | no | normal |
| R `lmtp` 1.5.4 with `ife` 0.2.3 | the cluster mean | no | normal |
| R `drtmle` 1.1.2 | no cluster argument | not applicable | not applicable |

### Few clusters

A clustered fit whose effective number of clusters $K$ ([Unequal cluster sizes](#unequal-cluster-sizes))
rounds to $3 \le \lfloor K+0.5\rfloor < 40$ reports its intervals and p-values on a Student $t$
reference with $\max(K_{df}-2,1)$ degrees of freedom, which is $J-2$ at equal cluster masses. A fit
whose rounded $K$ lies below its interval floor, or where one cluster dominates ($I>1.07$),
carries the experimental label and the status `"few_cluster_plugin"`. The floor is 10 for a point-treatment fit and 20 for a longitudinal one,
and lower for the measured contrast of some fit families (the floor table below).
Nugent et al. (2024), Section 2.2, last paragraph, give the rule. When $\lfloor K+0.5\rfloor$ and $\lfloor K_{df}+0.5\rfloor$ are both 40 or more the normal
reference stays, except for a fold-evaluated estimate, which takes $J-V$ at every cluster count,
or $\max(K_{df}-2,1)$ when that is smaller below 40.
`ParameterEstimate.reference_df` holds the degrees of freedom, or `None` for the normal reference.

An arm estimate reads the smaller of these degrees of freedom and those of the
[arm leverage correction](#clustered-arm-estimates), at every cluster count.

| estimate | `reference_df` |
| --- | --- |
| a marginal estimate of the fit | $\max(K_{df}-2,1)$ on the estimate's own curve and centring, $J-2$ at equal masses |
| a baseline-stratum estimate | the same, on the clusters of the stratum |
| a fold-evaluated estimate over $V$ validation folds: the `cv_evaluation=True` report and the `fold_evaluated` report of `cv_targeting` | $J-V$ at every cluster count, the pooled within-fold count, or $\max(K_{df}-2,1)$ when smaller and the rounded counts lie below 40. From 40 clusters too, so it is never `None` |
| a derived estimate: `contrast()`, `ratio()`, and the median over `repeats` | the smallest `reference_df` of its inputs. `None` counts as infinite. Its variance re-centres each input on that input's own mass ([Unequal cluster sizes](#unequal-cluster-sizes)), and its leverage factor is its own |
| an in-fit `rr` or `or` | the value of the arm means it reads |
| a coefficient, contrast or curve point of a projection or working model, on clusters or replicate weights | the smaller of the first row's value and the degrees of freedom of the clusters that decide it, where fewer than 40 do ([its count](#leverage-of-a-projection-coefficient)) |
| an estimate or a `contrast()` of a clustered `StructuralNestedMean` fit | the smaller of the first row's value and the degrees of freedom of the clusters that decide it, where fewer than 40 do ([structural dynamic effects](structural-dynamic-effects.md#deciding-rows-and-clusters)) |
| every estimate of a `"no_cluster_variance_plugin"` fit | `None`. The diagnostic keeps the normal reference |

The stamp in `TMLE._retarget_detailed` computes the value from the rows each estimate reads, and
only when the fit supplies inference. A status that shows its interval supplies inference. `ci`, `pvalue`, `wald_test()`, `plugin_interval`, the
missingness tilt and the omitted-variable limits read it through `wald_ci` and
`reference_quantile` in `cleverly.inference.delta`. The summary prints a `df` column and a note.

| request on a fit with a $t$ reference | result |
| --- | --- |
| the default simultaneous band | skipped. The summary states the reason. No source gives a $t$-calibrated band. A clustered fold-evaluated fit carries a $t$ reference at every cluster count, so it has no simultaneous band at 40 clusters or more either; the stacked report keeps its band there |
| `simultaneous_bands()` | `CapabilityError` |
| the cluster bootstrap | printed as a percentile range from 3 clusters up to the estimate's interval floor ([Clusters](#clusters)), whatever the status. An estimate under `few_cluster_estimand_plugin` or `unmeasured_estimand_plugin` reads its own floor, not its family's. From the floor it keeps the interval names and carries the label `experimental`, because no support row lists the `bootstrap` kind for a clustered fit |

$J-2$ is the rule that Nugent et al. (2024) and Benitez et al. (2023), Sections 3.1.2 and 3.2.1,
state for cluster-randomized trials. A classical one-sample mean of independent normal cluster
totals with a common variance uses $J-1$. R `ltmle` uses $J-1$.
The $J-2$ quantile is larger, but this comparison does not establish coverage for estimated
TMLE curves.

A fold-evaluated report takes $t_{J-V}$ at every cluster count. Its variance centers the cluster
totals inside each fold, so it pools $J_v-1$ degrees of freedom from each of the $V$ folds. Under
the normal one-way model with equal folds the studentized estimate is exactly $t_{J-V}$. Unequal
fold sizes and heterogeneous cluster variances make the count an approximation. With $V$ fixed,
$t_{J-V}$ tends to the normal as $J$ grows, so the rule needs no cutoff at 40, where the stacked
rule switches.

An implementation review measured the difference from $t_{J-2}$ at $J=10$ and
$V=5$, with 2 clusters per fold: over 1,500 draws, $t_{J-2}$ covered 0.935 and $t_{J-V}$ covered
0.955. The registered few-cluster study and the covariate pair of the unequal-size study, at 40
clusters in 10 folds on $t_{30}$, measure the rule at equal cluster sizes.

The training complement of a validation fold is every cluster outside it, the clusters that fit
that fold's outcome and treatment models. The registered
[few-cluster fold variance study](method-evidence/few-cluster-fold-variance.md) measures the
centred fold variance on $t_{J-V}$ at 2, 4, 6, 8, 16 and 24 training clusters. A cell passes when
the exact 99% interval of shown coverage lies inside [0.92, 0.98], the exact 99% lower end of
all-draw coverage is at least 0.90, and the 99% lower end of the variance ratio is at least
0.8649.

With the propensity estimated or declared known, every cell passes from 4 training
clusters. The conditions are equal cluster sizes, equal folds of 2 to 6 clusters at $V = 2$ and 5,
unpenalized logistic learners and two binary-outcome laws. At 2 training clusters three of the four
cells fail: the all-draw coverage falls below 0.90, or a propensity fitted on 2 clusters adds variance
that the standard error does not read.

A validation fold of 2 clusters passes when its complement is large, so the limit is the training
complement and not the validation fold. `MINIMUM_FOLD_TRAINING_CLUSTERS` holds the floor per
treatment mechanism (4 estimated, 4 known), and a fold-evaluated `TMLE` whose smallest training
complement holds fewer positive-mass clusters takes `"few_cluster_plugin"`. With the whole-fit
floor of 8 for the ATE, that happens only when weights leave almost every positive-mass cluster in
one validation fold. The whole-fit floor still labels a fit below 8 effective clusters, so the
passing training cells below 8 clusters keep `"few_cluster_plugin"`.

Before fitting any learner, `cv_evaluation=True` checks that clusters with positive total
weight have equal denominator mass for the requested target. Means and the ATE use total
weight, which is the row count without weights. The ATT uses each non-reference arm in turn
and the ATC uses the reference arm. The default sums the weights of rows in that arm.
`conditional_form="known_score"` sums the declared probabilities of that arm over all rows
in the cluster, multiplying each by its observation weight.

Unequal masses can give a fold ratio a random denominator. For iid clusters in random
folds of about $J/V$ clusters each, the equal average can amplify a nonzero leading
ratio bias by about $V$ relative to pooling. The pooled ratio can itself have bias of
order $1/J$. A $t$ reference cannot correct point bias.

The `api_redirection` refusal names the stacked report for
the same parameter. A learned-rule fit is exempt because its target requires the $1/V$
average. [CV-TMLE](cv-tmle.md#clusters-of-unequal-mass) gives the trigger, the handling
of `estimands="all"` and the measured bias.

Wang et al. (2024), Remark 3, caution against complex nuisance learners at about 20 clusters.
Below 40 clusters the label covers no data-adaptive outcome or treatment learner: every fit on the
$t$ tier with one is experimental with its interval shown. The package does not certify a learner
(`nuisance_family` in `cleverly._support` reads only whether a learner is parametric); the analyst
who brings an adaptive learner owns its validation. A scikit-learn pipeline of fixed polynomial or
scaling transforms before a parametric model counts as parametric. The reduced-regression learners
of `DRTMLE` are not read on this tier.

The reason states what one study measured, for information only.
[`few-cluster-adaptive-learners`](method-evidence/few-cluster-adaptive-learners.md) fits the
default learner library for every nuisance at 10, 20 and 40 clusters. Stacked `TMLE` covered 0.937
to 0.953 and cross-fitted `LTMLE` 0.941 at 20 clusters, on equal clusters with binary
outcomes. Those readings license no row and no label.

The study's in-sample cells read coverage
0.906 to 0.919 and a variance ratio of 0.72 to 0.88, which is the Donsker failure that
[what the checks do not establish](nuisance-learners.md#what-the-checks-do-not-establish) describes: each learner predicts
from its fit to the full sample, so the residuals the interval reads shrink at any cluster count.
On the $t$ tier an in-sample fit names that remedy first. The support key records the case as
the soft qualifier `adaptive_nuisance` (`cleverly._support.adaptive_nuisance_shortfall`).

The `"few_cluster_plugin"` range counts clusters with positive weight mass in the fit or in one
reported baseline stratum. Its upper bound is one below the fit's interval floor.
`CLUSTER_INTERVAL_FLOORS` holds one floor per measured fit family. Each is the smallest count from
which every count of the family passes in
[`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md),
[`few-cluster-floor-stacked`](method-evidence/few-cluster-floor-stacked.md) or
[`few-cluster-floor-cross-fitted-ltmle`](method-evidence/few-cluster-floor-cross-fitted-ltmle.md),
and for the point families also in
[`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md), which measured the
ATE again on unequal-share and unequal-arm laws and raised three floors to 9. A floor holds for
the measured contrast alone.

Each floor of a point family is the larger of its readings. With the variance of
[clustered arm estimates](#clustered-arm-estimates), the rerun of
[`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md) reads 5 for in-sample `TMLE`, 7 for
fold-evaluated `TMLE` and 8 for `DRTMLE`, and that of `few-cluster-floor-stacked` reads 6 for stacked
`TMLE`. The first run of [`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md)
reads 9, 8, 9 and 9, in that order with stacked `TMLE` last, and its rerun reads 6, 8, 9 and 8. A rerun raises a
floor and does not lower one, so the first run's floors are kept. The in-sample
`LTMLE` floor of 6 is the reading of `few-cluster-floor-tmle`.

A floor certifies coverage of 0.90 and not 0.95. From its floor to 10 clusters an ATE interval covers
0.923 to 0.966 in those reruns, and an in-sample `LTMLE` contrast 0.922 to 0.953. The lowest readings above
10 are 0.938 and 0.932.

For point TMLE, the [few-cluster reference study](method-evidence/clustered-few-cluster-tmle.md)
named by T11 scores the ATE. Two auxiliary studies measured both `ey0` and `ey1`.
[Arm means](method-evidence/few-cluster-arm-means.md) measured in-sample, stacked and
fold-evaluated fits with estimated propensity at 30 clusters on the equal-size laws,
and the first two fits on informative unequal sizes and unequal arms.
[Point estimands](method-evidence/few-cluster-point-estimands.md#what-raised-the-shipped-floors)
also measured unequal treatment shares and raised the in-sample and stacked arm floors.
These studies inform the effective-count limits below. Each T11 row still requires its
own minimum number of clusters and the fold-evaluated row requires equal masses.

`POINT_ESTIMAND_FLOORS` holds the floor of every other estimate kind of the four point families,
from [`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md).
`LONGITUDINAL_ESTIMAND_FLOORS` holds the floor of every estimate of the two `LTMLE` families on
each of 30 panel designs, from
[`few-cluster-longitudinal-designs`](method-evidence/few-cluster-longitudinal-designs.md) and, for
working-model coefficients,
[`few-cluster-longitudinal-msm`](method-evidence/few-cluster-longitudinal-msm.md)
([floors of `LTMLE` estimates](#floors-of-ltmle-estimates)). An entry never lies below
its family's floor and can lie above the default. An estimate with no entry reads 40, because no
study measured it below 40 clusters. A fit outside the families keeps the default of its kind,
`DEFAULT_POINT_INTERVAL_CLUSTERS` (10) or `DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS` (20).
**Rerun pending** for the lowest counts of `few-cluster-longitudinal-msm`.

| fit family | measured contrast and its floor | the two arm means | every other estimate |
| --- | --- | --- | --- |
| in-sample `TMLE` | ATE, 9 | 15 | its kind's entry, 9 to 40 |
| stacked cross-fitted `TMLE` | ATE, 9 | 15 | its kind's entry, 9 to 40 |
| fold-evaluated `TMLE` (`cv_evaluation=True`) | ATE, 8 | 8 | its kind's entry, 8 to 40 |
| cross-fitted foldwise `DRTMLE` with a declared treatment mechanism | ATE, 9 | 15 | its kind's entry, 9 to 20 |
| in-sample `LTMLE` | always against never, 6 on one binary node without censoring | 12 on that design | its design and kind's entry, 6 to 40 |
| cross-fitted `LTMLE` | always against never, 5 on two binary nodes with censoring | 5 on that design | its design and kind's entry, 5 to 40 |

[`few-cluster-point-estimands`](method-evidence/few-cluster-point-estimands.md) gives each point
kind's entry by family. The ones at 40 are measured failures, not missing studies: in-sample and
stacked learned-rule means and natural contrasts, incremental-propensity and tilt means, and
identity-link working-model coefficients, and the fold-evaluated attributable fraction.

The arm means are `ey1` and `ey0` of a point fit, and `ey_regimen[...]` of the plan that treats at
every node and of the plan that treats at none for an `LTMLE` fit. A stacked fit takes its floor of
9 with a declared mechanism, or with an estimated one truncated at `g_bounds="auto"` or at fixed
bounds at least as wide as `STACKED_MEASURED_G_BOUNDS`, `(0.01, 0.99)`
(`measured_truncation`). A narrower fixed bound adds a truncation bias that no cell measured, so
that fit keeps 10 for every estimate; its support key carries the qualifier
`unmeasured_truncation`.

For `LTMLE` the measured contrast is the difference between the static plan that treats at every
node and the static plan that treats at none, on an outcome without horizons or causes and
without `variance="policy_weighted"`. The family floor in the table is the one measured on one
binary node without censoring in sample (`IN_SAMPLE_LTMLE_DESIGN`) and on two binary nodes with
censoring cross-fitted (`CROSS_FITTED_LTMLE_DESIGN`). On any other measured design the same
contrast reads that design's own entry.

Every other estimate reads its own floor, the entry of its kind in `POINT_ESTIMAND_FLOORS`
(keyed by family and kind) or `LONGITUDINAL_ESTIMAND_FLOORS` (keyed by family, design and kind).
The kind comes from the estimand and the declared intervention, never from a learner: the arm
means of a binary fit read `arm_mean`, an ATT reads `att`, and the always and never means of
`LTMLE` read `arm_mean_always_never`. On a fit at or above its family's floor
but below that entry, the estimate takes the parameter status `"few_cluster_estimand_plugin"`. An
estimate whose kind has no entry, such as a four-arm mean, reads 40 and takes `"unmeasured_estimand_plugin"` below it. So does an `LTMLE` estimate whose
entry is [not verified for this
version](method-evidence/few-cluster-longitudinal-designs.md#entries-not-verified-for-this-version)
(`UNMEASURED_LONGITUDINAL_ENTRIES`),
any estimate on a design no floor study measured, a magnitude or follow share outside the measured range (`MEASURED_FOLLOW_SHARES`,
`MEASURED_SHIFT_BOUNDS`, `MEASURED_MODEL_PLANS`), a coefficient of a working model that the study did
not cover, and an estimate derived after the fit. Both labels show the interval on
$t_{\max(K_{df}-2,1)}$ under the experimental label, and the fit's measured contrast keeps the ordinary
status.

**Working-model and projection coefficients of a point fit.** `few-cluster-point-estimands` ran one
working model, $(1, a, W_1, a W_1)$, and one projection of a contrast, on $(1, W_1)$. Both had two
arms, equal projection weights and a covariate that varies within clusters. An `msm`,
`cate_projection` or `log_crr_projection` coefficient reads its entry only when these conditions
hold, and otherwise 40 with the reason `"outside the measured magnitudes"`:

- The model has the measured number of terms, four, or two for a projection, and the fit reports no
  stratum coefficients beside them.
- The treatment has two arms.
- The projection weights are equal, to a relative $10^{-12}$, over the arms and the rows of positive
  observation weight.
- No combination of the terms, taken over both arms together, varies only between clusters. A
  site-level covariate fails this for the whole model, and so does a modifier whose difference
  between the arms varies only by site. A part smaller than about $10^{-8}$ of a term's spread counts
  as rounding.
- The clusters that decide the coefficient number at least 0.75 of those that the observation
  weights hold. This condition applies to one coefficient at a time. Both counts are
  $(\sum_g p_g)^2 / \sum_g p_g^2$, with $p_g$ the sum of a cluster's squared least-squares loadings
  or squared weights.

The last condition is a screen on the design, taken from `LTMLE`. It catches a skewed covariate whose
extreme rows sit in few clusters. It does not promise coverage above 0.75: it says nothing about
effects that differ between clusters. The conditions name no form for the terms, so
$(1, a, W, W^2)$ reads the entry as an extrapolation. They change the floor, its reason and the
status, and never the estimate, its standard error or its interval. When few rows also decide the
coefficient, the summary states both facts.

`result.estimand_floors` gives each estimate's floor, and
`result.estimand_floor_reasons` says why an estimate reads 40: one of `UNMEASURED_REASONS`, such
as `"no floor study"`, `"floor not verified for this version"`, `"outside the measured designs"` or `"derived after the fit"`. The summary
prints both beside a labelled estimate. Each `ParameterEstimate` holds them as `estimand_floor`
and `floor_reason`, beside `floor_family` and `effective_clusters`, the family and the effective
cluster count $K$ its status compared with the floor.

A contrast or ratio built after the fit with `result.contrast(...)` or `result.ratio(...)` is
derived after the fit, and no study sets a floor for it. When the fewest clusters its inputs' fit read
is below 40, it takes `"unmeasured_estimand_plugin"` with floor 40, unless an input already
carries the fit's own `"few_cluster_plugin"`. So below 40 a difference of the two arm means, which
is numerically the fit's own measured contrast, carries the label while the reported contrast
does not. The label errs on the conservative side; read the reported contrast for the measured
interval.

Nine [one-visit entries](method-evidence/few-cluster-point-estimands.md#floors-awaiting-verification)
read 40 with the reason `"floor not verified for this version"`. A constant treatment level
can now withhold an interval on a draw the earlier study counted as covered.

An arm-mean floor sits at or above its family's contrast floor. A cluster effect partly cancels in
a contrast and enters an arm mean in full: on `few-cluster-floor-tmle`'s primary, in-sample
`LTMLE` at 10 clusters, `ey_regimen[never]` covers 0.914 [0.889, 0.935] against 0.931 for the ATE
on the same draws. The arm-mean study's cell at that count passes, but `ey_regimen[never]` on
unequal cluster sizes covers 0.908 at 11 clusters, so the floor is 12. A declared-mechanism
`DRTMLE` arm mean's floor of 15 lies above the default because its IID control at 10 clusters
cannot be read: the positive's SE-ratio upper end is 1.82, above the ceiling of 1.20.
[F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) records the measured limits
below each floor.

### Floors of `LTMLE` estimates

An `LTMLE` entry is keyed on the fit family, the panel design and the estimate's kind. The study
pages list all of them, 448 for the
[plan means and contrasts](method-evidence/few-cluster-longitudinal-designs.md#the-floors) and 180
for the [working-model coefficients](method-evidence/few-cluster-longitudinal-msm.md#the-floors).

The entries of 40 for a mean or a contrast are of two kinds. Most, 360, are [not verified for this
version](method-evidence/few-cluster-longitudinal-designs.md#entries-not-verified-for-this-version).
The others are on panels of three nodes with three levels each, where few rows follow a plan at every
node. They are measured failures, not missing studies. Three of them,
for a stochastic mean, follow from the [withheld intervals of a clipped
plan](method-evidence/few-cluster-longitudinal-designs.md#entries-raised-after-the-run).

`panel_design` names the design from the prepared data: the number of treatment nodes (1 to 3), the
number of levels (2 or 3 at every node, or a continuous dose at one uncensored node or two censored
ones), whether a censoring event occurred on the declared censoring columns, and whether the
outcome is an end-of-study value, a survival curve or a competing-risks curve. Declared censoring
columns without an event read as no censoring, because the estimator is then the uncensored one. A
panel outside these designs, such as four nodes or a node with four levels, reads 40 with the
reason `"outside the measured designs"`.

| kind | what the estimate reads |
| --- | --- |
| `arm_mean_always_never`, `contrast_always_never` | the plans that give the top level at every node, or the bottom level at every node, and their difference |
| `arm_mean_static`, `contrast_static` | any other static plan, and its contrast with a static plan |
| `rule_mean`, `rule_contrast` | a plan with a declared rule at some node, and its contrast with a static plan |
| `stochastic_mean`, `stochastic_contrast` | a plan with a declared assignment density at some node, and its contrast with a static plan |
| `policy_mean`, `policy_contrast` | a `Shift` at every node of a continuous design, and its contrast with the natural course |
| `msm_identity`, `msm_log`, `msm_logit` | every coefficient of a working model (`msm=`) with that link |

On a curve design, one entry covers every horizon and cause of its kind. The study fitted one
iterated-mean recursion per horizon, so an estimate of a curve reads 40 when
`survival_model="hazard"` or `isotonic=True`. A fit with `eliminate=` also reads 40: it weights rows
for the prevented causes, which no study cell did.

A rule or stochastic plan also needs a follow share of at least its bound in
`MEASURED_FOLLOW_SHARES`. The follow share is the average over rows, weighted by the row weights,
of the probability with which the plan would have assigned the treatments the row received, and a
censored row counts as not following. For a rule the claim runs down to the measured rule that
works against the treatment mechanism. On the six designs with three nodes of three levels it
covers only the rule that works with the mechanism, because the pilot removed the other one there.

For a stochastic plan the claim is narrow: the study measured one density, which gives the top
level with probability $\mathrm{expit}(0.4) \approx 0.599$, or $\mathrm{expit}(1.2) \approx 0.7685$
where the node's covariate is 1, and the bottom level otherwise. A density that assigns any probability
above $\mathrm{expit}(1.2)$, up to a rounding tolerance of $10^{-9}$, reads 40 with the reason
`"outside the measured magnitudes"`, and so does one beside a node with one fixed level. The two
conditions bound the claim and do not prove that coverage carries over to every plan inside them.

No floor covers a law in which a rare kind of cluster decides the estimate. If a tenth of the clusters
carry a feature that moves the outcome or the plan, about half of all draws of 6 clusters hold none of
them, and no interval from such a draw can show it. This holds for static plans and rules too.

In the population, the inverse of the follow share is the average inverse probability of treatment and
retention over the rows that follow the plan, each counted by the plan's probability of its treatments.
In one sample the two can differ. The follow share does not order the variance of the weights, so it
does not bound a rule by the static plans it tends to.

The kind is the one of the plan that the fit ran. A callable or a density that gives every row the same
level reads the static plan's entry, and any other density with only zeros and ones reads the rule's.
The limit on the probabilities applies to the densities that remain.

A policy kind needs the classifier ratio route (`LTMLE.ratio_route`) and a largest
$|\delta_k|/\mathrm{sd}(A_k)$ over the nodes of at most its bound in `MEASURED_SHIFT_BOUNDS`, 0.478.
The study shifted every node by 0.5 or by -0.5, with no cap. A plan inside the bound with unlike
shifts or a fixed cap reads the same entry, and one with a cap tuned on the data reads 40.
An estimate outside a bound or on another route reads 40 with the reason
`"outside the measured magnitudes"`.

In a fit with one split (`repeats=1`), the same reason covers an unmeasured truncation bound. The study estimated its mechanisms under
`g_bounds="auto"`, which is 0.01 for up to 3,702 effective rows, and read the true mechanism without
truncation. A fixed lower bound under the one `"auto"` resolves to therefore reads 40, unless
`treatment_probabilities=` and `censoring_probabilities=` declare every factor. A learner that returns
the true probabilities is not a declaration, and neither is `mechanism_law="sample"` beside weights,
where the fit estimates the tilt. A larger fixed bound keeps the entries of a mean or a contrast,
because the truncation status already withholds an interval whose bound leaves too much out
(`bound_ratio`). A
truncation curve reads the status at each bound it replays, and a refit at the bound it kept.

The entries are measured on the default interval from the influence curve. A fit with
`cluster_variance="jackknife"` reads the same entries, and its support label stays `experimental`.

65 of the 180 working-model entries are raised above the study's measured floor, because the run
predates the rule that hides an interval that [fewer than three clusters
decide](#leverage-of-a-projection-coefficient). **Rerun pending**: the [study
page](method-evidence/few-cluster-longitudinal-msm.md#entries-raised-after-the-run) lists them.

**Working-model coefficients.** An `msm_*` entry covers a model with the number of terms that the study
ran, five on an end-of-study design and six on a curve, and with the same projection weight on every
plan and row of positive observation weight. Every plan of the model must be inside the measured range, because each coefficient reads
all of them. A static plan always is. A known rule or stochastic plan needs a follow share of at least
its bound in `MEASURED_MODEL_PLANS`, with the same limit on the probabilities as above, and a `Shift`
needs the classifier ratio route and a size within its bound. Any other model reads 40 with the reason
`"outside the measured magnitudes"`, or with the reason of its unmeasured plan.

More conditions keep a coefficient off its entry:

- A combination of the terms varies only between clusters, such as a site-level covariate. Its
  coefficient is learned from one point per cluster, and its interval covers too little. The check
  reads one plan at a time, and [point fits](#few-clusters) share it.
- Too few clusters decide the coefficient, such as one of a subgroup that two of ten clusters hold. The
  clusters that decide it must number at least 0.75 of the fit's effective clusters.
- On a curve, the clusters that follow the plans it reads number fewer than 0.4 of the fit's.
- The cumulative bound clips more than 5% of a node's scored rows, or meets the sparse-weight trigger of
  the status `"truncated_cumulative_plugin"`. This floor exclusion also applies at fixed bounds. The [coefficient decision](msm-projections.md#cumulative-clipping) uses the ratio and reach separately from this exclusion.
- The coefficient reads two rules or stochastic plans and no static plan. It is then their contrast, which
  reads 40 with the reason `"two non-static regimens"`.

On an end-of-study design the coefficient compares with its entry the effective number of clusters that
follow the plans it reads, as the plans' means do. Below 3 such clusters the interval is withheld, as
theirs is. Otherwise only the label changes: the interval's degrees of freedom count the [clusters that decide the coefficient](#leverage-of-a-projection-coefficient).

On the survival and competing-risks designs, most of these floors say where the fit starts to run
reliably. `LTMLE` refuses a working-model fit when all followers at risk of one plan have the same
outcome at a horizon, and the study counts a refused fit as a miss. The
[study page](method-evidence/few-cluster-longitudinal-msm.md#floors-set-by-refused-fits) names the
floors that rest on refusals alone.

### How the status is read

With fewer than 3 effective clusters (`MINIMUM_T_REFERENCE_CLUSTERS`), a $t$ reference has no
degree of freedom left. The fit takes `"no_cluster_variance_plugin"` and withholds its interval,
and F28 holds those counts.

The status is determined from prepared cluster labels, strata, weights and treatment arms, and on
a fold-evaluated fit from its folds, without reading a fitted quantity. The reference df reads the
estimate's curve through $K_{df}$. A fit has one status, so the stratum with the fewest clusters sets it for every
estimate. `"few_cluster_estimand_plugin"` and `"unmeasured_estimand_plugin"` are parameter
statuses beside it, read from the same count. Each estimate keeps the degrees of freedom of the rows it reads. The rule applies to
the in-sample and the cross-fitted `LTMLE` fit too, whose data hold no baseline strata.

At equal masses the rule counts contributing clusters. So 30 rows with `id=` and one row in each
cluster, unweighted, report $t_{28}$ intervals, and the same rows without `id=` use the normal
reference. The $t_{28}$ reference is the more conservative of the two.

The threshold is a reporting policy, not a coverage guarantee at 40 clusters. $K$ measures how the
weight mass concentrates over clusters, so a fit with 40 clusters that puts almost all weight on
one reads a small $K$ and a large $I$. It does not see concentration of a continuous exposure.
Inspect the weight report and overlap before using an interval.

| function in `cleverly.inference.cluster` | what it reads |
| --- | --- |
| `fewest_clusters` | the distinct cluster count with positive weight mass. On a fit with baseline strata, it also counts those clusters within each stratum and returns the smallest count |
| `effective_clusters` | $K$, $I$, $T_w$'s p-value and $K_{df}$ of the rows one estimate reads, as an `EffectiveClusters` record |
| `cluster_reference_df` | an `EffectiveClusters` record, as $\max(K_{df}-2,1)$, or `None` when both rounded counts are 40 or more |
| `fold_evaluated_reference_df` | a fold-evaluated estimate, as $J-V$, or $\max(K_{df}-2,1)$ when smaller below 40 |
| `smallest_training_clusters` | the fewest positive-mass clusters in one training complement of a fold-evaluated fit, which the training floor reads |
| `unequal_positive_cluster_mass` | the range of one estimand's denominator mass over the clusters with positive total mass, which the `cv_evaluation=True` refusal reads |
| `cluster_sizes`, `cluster_weight_mass`, `unequal_cluster_sizes` | the row count and the weight mass of each cluster, for the summary facts only |

The facts block of `TMLEResult.summary()` prints the cluster count, and the effective count when
the masses differ. It adds unequal row or
weight-mass ranges, including within-stratum ranges. It names clusters with positive weight mass
when some have zero mass, and the fewest contributing clusters in one stratum.
`LongitudinalResult.summary()` prints the cluster count too. It adds the count of clusters with
positive weight mass when some clusters have zero mass.

`FEW_CLUSTER_THRESHOLD` in `cleverly._inference_status` holds the count 40, and
`MINIMUM_T_REFERENCE_CLUSTERS` holds 3. `tests/unit/test_cluster_status.py`,
`tests/unit/test_longitudinal_cluster_status.py`, `tests/unit/test_few_cluster_reference.py` and
`tests/unit/test_cluster_interval_floors.py` hold a witness, a control, and a mutation for each
rule, and `tests/unit/test_effective_clusters.py` for $K$, $I$, $T_w$, $K_{df}$ and the variance.
`tests/unit/test_cluster_centring.py` holds them for the centring mass of each estimate.
[References](../references.md#grouped-folds-and-clustered-cross-fitting) gives the sources.

### Cluster jackknife

`LTMLE(cluster_variance="jackknife")`, or `Inference(cluster_variance="jackknife")` on a study,
replaces the cluster influence-curve variance of every reported estimate with the delete-one-cluster
jackknife. `TMLE` takes the same argument on a stacked cross-fitted fit from 10 positive-mass
clusters, and refuses it otherwise (the last table of this section). For each of the $J$
positive-mass clusters the fit refits every nuisance and redoes the targeting with that cluster
removed, giving $\hat\theta^{-g}$ on each estimate's inference scale. A `FittedPolicy` stays as each
fold of the full fit got it, because the target is the average over folds at those policies
([below](#a-fitted-policy-under-the-jackknife)).
The reported covariance is
$\frac{J-1}{J}\sum_g(\hat\theta^{-g}-\bar\theta)(\hat\theta^{-g}-\bar\theta)^\top$, and the
interval keeps the $t$ reference of [Few clusters](#few-clusters). A contrast, a ratio or a
transform takes its variance from that covariance through its gradient. Fang et al. (2025),
Section 3.3, use the cluster jackknife as a small-sample variance for cluster-randomized trials
with Cox models, and prove no result.

With every nuisance a finite-dimensional model fitted by smooth estimating equations, the
estimator is an M-estimator over independent clusters. A one-step expansion then gives
$\hat\theta^{-g}-\hat\theta=-\tilde\psi_g/(J-1)+o_P(J^{-1})$, with $\tilde\psi_g$ the cluster
total of the stacked influence function, nuisance scores included. The jackknife variance is
therefore the cluster variance of $\tilde\psi$ to first order, and the interval has the limit of
the shipped one. With an estimated, correctly specified parametric propensity and a misspecified
outcome regression, $\tilde\psi$ is the efficient curve minus its projection on the propensity
scores, so the reported influence-curve variance is conservative and the jackknife is not. A
data-adaptive learner would need a stability bound on its refits that no source read here gives.

The option therefore runs only where that argument can hold, and refuses the rest before any
learner with code `inference_gap` and roadmap
[F28](../roadmap.md#f28-finite-sample-limits-of-clustered-intervals):

| condition | why |
| --- | --- |
| each nuisance in use is `LogisticRegression`, `LinearRegression`, `GLM`, a Super Learner of those, a learner whose class declares `cleverly_learner_family = "parametric"`, or a declared known mechanism | the expansion needs finite-dimensional smooth estimating equations |
| a cross-fitted fit's drawn split puts at least 2 positive-mass clusters in every fold | a refit holds the split fixed and removes one cluster from its fold, so a fold must not empty. A `FittedPolicy` has run its `fit` once per fold by the time this check reads the split |
| a plain `"tmle"` fit with one split: not fold-evaluated, not fold-targeted, `repeats=1` and at most one split given to `refit`, no learned rule, incremental intervention, effect-modification projection, policy-weighted variance, or continuous treatment, and at a point treatment no vector treatment | each of these centres its variance within folds, aggregates over splits, or moves its target with the refit |
| `n_bootstrap=0` | the bootstrap and the jackknife both replace the variance (`invalid_declaration`) |

The learned rule here is `LearnedRegimen` or a point-treatment rule, whose choice comes from the
nuisances that each refit replaces. A `FittedPolicy` is not one.

`SDR` and `IPSI` take no `cluster_variance` argument, and `SDRMethod` and `IPSIMethod` refuse
`Inference(cluster_variance="jackknife")` at construction with the same reason.

A refit that raises, or that withholds an estimate's interval for a reason other than an
estimate outside its bounds, leaves that estimate's jackknife undefined. The estimate then takes
the status `"jackknife_refit_plugin"`, which withholds its interval, and the fit emits a
`DataWarning` naming each cluster. A jackknife fit reports no simultaneous band, and
`simultaneous_bands()` refuses it. The truncation curve, the marginal sensitivity bounds and the
omitted-variable confidence limits read the influence-curve variance at refitted or re-targeted
nuisances, so each refuses a jackknife fit with its reason. `to_frame()` adds `variance_source`,
`influence_curve_std_err`, `jackknife_std_err` and `jackknife_failed_refits`.

Each refit takes the targeting controls of the fit (`stopping`, `step_bound`, `max_iter`,
`submodel_alpha`, `node_bounds` and the rest). Stopping early alone does not remove a
refit from the variance. The exceptions above still withhold the interval when a refit's score
equation separates or a positive hazard lower bound meets a regimen with no events.

**A declared node bound can make the standard error much too small.** When a
refit's event proportion falls outside `node_bounds=`, its estimate can stay near the bound.
Several such refits differ too little from each other, even if the full fit converged. The table is
from simulated end-of-study `LTMLE` fits with a node bound of 0.03, 12 rows per cluster and 600
samples per setting. It covers the mean of the regimen near the bound, in the samples where the
full fit converged, at least one refit did not, and both fits show an interval. The last column is
the same samples without the bound, whose estimates differ by less than 0.002. Settings with fewer
than 40 such samples are left out.

| clusters | true risk of the regimen | samples | coverage with the bound | coverage without it |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.05 | 164 | 0.99 | 1.00 |
| 8 | 0.08 | 116 | 0.73 | 1.00 |
| 8 | 0.10 | 85 | 0.42 | 0.87 |
| 20 | 0.05 | 119 | 0.61 | 1.00 |

In each row the median standard error was 0.61 to 0.68 of the one without the bound. Where every
refit converged, the two coverages differed by at most 0.01. The risk difference against a regimen
with a risk of 0.32 lost less: it covered in 93% to 96% of the same samples, with a standard error
about 0.95 of the one without the bound. A hazard fit (`survival_model="hazard"`) can have the same
problem. Its loss of coverage was smaller in the one simulation run.

#### Checking node bounds in variance refits

`LTMLE` issues one `DataWarning` if targeting fails to converge at a node with a declared bound in
a returned jackknife or [replicate refit](#replicate-weights). For a hazard walk, the test is
nonconvergence of the walk and a declared hazard bound at or before the horizon of the fit
carrying that walk. A joint walk can couple several causes, regimens and horizons. The warning
lists the targeted regimens and horizons and up to ten applicable bounds on the hazard scale.
It cannot locate the failure within the walk or tell which intervals it affects.

The count includes each matching deletion of a positive-weight cluster or positive-scale replicate
column once, even when the refit withholds estimates. A refit that raises or stops before fitting
for lack of followers contributes nothing to the count. The warning identifies the first match
in task order by internal cluster code or column name. For an iterated mean it gives the regimen,
cause, horizon, node, grid time and bounds in outcome units. The check includes all fitted
horizons, even after isotonic pooling or selection of the reported levels.

A step limit can stop targeting even when the bound has no effect on the standard error.
Conversely, clipping predictions can change a refit's estimate even when every solve converges.
**Silence does not show that the standard error is right.** The warning changes no estimate,
interval or support label.

Inspect the indicated deletion or column for sparse follow-up. If the warning appears or a bound
is close to a regimen's event proportion, repeat the fit without `node_bounds=` when scientifically
reasonable. Keep the same design and seed and compare estimates, standard errors, contrasts and
bands across the curve. Report the sensitivity before relying on the intervals, including any
change in scientific assumptions or any status that withholds an interval. Neither fit guarantees
coverage, and choosing between them by significance invalidates the comparison.

A cap on the steps did no harm in the settings tried. In simulated `TMLE` fits with 20 replicate
columns, `step_bound=0.1` and `max_iter=5`, 234 samples had a converged full fit and at least one
refit that stopped early. The risk difference and its standard error equalled those of the default
controls, because the capped fits had almost solved the score equation. This does not cover a cap
that stops a refit far from its solution.

A full fit that itself did not converge reports a `ConvergenceWarning`, and its interval can miss
too. With a true risk of 0.05, 8 clusters and the bound of 0.03, the interval of the regimen's mean
covered in 39% of 89 such samples, against 100% without the bound. With `submodel_alpha=0.99`, 20
replicate columns and about 1.5% events, the interval of the risk difference covered in 87% of 205,
against 93% with the default. Remove or widen the bound, or use the default
`submodel_alpha="auto"`.

#### Evidence for cluster floors

The two floor studies compare the jackknife (C) with the shipped reference (A) and with Wang et
al.'s inflated variance (B), $\frac{J}{J-p}\hat\sigma^2$ on $t_{J-p}$, on the same draws:

| fit family | jackknife | as shipped |
| --- | --- | --- |
| in-sample `TMLE` | not admissible from 5 clusters: at `equal10` the paired coverage gain over (A) has lower ends near -0.17 at 5 clusters and -0.08 at 6, against the margin -0.03, and the pooled gain has lower ends -0.012 and -0.013 against -0.01. Each single count from 7 passes | refused before any learner, code `inference_gap`, roadmap F28 |
| stacked cross-fitted `TMLE` | admissible from 10 clusters, at `g_bounds="auto"`, where it covers 0.939 to 0.957 ([`few-cluster-floor-stacked`](method-evidence/few-cluster-floor-stacked.md)) | an option from 10 positive-mass clusters (`STACKED_JACKKNIFE_CLUSTERS`) under the experimental label. Below 10 it is refused before any learner, code `inference_gap`, roadmap F28 |
| in-sample `LTMLE` | admissible from 6 clusters | an option under the experimental label |
| cross-fitted `LTMLE` | admissible from 10 clusters | an option under the experimental label |

No support row lists the jackknife, so its intervals stay experimental. (B) is the most often
calibrated construction for in-sample `TMLE` and both `LTMLE` fits, but (A) is for stacked
`TMLE`, and the declared rule adopts (B) only when it wins every compared family. The package keeps
(A). [`few-cluster-floor-tmle`](method-evidence/few-cluster-floor-tmle.md) gives the counts, and
[`few-cluster-floor-stacked`](method-evidence/few-cluster-floor-stacked.md) re-measures the stacked
jackknife at the default bounds.
`tests/unit/test_cluster_jackknife.py` checks the formula, the leave-one-out values against
independent refits, the fixed split, the nuisance term at 100 clusters, each refusal, and a
mutation for each.

`replicate_variance="refit"` on a replicate design ships for an in-sample `TMLE` where this
jackknife is refused. Its JK1 deletions are these refits, and the refusal rests on the floor
measurement from 5 clusters. The refit route requires a design df of at least
`REPLICATE_DF_FLOOR` (15, because study `replicate-weight-tmle` passes there and measured no smaller df) on the design and on each
declared baseline stratum, and refuses below it ([Replicate weights](#replicate-weights)).

#### A fitted policy under the jackknife

The target of a `FittedPolicy` is $V^{-1}\sum_v\Phi(P_0,d_{n,v})$, the average over folds at the
policies $d_{n,v}$ that this split gave ([fitted policies](longitudinal-tmle.md#data-tuned-caps-and-fitted-policies)).
Each refit evaluates $d_{n,v}$ on the kept rows and does not call `fit`. A refit with another policy
would estimate another target, and the jackknife would count the difference between the targets as
sampling error.

No source gives a jackknife for this target. With a fixed number of folds, the expansion above
extends to it: $\hat\Sigma_J$ is consistent for the variance of the linear part of
$\hat\theta-V^{-1}\sum_v\Phi(P_0,d_{n,v})$ as $J$ grows, under these conditions.

- The clusters are independent and represent their population. The split is drawn independently of
  every measurement, and each fold keeps a positive share of the clusters. The library's own draw is
  independent. A split chosen from the data and passed to `refit` is not.
- $J$ times the variance of the linear part stays between two positive bounds, and no few clusters
  decide it. For fixed cluster masses $w_i$ scaled to mean 1, it is enough that
  $\sum_i w_i^2=O(J)$ and $\max_i w_i^2/\sum_i w_i^2\to0$, with contributions centred given the
  masses, bounded cluster means and coefficients, and bounded fourth moments of the scores. Random
  masses need a bound on the tail of their distribution too. A largest cluster whose share of the
  mass vanishes is not enough.
- Each nuisance is a smooth finite-dimensional model with its equations solved. The derivatives of
  those equations have bounded inverses near the limit, and the bounds on the treatment and
  censoring probabilities are inactive.
- Each fold's policy settles, as the second condition of Hubbard et al. (2016), Theorem 1, asks, and
  the nuisance terms at it converge.
- The treatment and censoring models are correct. The outcome regressions can be wrong.
- The remainder of the full fit is $o_P(J^{-1/2})$. The remainders $\rho_g$ of the deletions
  $\hat\theta^{-g}-\hat\theta$ satisfy $\sum_g\rho_g^2=o_P(J^{-1})$. Both hold uniformly over the
  policies that `fit` can return.

The library checks none of these. All but the fourth, and the uniformity in the last, are what the
jackknife of a fixed regimen needs too, the condition on the cluster masses included. For a fixed
regimen the outcome regressions can also be right in place of the treatment model. When the outcome
regressions are wrong, the default influence-curve variance can differ from the jackknife to first
order, because it leaves out the estimated treatment and censoring models. The two agree where the
targeted means do not move with those models to first order. Nothing is claimed with
a wrong treatment or censoring model, or where the policy does not settle.

**The limit near a tie.** A policy does not settle when `fit` switches a whole group between
policies that are about equally good, however many clusters there are. If the choice is also linked
to the errors of the estimate, the errors of the folds can depend on each other through it. No
variance here estimates that part, and the interval can lose coverage. A choice that is independent
of those errors does not cause this loss. In two simulated designs with an exact tie and
100 clusters, 95% intervals covered as follows (spread: the mean standard error over the true one):

| design | default variance | this jackknife |
| --- | --- | --- |
| one normal mean per arm and cluster, 100,000 samples | 0.886 | 0.903, spread 0.84 |
| a strong covariate in the treatment model only, 20,000 samples | 0.951 | 0.926, spread 0.88 |

Neither variance is the better one in general.

In `LTMLE` fits with 100 clusters whose step reads the outcome, the jackknife covered 0.893 and the
default 0.877 (300 samples). A step that never reads the outcome can lose as much when it switches on
a covariate that changes the effect: 0.873 at 100 clusters and 0.868 at 300 in one design. A cut on
tied values of a covariate switches all of them together and loses the same way (0.866 to 0.872),
while a cut that moves smoothly through a covariate does not. In these designs the loss was gone when
the policies differed by about three standard errors. They are examples and not a bound.

Each interval that reads a policy fitted at a visit with treatment categories states this limit in
its support reason, under both variances, and reads `experimental`. A risk or a restricted mean that
ends before the first such visit does not state it, unless `isotonic=True` averaged it with a later
risk. A visit that holds one dose does not state it either. A
visit with categories beside a dose states it under the default variance, the only one that takes
such a visit.

`tests/unit/test_cluster_jackknife_fitted.py` compares each refit with a fit that calls `fit` again
and gets the same policies, for contrasts, weights, survival, competing causes, a repeated outcome, a
held decision and a vector node, and holds a mutation for the fold, the visit and the regimen.

### Replicate weights

Longitudinal support checks count only rows with positive observation weight, including
in refits and training complements. Each regimen needs followers at every node through
its last horizon. If a policy gives a level positive probability on any positive-weight
row at risk, some positive-weight follower in the training sample must receive that
level. A bootstrap draw or replicate that loses support counts as failed. If all followers
have already had the event, ask for an earlier horizon or fit the other regimens alone.

`replicates=` (`cleverly.ReplicateDesign`) declares survey replicate weight columns $w_{r}$,
$r=1,\dots,R$, beside the full-sample weight $w$. The estimand stays $\Psi(P_w)$ of
[observation weights](../user-guide/data-design.md#observation-weights-are-not-estimand-weights),
and the point estimate is unchanged in sample. A cross-fitted fit with `strata=` deals whole PSUs
to $\min(n_\text{folds},\min_h n_h)$ folds within strata, so its estimate is that split's.
[Replicate weights](replicate-weights.md) states what
the interval estimates, its conditions and when to choose each variance. With multipliers $m_{ri}=w_{ri}/w_i$ (0 where $w_i=0$) and
the estimate's curve $\mathrm{IC}$, the default `replicate_variance="linearized"` reports

$$
\hat\Sigma=\text{scale}\sum_r \text{rscale}_r\,(t_r-c)(t_r-c)^\top,\qquad
t_r=\frac1n\sum_i m_{ri}\,\mathrm{IC}_i,
$$

with $c=t_0=\bar{\mathrm{IC}}$ under `mse=True` and the mean of the $t_r$ with positive rscale
otherwise. `mse=None` resolves (`ReplicateDesign.resolved_mse`) to `True` for every type but the
bootstrap. The PSU groups come from `id=`, from the rows each replicate zeroes
(`group_source="zero_pattern"`), or, for unadjusted Fay, from the rows each replicate weights up
(`"fay_pattern"`).

| type | scale | rscale |
| --- | --- | --- |
| BRR | $1/R$ | 1 |
| Fay ($\rho$) | $1/\{R(1-\rho)^2\}$ | 1 |
| JK1 | $(R-1)/R$ | 1 |
| JKn | 1 | $(n_h-1)/n_h$, derived from the deletions within `strata=`, or declared |
| bootstrap (mean of $K$, `bootstrap_average=`) | $K/(R-1)$ | 1 |
| other | declared | declared |

On a stratified design with two PSUs per stratum and a mean-zero curve, BRR on a fully balanced
Hadamard design, Fay and JKn equal $\sum_h(T_{h1}-T_{h2})^2/n^2$ exactly, and JK1 equals the
cluster influence-curve variance of the PSUs (`tests/unit/test_replicate_weights.py`, T2 and T3).
Every interval uses a t reference on the estimate's structural design df: the rank of the
group-by-replicate zero indicator minus 1 for BRR, the rank of the up-weighting indicator minus 1
for unadjusted Fay, the groups minus 1 for JK1, the groups minus the strata for JKn and the
bootstrap, and `degf=` for `"other"` and adjusted Fay. A declared `degf=` caps it, and so do the
positive-weight PSU groups the estimate reads, minus 1. The bootstrap reads
$\nu=(1/\text{df}+1/(R-1))^{-1}$. A df below 1 withholds the fit's intervals
(`"no_cluster_variance_plugin"`).

`replicate_variance="refit"` refits the in-sample `TMLE` once per column on the weights $m_rw$ and
reports the same quadratic form of the refitted estimates. It takes the cluster jackknife's learner
rule (GLM learners or a declared mechanism) and refuses cross-fitting, `n_bootstrap`, the
constructions the jackknife refuses, and a design df below `REPLICATE_DF_FLOOR`. A refit that
raises gives `"replicate_refit_plugin"`. On `LTMLE` the refit takes the same learner rule on every
role, in sample, with no df floor; `LTMLE`, `SDR` and `IPSI` read the linearized form from their
stored curves ([longitudinal fits](replicate-weights.md#longitudinal-and-survival-fits)). A ratio
or contrast of replicate estimates reads the replicate records of its inputs under either route.

With `node_bounds=`, the [variance refit warning](#checking-node-bounds-in-variance-refits)
counts only returned `LTMLE` refits with positive rscale. A zero scale changes nothing about the
checks for failed refits.

A coefficient that [too few units decide](#leverage-of-a-projection-coefficient) is withheld but keeps the
refitted values, so a contrast in which the thin level cancels has the refitted variance too. The
cluster jackknife does the same.

The operator does not re-centre a curve, so $t_0$ is the score the targeting left unsolved. A
converged fit bounds it: with $\tau_j$ the threshold of score column $j$ (the declared rule's, or
the tolerance times the column's score scale under `stopping="relative"`) and $\lambda$ the
estimate's gradient in the column means, $|t_0|\le\tau=\sum_j|\lambda_j|\tau_j$. A ratio and a
derived contrast take $\lambda$ from the exact linear map of their curves onto the columns'. The
fit warns, naming the estimate, when $|t_0|>1.01\,\tau$, which means the stamped curve is not the
estimate's (T2b and T13).

A fit stopped at `max_iter`, a fold-targeted fit under a declared rule
and a doubly-robust fit are not checked. A longitudinal fit takes the bound from each regimen's
node scores ([longitudinal fits](replicate-weights.md#longitudinal-and-survival-fits)). Under a declared rule the remaining score still widens
each interval, and that widening adds to the replicate half-width.

`simultaneous_bands()` on replicate estimates draws $Z=B^\top\xi$ with $\xi\sim N(0,I_R)$, where
$B_r=\sqrt{\text{scale}\cdot\text{rscale}_r}\,(t_r-c)$, so $Z$ has covariance $\hat\Sigma$. Two-point
multipliers over $R$ rows are not Gaussian, so `multiplier_kind` is not read. Under `"refit"` the
band draws from the refitted covariance through its symmetric square root. `band_reference="t"`
puts each critical value on the estimate's `reference_df`, so the band of one estimate is its interval.
A normal band over a coefficient that few sampling units decide is refused. A fit reports no default band, as a
clustered fit with a t reference does.

Study [`replicate-weight-tmle`](method-evidence/replicate-weight-tmle.md) supports intervals for point
`TMLE` arm means and the ATE on the stacked linearized `T59` rows with declared bounds. The
in-sample linearized and refit rows lack declared bounds and their intervals read experimental. Study
[`replicate-weight-ltmle`](method-evidence/replicate-weight-ltmle.md) supports in-sample `LTMLE`
regimen means and their difference on the configurations of rows `G67`
([replicate weights](replicate-weights.md#validation)); every other replicate fit reads
experimental. A fit whose design and declared baseline strata are at or above
`REPLICATE_DF_FLOOR` reads the `"replicate"` dependence tier, and one below it
`"replicate_below_floor"`, which names the floor in its reason and reads experimental.
An estimate whose own design df is below the floor, such as an indicator projection over a few
PSUs, names the floor too and reads experimental on a `"replicate"` fit (T20).

## Transformed parameters

For a point treatment, the `derived` kind on a support row and supported inputs are
necessary for a supported post-fit ratio. The fitted arms, reference arm, ratio, estimation
procedure and interval must also match a measured comparison. For example, the
[in-sample](method-evidence/canonical-point-treatment-tmle.md) and
[stacked](method-evidence/stacked-point-treatment-cv-tmle.md) binary studies scored
pointwise 95% log risk and log odds ratio intervals. The result cites the matching study.
Evidence for the input means and their simultaneous band stays with those results.
An attached [bootstrap interval](#bootstrap) needs its own evidence.

A function passed to `result.contrast()` on a point-treatment fit remains experimental.
Matching a fitted value and gradient establishes local agreement only. For example, adding
$(a-\hat a)^2$ to $a-b$ leaves both unchanged at the observed risks $(\hat a,\hat b)$.
Even matching the [MOVER construction](#small-sample-scale) cannot verify a callback.
Use the fitted ATE for the measured difference.

With missing outcomes, discard zero slopes in the gradient of the reported contrast.
For one remaining slope $c$, multiply that risk's allowance by $c^2$. For two
opposite slopes $(c,-c)$, multiply the difference's own allowance by $c^2$.
A constant shift contributes no variance. This is a first-order rule even for a
nonlinear function because its linear approximation has the same influence curve.
A multiple of one risk or of a difference, plus a constant, also takes the fitted
interval, scaled and shifted. A nonlinear function gets a symmetric interval instead,
because the range of a risk does not give the range of the function.

For other gradients, such as the mean of two risks, there is no general rule.
If an input with nonzero slope has extra variance and the contrast adds none,
the support reason warns that the interval can be too short.

Let $h$ be a smooth function of estimates $\hat\psi$ with joint influence curve $IC$, and
$f$ a monotone transform with derivative $f'$. For ordinary Wald limits, $q$ is the
two-sided normal or Student $t$ critical value at the applicable degrees of freedom, including
the [arm leverage cap](#arm-leverage-correction). The standard error uses the curve on the
inference scale. A bounded difference follows the [two rules](#small-sample-scale) for its components.

| construction | estimate | curve on the inference scale | interval |
| --- | --- | --- | --- |
| `contrast(h, names)` | $v=h(\hat\psi)$ | $\nabla h^\top IC$ | $v \pm q\,se$ |
| `contrast(h, names, scale="ratio")` | $v=h(\hat\psi)>0$ | $\nabla h^\top IC / v$ | $\exp(\log v \pm q\,se)$ |
| `contrast(h, names, transform=f)` | $v=h(\hat\psi)$ | $f'(v)\,\nabla h^\top IC$ | the sorted pair $f^{-1}(f(v) \pm q\,se)$ |
| `ratio(a, b)` | $v=\psi_a / \psi_b$ | $IC_a/\psi_a - IC_b/\psi_b$ | $\exp(\log v \pm q\,se)$ |

These are the symmetric base intervals. For a ratio of two distinct static
arms see [risk ratios of static arms](#risk-ratios-of-static-arms). A named ratio
and a custom quotient can therefore give different limits and p-values.

The transform row is `ci(contrast = list(f, f_inv, h, fh_grad))` of R `drtmle` 1.1.2
(`R/confint.R`, lines 146 to 167). `drtmle` takes the gradient of $f \circ h$. This package takes
$\nabla h$ and $f'$ and applies the chain rule. The limits are sorted after the inverse map, so a
decreasing $f$ gives an ordered interval. `drtmle` does not sort them. A `Transform` built
from lambdas does not pickle. A fit never stores a transformed estimate.

With repeated splits, `result.contrast(h, names, transform=f)` applies $f$ within
each split. Both the variance and the displacement from the median enter the
pooling rule on that scale. The median alone cannot recover those terms.
`cleverly.inference.results.transform_estimate` raises `ValueError` on a pooled
median or an estimate that already has a transform. To change scales, apply
the new transform once to each original estimate before calling `median_estimates`.

For the same positive quotient $h=x/y$ and analytic gradient $(1/y,-x/y^2)$,
`Transform.log()` and `scale="ratio"` both apply the log slope $1/h$. Their standard
errors and intervals agree. Their p-values agree at a common positive null.
For the [risk ratio example](../user-guide/inference.md#ratios-differences-and-tests-of-estimates),
compare `ratio.wald_test(null=1).pvalue` with `logged.wald_test(null=1).pvalue`.

Only the ratio defaults to 1. The log of the transformed contrast's default null, 0,
is undefined, so its default test raises an error and its table shows no p-value.

For an ordinary Wald interval, `estimate.wald_test(null=c)` reports the statistic
$(\tilde\psi - \tilde c)/se$ and the two-sided tail probability under the same reference.
The normal case corresponds to `wald_test(null = )` of R `drtmle` 1.1.2
(`R/test.R`, lines 85 to 183).

For a ratio $\tilde c = \log c$, so $c$ must be positive.
A transformed contrast uses $\tilde c=f(c)$. The default null is 1 for a ratio and 0
for a level, difference or fraction. Supply a null in the transform's domain when it excludes
the default. A non-inferential estimate refuses `wald_test` and `pvalue`.

`tests/unit/test_contrast_conveniences.py` checks each row against a longhand statement. It also
runs one mutation control for each transform and gradient.
`tests/unit/test_point_contrast_arithmetic.py` reconstructs the residual shares, projected
variance and interval endpoints for binary arm comparisons.

Implementation:
[`inference/influence.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/influence.py),
[`inference/delta.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/delta.py),
and
[`inference/cluster.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/cluster.py).

## Simultaneous bands

A fit that reports several correlated parameters needs error control over the family and not over
each interval separately. The multiplier bootstrap draws from the joint influence matrix and
estimates a familywise critical value. The exact quantile of the max-$t$ statistic is at least
$z_{1-\alpha/2}$, because the maximum dominates each member. On strongly correlated members the
Monte Carlo quantile can fall below that bound, so a critical value below it is raised to it
(`tests/unit/test_inference.py`, the three-copies test).

| choice | what it does |
| --- | --- |
| `simultaneous=` | turns the familywise band on. The default depends on the estimator (below) |
| `n_multiplier=` | the number of draws: 10,000 by default on every engine. Fewer than $\lceil 1/\alpha \rceil$ are refused, because the $1-\alpha$ quantile would fall on or past the largest draw |
| `multiplier_kind=` | the multiplier distribution: `mammen` (the default), `rademacher`, or `normal` |
| `band_scale=` | the scale of the band of a probability or of a difference of two probabilities: `logit` (the default) or `identity` |
| `band_reference=` | the reference each estimate's band slice is read on: `normal` (the default) or `t`, a Student $t$ per estimate ([The t reference](#the-t-reference)) |

| estimator | the band by default |
| --- | --- |
| `TMLE` and the estimators built on it (`DRTMLE`, `CTMLE`, `AdaptiveIPTW`); `LTMLE`, `SDR`, `IPSI` and the sequential baselines; `StructuralNestedMean`; `BlipProjection`, over every node's coefficients | on (`simultaneous=True`). A fit whose status withholds the interval, such as a selector-path `CTMLE`, builds no band |
| `DoseResponseTMLE` | always on, over every declared pair; the estimator takes no `simultaneous=` |
| `ContinuousSurvivalTMLE` | off; pass `simultaneous=True` |
| `SurvivalDRTMLE` | off, and `simultaneous=True` is refused: each horizon is targeted separately, and no source treats the joint curve of separately targeted horizons ([X62](../roadmap.md#x62-other-dr-tmle-and-c-tmle-compositions)) |
| `SurvivalCTMLE` | off, and `simultaneous=True` is refused: no result supports a confidence statement after the collaborative selection |
| the adaptive TMLE of a trial with external data | none; the method takes no band settings |

The band's settings (Mammen multiplier, logit scale, 10,000 draws) are the same for
`simultaneous_bands()`, `median_bands()`, every estimator and `Inference`. The logit scale maps only an estimate that carries
its range. `DoseResponseTMLE` passes none, so its band is the Mammen band at 10,000 draws on the
identity scale, and a limit can leave [0, 1]. The module docstring of
[`inference/multiplier.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/multiplier.py)
says why each choice holds, and `tests/unit/test_band_defaults.py` pins every signature to it. A
projection curve's band (`ProjectionCurve.band()`, `TMLEResult.effect_curve()`) is a different
object and keeps the Rademacher multiplier at 1,000 draws.

The result tables below print the band's own label beside its limits, because that label can differ
from the label of a row's estimate. `to_frame()` of a point-treatment, longitudinal, blip,
structural or continuous-time result names the columns with the prefix `simultaneous`. The
dose-response frame and the `curve()` tables of the longitudinal and continuous-time results use
the prefix `band`. A targeting curve is the exception: its table prints `band_lower` and
`band_upper` with a `status` for each row only, and no label for the band.

| column, after the prefix | content |
| --- | --- |
| `_lower`, `_upper` | the limits, matched to the row by estimand name; `curve()` maps them to the requested view as it maps the interval |
| `_support` | the label of the whole band, `result.simultaneous.support.label` or `result.band.support.label` |
| `_support_reason` | the full reason, for a supported band too |
| `_support_evidence`, `_support_limits` | the evidence and the stated limits, each joined by `;` |

`_support` is null on a row the band leaves out, such as a parameter whose interval is withheld. A
fit with no band has none of the columns. They describe the multiplier band: a bootstrap band stays
in `result.bootstrap_band`. `SimultaneousBands.to_frame()` carries the same label without a prefix.
`tests/unit/test_band_exports.py` checks each table against its band, and
`tests/unit/test_continuous_survival_functionals.py` checks the limits in the continuous-time
`curve()`. For the point, longitudinal
and dose frames it repeats the check after a save and load and after a round trip through CSV.

A band reads `supported` only when the fit's support row lists the band kind and a registered band
cell measured the band for that row. `BAND_CELLS` in
[`_support_families`](https://github.com/esbraun/cleverly-tmle/tree/main/src/cleverly/_support_families)
names each row's cells, and `tests/unit/test_band_cell_mapping.py` ties every entry to a positive
`*__simultaneous_band` row of a study the row cites. `T_BAND_CELLS` does the same for the $t$
reference. The band must also use a multiplier kind, band scale and reference that the row's
cells measured. Any other choice makes the band `experimental` and
leaves the pointwise intervals as they are, because pointwise inference never reads the
multiplier.

For pooled cross-fitting on a binary treatment and outcome (row `T02.binary`), the
[default band study](method-evidence/default-simultaneous-bands.md) measured
`default_fit__simultaneous_band` with ten folds, and the
[five-fold study](method-evidence/five-fold-cvtmle.md) measured the same band with five. The row requires a 95% band (`alpha=0.05`)
with Mammen multipliers, at least 10,000 draws, `band_scale="logit"` and the normal reference.
The band must contain exactly `ate`, `att`, `atc`, `ey1`, `ey0`, `rr` and `or` after exclusions.
Reordering these estimates preserves the maximum in each draw. Adding, dropping or replacing
an estimate can change the critical value, so the recomputed band reads `experimental`.

For example, adding `ey_obs`, `par` and `paf` can leave ten `supported` pointwise intervals.
The study measured that ten-member band in sample (`ordinary_binary`), so it gives no joint
coverage evidence for the cross-fitted band.

Every committed band cell of a fit's multiplier band measures the default band. (The curve bands of
`targeting-curves` and the bootstrap band of `long-horizon-categorical-ltmle` are other objects.)
The band-finite-sample rerun re-measured each cell the change moved on its committed fits
(`tests/canonical/band-rerun-plan.json` lists them, and
`tests/canonical/band-rerun-decision.json` records each reading). Every cell that `BAND_CELLS` maps
to a row passes, so each row it names lists `multiplier_kind="mammen"` with
`band_scale="logit"` and the normal reference. Five cells that were red before the rerun passed and left their red-cell
ledgers under the declaration's rule that a red cell turns green when its rerun reading passes.
That reading re-reads the same replicates under the new band, paired, rather than replicating
them independently; the cells were selected on the same data; and no family-wise control spans
the 81 per-cell 99% tests.

A red cell also binds a row whose band another cell licenses: the
`categorical_ltmle` cell of `default-simultaneous-bands` measures the default band of row
`G08.in_sample` at joint coverage 0.9191 to 0.9458, so that row's default band reads
`experimental` with the reading as its reason. The same applies to `T30` for the `cde_z0` cell.
These limits apply only to the default band because
[the t reference](#the-t-reference) has cells of its own on those rows.

Row `D09` licenses its band at 1,000 draws, the count `multi-arm-mar-drtmle` pins by design, and
every other row needs at least 10,000. `composite-missing-drtmle` pins 1,000 draws too, but its
band cells license no row. Fewer draws make the band `experimental`. The `rademacher` and
`normal` multipliers and `band_scale="identity"` read `experimental` on every row, with the reason
"no registered study after band-finite-sample". The `longitudinal-sdr` study still reports the
former default band (Rademacher, identity scale, 2,000 draws) on its own fits, at joint coverage
0.931 (99% interval 0.926 to 0.937), in a row that states no verdict
([`longitudinal-sdr`](method-evidence/sequentially-doubly-robust-estimation.md)).

A family that holds a cross-fitted [learned-rule value](point-treatment-tmle.md#learned-rules), such as
its strata, takes Sidak's critical value $\Phi^{-1}\{(1 + (1 - \alpha)^{1/k})/2\}$ for $k$ estimates
(`sidak_critical_value`). The multiplier draws read the influence curves, which do not hold the
covariance between the folds, so their correlations are not those of the reported standard
errors. Sidak's value is at least the critical value of jointly normal estimates under any
correlation.

### The band scale

On a binary outcome a mean of the outcome under an intervention is a probability, and the Wald
standard error of a probability moves with the estimate: above 0.5 a high estimate has a small
standard error. At moderate effective sample sizes this coupling makes a max-$t$ band on the
identity scale under-cover even when every pointwise interval is calibrated
([Brown, Cai and DasGupta 2001](../references.md#intervals-for-a-proportion); the [SDR study](method-evidence/sequentially-doubly-robust-estimation.md) measures
it). `band_scale="logit"` builds the band of each bounded estimate on
$f(\psi) = \operatorname{logit}((\psi - a)/(b - a))$, where $(a, b)$ is its range:

$$
f^{-1}\bigl(f(\hat\psi) \pm \hat c\,\widehat{se}\,f'(\hat\psi)\bigr).
$$

For a probability that is the logit band, and for a difference of two probabilities, whose range is
$(-1, 1)$, it is the $\operatorname{atanh}$ band. The limits stay inside the range and are
asymmetric away from the middle of it. The max-$t$ statistic does not change when one column of the
influence curves and its standard error are rescaled together, so $\hat c$ is the same on every
scale and the logit band costs nothing beyond the identity band.

| estimand, binary outcome | range the logit band reads |
| --- | --- |
| a mean under an intervention, regimen, policy, regime, tilt or the observed law | $(0, 1)$ |
| a difference of two such means, including `att`, `atc` and `par` | $(-1, 1)$ |
| a ratio | no bounds, with a skew-widened $t$ on the log scale for overlapping policies or [one-sided widening for static risks](#risk-ratios-of-static-arms) |
| `paf` | no bounds, with a skew-widened $t$ on the identity scale |
| `contrast(..., transform=)` | no bounds, with a skew-widened $t$ on the transformed scale for two overlapping policies |
| a projection or MSM coefficient | no bounds on its own scale |
| any parameter of a continuous outcome, with or without `q_bounds` | none |

Each target declares whether it is a mean, a difference of means, or neither
(`Target.bounded`), and `ParameterEstimate.bounds` carries the range only when the outcome is
binary. An estimate on or outside its range with a positive standard error has no logit band: a
one-step estimator such as `SDR` can report a level outside $[0, 1]$.
`simultaneous_bands()` and `median_bands()` then raise `CapabilityError`, and a fit skips its
band and names the estimate in `summary()`. A zero standard error at a bound gives the point band.
The pointwise intervals keep the identity scale on every setting.

`multiplier_kind="mammen"` draws Mammen's two-point multiplier, which matches the third moment of
the influence curves as well as the first two. The critical value keeps the standard errors fixed
across draws. A bootstrap-$t$ that restudentizes each draw breaks on a sparse column: a draw that
gives no weight to the few units carrying the column has a zero standard error.

On a clustered fit the multiplier draws perturb whole clusters, the unit its standard errors
read. A fit passes its own cluster codes. A direct call to `simultaneous_bands()` or
`median_bands()` on estimates that read fewer clusters than rows needs them as `cluster=`, and
refuses without them, with codes for fewer clusters than the estimates read, or with one code
per row (`invalid_declaration`). A finer grouping than the fit's is not detected: one draw per row ignores the within-cluster correlation and gives a
critical value too small for the cluster standard errors.

Ordinary and cluster resampling both preserve the declared independent unit. Whole-cluster
resampling gives each sampled occurrence a distinct cluster code. Repeated draws of one source
cluster therefore remain separate for fold construction and variance estimation.

Bootstrap configuration is refused for engines that cannot implement it. An engine does not
accept and then discard this configuration. `TMLE` and `LTMLE` both take `n_bootstrap=`, and each
replicate refits the whole estimator. The
[longitudinal bootstrap contract](longitudinal-tmle.md#the-full-refit-bootstrap) states what a
replicate resamples and refits.

The
[full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md)
measures the percentile interval with correctly specified cell-mean nuisances on finite binary
laws, at $n = 1000$, and at 1,500 rows in 60 clusters for the cluster bootstrap. No result covers
a data-adaptive nuisance. You choose and
[validate the nuisance learners](nuisance-learners.md#checks-of-one-fits-learners) on your data.
A supported percentile interval does not certify those learners.

A support row lists the `bootstrap` kind when a registered cell measured the percentile interval
for that configuration. The rows `T01.binary`, `T31`, `G01`, `G11.nodes4`, `T49.in_sample` and
`T50.in_sample` list it. The [known treatment study](method-evidence/known-treatment-mechanism.md)
covers `T31`. Each row also requires the [measured percentile settings](#bootstrap).

On `G01` the cells scored the mean of always treating and its difference from never, so other means
and differences keep an experimental percentile interval.
On `G11.nodes4` the cells scored the always-1 risk at visits 2 and 4, so other risks and every
difference keep an experimental percentile interval
([targets](longitudinal-tmle.md#which-estimates-a-support-row-covers)).

On `T01.binary` and `T31`, the studies measured percentile coverage only for the ATE.
For example, if you request `ey0`, `ey1` and `ate` together at the measured settings,
only `ate` can have a supported percentile interval. Both arm means retain their numerical
percentile intervals with the label `experimental`. The analytic intervals have separate
support labels.

On `T01.binary` the entire request must also stay within family P1 (arm means and the ATE).
Requesting `ate` and the risk ratio `rr` (P2) together makes both percentile intervals
experimental (`tests/unit/test_support_review_fixes.py`). With a known treatment mechanism
on `T31`, the same request leaves `ate` eligible and `rr` experimental.

A point-treatment ratio or custom contrast built after fitting has no matching percentile
study, even with all 200 draws usable.

The experimental label also applies to a cross-fitted point fit, whose replicates redraw
the split. Its label carries the reason that names
[F2](../roadmap.md#f2-targeted-bootstrap-inference). That includes the cross-fitted projection
coefficients of a `ConditionalContrast` fit, whose in-sample bootstrap the
[projection-compositions study](method-evidence/projection-compositions.md) measured. It also
covers a clustered fit, a competing-event fit, and every `DRTMLE` fit. Of these, the full-refit
bootstrap study measured only
the in-sample clustered `LTMLE` bootstrap, in cells `boot_ey_clustered` and `boot_ate_clustered`.
The contrast cell failed calibration, so its support row `G05.in_sample` lists the point kind
alone.

Every `CTMLE` bootstrap prints as a diagnostic, because no reviewed theorem covers the bootstrap
of a selector path. The registered study measured the interval only with correctly specified
nuisances. An in-sample fit outside the Donsker conditions or a fit with adaptive learners
on the few-cluster $t$ tier reads experimental. You choose and validate your nuisance learners.
Use the [checks of one fit's learners](nuisance-learners.md#checks-of-one-fits-learners)
to assess their predictions. A support label does not certify them.

`simultaneous_bands` refuses an estimate that declares the `"second_moment"` covariance rule. The
multiplier draws center each influence curve. Centering matches the raw second moment only on a
mean-zero curve, and `simultaneous_bands` does not check the mean.
[Covariance rules](#covariance-rules) lists this refusal with the others. A repeated
point-treatment fit also refuses bands, as the [CV-TMLE reference](cv-tmle.md#variations) states.

A repeated longitudinal fit builds the band by `median_bands`. Each draw gives a multiplier critical
value $c_r$ from its own curves and standard errors, with one multiplier seed for the fit. The band
is $\tilde\psi_j \pm c_{\mathrm{med}}\,\tilde\sigma_j$, with $c_{\mathrm{med}} =
\operatorname{median}_r c_r$ and the reported standard error $\tilde\sigma_j$. The band contains each
marginal interval when $c_{\mathrm{med}}$ is at least the normal quantile. That is not guaranteed,
because each $c_r$ is an empirical quantile. A `CausalStudy` result that narrows the family
rebuilds the band by the same rule over the narrowed draws.

A band returned by a direct call to `simultaneous_bands()` or `median_bands()` reads
`experimental`, even when every estimate it covers reads `supported`. An estimate's label speaks
for its pointwise interval, and the function does not know which support row the fit matched. A fit
labels its own band from that row, the band options, the draws and the support of its estimates.

Each fit seeds its multiplier draws with its own `random_state`. Every fit that uses one seed
therefore draws the same multiplier sign matrix. A registered study that fixes `random_state`
measures the band as it ships.

Implementation:
[`inference/multiplier.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/multiplier.py)
and
[`inference/bootstrap.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/bootstrap.py).
`rank_exposures` adjusts its rows with a step-down max-T on the correlation of their
curves by default, after van der Laan, Dudoit and Pollard (2004), and with Benjamini and Hochberg
(1995) under `adjustment="bh"`
([exposure ranking](validation-methods.md#exposure-ranking)); see
[multiple testing](../references.md#multiple-testing).

### The t reference

`band_reference="t"` keeps the multiplier critical value $\hat c$ and reads estimate $j$ on its
own Student $t$ reference:

$$
c_j = F^{-1}_{t,\nu_j}\bigl(\Phi(\hat c)\bigr), \qquad
\nu_j = \max(K_j, 5), \qquad
K_j = \frac{\bigl(\sum_i d_{ij}^2\bigr)^2}{\sum_i d_{ij}^4},
$$

where $d_{ij}$ is the centred influence curve of estimate $j$, or its centred cluster sums on a
clustered fit. The slice of estimate $j$ is the default band's slice at $c_j$ in place of
$\hat c$, on the same scale and with the same standard error, so $c_j \ge \hat c$ and the $t$
band contains the default band. A zero curve has $\nu_j = \infty$ and $c_j = \hat c$. The
statistic $u = \max_j \Phi^{-1}(F_{t,\nu_j}(|T_j|))$ is inside $\hat c$ exactly when every
$|T_j|$ is inside its $c_j$. With one estimate the band is the two-sided $t$ interval at
$\nu_1$. `kish_count()` computes $K_j$, and `SimultaneousBands.reference_df` and
`critical_values` report $\nu_j$ and $c_j$.

$K_j$ is $n/\hat\kappa_j$, with $\hat\kappa_j$ the sample kurtosis of the curve: a few large
terms give a small count. It is the realised-term degrees of freedom of
[Fay and Graubard (2001, Appendix B)](../references.md#multiple-testing), a Satterthwaite count shrunk by a factor of 2 to 3.
For families whose comparisons carry different df,
[Pallmann, Ritz and Hothorn (2018, sections 2.3 and 2.4)](../references.md#multiple-testing)
give comparison-specific critical values and a normal or $t$ copula on univariate $t$ margins.
Reading each estimate on its own $t$ reference at the multiplier's tail is the per-estimate
mapping of their normal-copula variant. Their df are residual df of Gaussian models, not a Kish
count, and no source derives the Kish count for an influence-curve estimator, so the
finite-sample claim rests on the study, cell by cell.

To first
order $c_j/\hat c - 1 = (\hat c^2 + 1)/(4\nu_j)$, and since $K_j \to \infty$ under a fixed law
with finite fourth curve moment, the $t$ band has the default band's limit. The floor 5 bounds
the widening of a coordinate whose count rests on a few terms: its $c_j$ is at most the
$t_5$ quantile at the same tail.

The claim is joint coverage only. A passing cell can combine an over-covered sparse coordinate
with slightly short ones. On a clustered, weighted or repeated fit (`median_bands` maps the
median $\hat c$ with each combined curve's count) the band is built and reads `experimental`
on every row, because no cell measures it there. `SurvivalCTMLE` refuses a non-default
reference.

The [`band-t-reference` study](method-evidence/band-t-reference.md) measured the $t$ band on
eleven plain fit shapes, beside the default band of the same fits, at 5,600 replications per
cell. Every $t$ band kept its 99% joint-coverage interval inside $[0.92, 0.98]$ and every
pointwise control fell below 0.95, so the study licenses
`("mammen", "logit", "t")` on the rows below. Its longitudinal cells fitted static plans. The
[study of stochastic plans](method-evidence/band-t-reference-stochastic.md) measured one in-sample
categorical fit of five static and two known stochastic plans, so `G08.in_sample` covers both kinds.
`G08.cross_fitted` covers the $t$ band of a fit whose plans are all static, and with a stochastic
plan the band reads `experimental`. `T_BAND_CELLS` in
[`_support_families`](https://github.com/esbraun/cleverly-tmle/tree/main/src/cleverly/_support_families)
maps each row to its cells, and `tests/unit/test_band_cell_mapping.py` ties every entry to a
passing `*__t_band` cell whose controls passed. A licence covers every family that the row's band
covers, at 10,000 or more draws. On every other row the $t$ band reads `experimental`.

| row | configuration | $t$ band joint coverage | default band on the row |
| --- | --- | --- | --- |
| `G08.in_sample` | in-sample categorical LTMLE | 0.9461 ($n = 2000$), 0.9496 ($n = 8000$), 0.9454 (with stochastic plans, $n = 2000$) | `experimental`: its cell is red |
| `G08.cross_fitted` | cross-fitted categorical LTMLE, static plans | 0.9502 | `experimental`: unlisted |
| `G23.cross_fitted` | cross-fitted sequentially doubly robust fit | 0.9482 | `supported` |
| `T01.binary` | ordinary in-sample TMLE, binary outcome | 0.9505 | `experimental`: unlisted |
| `T13` | in-sample TMLE with baseline strata | 0.9555 ($n = 2000$), 0.9516 ($n = 8000$) | `supported` |
| `T14` | cross-fitted TMLE with baseline strata | 0.9643 | `supported` |
| `T18` | in-sample point-treatment MSM | 0.9509 | `experimental`: unlisted |
| `T30` | controlled direct effect with missing outcomes | 0.9543 ($n = 2000$), 0.9441 ($n = 8000$) | `experimental`: its cell is red |

The paired gain of each $t$ band over the default band of the same fits is reported on the
study page with its 99% interval and gates nothing. The default band of the same fits covers
0.9371 (`G08.in_sample`), 0.9382 (`T30`) and 0.9470 (`T13`). These 5,600-replication
controls measure the paired gain. The separate 2,400-replication studies determine the
default-band licences. The registered `T13` band covers 0.9350 (99% interval 0.9209 to
0.9473), inside the declared range $[0.92, 0.98]$ but below nominal coverage, so `BAND_CELLS`
maps it to the row and the row states the reading in its limits.

On `G08.in_sample` and `T30`, `band_reference="t"` gives the only `supported` band. On `T13`
both bands are `supported`. The held-out
[`band-t-reference-held-out` study](method-evidence/band-t-reference-held-out.md) reads the
strata law at $n = 1000$, where the floor binds on most fits, at joint coverage 0.9566. It
licenses no row.

A band is built over every estimate that supplies inference, with two status rules. An estimate
whose status is `"out_of_range_plugin"` stays in the family at its plug-in standard error. An
estimate whose status is `"constant_arm_cell_plugin"` (a treatment arm whose observed outcomes in
its stratum take one value) or `"separated_score_plugin"` (a targeting step without a finite
solution) refuses the whole band with an `inference_gap` refusal, which the summary names:
no band covers such an estimate, and a band over the remaining members would describe a family
the data chose. [Small-sample scale](#small-sample-scale) states what sets each status.

The pointwise interval of a band member is its own `ci`, and the band is symmetric on its scale
with half-width $\hat c\,\widehat{se}$. The two share the centre and the standard error, so the band
contains the pointwise interval exactly when $\hat c$ reaches the member's pointwise critical value
on each side. That value is 1.96 for a member on the identity scale (the log scale for a ratio).
A `"log_skew_t"` member on the log scale or a `"skew_t"` member on the identity scale reaches $t + |\hat a| K$ standard
errors on its heavy side and $t$ on the other, where $t$ is its existing critical value and
$K = 2z^2 + 1$. A MOVER
difference (`"mover"`) has two half-widths that differ:

| target | default band | $t$ band |
| --- | --- | --- |
| an `"identity"` or `"log"` member: a ratio, or an unbounded target that takes neither the skew-widened $t$ nor MOVER, under either band scale | contains the pointwise interval when $\hat c \ge 1.96$ | contains it when $\hat c \ge 1.96$, since $c_j \ge \hat c$ |
| a `"skew_t"` or `"log_skew_t"` member on its inference scale | contains it only when $\hat c \ge t + \lvert\hat a\rvert K$; otherwise not nested | the same, with $c_j$ |
| a policy difference with a variance supplement on the identity scale | the critical value uses the curves alone. The half-width uses the total SE and contains the pointwise interval only if it reaches both sides | the same with $c_j$ |
| a `"mover"` difference under `band_scale="identity"` | contains it only when $\hat c\,\widehat{se}$ reaches both MOVER half-widths; otherwise not nested | the same, with $c_j$ |
| bounded binary-outcome mean or difference under `band_scale="logit"` | not nested: the band sits on the range-logit scale | not nested |

$\hat c \ge 1.96$ is not guaranteed for a multiplier quantile. The smallest $\hat c$ on the
committed red-cell fits is 2.25. An effect curve reports both objects:
`EffectCurveResult.interval` is the skew-widened $t$ at each row of a continuous-outcome curve and
`EffectCurveResult.band` is symmetric, so the band holds a row's pointwise interval only under the
`"skew_t"` condition above.

### Evidence for the default band

A joint-coverage cell reads the default band of a fit and the pointwise intervals of the same fit.
The band cell passes when its 99% joint-coverage interval lies inside $[0.92, 0.98]$. The control
cell reads the pointwise intervals jointly and passes when its 99% upper endpoint is below 0.95.
The rules overlap. For example, an interval from 0.924 to 0.937 satisfies both.
These checks do not test a difference in coverage or isolate the effect of the critical value.
`tests/unit/test_simultaneous_cell_design.py` checks before any run that each control can fail.

Each study page gives the measured coverage. Every committed multiplier band cell of a fit measures
the default band. The `longitudinal-sdr` cell was declared on it, and the band-finite-sample rerun re-measured every
other cell on its committed fits. `tests/canonical/band-rerun-plan.json` lists those cells and the
fits that write them. The two studies that pin `N_MULTIPLIER = 1_000`, `composite-missing-drtmle`
and `multi-arm-mar-drtmle`, measure the Mammen logit band at 1,000 draws.

| registered study | shapes it measures |
| --- | --- |
| [stacked arm-indexed missing-outcome CV-TMLE](method-evidence/stacked-arm-indexed-missing-outcome-cvtmle.md) | the arm means and contrasts of four laws, through `CausalStudy`. |
| [ordinary multi-arm TMLE](method-evidence/ordinary-multi-arm-tmle.md) | three arm means, two differences, two risk ratios and two odds ratios. |
| [ordinary end-of-study longitudinal TMLE](method-evidence/ordinary-end-of-study-longitudinal-tmle.md) | three regimen means and two contrasts |
| [ordinary survival-curve longitudinal TMLE](method-evidence/ordinary-survival-curve-longitudinal-tmle.md) | the risk curve of one plan over two horizons, and all ten parameters of three plans |
| [ordinary competing-risk longitudinal TMLE](method-evidence/ordinary-competing-risk-longitudinal-tmle.md) | two causes at two horizons for one plan, and all ten parameters at horizon two |
| [stratified point-treatment TMLE](method-evidence/stratified-point-treatment-tmle.md) | marginal and stratum parameters, in sample and cross-fitted |
| [observational missing-data DR-TMLE](method-evidence/observational-missing-data-dr-tmle.md) | the arm means and contrasts of the composite indicator at two and three arms, with an observational missing outcome and with a missing treatment |
| [default simultaneous bands](method-evidence/default-simultaneous-bands.md) | 25 further shapes: the `TMLE()` default, weights, missing outcomes, DR-TMLE, the controlled direct effect, MSMs, clusters, shift and incremental grids, regimes, and the cross-fitted, weighted and categorical longitudinal fits |

These fit shapes publish no default band.

| shape | why it publishes no band |
| --- | --- |
| a point-treatment fit with more than one repeat | refused with two or more estimands, as the [CV-TMLE reference](cv-tmle.md#variations) states. A projection fit's `effect_curve()` builds its band by `median_bands` |
| fold-targeted CV-TMLE, the learned-rule value, and the missing-outcome natural-course mean | one estimate per fit |
| the C-TMLE selector and outcome-adaptive paths | their status supplies no inference, so no band is built |
| a status that withholds its interval, or a $t$ reference | no band is built. A status that shows its interval with no $t$ reference builds a band that carries `support` |

## Bootstrap

For the studentized joint band, a draw with a zero standard error for any member
has infinite maximum deviation, even if the estimate equals its original value.
The fit skips draws with missing estimates or nonfinite or negative standard errors.
It uses rank $\lceil(1-\alpha)(B+1)\rceil$ among the $B$ remaining draws. If the
rank selects infinity the fit warns and reports no band. If the rank exceeds $B$,
the band keeps its replicate count and has NaN for the critical value and both
limits. The percentile calculation keeps finite estimates at a limit.

Recomputing an interval with `result.bootstrap.interval(name)` retains the fitted estimate's
`diagnostic`, `withheld`, `boundary_node`, `below_floor` and `cluster_floor` values, including
for stored restricted means and differences. The fitted summary carries the support decision
for its interval method. A new calculation from draws does not transfer that support.

`n_bootstrap=B` adds a full-refit bootstrap beside the influence-curve interval. Each replicate
draws the units with replacement and reruns the whole estimator on them: the split, every nuisance
fit and the targeting. Holding the nuisance fits fixed would leave their estimation out of the
spread. The module docstring of
[`inference/bootstrap.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/inference/bootstrap.py)
states the construction. The rules below are shared, and each method page states where its
bootstrap runs, what a replicate refits and which support rows license the interval:
[longitudinal TMLE](longitudinal-tmle.md#the-full-refit-bootstrap),
[continuous-time survival](continuous-time-survival.md#the-full-refit-bootstrap) and
[conditional effects](conditional-effects.md#bootstrap). The
[full-refit bootstrap study](method-evidence/full-refit-bootstrap-and-derived-contrasts.md)
measures the longitudinal intervals and their derived contrasts.

| question | rule |
| --- | --- |
| the resampled unit | a row, or with `id=` a whole cluster (`bootstrap_resampling="auto"`; `"iid"` or `"cluster"` overrides it). Each drawn occurrence of a cluster gets its own code, so two draws of one source cluster are two clusters in the replicate |
| weights | resampled with their rows and renormalized within the replicate. They are not derived again, so on weights from a fitted selection or calibration model the bootstrap interval conditions on that fit, as the influence-curve interval does |
| a replicate that cannot run | dropped, not drawn again, and counted in `n_failed`. The interval is conditional on the replicates that ran. Under a rare arm the dropped replicates are those in which the arm is rarest, so the surviving spread can be narrower than the unconditional one |
| a replicate whose [fold average](cv-tmle.md#the-refusals-a-caller-can-meet) requires a validation fold with no positive weight | dropped and counted in both `n_failed` and `BootstrapResult.n_weightless`. If every refit fails and at least one fails for this reason, the fit keeps its estimate and analytic interval. The warning and `withheld_reason` give the counts and explain why there is no bootstrap interval. All other total failures raise `RuntimeError` |
| a replicate of a stacked `targeting_scheme="fold"` fit | computes the reported estimate alone and no fold-level report, so a validation fold that [cannot evaluate a target on its own rows](msm-projections.md#a-validation-fold-without-the-feature) does not drop the replicate. The other checks of the fit run in each replicate |
| a replicate whose rows do not identify the working model of a point-treatment `msm=` or `effect_modification=` fit | dropped as above, and also counted in `BootstrapResult.n_unidentified`. When these are more than half of the requested replicates, the standard error and limits are `nan`, `BootstrapResult.withheld_reason` and the support reason say why, and `bootstrap_band` raises. At exactly half the interval is reported. The threshold is a reporting policy: the replicates left are those whose resample held the rare feature, and no result says how many may be lost |
| the standard error | the sample standard deviation of the finite replicate estimates |
| the percentile interval, `bootstrap_interval="percentile"` (the default) | `np.quantile` of the finite draws at $\alpha/2$ and $1 - \alpha/2$ |
| the BCa interval, `bootstrap_interval="bca"` | the bias-corrected and accelerated limits below. `LTMLE`, `SDR`, `IPSI` and `ContinuousSurvivalTMLE` admit it. A point-treatment fit and the sequential baselines refuse it ([engine settings on a method object](scope-and-refusals.md#engine-settings-on-a-method-object)), and `SurvivalCTMLE` and `SurvivalDRTMLE` refuse any bootstrap |
| the diagnostic names | the [inference status](#inference-status) section gives the column names a bootstrap takes when its estimate supplies no inference or the fit reads fewer clusters than its interval floor |

A resample that identifies the terms after column scaling counts as a successful refit if the rest
of the fit succeeds, so fewer draws may be dropped and a bootstrap interval may move or become
available.

For the two-sided percentile interval, every registered row requires 95% confidence, exactly
200 requested refits, zero failed refits and 200 finite values for the target. These settings
can only narrow the support of an eligible fit. An unregistered setting gives `experimental`,
even with 200 usable values from 201 requests. The study's average failure criterion gives
no per-fit allowance or coverage guarantee conditional on success. One-sided limits are
descriptive. The Wald interval, BCa interval and simultaneous band have separate support rules.

`run_bootstrap` warns and drops failed refits without replacement. If all fail it raises.
Even a successful refit can omit an estimate, so retaining only finite values can select
a subset of the resamples. With $m$ finite values the lower percentile limit interpolates at
zero-based rank $(m-1)\alpha/2$, and the upper rank reflects it about the middle.

At 95% with three draws the lower limit puts 95% of its weight on the minimum and 5% on
the middle draw. With 20 draws the rank is 0.475 at 95% and 0.95 at 90%.
With 200 draws at 95% it is 4.975, about five draws into the tail. More draws can reduce
Monte Carlo error, but neither more draws nor matching tail counts establish coverage.

The BCa limits are those of DiCiccio and Efron (1996), with the nonparametric acceleration of
their display (6.6) read from the influence curve ([references](../references.md)). The bias correction is
$z_0 = \Phi^{-1}(\#\{\psi^*_b < \hat\psi\} / B)$, with a draw equal to $\hat\psi$ counted as one
half. The acceleration is $\hat a = \sum_i D_i^3 / \bigl(6 (\sum_i D_i^2)^{3/2}\bigr)$, with $D_i$
the centred influence curve of the estimate. Under a cluster bootstrap the curve is summed within
each cluster first, and $D_i$ is the centred cluster total; on a mean-zero curve the two orders agree.
That is the skewness of the curve over $6\sqrt n$.

Each limit is read at the level $\Phi\bigl(z_0 + (z_0 + z_q) / (1 - \hat a (z_0 + z_q))\bigr)$ for
$q = \alpha/2$ and $1 - \alpha/2$. The lower limit is the
$\lfloor \text{level}\,(B + 1) \rfloor$-th order statistic of the draws and the upper limit the
$\lceil \text{level}\,(B + 1) \rceil$-th, so each limit is a replicate value. The limits are `nan`
when every draw lies on one side of $\hat\psi$, or when $1 - \hat a (z_0 + z_q)$ is not positive.
With fewer than two finite draws neither interval has limits.
`tests/unit/test_bootstrap_intervals.py` checks the limits against a hand computation, the ranks at
the boundary, the tie rule and the one-sided case.

## Reporting a subset of a family

When the public layer reports a subset of the parameters an engine computed, the inference it
reports is the inference for that subset. A joint band is a statement about a family. Narrowing the
family and keeping the critical value would assert a coverage property over parameters the result
no longer contains. `cleverly` recomputes from the retained influence curves under the same
significance level, draw count, multiplier distribution, seed, and cluster structure. A
longitudinal fit's studentized bootstrap band is rebuilt the same way, from the retained
parameters' replicate estimates and replicate standard errors at the same level.

A [pair with a constant treatment level](#a-difference-with-a-constant-treatment-level)
stays out of both families. Below two retained parameters neither band exists.
A narrowed band of either kind is `experimental` because no study measures a band over the subset.

## What is not on this page

Some inference rules belong to one method each, and each method entry states its own.
`ParameterEstimate.variance_source` names the variance an estimate reports, and `to_frame()`
carries it as a column when a rule other than the influence curve applies. Its nine values include
`"split_hidden_variance"` when the split variances include the allowance for unseen outcomes,
`"influence_curve"`, the curve's variance on this page; `"jackknife"`, the
[cluster jackknife](#cluster-jackknife) above; `"replicate"`, the
[replicate-weight variance](#replicate-weights) above; and the rules in the table.

| rule | where it is stated |
| --- | --- |
| the cross-validated variance under fold evaluation, and why it is not a fold-averaged second moment | [CV-TMLE](cv-tmle.md#variations) |
| the plug-in influence-curve variance for `LTMLE`, and what it does not absorb | [Longitudinal TMLE](longitudinal-tmle.md#validation-issues-special-to-this-method) |
| `"policy_weighted"`: the larger of the curve's variance and a policy-weighted one, under `variance="policy_weighted"` on `LTMLE` and `SDR` | [the interval under heavy cumulative density ratios](longitudinal-tmle.md#the-interval-under-heavy-cumulative-density-ratios) |
| `"fold_covariance"`: the curve's variance plus the covariance between the folds that learned a treatment rule | [learned rules](point-treatment-tmle.md#learned-rules) |
| `"hidden_variance"` when the contrast adds variance for outcomes that the observed policy followers may have missed | [small-sample scale](#small-sample-scale) |
| `"boundary_node"`: the curve's variance plus the node-variance supplement, which bounds the error that a node held at a constant can hide, inside the supplement's reach | [a node with no event](longitudinal-tmle.md#a-node-with-no-event) |
| `"predictable_variation"`: the larger of the curve's variance and the predictable variation of its martingale part, when the curve is sparse, under the default `variance="switched"` of `ContinuousSurvivalTMLE` | [the switched variance](continuous-time-survival.md#the-switched-variance) |

The corrected curve `DRTMLE` reports is the estimator's own influence function rather than the
efficient one. [DR-TMLE](dr-tmle/index.md#what-this-solves) says what follows from that.

Evidence for everything above:
[`tests/unit/test_inference.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_inference.py)
pins the exact covariance identities, the weighted effective sample size, cluster aggregation, the
delta-method transformations, the multiplier critical value, and the simultaneous bands.
A repeated cross-fitted point-treatment fit reports no covariance, except over the projection
coefficients of a `ConditionalContrast`, which `tests/unit/test_projection_compositions.py` checks
against the matrix rule.
[`tests/unit/test_repeated_crossfit.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_repeated_crossfit.py)
pins that refusal, and pins the median point and the split-adjusted median variance the fit reports
instead.
[`tests/unit/test_longitudinal_repeats.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/unit/test_longitudinal_repeats.py)
pins the longitudinal matrix rule, the per-draw derived estimates, the status precedence and the
median band.
