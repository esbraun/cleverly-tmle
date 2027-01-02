# Marginal structural model projections

Read the [cautions](../user-guide/reading-output.md#cautions) for each coefficient before interpreting its interval.

## What this solves

You have four arms, or six regimens, or a dose you want to read as a trend. Reporting every
counterfactual mean separately is honest and unreadable. You want one summary: a slope in the dose,
or an effect that varies with one baseline characteristic.

A marginal structural model in `cleverly` is a **projection**. It is the best approximation of the
true counterfactual surface within a working model you declared. It is not a claim that the working
model is the true causal response surface, and the estimand is well defined whether or not the
working model fits.

| your situation | what this method buys | what it costs |
| --- | --- | --- |
| many arms, or many regimens | one coefficient vector instead of one mean per level | the coefficients mean what the working model says they mean. Read them as a projection |
| a dose you want to summarise as a trend | a slope, with an influence curve and an interval | a model linear in the arm reads the arm as a dose, so non-numeric labels are refused |
| effect modification by a baseline variable | an interaction term in the working design | the design must be full rank on the *realized* cells |
| repeated treatment over time | the same projection over regimen and horizon cells | the node fluctuations are pooled. Under every link the targeting is one backward pass |

The projection is a fourth parameter axis. `msm=` cannot be combined with `interventions=` or
`policies=`, because one fluctuation solves one set of score equations, and a fit reporting
parameters from two axes would put two of them under one heading.

A worked applied analysis is in the
[MSM projections tutorial](../examples/msm-projections.ipynb). It checks the saturated case
against the per-arm report.

## The algorithm as implemented

For design vector $\phi(a,V)$, nonnegative projection weight $h(a,V)$, and the identity link,

$$
\beta(P)=\arg\min_b E_P\left[\sum_a h(a,V)\{\bar Q_P(a,W)-\phi(a,V)^\top b\}^2\right].
$$

With $M=E\sum_a h\phi\phi^\top$ and $r=E\sum_a h\phi\,\bar Q_P(a,W)$, the coefficient is
$\beta=M^{-1}r$. The working design and the weights are known functions, and $M$ must be full rank.
The package cannot inspect a callable, so it reads a declaration for each one. `design_kind`
declares the design, and `weights_kind` declares the weights. [Variations](#variations) gives both
declarations and their refusals.

The numerical rank check first asks whether the Gram matrix $G$ is finite and its reciprocal
condition number is at least $10^{-10}$. If that check fails, the fit tries the same bound on
$G_{ij}/\sqrt{G_{ii}G_{jj}}$. This requires finite entries and strictly positive diagonal
entries. Each solve checks its own weighted matrix. For the identity link, a solve that needs
scaling takes two corrections from the row residuals. The coefficients, influence curves and
intervals use the declared units throughout the report.

For example, with an intercept and temperature near 310 kelvin, the slope gives the change per
kelvin. A birth year near 1950 or a calendar year near 2015 can also pass after scaling.
The spread and the other terms matter. A square or interaction can still be nearly collinear
with the main effects. Subtract a fixed typical value before building powers and interactions,
for example use temperature minus 310. This changes the interpretation of the intercept and
can change the main effects in a model with interactions.

With the identity link the clever covariate is $h(a,V)\,\phi(a,V)/g(a\mid W)$, one column per term,
so the score equation is one per coefficient rather than one per arm. The counterfactuals are still
the arms. What changed is the summary. A **saturated** working model, with one indicator per arm,
reproduces the per-arm point estimate and first-order estimating curve. Reported uncertainty
uses the [joint correction](inference.md#leverage-of-a-projection-coefficient) for the
coefficients. Choose the nuisance regressions and [check their predictions](validation-methods.md)
and overlap even where the correction limits the reported variance.

On a continuous dose, an integral over the dose range replaces the sum over arms. The estimand
is the projection on Lebesgue measure over $[d_1, d_K]$, the first and last of the declared
`doses=`:

$$\int_{d_1}^{d_K} E_W\big[h(a,V)\,\phi(a,V)\,\{\bar Q(a,W) - m(a,V;\beta)\}\big]\,da = 0,$$

with efficient influence function
$M^{-1}[h\phi(A)\,1\{A\in[d_1,d_K]\}(Y-\bar Q)/g(A\mid W) + \int h\phi\,(\bar Q(a,W) - m)\,da]$ and
$M = E\int h\,m'\,\phi\phi^\top da$. The declared doses do not weight the integral; they set
its range and are break points of the rule that computes it. The rule is composite
Gauss-Legendre with `nodes_per_piece` nodes (default 4) on each piece between the declared doses
and the binned density's edges and bin centres, so that $1/g$ is smooth on every piece.
`MSMSet.evaluate` in `src/cleverly/msm.py` builds the rule. Until X158-F2 the package summed
over the declared grid by the trapezoid rule, which is not a pathwise-differentiable functional.

The clever covariate is $H = h\phi/g$: $h\phi(A)\,1\{A\in[d_1,d_K]\}/g(A\mid W)$ at the observed
dose and $h\phi(a_k)/g(a_k\mid W)$ at a node $a_k$. The fluctuation is fitted in weighted form,
along the covariate $h\phi$ with regression weights $w/g(A\mid W)$, which are zero on rows
outside the dose range:
$\operatorname{logit}\bar Q_\epsilon(a,W)=\operatorname{logit}\bar Q(a,W)+\epsilon^\top h\phi(a,V)$.
Its score is $P_n[w\,H\,(Y-\bar Q^*)]$, the efficient score, so the reported score, the
convergence test and the influence curve read $H$.

The influence curve, and so the standard error, takes the residual at the initial outcome
regression, $Y-\bar Q$, with the integral term at $\bar Q^*$, as the
[dose-response curve's](dose-response.md#the-estimator) does. The initial regression is the
out-of-fold prediction when the fit is cross-fitted, the full-sample fit otherwise, and the
fold's own held-out prediction under `targeting_scheme="fold"`, started inside the
[outcome floor](point-treatment-tmle.md#the-outcome-floor)
as the fluctuation starts it. A group of that floor is an arm, or an arm within each
level of a design column that takes at most 20 values. When the columns of the model separate the outcomes of some
rows, the fluctuation has no finite solution. A coefficient that the other rows do not fix then withholds its
interval under `separated_score_plugin`. The other coefficients keep theirs.

The targeted residuals $Y-\bar Q^*$ are fitted values of a regression whose weights
$1/g$ concentrate on a few rows, so they run low exactly where those rows decide the variance.
When $\bar Q$ is consistent the two residuals give the same asymptotic variance. When it is not,
they estimate different variances. The initial residual's term has a nonzero sample mean, which
the centred variance rule takes off. Each coefficient records that mean plus the shift due to correction as its `score_offset`, and
its `score` (the mean of its curve less the offset) is the targeted equation the fluctuation
solved, so `score_check` holds the coefficient's influence-curve row to that equation.

In a residual probe (alarm law, a misspecified logistic $\bar Q$, R = 2,000 per cell) the $Y-\bar Q^*$ standard error ran 1 to 3% below the
replicate standard deviation and the initial-residual one within 2% of it, with a paired
coverage gain of +0.0025 to +0.0105. A check through the library's own cross-fitted path,
run when the change was planned and not committed with the package, repeated the sign. The
committed evidence is the regenerated
[stratified incremental MSM study](method-evidence/stratified-incremental-msm.md). The arm MSMs keep $Y-\bar Q^*$: their clever covariate is bounded by the
positivity floor. `tests/unit/test_continuous_msm_weighted_fluctuation.py` fails if the targeted
residual returns.

The fluctuation's $\epsilon$, its standard error and its condition number are in the coordinates
of $h\phi$, so on this fit they are not comparable with those of a fluctuation along $H$. The
linear fluctuation solves the same weighted least squares, and `build_submodel` in `src/cleverly/estimators/targeting.py` builds both
covariates.

The weighting bounds the plug-in's move. A targeted node prediction moves by
$h\phi(a_k)^\top\epsilon$ on the logit scale, at most $\lVert\epsilon\rVert\max_k\lVert h\phi(a_k)\rVert$. With $H$ as the
covariate it moved by $\epsilon^\top H(a_k)$, which grows like $1/g(a_k\mid W)$ and saturates
the logistic where the density at a node is small. `target_weights=True` asks for this weighted
form, so it gives the same fit. With an estimated density, the bounded move is what keeps the
fit's second-order remainder controlled when $1/g$ is large at some nodes. No theorem is cited for
it here: the remainder is small under the usual conditions, a density fitted without the outcome
(or cross-fitted), $E[w^2/\hat g]$ bounded in probability, and the product of the outcome and
density errors $o_P(n^{-1/2})$.
`tests/unit/test_continuous_msm_weighted_fluctuation.py` checks the fit against an independent
reimplementation, solves the efficient score with a control that drops the $1/g$ weights, and
compares the node shift with the old covariate's on a toy with small node densities.

Rows with positive observation weight determine the density grid and the quadrature breaks.
The fit uses these same breaks for the projection in every stratum. The density must be positive on all of
$[d_1, d_K]$ wherever $h > 0$, so a range past these observed doses, or one that crosses an empty
bin, refuses with a `DataError` that names the dose range. $1/g$ at the range's ends is larger.

The rule converges at its order when the outcome regression is smooth in the dose on each piece;
a learner with steps in the dose (trees, zero-order HAL, binned regressions) leaves a quadrature
error of order the total variation times the piece width over the node count, which does not
shrink with $n$. Every fit therefore also projects on the doubled rule, whose nodes are extra
arms that follow the same fluctuation with no weight in the projection. When a coefficient moves
by more than 0.05 standard errors between the two rules (`QUADRATURE_SHIFT_LIMIT`), the fit
raises a `DataWarning`, records the shift in `result.extra["msm_quadrature"]`, and every
coefficient carries `not_solved`. Raise `nodes_per_piece` to fix it. The shift is a
condition of the fit. Check it again after retargeting or changing the limit in
`truncation_curve`.

Put every kink or jump of $h$ or of the design among `doses=` so the rule breaks there. A declared conditional support (`treatment_support=`) is refused on
this fit ([Variations](#variations)), so no per-row support bound can put a kink inside a piece.
Positivity is needed at every node of both rules, since the doubled rule's nodes are arms of the
fit too. For the same reason the warning of `fluctuation="linear"` about targeted predictions
outside the outcome's range scans the doubled rule's nodes as well, and can fire on a node that
carries no weight in the reported projection. `targeting="one_step"` walks the same arms; on a
simulated fit with linear learners (n 4,000 and 6,000) it took 1.2 to 1.3 times the wall time of
the iterative fluctuation, at the same peak memory. Its steps, `step_bound=` and the declared
stopping rules are read in the scale of the design, so none of them depends on how the terms are
coded ([columns the user codes](point-treatment-tmle.md#columns-the-user-codes)).
With `step_bound=` and `iterate="best"`, the fit keeps the step that meets the stopping rule,
or the first minimum of the information norm if no step passes.

At the `K` nodes of both rules the fit holds two `(n, K)` arrays: the initial node predictions,
kept per fold as the outcome regression returned them, and their targeted copy, formed once after
the fluctuation is solved. A design that varies by row (one with `modifiers=`, or a design
function) adds its `(n, K, p)` array, and a `weights=` function adds the projection, clever and
fine weights at every row; `MSM.linear`'s design without modifiers and the default weights are the
same on every row, so the fit stores their `(K, p)` and `(K,)` blocks
(`cleverly.msm.msm_layout`; `MSMSet.design_by_row` and `MSMSet.weights_by_row` say which, and
`MSMSet.design_tile` and `MSMSet.weights_tile` read either layout for a set of rows, as broadcast
views of a row-constant block). The clever covariate's numerator is read the same way, at the
observed dose (`MSMSet.observed_clever_design`) and at every node for a set of rows
(`MSMSet.grid_clever_design`). Everything else is formed a row tile at a time and dropped: the
clever and scoring covariates, the fitted density at the nodes, the steps of the fluctuation, a
stratum's or a fold's block, the projections of the coefficients, the doubled rule's check and the
influence curve. A tile holds at most 64 MiB (`cleverly.fluctuation.node_arms.TILE_BYTES`), sized
from the arrays a pass was traced to hold. Each stratum's estimates, and under fold-wise targeting
each fold's, read the by-row arrays of those rows, one at a time.

The fit builds the held arrays
after the treatment mechanism, so they never sit beside the density's hazard table; every
refusal of the working model (a weight, a design value, a rank, a link, the dose range) still
runs before any learner, on `MSMSet.precheck`, which evaluates the observed dose and every coarse
node one at a time and keeps nothing. A design or weight that fails only at a node of the doubled
rule is refused after the treatment mechanism.

The result keeps the held arrays, so a saved result grows with `K` too. The
point fit's [memory guard](point-treatment-tmle.md#memory) adds this footprint
(`cleverly.msm.continuous_msm_term`, times the `repeats` draws the fit keeps and the bootstrap
replicates that `n_jobs` runs at once) to the margined arrays of its nuisance fits, without the
margin since the footprint is a bound already, and refuses before any
learner a fit whose sum exceeds `max_memory_bytes`, or the memory available when the fit starts if
it is `None`. `planned_fits` states the prediction and does not refuse.

The count is
`8 n K (2 + p_row + 3 w_row)` bytes, with `p_row` the design's width when it varies by row and
`w_row` 1 when the weights do, plus 9 bytes for each value of the largest stratum's and fold's
by-row arrays (`continuous_msm_memory`'s `stratum_rows` and `fold_rows`: a subset and its
finiteness mask), plus one tile. On the traced fits of
`tests/unit/test_continuous_msm_integral.py` (n = 2,000 and 3,000, `K` = 588 to 1,224, `p` = 2
to 8, up to five strata, in sample, cross-fitted and fold-wise) the held arrays measured 0.93 to
1.003 times the count's held part, and no tiled pass held more than its 64 MiB beside what it
returns. At 100,000 rows and 17 density bins the count
for `MSM.linear` is about 0.87 GB; before the arrays were tiled such a fit was measured at 7.9 GB
(X142 9z).

A continuous dose can also be read without a working model, as the
[kernel-smoothed dose-response curve](dose-response.md) at declared doses and bandwidths. That
curve reports a Wald interval per declared pair and a simultaneous band over the pairs, and its
own registered study measures it cross-fitted.

Theory: Neugebauer and van der Laan (2007), Rosenblum and van der Laan (2010), and chapter 12 of
van der Laan and Rose (2011). Petersen et al. (2014) gives the longitudinal construction. See the
[reference list](../references.md#longitudinal-survival-and-marginal-structural-models).
Implementation:
[`msm.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/msm.py),
[`longitudinal/msm.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/longitudinal/msm.py),
and
[`fluctuation/submodel.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/fluctuation/submodel.py).

### Under a link

Under a link $m=g^{-1}(\phi^\top\beta)$, the projection minimises the link's quasi-likelihood loss,

$$
\beta(P)=\arg\min_b E_P\left[\sum_a h(a,V)\left\{B(\phi^\top b)-\bar Q_P(a,W)\,\phi^\top b\right\}\right],
$$

where the cumulant $B$ has $B'=m$. The identity link has $B(\eta)=\eta^2/2$, which is the least
squares above. The logit link has $B(\eta)=\log(1+e^\eta)$, the quasi-binomial loss, and the log
link has $B(\eta)=e^\eta$, the quasi-Poisson loss. This is the projection of Rosenblum and van der
Laan (2010), equation 17, and the pooled logistic regression of Petersen et al. (2014). R `ltmleMSM`
uses the same quasi-binomial loss.

The loss follows the link because least squares on the mean scale is not convex in $\beta$ under a
link. On an eight-arm law it has a stationary point that is not its minimum, so Newton's method can
return a coefficient that is not the declared one (`tests/unit/test_msm_quasi_likelihood.py`). The
cumulant loss has curvature $h\,dm/d\eta\,\phi\phi^\top$, which is positive definite on a full-rank
design, so its minimiser is unique when it exists. The solver runs Newton's method with a line
search on the loss. When no finite minimiser exists, for example when the counterfactual means are
separated by the design, the fit reports that the projection did not converge.

Three consequences follow.

**The clever covariate is the identity link's.** The projection's estimating equation is
$E\sum_a h\,\phi\,\{\bar Q_P(a,W)-m(a,V;\beta)\}=0$, so the clever covariate is
$h(a,V)\,\phi(a,V)/g(a\mid W)$ under every link. It does not read $\beta$, so one fluctuation
solves the score equations, and `res.fluctuations["msm"].projection` is `None`.

**The influence curve is premultiplied by the derivative of that equation.** It is

$$
M = E\left[\sum_a h\,\frac{dm}{d\eta}\,\phi\phi^\top\right],
$$

with no term in the residual $\bar Q_P-m$. The influence curve is
$M^{-1}\{h\phi\,I(A=a)(Y-\bar Q)/g+\sum_a h\phi\,(\bar Q-m)\}$.

**The remainder is second order without being zero.** With the identity link a correct mechanism
drives the remainder to exactly zero, and that exactness is the *linearity* of the estimating
equation in the coefficient rather than a stronger form of double robustness. Under a link what is
left is quadratic in the coefficient error. The other half is untouched: a correct outcome
regression still gives exactly zero, under every link.

A saturated working model still reproduces the per-arm report through the link. The inverse link of
the coefficient is the counterfactual mean to machine precision, with the influence curves related
by the delta method. That is what says a link is a reparameterisation of the same counterfactual
means rather than a second estimator.

### The longitudinal projection

Pivoted QR selects a row basis after scaling the columns of the design on rows
with positive observation and projection weights and a nonzero predictor vector.
The cutoff for solving for coefficient loadings is
$\tau=\max(10^{-9},100\epsilon\kappa)$, where $\epsilon$ is double-precision
machine epsilon and $\kappa$ is the condition number of the scaled design.
Coordinates above $\tau$ times their row maximum in absolute value connect rows
through shared basis directions. Within each connected block the first-order score
derivative at the fitted link determines which rows the coefficient reads.
An unresolved loading withholds the interval.

For [the level check](longitudinal-tmle.md#a-node-with-no-event), connect rows
using $\max(10^{-6},\tau)$ instead. This keeps small loadings in the estimate's
check while allowing for single-precision rounding in the design. Check the rows
a coefficient reads together and in each separate part. At a given regimen and
horizon, use the largest absolute outcome among all those scored rows to set the
rounding tolerance for every part. A constant outcome at one treatment level
withholds the coefficient's interval.

Form interaction columns inside `design`, or store them in double precision.
A stored product that was rounded can join two groups' lines, and a constant
outcome in one group can then go unnoticed. Near either cutoff, changing the
order of rows or terms or the units of a column can change the interval decision.

Separate fitted lines for two groups are checked separately. With columns 1, V and Z,
the groups share the Z slope. A constant outcome within V = 1 at one treatment level can
then go undetected. In a cost example the interval for V covered the true value in 0 of
29 such samples. Count followers with observed outcomes at the horizon and list the
smallest and largest outcome by V and treatment received at each visit. For events,
include only followers still at risk and use the event of interest at that horizon.
Equal limits in a nonempty group deserve attention even when the fit shows an interval.

In 60 samples of 600 people, an indicator for a group of 8 lost its interval 19 times.
For groups of 12, 20 and 40 the counts were 15, 3 and 0. With effect coding the intercept
also depends on that group and loses its interval too.

`BlipProjection` uses this pass on a sub-panel: at node $t$, the units in the study at $t$ with
their history $H_t$ as the baseline (`LongitudinalData.from_node`), one cell per level of the node's
treatment with every later node at its reference, and the same design and weight in every cell. The
identity link then decouples the level blocks into projections of the blip
([blip projections](blip-projections.md#identification)). The curve weights each node's residual
through that node, Section 3.5 of Petersen et al. (2014); their Appendix B prints the weight one
node late.

The longitudinal MSM projects regimen, horizon, and cause-specific means onto a pooled working
model. Three things differ, and each is again a place where the obvious generalisation is wrong.

**The node fluctuation is pooled across the regimens.** At one node the design's columns get their
rank by summing over the arms *within a row*, because a unit contributes its design at the arm it
received. A regimen is a plan and not a value some unit took, so there is nothing to sum over within
a row. Whenever the working model has no effect modifier, the design is constant down the rows,
which makes a per-regimen design rank one and collapses its score equations into one. Each node
therefore solves a **single** fluctuation over the regimens stacked, with one shared coefficient.
The backward recursion is lockstep: outer over the nodes, inner over the regimens, one update,
all carried forward together.

For a [declared stopping rule](longitudinal-tmle.md#targeting-options-at-each-node), each
copy of a person has the same observation weight and unit code. Only units with positive
observation weight count, once across the stack. The working model's cell weights still
enter the score.

**A saturated working model reproduces the per-regimen report**, and not bit for bit on the
estimate. One indicator per regimen makes the stacked design exactly block diagonal, and each block
carries the loss weight the plain recursion uses. The pooled Newton convergence test and line search
are taken over all the stacked rows, so the two can stop on different iterates. On a law the sample
realises exactly, no step is taken at all and the agreement is exact. Elsewhere the gap is of the
order of the targeting tolerance `tol`. At the default `tol=1e-10` and five folds it measured
`1.1e-10`, when one stacked solve stopped one Newton step away from the separate solves.

**Cross-fitting pools the update.** Above one fold, each outer fold runs the untargeted backward
recursion of every regimen and horizon cell on its training rows. The fit stitches the held-out
predictions into one out-of-fold initial fit per node and cell. One stacked fluctuation per node
then targets every follower of every live cell. Its loss weight carries the out-of-fold cumulative
mechanism and the projection weight. No fold solves a fluctuation, and no fold computes a
coefficient.

The base result is the cross-fitted construction of Díaz, Williams, Hoffman and Schenck (2023),
Section 5.2, page 852, with Theorem 3, page 853, for each cell. The arXiv v4 algorithm fits the
tilting model "using all the data points in the sample", with the cross-fitted initial nuisances.
The stacked solve does not solve each cell's own score, so no cell estimate is a Section 5.2 TMLE
on its own. The coefficient error has three parts: the delta-method image of each cell's stitched
second-order remainder, the mean of the coefficient's curve, and an empirical-process term. Each
cell remainder has the product-rate form of Theorem 3.

Each fold's initial fit is fixed given its training rows, and that controls the empirical-process
term. The targeted fit adds a fixed-dimension index: one fluctuation coefficient per term at each
node, and the projection coefficients. This is the fixed-dimension stack of the
[natural-extension verdicts](natural-extension-verdicts.md). The inherited conditions are the
Theorem 3 rates and bounded density ratios in every cell, a fixed number of cells, and a full-rank
realized design. With `id=`, the [cluster rules](longitudinal-tmle.md#clusters) apply as well.

| evidence | what it shows |
| --- | --- |
| `tests/unit/test_cross_fitted_longitudinal_msm.py` | a saturated model reproduces the cross-fitted per-regimen report on survival, competing-risk, dynamic and three-level grids. The coefficient curve is the stacked delta-method curve. Every node's stacked score is solved. Eight mutations fail, including a fold-local fluctuation |
| `tests/e2e/test_ltmle_msm.py` | the saturated reduction at one and five folds, under the identity and the logit link |
| [cross-fitted longitudinal MSM projection](method-evidence/cross-fitted-longitudinal-msm-projection.md) | repeated-sampling properties on the projection law of the ordinary study, comparator-backed and paired with a projection of four cross-fitted R `lmtp` regimen fits |

Survival, competing-risk, weighted and clustered projections have the fast-tier exact identities
only. A cross-fitted `lmtp` 1.5.4 regimen fit differs from this construction twice. It fluctuates
on each training fold, and it targets each regimen with its own scalar fluctuation. Upstream
commit `9996b04` classifies that training-fold update as a bug.

**A hazard fit targets the coefficient scores on the hazards.** With `survival_model="hazard"`
and `targeting="one_step"`, `LTMLE` walks one set of hazards along the coefficient scores of every
cause and projects the targeted cell plug-ins with the same solver. It runs no backward pass.
The subsection "A working model over the hazard curve" of
[hazard-based survival targeting](longitudinal-tmle.md#hazard-based-survival-targeting) states
that construction, and the [hazard working-model study](method-evidence/hazard-msm.md) measures
its repeated-sampling properties on finite laws with one cause and with two competing causes.

**Under a link, the targeting is still one backward pass.** The node covariate is the projection
weight times the design, which is free of the coefficient, so each node fluctuates once. The
pooled loss weight is the projection weight times the cumulative mechanism, the update of
`ltmle`'s `UpdateQ`. The coefficient is the quasi-likelihood projection of the targeted cell means,
solved after the pass.

**The projection weight and the observation weight are different objects and must stay so.** The
first says how the regimens are traded off inside the projection. The second tilts the *population*
the projection is taken over. Both multiply the node's loss weight, and only the observation weight
multiplies the finished influence curve row by row. The projection is solved on the **raw** outcome
scale, because a coefficient vector has no single scale to map back with.

**Under `SDR`, the projection solves one estimating equation over the transforms.** The
[sequentially doubly robust estimator](longitudinal-tmle.md#the-sequentially-doubly-robust-estimator)
fits no fluctuation. Each regimen and horizon cell $c$ has its own first transform
$\varphi_{1,c}$, and `project_sdr_cells` solves the working model's equation over the stacked
cells. The coefficient curve is

$$
M^{-1} \sum_c h \, x(c, V) \bigl(\varphi_{1,c} - m(c, V; \beta)\bigr),
$$

with $x$ the design, $V$ the baseline covariates, and $M=\sum_c h\,(dm/d\eta)\,xx^\top$ the
derivative of the equation in $\beta$, averaged over units. The conditional form of Lemma 1 of Díaz, Williams, Hoffman and Schenck (2023) at $H_1$
makes each cell's transform unbiased given $V$. No published result states this composition, and
the [natural-extension verdicts](natural-extension-verdicts.md) record its steps. The identity link
always has a solution. A transform can leave $[0, 1]$, so a logit or log projection can have no
finite solution. The fit raises `CapabilityError` when that projection does not converge.
`tests/unit/test_sdr_exact_laws.py` checks the four families on the exact law, and
`tests/unit/test_sdr_double_robustness.py` checks the identity projection in every robustness
pattern.

## Variations

| option | what it does |
| --- | --- |
| `MSM(...)` design | the working design vector, including effect modifiers and interactions |
| `design_kind="known"` | the declaration that a `design=` callable is a fixed function of the arm, or of the regimen and horizon, and the covariates, chosen without reading the data. `MSM.linear` takes no `design_kind`, because the design it builds is known by construction |
| projection weights | how the arms or regimens are traded off inside the projection |
| `weights_kind="known"` | the declaration that a `weights=` callable is a fixed function of the arm and the covariates, chosen without reading the data. `MSM.linear` forwards it. Uniform weights, `weights=None`, need no declaration |
| `link="identity"` | the least-squares projection. A correct mechanism drives the remainder to exactly zero |
| `link="log"`, `link="logit"` | the quasi-Poisson or quasi-binomial projection, with the same clever covariate and one fluctuation. `res.coefficients(scale="ratio")` exponentiates them |
| `MSM.linear` | a model linear in the arm. **Refused on non-numeric labels**, because it would read the sort order as a dose scale nobody chose. The tuple levels of an all-categorical vector treatment are not numbers either, so `CausalStudy.identify` refuses `MSMProjection(MSM.linear(...))` on such a design with `CapabilityError` (`invalid_declaration`) before any learner (`tests/unit/test_vector_treatment_refusals.py`) |
| longitudinal `msm=` | the same projection over regimen, horizon, and cause cells, with rank checked on the actual realized design. Above one fold, the fold recursions stay untargeted and one stacked fluctuation per node pools the update |
| `targeting_scheme="fold"` | each fold solves its own fluctuation along the same covariate, under every link. The pooled score is exactly zero because each fold's is zero. Each fold needs its own [rows that identify the update](#rows-that-identify-a-point-treatment-model), and a fold without a rare feature [reports no coefficients](#a-validation-fold-without-the-feature). This is a package extension and not the common-update CV-TMLE of Zheng and van der Laan |
| point-treatment `"fold"` against longitudinal `n_folds` | point-treatment fold targeting is available. A longitudinal fit never targets inside a fold: above one fold it pools the update over every follower |

### Baseline strata

With `strata=`, a stratum's coefficients $\beta_s$ are the projection on the law given $S=s$.
The projection loss separates by stratum, so $(\beta_s)_s$ are the coefficients of one working
model with the expanded design $(I(S=s)\varphi)_s$.

| link | stratum coefficients | marginal coefficients |
| --- | --- | --- |
| every link, finite arms or a dose grid | one block $I(S=s)H/P_n(S=s)$ per stratum, in one pooled fluctuation | the same fluctuation; its score is the weighted sum of the blocks |

The clever covariate $H$ is free of the coefficients under every link, so one fluctuation is the
stratum fluctuation for every stratum and the marginal fluctuation at once. Each estimate is
asymptotically linear with its own curve, so the stacked-curve covariance of any marginal and
stratum coefficients stays valid.

Before any learner, the fit restricts the evaluated design to each stratum's rows and reruns the
raw and, if needed, column-scaled rank checks. A refusal names the stratum first. A term
that is constant there, such as the stratum column itself, and a term that copies another
there, such as `a:S` in stratum `S = 1`, are both singular. A link does not change the rank,
because $dm/d\eta>0$.

`tests/unit/test_stratified_msm_exact.py` checks the linked coefficients and curves against the
expanded-design fit, and the curve against a complex-step Gateaux derivative of $\beta_s$.
`tests/unit/test_stratified_continuous_msm_exact.py` checks the dose case against the expanded
design under the identity and logit links. The
[stratified identity-link MSM study](method-evidence/stratified-msm-identity.md) and the
[stratified incremental MSM study](method-evidence/stratified-incremental-msm.md) measure the
stratum coefficients against exact laws.

The package cannot inspect a callable, so it reads the declarations of the design and of the
projection weight. These places check both declarations.

| checked by | when |
| --- | --- |
| the `MSM` class | when you declare the model |
| the `TMLE` and `LTMLE` fits | before the first learner and before the first call to the design. A copied or modified model can carry a declaration that the fit refuses. The `TMLE` fit also checks before each refusal of its configuration, for example `cv_evaluation=True`. So a modified model gets the declaration refusal first |
| `TMLE.retarget()` | before it recomputes an estimate. Each sweep that retargets, such as `truncation_curve()`, meets this check |
| `MSMSet.evaluate` and `evaluate_regimen_msm` | before they call the design or the weight. A direct call and the simulated-confounding replay both meet this check |

Each refusal raises `CapabilityError`. The
[scope and refusals](scope-and-refusals.md#how-to-read-a-refusal) page defines each reason code.

| refused | code | reason |
| --- | --- | --- |
| a `design=` callable with no `design_kind` | `invalid_declaration` | the package cannot tell a fixed design from a design computed from the sample. The message asks for `design_kind="known"` |
| `design_kind="estimated"`, for example a covariate centred at its sample mean | `implementation_gap` | for a population-law target that centres at $E_P[W]$, the curve needs the derivative through that mean. The reported curve omits it. Conditioning on a centre learned from these same rows defines a different target, with no validated interval here |
| a `weights=` callable with no `weights_kind` | `invalid_declaration` | the package cannot tell a fixed weight from a weight computed from the sample. The message asks for `weights_kind="known"` |
| `weights_kind="estimated"`, a "stabilised" MSM | `implementation_gap` | the weight is a functional of $P$, so the influence curve needs a further term for the pathwise derivative through the estimated mechanism. The reported curve does not have it. This is the same argument that gives an incremental intervention its own axis |
| an array in place of a `weights=` callable | `invalid_declaration` | an array is one evaluation of the weight, and nothing shows that the sample did not set it |
| a continuous dose with missing outcomes (`delta=`, or `PointTreatment(missingness=...)`) or with `intermediate=`, in sample or cross-fitted | `implementation_gap` | the weighted fluctuation would then also need the response or intermediate mechanism at the observed dose, in its regression weights and in the influence curve. No targeting step or evidence for it is written. `TMLE` refuses before any learner, and `CausalStudy.identify` refuses `MSMProjection` with a missing outcome. `tests/unit/test_continuous_msm_mechanism_refusals.py` checks both. [X10](../roadmap.md#x10-continuous-dose-msm-with-a-second-mechanism) tracks the construction |
| a continuous dose with a declared conditional support (`treatment_support=`) or declared dose atoms | `DataError` | the projection evaluates the outcome regression at every quadrature dose on every row and reads no declared support, so `TMLE` refuses the declaration without `policies=` before any learner, covering or not. `tests/unit/test_dose_response_study.py::test_a_continuous_msm_with_a_declared_support_is_refused_before_any_learner` checks it on `MSMProjection` |

A malformed input raises `DataError`. The table gives the four cases.

| input | example |
| --- | --- |
| a `design=` value that is not callable | an array or a float. The message gives the point-treatment signature and the longitudinal signature |
| a `design_kind` value other than `"known"`, `"estimated"`, or `None` | `"Known"`, `True`, or `1` |
| a `weights_kind` value other than `"known"`, `"estimated"`, or `None` | an array or `pandas.NA` |
| `weights_kind="estimated"` with `weights=None` | the declaration describes a weight that the model does not have |

The simulated-confounding replay reports each of these inputs as `CapabilityError`. Its function
`validate_fixed_replay` converts each `DataError` that its checks raise into a `CapabilityError`.

A longitudinal MSM stores evaluated arrays and evidence that its source declarations passed. A
projection built by hand has no such evidence, and it refuses truncation replay. The evidence
survives a save and a load.

Except under the rule below, every call that recomputes an estimate from a `TMLE` result with an
undeclared function refuses with the undeclared message. `retarget()` checks the declarations first,
so each sweep that calls it refuses, for example `truncation_curve()`. `refute()` refits through
`fit()`, which checks them too. The simulated-confounding replay refuses in `MSMSet.evaluate`,
before the design or the weight runs.

One rule reads a design with no declaration as known. `MSM.linear` leaves `design_kind` as `None`.
When the design has the exact type that `MSM.linear` builds, the model reads as
`design_kind="known"`. Its result still recomputes when its weight is uniform or declared
`"known"`. That design is a fixed function of the arm and the named covariates.

A result with any other undeclared design refuses every recomputation. The `from_linear` flag
is not a declaration, because a user can set it on any design. A subclass of the `MSM.linear` design
type is not a declaration either.

| test file | what it pins |
| --- | --- |
| `tests/unit/test_msm_projection_weights.py` | for the weight: the stored interval, the refusals, the evaluator checks, a declared control, and a mutation that removes the check |
| `tests/unit/test_msm_design_declaration.py` | for the design: the same five items, the exact-type rule, a malformed model at each fit entry, the replay refusal before any call to the design or the weight, and an `MSM.linear` result that still recomputes |

An `LTMLE` MSM result holds the evaluated design and weight arrays, not the `MSM` object. Its
`truncation_curve()` reuses those arrays, runs no user function, and reports point estimates only.
It therefore needs no declaration check. `tests/unit/test_longitudinal_truncation_refit.py` pins the
columns of an `LTMLE` truncation curve, and it replays an MSM result from the stored arrays.

`dataclasses.replace(model, design=new)` keeps the `design_kind` of `model`, as it keeps
`weights_kind`. Pass `design_kind` again when you replace the design function. A model from
`MSM.linear` holds `None`, so `replace` refuses a new design that has no `design_kind`. The test
`test_replacing_the_shorthand_design_drops_its_declaration` pins this.

A weight computed from the sample and declared `"known"` still fits, because the declaration is
your statement. `tests/unit/test_msm_projection_weights.py` measures the cost on an exact law, with
the arm share as the weight. The reported curve is the efficient influence function of the
fixed-weight coefficient. The table gives its standard error over that of the estimated-weight
coefficient. The retired roadmap item [RM13](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm13-estimated-msm-projection-weights), linked at the commit that held it, recorded the defect.

| coefficient | standard-error ratio |
| --- | --- |
| `msm[W]` | 0.742 |
| `msm[(intercept)]` | 0.913 |
| `msm[a]` | 1.000, because the share term vanishes for this coefficient on this design |

A design computed from the sample and declared `"known"` also still fits.
`tests/unit/test_msm_design_declaration.py` measures the cost on an exact law with the design
$[1, a, W-c]$. Here $c$ is the sample mean of $W$, which is 0.7. The reported curve is the efficient
influence function of the fixed-centre coefficient. The table gives its standard error over that of
the estimated-centre coefficient. The retired roadmap item [RM27](https://github.com/esbraun/cleverly-tmle/blob/4ce96cda2bda93ba9233026977e3ff63ea3e0003/docs/roadmap.md#rm27-declared-msm-design-functions),
linked at the commit that held it, recorded the defect.

| coefficient | standard-error ratio |
| --- | --- |
| `msm[(intercept)]` | 0.893 |
| `msm[a]` | 1.000, because the centre term moves only the intercept |
| `msm[W]` | 1.000, because the centre term moves only the intercept |

The omitted term is $\beta_W(W-c)$ in the intercept curve. It changes the variance of the intercept
by $\beta_W^2\,\mathrm{Var}(W)+2\beta_W\,\mathrm{Cov}(D,W)$, where $D$ is the reported curve. That
change can have either sign, and it vanishes at $\beta_W=0$. The class
`TestAKnownDesignKeepsItsInterval` fits two controls, a design with the fixed centre 0.7 and
`MSM.linear`. Both keep their intervals. The code cannot detect the false `"known"` declaration: the
fixed-centre curve and the witness curve are bitwise equal.

## Cumulative clipping

For each longitudinal LTMLE or SDR coefficient, including a [blip or inner
coefficient](blip-projections.md#status), read the first-order curve $D$ before leverage
correction. Restore the raw cumulative multipliers holding the targeted residuals and
any tuning term fixed. Call the change $O$ and the error reading below $E$. With $P$
the arithmetic mean including zero weights, use

$$
R=\sqrt{V(D)/(V(D+O)+(P O)^2)},\qquad H=E/\sqrt{V(D)}.
$$

$V$ is sample variance divided by $n$ for independent rows. For $m$ clusters of positive
mass or nonzero curve, with sums $S_g$ and original observation mass shares $s_g$, use
$(m-1)/(mn^2)\sum_g[(S_g-s_g\sum_h S_h)/(1-s_g)]^2$. The curves already contain the
observation weights. The estimate retains $D$ as `first_order_curve` and the centring
masses as `omission_centring` for a weighted cluster design. Use stitched predictions and the pooled update for each split.

| Reading | Consequence |
| --- | --- |
| No available unit variance | Keep the variance refusal without a numeric decision |
| Earlier mechanism, design, unseen history or trim refusal | Keep that refusal |
| $R<0.95$ and $H\ge0.65$ | Withhold with `truncated_cumulative_plugin` before cluster, deciding-unit, floor, sparse, constant and separation decisions |
| Otherwise | Keep the existing status |

An absent omission or zero denominator gives $R=1$. A nonfinite restoration gives zero.
A scored raw zero with nonzero multiplier counts even at zero residual. Combine unknowns
by union after excluding zero mass and zero loading. Zero error gives zero reach.
Positive error at zero spread and undefined error give infinite reach. Only plans use
the additional automatic sparse-weight trigger. The measured floor still excludes
clipping above 5% or sparse admitted weights at any bound.

Write $w$ for mean-one observation weights, $A_c=h_cX_c$ for weighted design,
$J=P w\sum_c A_c m'_c X_c^T$ for the fitted derivative and $L_c=[J^{-1}A_c]_j$.
Differentiating the projection equation at fixed predictions gives
$O=\sum_c L_c w o_c$, where $o_c$ multiplies each scored clever-weighted residual by
bounded over raw cumulative probability minus one, through that horizon. This includes
upper clipping. Use the cause-specific walk for hazards and the single transform for SDR.
Work on the outcome scale once. Clear absolute diagnostic loadings below $10^{-9}$
times the term maximum. Absolute contributions add in $E=\sum_c B_c(w|L_c|;n)$.

For $B_c(a;n)$ sum over visits the incoming clipped mass times the sum of residual
sizes from that visit on. Mass is the sum divided by $n$ of $a$ times the preceding
bounded clever weight including its numerator times $(1-g/b)_+$, raw over bounded.
Read at-risk prior followers even if they now depart. Average over policy arms using
each arm's retention. For $S_c(a,f)$ sum the sizes of residuals multiplied by $f$
(use one in $B$). Each size is the maximum of four weighted root mean squares on trained
followers with positive $a h$, where $h$ is their bounded clever weight. Use $ah$ on
all, $ah(b/g-1)$ on positive lower clips and $ahb$ on zero clips and separately on
all lower clips. Empty groups give zero. For hazards use one for the whole remaining risk.
A required undefined mass, including an upper clip, trim, unavailable policy arms,
fold average, modified treatment policy, tilt or separable factors, gives infinite reach.

A function inherits any truncated named input, including at zero slope. It also combines
$D,O$ with signed slopes and $E$ with absolute slopes on its inference scale. A pure
transform preserves the decision. Repeats take precedence before the median and report
the smallest ratio among hits, otherwise the smallest ratio, with that draw's reach.
Bands use surviving members only. A bootstrap cannot reinstate an interval.

### Limits of the clipping decision

The gated study of [coefficient intervals that a cumulative bound makes too narrow](method-evidence/msm-cumulative-bound.md) checks the rule on independent, unweighted rows. It withholds at least 99.8% of the intervals in ten cells where the clipped interval covers 0.175 to 0.866, and none of the tested intervals in seven ordinary cells. In three cells near the cuts the shown intervals are held to 0.90 on average. On its law built against the reach they cover 0.917, against 0.959 without clipping. Where a small reach keeps an interval and the bound clips a dozen or fewer treated people, they cover 0.887 there. The withheld ones cover 0.892.

The screens below are exploratory. At the default bound, the rule withheld 31% of intervals for each of `d` and `V` in `loss_confounded`. In an early screen with three visits, persistent treatment and eight plans it withheld 21% of `W` slope intervals. These covered about as well as at the small bound (78 of 86 versus 79). You keep the point and diagnostic limits but lose the inferential interval, standard error, p-value and place in simultaneous bands.

The following counts are also exploratory. The rare-plan screen caught 118 of 120 always coefficients. In `loss_confounded`, 86 of 92 fits showing `d` lost the corresponding plan contrast, 84 to the automatic sparse-weight trigger alone. That trigger applies to plans. A withheld level can also block a contrast. Thin cells can still give poor coverage even when the bound leaves the score unchanged.

Leaving the plan-only trigger off coefficients saved 44 of 600 intervals on one law.
One additional dose interval near the cut missed in E1. In C7 all 100 inner slopes lost
intervals although 95 covered. Ratios read followers and the residual sizes stand in
for unknown regression errors. These calculations give no coverage guarantee after
selection. Thin cells can cover about 90% or less. Removing zero-weight rows can change
the fitted regressions and both readings (up to 0.015 and 0.044 in a 12-cluster example).
The gated study reads independent unweighted rows only. Cluster calculations
alone cannot establish coverage at 40 clusters. With rare treatment the few intervals that
the rule shows can miss often, and a smaller bound misses there too (`Rare` in that study). The same holds for an interval
with a large reach and a ratio just above 0.95.

## Coefficients that few rows decide

A coefficient rests on the rows where its term varies, such as the treated and untreated rows of a
rare modifier level. Each coefficient's influence curve carries the leverage correction of those
rows, and its interval reads a Student $t$ on their number when it is below 40. When fewer than 3
rows or clusters decide it, the coefficient keeps its value and has no interval
(`few_deciding_units_plugin`).

In a longitudinal model, if every row of a level received one arm,
the terms that read the empty cell are withheld, and the sum that describes the filled cell keeps
its interval through `result.contrast()`. A point-treatment `msm=` whose terms read an empty cell is
refused ([the rows that identify the model](#rows-that-identify-a-point-treatment-model)).
`working_model_means` reads each level's own rows. A coefficient is also withheld when the rows that
decide it all have one outcome value, such as a rare level without an event among the rows that
follow a regimen ([rows of one outcome value](inference.md#rows-of-one-outcome-value)). For a rare level, merge it
with another, drop its term, or use cross-fitting. [Leverage of a projection
coefficient](inference.md#leverage-of-a-projection-coefficient) gives the correction for each estimator and each variance, replicate
weights and the jackknife included, and its limits.

A hazard fit over several visits loses the most intervals to that rule, good ones included, because a small group
often has a visit without an event. On a law with four visits and 60 rows in the group, 24 of them treated, about
8% of the intervals of the group's product with treatment were withheld. All of them together covered 0.95. Fewer
visits, wider intervals or a coarser group help, and the point estimate stays.

A coefficient of a longitudinal model over policies can also lose its interval because a policy uses
treatment histories that no unit has (`unseen_history_plugin`). Each coefficient is judged by its own
shift ([histories that no unit has](longitudinal-tmle.md#histories-that-no-unit-has)).

A contrast of two coefficients is read on the rows that decide the contrast, which can be more or
fewer than for either coefficient.

Below 40 effective clusters, a coefficient also reads the few-cluster floor of its kind. That floor
covers only models like those its study ran, so unequal projection weights, a site-level covariate
or a third arm take a coefficient of a point fit off it. [Few clusters](inference.md#few-clusters) lists the
conditions.

## Rows that identify a point-treatment model

A point-treatment fit with `msm=` or `effect_modification=` checks two conditions on its basis
$\varphi$ before any learner. Neither reads an outcome value.

- **The projection.** The rows of positive weight must identify every coefficient. An `msm=` whose
  modifier varies only among rows of weight 0 is refused, as `effect_modification=` is.
- **The update.** The fluctuation is fitted on the rows with positive weight, an observed outcome
  and, for a controlled direct effect, the intermediate at its level. It then moves the prediction
  of every row at every arm of the projection. The loss is strictly convex in the linear predictor,
  so two minimizers agree at each row whose $\varphi$ is in the span of the fitted rows. At any other
  row the prediction depends on which minimizer the solver returns, and that depends on how the
  modifier is coded. The fit is refused when a prediction that the projection reads is outside the
  span.

For `msm=` the basis reads the arm, so with a term $aV$ and a rare level of $V$ that one arm never
holds, the fit is refused. An additive model of the same data runs, because the rows of the other
levels span the prediction. For `effect_modification=` both arms of the contrast share the row
$\varphi(V)$, so one arm is enough. The fit is refused when every row that holds the level has a
missing outcome, or received a third arm.

The rule applies to `TMLE`, `CTMLE` and `DRTMLE`, in each stratum of `strata=`, and to each refit of
the bootstrap, a replicate-weight variance or a jackknife. Under `targeting_scheme="fold"` it also
applies inside each validation fold, and the message names the fold. For a continuous dose it reads the nodes of
the quadrature rule, so observed doses outside `doses=` do not count. Scaling the projection
columns cannot supply missing rows for the update. For the update, each column is scaled to unit
mean square, singular values below $10^{-10}$ of the largest count as zero, and a row is in the span
when at most $10^{-6}$ of its length is outside. The error is a `DataError` that names the arm and
the terms. `tests/unit/test_projection_fold_rank.py` checks each case beside a fit that must run. It
compares the `TMLE` fits with pooled targeting and with an additive model at three codings of the
modifier. `DRTMLE` keeps a small dependence on the units, because its own alternation stops on scores
in those units.

A few rows in the cell satisfy the rule, and the interval can still cover below its level there
([limits](inference.md#leverage-of-a-projection-coefficient)).

### A validation fold without the feature

Under `targeting_scheme="fold"` a validation fold can hold no row of a rare level. Its projection
then has no unique solution, although its update is identified: every row it predicts lies in the
span of its fitted rows. The fit reports the coefficients, their influence curves and their standard
errors, because each one projects the stitched targeted predictions of the whole sample and reads no
fold's coefficients. It leaves the projection out of the fold-evaluated report
(`result.cv_targeting.fold_evaluated` and `variance`). Under `repeats=` one such draw is enough for that. `fold_estimates` describes the first draw
and leaves the projection out when that draw has such a fold. A warning names the fold and the terms.

A [fold with no positive weight](cv-tmle.md#the-refusals-a-caller-can-meet) keeps its initial
predictions. The stacked coefficients remain available, the fold report omits them and the fit
withholds their intervals (`few_deciding_units_plugin`). The variance check reads such a fold as one it
cannot assess. The status does not mean here that few rows decide the estimate.

A fold is judged on the unit-diagonal Gram matrix of its rows of positive weight, whose reciprocal
condition number must exceed $10^{-10}$. The subset must also pass its model's own rank check.
A fold that passes after column scaling contributes to the report if the other checks pass.
When a fold lacks the feature, a log-ratio contrast still reads the fold's fitted
$\varphi^\top\beta$ in its covariate. The fold solves for it in a basis of the directions
its rows determine. The covariate is unique and the recorded coefficients are `NaN`.

The covariate columns of such a fold are linearly dependent, so its steps are taken in a basis built
from the weighted covariate rows, which leaves out only the directions whose singular value is below
$10^{-10}$ of the largest. A direction that the rows barely see is still solved. The estimate then
does not depend on how the modifier is coded, beyond the solver's tolerance and the digits that a
shift of the modifier costs. This needs learners whose predictions do
not depend on the coding, one split, and no separated cells of a binary outcome.
`tests/unit/test_projection_fold_rank.py` compares codings of both scales and of `msm=` links, alone
and beside a continuous modifier. Under `repeats=` the median is taken coefficient by coefficient, so
an intercept that a shift of the modifier mixes with a slope can move. No registered study covers a
fold-targeted projection.

### Fold targeting with few rows for each term

Under `targeting_scheme="fold"` the leverage correction of a working model reads each fold's own
update. Two checks stop most fits whose folds hold only about one or two rows of an arm. A fold whose
rows do not [identify its update](#rows-that-identify-a-point-treatment-model) is refused, and a
coefficient with more than 1% of its variance in directions that one row alone sets has no interval.

The checks do not cover every thin fold. When the folds hold about as many rows as their updates fit
terms, few residual degrees of freedom are left, and the interval of an `msm=` coefficient can be too
narrow. The table gives the coverage of the 95% interval of the arm coefficient, with constant
nuisances, uniform errors, no effect and the same number of rows of each arm in every fold.

| terms of the model | rows in a fold | folds | coverage |
| --- | ---: | ---: | ---: |
| intercept, arm | 2 | 20 | 0.837 |
| intercept, arm | 4 | 20 | 0.970 |
| intercept, arm | 10 | 10 | 0.963 |
| intercept, arm | 60 | 4 | 0.951 |
| intercept, arm, covariate | 4 | 20 | 0.913 |

The first four lines were computed from the library's formulas over 20,000 draws each. The last one
counts 1,000 library fits with `q_bounds=(-4, 4)` and has a simulation error of 0.009; other
bounds can give another value. That line shows that the wide intervals of the two-term model at four
rows do not carry over to a model with more terms. For the two-term model, random folds almost never
give the balanced split of the first line. The
[script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x402_thin_folds/run.py)
and its
[readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/diagnostics/x402_thin_folds/reading.csv)
are in the repository. With so few rows in a fold, use `targeting_scheme="pooled"`, the default, or
fewer folds.

## Assessing a projection

A projection fit runs the assessment operations of its result family, point-treatment or
longitudinal, which
[which operations each result family runs](validation-methods.md#which-operations-each-result-family-runs)
lists, and the boundaries of [refutation operations](validation-methods.md#refutation-operations)
and the [simulated common-cause stress surface](validation-methods.md#simulated-common-cause-stress-surface)
apply. Of the declared operations, one differs on a continuous dose: `support` is unavailable,
because the arm support report does not cover a dose grid, while a projection over discrete arms
keeps it. The [omitted-variable bounds](validation-methods.md#omitted-variable-bounds-robustness-value-benchmark-and-contours)
and some refutations refuse a continuous-dose coefficient too, as those sections state. The
simulated common-cause surface runs on the continuous-dose coefficients
(`tests/unit/test_continuous_msm_assessment.py`).

## Validation issues special to this method

**A saturated oracle proves nothing about a projection.** A saturated working model *fits*, which
is exactly what a projection does not promise. A check against the per-arm means therefore cannot
see a component that vanishes when the model fits, such as the projection weight. The oracle's
working model is therefore deliberately **not** saturated: three coefficients against six
covariate-and-arm cells at one node, and three coefficients against twelve regimen cells
longitudinally. Both choices are asserted on the law itself, so they are shown to be
load-bearing rather than claimed to be.

**Uniform weights are equally disqualifying.** With a constant weight the design is orthogonal and
the coefficient collapses to the marginal ATE *identically*, so code that reported the ATE under
the name of an MSM coefficient would pass every check. The oracle's weights are deliberately not
uniform.

**A comparison is not analytic.** Under a link the oracle solves its own normal equations by a
*fixed* number of Newton steps with no convergence test, because a functional that branched on a
convergence test could not be differentiated by a complex step at all. A separate check requires
that doubling the step count moves neither the value nor the curve.

**The linked projection is checked against its own loss.** On the eight-arm law where least squares
on the mean scale has a stationary point that is not its minimum, the reported coefficient
minimises the cumulant loss from every start of an independent optimiser and differs from that
stationary point (`tests/unit/test_msm_quasi_likelihood.py`).

**Seven mutations were applied to the longitudinal projection and the tests watched.** Three passed
on the first try and exposed real gaps. That is why deliberate mutation is part of the development
guidance rather than an optional extra.

| where to read the evidence | what is there |
| --- | --- |
| [the `msm` row](evidence.md#the-table) | the Gateaux comparison, the nonzero remainder, the saturated reduction, the link-specific submodel tests, and the continuous-dose density-ratio scores |
| [working model over regimen and horizon cells](evidence.md#longitudinal-estimands-outside-the-target-registry) | the non-saturated, nonuniform projection law, the exact pooled-design and loss-weight checks, and the rank-refusal tests |
| [point-treatment repeated-sampling study](method-evidence/point-treatment-msm-projection.md) | truth, R `tmle3` agreement, coefficient efficiency, robustness, targeting, and a load-bearing projection-measure control |
| [ordinary longitudinal repeated-sampling study](method-evidence/ordinary-longitudinal-msm-projection.md) | projected joint R `ltmle` curves, longitudinal robustness, coefficient efficiency, targeting, and the projection-measure control |
| [cross-fitted longitudinal repeated-sampling study](method-evidence/cross-fitted-longitudinal-msm-projection.md) | projected joint cross-fitted R `lmtp` curves, the same families at five folds, logit-link calibration, a fully grown tree pair, and a simultaneous band |
| [hazard working-model study](method-evidence/hazard-msm.md) | the hazard fit's coefficients on one cause and two competing causes: exact truths and efficiency bounds, calibration, a simultaneous band, robustness to a wrong hazard learner, targeting necessity, the root-n rate and power, and its agreement with the iterated-mean fit, reported with no verdict |

The registered rows cover fixed projections. In sample they cover the identity link, and the
stratified incremental MSM study below adds the logit link. Under
cross-fitting they cover the identity link and the calibration of a logit link. The
[stratified incremental MSM study](method-evidence/stratified-incremental-msm.md) calibrates the
continuous-dose interval at n = 8,000 on the identity and logit links, with the interval-normal
hazard, and gates the dose slopes under a wrong outcome model. The continuous-dose
integral has an exact witness: `tests/unit/test_continuous_msm_integral.py` recovers the
integral truth from a wrong outcome regression on an exact law under every link, checks the
reported curve against a complex-step Gateaux derivative of the nonlinear integral functional
along `W`, `A | W` and `Y | A, W` scores, and makes four deliberate mutations (the trapezoid,
a rule without the density's breaks, the quadrature mass in the clever covariate, the
observed-dose indicator dropped) each miss. `tests/unit/test_continuous_msm_weighted_fluctuation.py` checks the
weighted fluctuation as [the algorithm as implemented](#the-algorithm-as-implemented) describes.
