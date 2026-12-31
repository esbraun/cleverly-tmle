# Mediation effects

## What this solves

A mediation analysis splits the effect of a point treatment $A$ on an outcome $Y$ into a part that
runs through mediators $M$ and a part that does not. `MediationTMLE` estimates the static
interventional direct and indirect effects of Díaz, Hejazi, Rudolph and van der Laan (2021), cited
here as [1], with an optional binary mediator-outcome confounder $Z$ that the treatment affects. It
also estimates the natural direct and indirect effects when no such confounder exists, and the
incremental direct and indirect effects of Hejazi, Rudolph, van der Laan and Díaz (2023), cited
here as [2], under interventions that multiply the odds of treatment. Every locator of [1] on this
page is an arXiv:1912.09936v2 locator, marked "(arXiv)". The published *Biometrika* text was not
available to read, so the page does not say whether it differs.

| claim | status |
| --- | --- |
| the blocks $\theta(1,1)$, $\theta(1,0)$ and $\theta(0,0)$ and the interventional effects `ide`, `iie` and `ite`, binary $Z$, two arms, cross-fitted | ships, `supported` for a binary or bounded continuous outcome |
| the same blocks and effects without $Z$, two arms, cross-fitted | ships, `supported` for a binary outcome: the fit is the natural-effects computation, which law S0 calibrates. A bounded continuous outcome reads `experimental` |
| the natural effects `nde`, `nie` and `nte`, no $Z$, two arms, cross-fitted | ships, `supported` for a binary outcome. A bounded continuous outcome reads `experimental` |
| the interventional effects on the ratio scale (`ide_rr`, `iie_rr`, `ite_rr`) | ships for a binary outcome, with the interval on the log scale, `supported` with a binary $Z$: law S calibrates the three ratios. Without $Z$ they read `experimental`, because law S0 has no ratio calibration row. The blocks of the same fit keep their label |
| the natural effects on the ratio scale (`nde_rr`, `nie_rr`, `nte_rr`) | runs for a binary outcome and reads `experimental`: law S0 has no ratio calibration row. The blocks of the same fit keep their label |
| three or more treatment levels, or an in-sample fit (`cross_fit=False`) | runs and reads `experimental` |
| a natural effect with $Z$ declared | refused: not identified |
| a confounder $Z$ with more than two values | refused, [F43](../roadmap.md#f43-mediation-with-a-non-binary-intermediate-confounder) |
| the incremental blocks $\theta_{1,0}$, $\theta_{1,\delta}$ and $\theta_{2,\delta}$ and the effects `de_ipsi`, `ie_ipsi` and `te_ipsi` of [2], with or without $Z$, binary treatment, cross-fitted | ships, `supported` for a binary outcome with every $\delta$ in $[0.5, 2]$, the range the study measured (`MEDIATION_MEASURED_TILT_RATIO`). A bounded continuous outcome, or a $\delta$ outside that range, reads `experimental` |
| incremental effects on the ratio scale, or of a treatment with more than two levels | refused |

The [user guide](../user-guide/mediation.md) runs an analysis end to end. The validation studies
give the evidence and its limits: [static and natural effects](method-evidence/mediation-effects.md)
and [incremental effects](method-evidence/incremental-mediation-effects.md).

## Estimands

Write $g(a \mid w) = P(A = a \mid W = w)$, $q(z \mid a, w) = P(Z = z \mid A = a, W = w)$,
$b(a, z, m, w) = E(Y \mid A = a, Z = z, M = m, W = w)$, $h(a \mid m, w) = P(A = a \mid M = m,
W = w)$ and $r(z \mid a, m, w) = P(Z = z \mid A = a, M = m, W = w)$. The building block is

$$
\theta(a', a^*) = E\Big[\sum_z \int b(a', z, m, W)\, q(z \mid a', W)\, p(m \mid a^*, W)\, dm\Big],
$$

the mean outcome with treatment set to $a'$ and the mediators drawn from their law under $a^*$
given $W$ ([1], Section 2 (arXiv)). The fit reports the three blocks as
`ey_med[a=<a'>,m=<a*>]`, and the effects as differences of blocks:

| effect | definition |
| --- | --- |
| `ide`, `nde` | $\theta(a', a^*) - \theta(a^*, a^*)$ |
| `iie`, `nie` | $\theta(a', a') - \theta(a', a^*)$ |
| `ite`, `nte` | $\theta(a', a') - \theta(a^*, a^*)$, the sum of the two |

`InterventionalMediation(treated=, control=)` names $a'$ and $a^*$, with defaults 1 and 0. With
`scale="ratio"` the effects are the ratios of the same blocks, `ide_rr` $= \theta(a', a^*) /
\theta(a^*, a^*)$ and so on, with the interval from the delta method on the log scale. When $Z$ is
present, `ite` is not the average treatment effect, because drawing $M$ from $p(m \mid a, W)$
breaks the dependence of $M$ on $Z$. Without $Z$, `nte` is the average treatment effect.

For binary outcomes the indirect difference, the log indirect ratio and all three
incremental differences use the [skew-widened interval](inference.md#small-sample-scale).
A ratio of blocks sharing outcome rows uses the same log-scale rule. The check groups
observed outcomes by the sign of the gap in their final outcome weights. It cannot
see an empty group or scarcity of mediator events among controls. Static direct
and total effects compare different treatment arms and keep their intervals.

## Identification

The block $\theta(a', a^*)$ is identified ([1], Section 2 (arXiv)) under:

- no unmeasured confounding of $A$ with $(Z, M, Y)$ given $W$;
- no unmeasured confounding of $M$ with $Y$ given $(A, Z, W)$;
- no unmeasured confounding of $A$ with $M$ given $W$;
- positivity: $g(a' \mid w) > 0$ and $g(a^* \mid w) > 0$, and $p(m \mid a^*, w) > 0$ implies
  $p(m \mid a', z, w) > 0$.

The natural effects take the same functional with no $Z$. They need the three conditions above and
the cross-world condition $Y(a, m) \perp M(a^*) \mid W$ (Tchetgen Tchetgen and Shpitser 2012,
Section 2.1). No experiment can check the cross-world condition, and randomizing the treatment does
not ensure it. When $Z$ is affected by treatment, the natural effects are not identified even with
$Z$ observed (Avin, Shpitser and Pearl 2005, as [1] and Tchetgen Tchetgen and Shpitser cite them),
so `NaturalMediation()` refuses a design that declares `intermediate_confounder=`, with
`invalid_declaration`. The interventional effects need no cross-world condition.

## Efficient influence function

For binary $Z$, [1] terms (12) to (14) (arXiv) give the efficient influence function of a block:

$$
\begin{aligned}
D_{\theta(a', a^*)}(O) ={}& H_Y \{Y - b(a', Z, M, W)\}
  + \frac{1\{A = a'\}}{g(a' \mid W)}\, \Delta u(W)\, \{Z - q(1 \mid a', W)\} \\
&+ \frac{1\{A = a^*\}}{g(a^* \mid W)} \{\tilde Y - v(a^*, W)\} + v(a^*, W) - \theta(a', a^*),
\end{aligned}
$$

with

$$
H_Y = \frac{1\{A = a'\}}{g(a^* \mid W)}\,
  \frac{q(Z \mid a', W)\, h(a^* \mid M, W)}{r(Z \mid a', M, W)\, h(a' \mid M, W)},
\qquad \tilde Y = \sum_z b(a', z, M, W)\, q(z \mid a', W),
$$

$\Delta u(W) = E[b(a', 1, M, W) - b(a', 0, M, W) \mid A = a^*, W]$ and $v(a, W) = E[\tilde Y \mid
A = a, W]$. Without $Z$, $q$ and $r$ are constant, the second term vanishes, and $D$ is the
influence function of the mediation functional of Tchetgen Tchetgen and Shpitser (2012),
Theorem 1. `tests/unit/test_influence_gateaux_mediation.py` checks $D$ against a numerical Gateaux
derivative on the finite law of `tests/discrete_law_mediation.py`, for every block, with and
without $Z$ and with three arms.

## The estimator

The fit is the cross-fitted TMLE of [1], Section 4.2 (arXiv), with ten folds by default. All three
blocks share one fold draw and one set of initial nuisances. For each fold $j$:

1. $g$, $h$, $q$, $r$ and $b$ are fitted on the training rows $T_j$.
2. $u_j$ regresses the fold's plugged difference $\hat b_j(a', 1, M, W) - \hat b_j(a', 0, M, W)$ on
   $(A, W)$ over $T_j$, and is read at $A = a^*$. At the truth this is the $\Delta u$ above. It
   replaces the supplement's Lemma 1 construction, a weighted regression on $(Z, A, W)$: it carries
   no inverse weight and is consistent whenever $b$ is, so a wrong $q$ alone leaves the estimate
   consistent.
3. Each block $k$ tilts $q$ along one column, $1\{A = a'_k\}\operatorname{sign}(\Delta\hat u_k)$,
   with offset $\operatorname{logit}\hat q$, no intercept, and regression weight $|H_Z^{(k)}|$,
   where $H_Z^{(k)} = 1\{A = a'_k\}\, \Delta \hat u_k(W) / g(a'_k \mid W)$.
4. Each block tilts $b$ along the column $1\{A = a'_k\}$ with offset $\operatorname{logit}\hat b$
   and weight $H_Y^{(k)} \ge 0$, read at that block's tilted $q$.
5. $v_j$ regresses $\tilde Y$, built from the fold's initial $\hat b_j$ and $\hat q_j$ with block
   $k$'s pooled tilt coefficients, on $(A, W)$ over $T_j$, and predicts on the validation rows.
6. Each block tilts $v$ along $1\{A = a^*_k\}$ with weight $1 / g(a^*_k \mid W)$, on the
   pseudo-outcome rescaled to $[0, 1]$. The estimate is the mean of the tilted $v$ at $a^*_k$.

Each tilt's offset starts inside its own [outcome floor](point-treatment-tmle.md#the-outcome-floor), with the observed arms
as groups. A tilt without a finite solution raises a `CleverlyError`. The incremental loop runs this check once, after
its last pass, and keeps its treatment tilt in a fixed interval, because no outcome bears on it. An explicit
`submodel_alpha` skips the check and reads `experimental`, and so does a fit whose clipped predictions rest on too
[few events](point-treatment-tmle.md#the-outcome-floor). `result.diagnostics.score_equations()` shows each tilt's floor.

Each weighted score equals the clever-covariate score: for the $q$ tilt,
$\sum_i |H_Z^{(k)}|\, 1\{A_i = a'_k\} \operatorname{sign}(\Delta \hat u_k)(Z_i - \tilde q_k) =
\sum_i H_Z^{(k)} (Z_i - \tilde q_k)$, and likewise for $b$ and $v$. So the fit solves
$P_n D_k = 0$ for every block, as [1] Theorem 3 (arXiv) needs. The weights read only $g$ and
$\hat u$, which no tilt moves, so in the order $q$, $b$, $v$ each tilt is one solve run to its
score, and no iteration is needed. The pseudo-regression of step 5 depends on the validation rows
only through the pooled tilt coefficients, a vector of fixed dimension, which is the conditional
form [1]'s proof of Theorem 3 uses. `tests/unit/test_mediation_crossfit.py` pins that fold rule,
and `tests/unit/test_mediation_targeting.py` the solved scores.

Every tilt is a logistic submodel solved by the package's backtracking Newton step, and the fit
refuses a sample on which a score stays above `Targeting(tol=)` (default $10^{-10}$, relative
rule). $g$, $h$ and $r$ are truncated below at `Targeting(g_bounds=)`, whose `"auto"` value is
$5 / (\sqrt n \log n)$. Each compared level is bounded below only, so a `g_bounds` pair whose
upper bound is not one minus its lower bound is refused. The fit warns `PositivityWarning`, and
records it in `fit_warnings`, when more than 5% of the rows have a fitted $g$ (static fits), $h$, $r$
or $1 - r$ at a compared level below the bound: the truncation then moves the estimate away from
the untruncated target. A continuous outcome is rescaled to $[0, 1]$ by its declared range,
`Targeting(q_bounds=(lower, upper))`, and the fit refuses an outcome outside it. The reported
influence curve is $D$ at the targeted nuisances, and the effects take differences of the same
rows' curves, so `ide + iie = ite` holds exactly and the joint covariance of blocks and effects is
the covariance of their curves.

### Why the tilts are weighted

A tilt along the clever covariate itself, with every block's covariates as columns of one pooled
submodel, solves the same scores. It is not the same estimator in a finite sample: a row's share
of a tilt's information is $H_i^2 / \sum H^2$ along the covariate and $|H_i| / \sum |H|$ along the
weighted column. With a heavy-tailed $H_Y$, the few rows with the largest density ratios absorb
most of a pooled tilt. The study's two-arm witness measures the difference on law S with the
true $h$ and $r$, on the same 4,000 draws and fits: the shipped submodel covers `iie` at 0.939, and
the pooled multi-column submodel at 0.900 (`submodel_witness` on [the study
page](method-evidence/mediation-effects.md)).

The weighted submodel leaves Theorem 3 of [1] as it is. The proof needs the solved scores and a
finite-dimensional family of tilts, and both hold. What the submodel moves is the limit of a
configuration that fails: the tilt's path decides where an inconsistent fit lands. M20 of
`tests/unit/test_remainder_mediation.py` pins the $g + b$ limit under both submodels and checks
that they differ.

The weighting has a cost when the treatment model or the confounder-given-mediators model is
wrong. With a wrong treatment or mediator-density model the targeted estimate stays consistent,
but its SD at n = 2000 reached 1.8 times the efficient SD in the study's cells.
`tests/studies/mediation_static.py` generates that sentence from the committed run
(`efficiency_cost_sentence`).

## Remainder and robustness

Write $g' = g(a' \mid W)$, $g^* = g(a^* \mid W)$, the subscript 1 for the limit of an estimated
nuisance, and $\kappa = q h^* / (r h')$. The second-order remainder $R = P D(\eta_1) - \theta$ is

$$
\begin{aligned}
R ={}& (v_1 - v)\Big(1 - \frac{g^*}{g_1^*}\Big)
  + \frac{g'}{g_1^*} \int (\kappa_1 - \kappa)(b - b_1)\, q\, p(m \mid z, a') \\
&+ \frac{g^*}{g_1^*} \int (u - u_1)(q_1 - q)
  + \frac{g'}{g_1^*} \int \kappa\, (b_1 - b)(q_1 - q)\, p(m \mid z, a')
  + \Big(\frac{g^*}{g_1^*} - \frac{g'}{g_1'}\Big) \int u_1 (q_1 - q),
\end{aligned}
$$

with the integrals over $(z, m)$ given $W$ and $P$ averaging over $W$.

This corrects the typeset Theorem 4 of [1]'s supplement (arXiv), a defect of that supplement. The
typeset third term carries the weight $g'/g_1^*$ in place of $g^*/g_1^*$, and the typeset theorem
has no last term, a product of the $g$ error and the $q$ error that vanishes without $Z$. On the
finite law of `tests/discrete_law_mediation.py`, with $g$ and $q$ wrong, the enumerated remainder
of $\theta(1,0)$ is $-2.7306 \times 10^{-3}$, the corrected form equals it to $10^{-15}$, and the
typeset form gives $8.498 \times 10^{-4}$ (`TestClosedForm` in
`tests/unit/test_remainder_mediation.py`). A correction to [1] was published (*Biometrika*
111(2):723–726, doi:10.1093/biomet/asae009). Its corrected Theorem 2 agrees with the remainder
above, and its corrected Lemma 2 (p. 724) withdraws the claim of consistency whenever $v$, $b$
and $u$ are consistent, which the enumeration below also finds.

The table enumerates every single and pairwise misspecification on the finite law, for the one-step
limit and for the TMLE limit under the weighted submodel; $p$ means every pseudo-regression wrong at
once. Values are the largest absolute bias over the three blocks. `TestRobustnessTable` pins each
signed per-block value, with every consistent cell below $10^{-12}$ and every failing cell above
$10^{-4}$.

| wrong nuisances | one-step | TMLE | verdict |
| --- | --- | --- | --- |
| none; $g$, $q$, $h$, $r$, $b$ or $p$ alone | $< 10^{-12}$ | $< 10^{-12}$ | consistent |
| $g+h$, $g+r$, $q+h$, $q+r$, $h+r$, $h+p$, $r+p$, $b+p$ | $< 10^{-12}$ | $< 10^{-12}$ | consistent |
| $g+q$ | $2.73 \times 10^{-3}$ | $2.66 \times 10^{-3}$ | fails |
| $g+b$ | $3.65 \times 10^{-3}$ | $1.60 \times 10^{-3}$ | fails |
| $g+p$ | $8.04 \times 10^{-3}$ | $5.69 \times 10^{-3}$ | fails |
| $q+b$ | $4.06 \times 10^{-3}$ | $4.27 \times 10^{-3}$ | fails |
| $q+p$ | $7.15 \times 10^{-3}$ | $6.82 \times 10^{-3}$ | fails |
| $h+b$ | $1.21 \times 10^{-2}$ | $9.60 \times 10^{-3}$ | fails |
| $r+b$ | $9.19 \times 10^{-3}$ | $7.85 \times 10^{-3}$ | fails |

The configuration "$(b, u, v)$ right" of the supplement's Lemma 2(i) (arXiv) is not robust when $g$
and $q$ are both wrong: the last term of $R$ survives. With the counterfactual-regression $u$ of
step 2, a wrong $q$ alone is consistent; with the Lemma 1 $u$ it is not (M19 in `TestLemmaOneU`).

For the natural effects $q$ and $r$ are constant, every term with a $q$ error vanishes, and the
pairs that fail are $g+b$, $g+p$ and $h+b$. The study's law S0 carries a must-fail control for each
of them and consistent cells for $g+h$, $h+p$, $b+p$ and every single nuisance.

### Rate conditions

The interval is valid when every product in $R$ is $o_P(n^{-1/2})$:
$\lVert \hat v - v \rVert \lVert \hat g - g \rVert$,
$\lVert \hat \kappa - \kappa \rVert \lVert \hat b - b \rVert$,
$\lVert \hat u - u \rVert \lVert \hat q - q \rVert$,
$\lVert \hat b - b \rVert \lVert \hat q - q \rVert$ and
$\lVert \hat g - g \rVert \lVert \hat q - q \rVert$, the last from the term the typeset theorem
omits. Positivity bounds every ratio, and cross-fitting replaces the Donsker condition ([1],
Theorem 3 (arXiv)). The package cannot check these rates for a user's learners.
`result.validate()` reads the out-of-fold fits of $g$, $h$, $q$, $r$ and $b$ (`nuisance_models`),
not the pseudo-regressions $u$ and $v$ and not the rate condition.
`inverse_weight_calibration(result)` and the calibration check of `diagnostics.learners()` read
the [inverse-weight calibration](validation-methods.md#inverse-weight-calibration) members of the
weights the clever covariates divide by: $g$ per compared arm, $h$ weighted by the rest of its
term, $r$ weighted by $q$, and the compatibility of $h$ averaged over the mediators with $g$.
Every term of $R$ is a product
of two errors, and no nuisance regresses on an estimated index, so the remainder has no linear
term.

## Incremental effects

### Estimands and identification

For a binary treatment, write $D_\delta(w) = \delta g(1 \mid w) + 1 - g(1 \mid w)$ and
$g_\delta(1 \mid w) = \delta g(1 \mid w) / D_\delta(w)$, the propensity with its odds multiplied
by $\delta$, as `Incremental(delta)` defines it. With
$u(m, a, w) = \sum_z b(a, z, m, w)\, q(z \mid a, w)$, the blocks of [2], Theorem 2.1, are

$$
\theta_{1,\delta} = E \sum_a g_\delta(a \mid W)\, E[u(M, a, W) \mid A = a, W], \qquad
\theta_{2,\delta} = E \sum_a g_\delta(a \mid W)\, E[u(M, a, W) \mid W],
$$

and $\theta_{1,0}$ is $\theta_{1,\delta}$ at $\delta = 1$. In $\theta_{1,\delta}$ the treatment is
drawn from $g_\delta$ and $Z$ and $M$ follow it; in $\theta_{2,\delta}$ the mediators keep their
law under the observed treatment mechanism. $\theta_{1,0}$ equals $E[Y]$ only without $Z$, and the
fit never uses $E[Y]$ as its estimate (mutation M16). `IncrementalMediation(interventions=)` takes
one or more `Incremental` interventions, each with its own name `L`. The preview and fit
refuse `natural` and the simultaneous use of `L` and `L|natural mediator` because the
three means per intervention share a naming convention. The fit reports
`ey_med_ipsi[natural]` ($\theta_{1,0}$), `ey_med_ipsi[L]` ($\theta_{1,\delta}$) and
`ey_med_ipsi[L|natural mediator]` ($\theta_{2,\delta}$), with the effects

| effect | definition |
| --- | --- |
| `de_ipsi[L]` | $\theta_{2,\delta} - \theta_{1,0}$ |
| `ie_ipsi[L]` | $\theta_{1,\delta} - \theta_{2,\delta}$ |
| `te_ipsi[L]` | $\theta_{1,\delta} - \theta_{1,0}$, the sum of the two |

[2] reports $\psi_D = \theta_{1,0} - \theta_{2,\delta}$ and $\psi_I = \theta_{2,\delta} -
\theta_{1,\delta}$, natural course minus intervention. `cleverly` reports intervention minus
natural course, as its other incremental effects do, so `de_ipsi` and `ie_ipsi` are the negatives
of $\psi_D$ and $\psi_I$. Without $Z$, $\theta_{1,\delta}$ is the incremental mean of Kennedy
(2019).

The blocks are identified under the three no-confounding conditions of the static effects and
[2]'s Assumption A3 (Section 2.3): $0 < g(1 \mid w) < 1$, and $p(m \mid a, w) > 0$ and
$p(m \mid a, z, w) > 0$ wherever $p(m \mid w) > 0$. The odds shift keeps the intervention inside
the treatment support, so $\delta$ adds no positivity condition of its own. The incremental effects
need no cross-world condition.

### Efficient influence function and estimator

[2], Theorem 3.1 with Lemma 3.4, gives the efficient influence function of each block. It reads
$g$, $q$, $h$, $r$ and $b$, and the pseudo-regressions
$\bar u(a, w) = E[u(M, a, W) \mid A = a, W]$,
$\Delta v(a, w) = E[b(a, 1, M, W) - b(a, 0, M, W) \mid A = a, W]$,
$\Delta s(a, w) = E[b(a, 1, M, W) - b(a, 0, M, W) \mid W]$ and
$q_2(w) = E[u(M, 1, W) - u(M, 0, W) \mid W]$. `tests/unit/test_mediation_incremental.py` checks each
block's influence curve against a numerical Gateaux derivative on the finite law, with and without
$Z$.

The fit is a cross-fitted TMLE after [2], supplement S4, with ten folds by default and one fold
draw and one set of initial nuisances for every block and every $\delta$. Each fold fits the
pseudo-regressions on its training rows from its own initial models; `pseudo_learner` fits all
four. Each pass of the targeting loop then tilts:

1. $g$, one logistic submodel with one column per block: $q_1(W)$ for $\theta_{1,0}$,
   $\delta q_1(W) / D_\delta(W)^2$ for $\theta_{1,\delta}$ and $\delta q_2(W) / D_\delta(W)^2$ for
   $\theta_{2,\delta}$, with $q_1 = \bar u(1, \cdot) - \bar u(0, \cdot)$. The supplement's typeset
   covariates span only the last two kinds and leave the $\theta_{1,0}$ score of $g$ unsolved
   (mutation M13);
2. $\bar u$ for each $\theta_{1,\cdot}$ block, on the pseudo-outcome $u$ at the current $b$ and
   $q$;
3. $q$ for each block, along its clever covariate;
4. $b$ for each block, along a constant column with the block's clever covariate, which is
   nonnegative and carries the density ratios $q / r$ and $g_\delta / h$, as the regression weight.

$h$, $r$, $\Delta v$, $\Delta s$ and $q_2$ stay at their initial out-of-fold fits, and the
influence curve reads the same fits, so the solved scores are the scores of the influence
function.

The loop repeats until every score passes the relative rule at `Targeting(tol=)`
(default $10^{-10}$). A `max_iter` left at its default of 20 resolves to 2,000 passes
(`MediationTMLE.resolved_max_iter`), and a loop still unsolved after its passes refuses the fit,
naming the unsolved scores and `Targeting(max_iter=)` as the setting to raise. The multi-column $g$
tilt is solved in a rank-revealed basis. The estimate of each block is the substitution of [2],
eq. (4.21), at that block's tilted nuisances, and `de_ipsi + ie_ipsi = te_ipsi` holds exactly.
$g$ is not truncated; $h$ and $r$ are truncated below at the resolved `g_bounds`.

The $b$ tilt is weighted because a declared check found the pooled multi-column $b$ tilt
under-covering: on law S with the true $h$ and $r$, its direct and indirect effects covered 0.90
to 0.915 against the one-step estimator's 0.94 to 0.95 on the same fits
([the incremental study](method-evidence/incremental-mediation-effects.md#the-targeting-submodel)).
Mutation M21 keeps the pooled form.

### Robustness and rate conditions

The remainder is [2]'s Lemma S2. Given the static supplement's defect, its typeset form is not
relied on; `TestIPSIRobustnessTable` in `tests/unit/test_remainder_mediation.py` enumerates every
single and pairwise misspecification on a finite law with eight levels of $W$, at
$\delta \in \{0.5, 2\}$, and pins each signed value. $p$ means every pseudo-regression wrong at once.

| wrong nuisances | verdict |
| --- | --- |
| none; $q$, $h$, $r$, $b$ or $p$ alone | consistent |
| $q+h$, $q+r$, $h+r$, $h+p$, $r+p$, $b+p$ | consistent |
| $g$ alone, $g+h$, $g+r$, $g+q$, $g+b$, $g+p$, $q+b$, $q+p$, $h+b$, $r+b$ | fails |

Every consistent configuration needs the correct $g$, as [2], Lemma 3.7, states. A wrong $g$ alone
fails, but the $g$ tilt removes its error along the directions the influence function reads, so
the bias is second order as the error vanishes: `TestIPSISecondOrder` shows the $g$-only TMLE bias
over $t^2$ converging along $g_t = \operatorname{expit}(\operatorname{logit} g - 2 t W_1 W_2)$, and
the bias without the $g$ tilt (mutation M12) over $t$.

The interval needs [2], Theorem 4.1: a bounded influence function and the product rates of the
nuisance errors in its condition C2, to which the enumeration above adds
$\lVert \hat g - g \rVert \lVert \hat q - q \rVert$ (the $g+q$ row fails), as for the static
effects. Its condition C4 as printed is identically zero, so it cannot be the condition meant;
$\lVert \hat g - g \rVert^2 = o_P(n^{-1/2})$ is a sufficient condition in place of C4
[derivation], not a necessary one: the paper evidently meant the weaker
$P\{\int e^{\delta a}(\hat g - g)\, d\kappa\}^2 = o_P(n^{-1/2})$. The enumeration that checks the
amended remainder runs against `cleverly`'s own influence function
(`tests/discrete_law_mediation.py`), so it is evidence for both and not an independent
derivation of either. No study measures either condition; the
[slow-g study](method-evidence/incremental-mediation-effects-slow-g.md) reports coverage along one
direction of $g$ error and makes no claim about it. The package cannot check these rates for a
user's learners.

## Learners and the support label

A static block $(a,a')$ checks arm $a$ for a constant outcome. A contrast inherits the
status of its blocks, so the indirect effect can keep its interval when only the control
outcome is constant. Incremental blocks check both arms except for the natural block
without an intermediate confounder, whose curve is the centered outcome.

The user picks the six learners: `treatment_learner` ($g$), `intermediate_learner` ($q$),
`outcome_learner` ($b$), `mediated_treatment_learner` ($h$), `mediated_intermediate_learner`
($r$), and `pseudo_learner`, which fits $u$ and $v$ and, for the incremental effects, $\bar u$,
$\Delta v$, $\Delta s$ and $q_2$, each on a real-valued target. Validating them is the
user's job. `result.diagnostics.learners()` reads them: the calibration slopes, the history test
of $g$, $h$, $q$ and $r$, drift, the overfit gap, the swaps and the subsample ladder
([learner checks on the remaining families](validation-methods.md#refutation-operations)).
A flag on $h$ or $r$ matters only beside an outcome-regression error, by the remainder above. On
law S at $n = 2000$ the history test flagged an $h$ fitted without $M_1$ on all 200 data sets,
where the calibration slope flagged none
([the registered study](method-evidence/learner-assessment-families.md)). The support label
reads no learner. A fit reads `supported` when it is cross-fitted on at least
`MEDIATION_MEASURED_FOLDS` (10) realized folds, the count every study cell ran, has two treatment
levels, and `MEDIATION_MEASURED` lists its functional, design and outcome type, with its scale:

| functional | $Z$ | outcome | study |
| --- | --- | --- | --- |
| interventional | yes | binary | `mediation-static`, laws S and Sv, with the ratio scale on law S |
| interventional | yes | bounded continuous | `mediation-static`, law S-cont, calibration cells only |
| interventional | no | binary | `mediation-static`, law S0, difference scale only |
| natural | no | binary | `mediation-static`, law S0, difference scale only |
| incremental | yes or no | binary | `mediation-incremental`, laws S and S0, difference scale only, every $\max(\delta, 1/\delta)$ at most `MEDIATION_MEASURED_TILT_RATIO` (2) |

Without $Z$, the interventional and natural fits are one computation: they fit the same nuisances
and report the same estimates, intervals and influence curves, and differ in the causal assumptions
that give them meaning. So one study measures both, and their labels agree. Neither has a ratio
calibration row, so their effects on the ratio scale read `experimental`, with a reason that names
the missing row; the blocks of that fit are measured and read `supported`. Law S's ratios do not
license them, because its fit has regressions, and an influence-curve term, for $Z$ that a fit
without $Z$ drops.

A quantity derived from the estimates reads `experimental` unless a study measures it:
`result.ratio()` of two blocks keeps the label only where it equals a calibrated ratio (the
interventional effects of a binary outcome with $Z$), and an odds ratio, a continuous-outcome ratio
and any `result.contrast()`, such as the proportion mediated, read `experimental`, even one that
equals a reported effect. `ratio_contrast` and `smooth_contrast` of `cleverly.inference.results`
follow the same rule on these estimates. The registered study validates the interval with correctly
specified nuisances, so the label claims an interval that holds under the rate conditions of [Rate
conditions](#rate-conditions) for the static effects and of [Robustness and rate
conditions](#robustness-and-rate-conditions) for the incremental effects, which a user checks for
their own learners. The studies ran `g_bounds="auto"`, so a lower bound above `"auto"` at the fit's
sample size reads `experimental`: it truncates $g$ (for the incremental effects, $h$ and $r$) inside
its range and leaves a first-order remainder the interval does not include. Any other configuration
reads `experimental` with each reason.

## Differences from `medoutcon` and `medshift`

R `medoutcon` at `307b576` implements [1] and is the comparator of the
[study](method-evidence/mediation-effects.md), where every paired row passes. The differences below
are documented, not disagreements. Each is a reading of its source, not a measured gap. One more is
a defect of that commit: its `fit_nuisance_v` labels the two outcome curves of a binary $Z$ by order
of first appearance, so a fold whose first training row has $Z = 1$ swaps them in the targeting.
The study hands it rows sorted by $Z$.

| `medoutcon` | `cleverly` |
| --- | --- |
| $u$ by [1]'s Lemma 1: the pseudo-outcome $b\, c^*$ regressed on $(Z, A, W)$ | the counterfactual regression of step 2, so a wrong $q$ alone is consistent |
| each contrast $(a', a^*)$ cross-fitted separately, with its own folds | one fold draw and one set of initial nuisances for all three blocks, so `ide + iie = ite` exactly |
| the reported curve is the initial cross-fitted curve re-centred at the TMLE | the curve at the targeted nuisances |
| each EIF term stabilized by its weight's mean | no stabilization; a constant scaling of a tilt column leaves the solved score unchanged |
| a tilt coefficient above 2 in absolute value, or an unconverged tilt, set to zero; the convergence test reads a signed mean score | every tilt solved to its score under the relative rule, and an unsolved tilt refuses the fit |
| `effect = "pm"`, a proportion mediated, for the natural effects | no proportion mediated |

R `medshift` at `0ae0572` implements the incremental effects of [2] without an intermediate
confounder and is the declared comparator of the incremental study, on law S0; its runs are
pending. Its effects carry the paper's sign, natural course minus intervention, the negative of
`cleverly`'s `de_ipsi` and `ie_ipsi` (mutation M15 swaps the sign).

## Refusals

[Scope and refusals](scope-and-refusals.md#mediationtmle-refusals) lists every refusal of a
mediation fit with its code and roadmap item.

## Validation

- `tests/unit/test_mediation_exact.py`: the engine on the finite law, at the truth, with one wrong
  nuisance and at the pairs, with the mutation controls M4 to M8 and M11.
- `tests/unit/test_influence_gateaux_mediation.py`: $D$ against a numerical Gateaux derivative.
- `tests/unit/test_remainder_mediation.py`: the corrected remainder, the typeset mismatch, the
  robustness table, second order along a path, and the mutation controls M1 to M3, M19 and M20.
- `tests/unit/test_mediation_targeting.py` and `tests/unit/test_mediation_crossfit.py`: the solved
  scores, the weighted-score identity and the fold rule.
- `tests/unit/test_mediation_registry.py`: the names in [the evidence
  manifest](evidence.md#mediation-estimands-outside-the-target-registry) against the engine.
- The gated [`mediation-static` study](method-evidence/mediation-effects.md): primary rows on laws S
  and S0, calibration, robustness, rate, type I error, power, targeting necessity and the submodel
  witness.
- `tests/unit/test_mediation_incremental.py`: the incremental engine on the finite law, the
  Gateaux check of its influence curves, the covered and uncovered errors, the pass cap and M15.
  `TestIPSIRobustnessTable`, `TestIPSISecondOrder` and `TestIPSIMutations` in
  `tests/unit/test_remainder_mediation.py` pin the incremental robustness table, the second-order
  $g$ bias and M12 to M14 and M18.
- The gated [`mediation-incremental` study](method-evidence/incremental-mediation-effects.md):
  primary rows on laws S and S0, calibration, robustness, the necessity of the $g$ tilt and of
  targeting, type I error and power. The reporting
  [slow-g study](method-evidence/incremental-mediation-effects-slow-g.md) publishes coverage with a
  slowly learned $g$.
