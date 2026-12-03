# Mediation effects

## What this solves

A mediation analysis splits the effect of a point treatment $A$ on an outcome $Y$ into a part that
runs through mediators $M$ and a part that does not. `MediationTMLE` estimates the static
interventional direct and indirect effects of Díaz, Hejazi, Rudolph and van der Laan (2021), cited
here as [1], with an optional binary mediator-outcome confounder $Z$ that the treatment affects. It
also estimates the natural direct and indirect effects when no such confounder exists. Every
locator of [1] on this page is an arXiv:1912.09936v2 locator, marked "(arXiv)". The published
*Biometrika* text was not available to read, so the page does not say whether it differs.

| claim | status |
| --- | --- |
| the blocks $\theta(1,1)$, $\theta(1,0)$ and $\theta(0,0)$ and the interventional effects `ide`, `iie` and `ite`, binary $Z$, two arms, cross-fitted | ships, `supported` for a binary or bounded continuous outcome |
| the natural effects `nde`, `nie` and `nte`, no $Z$, two arms, cross-fitted | ships, `supported` for a binary outcome. A bounded continuous outcome reads `experimental` |
| the interventional effects on the ratio scale (`ide_rr`, `iie_rr`, `ite_rr`) | ships for a binary outcome, with the interval on the log scale, `supported`: law S calibrates the three ratios |
| the natural effects on the ratio scale (`nde_rr`, `nie_rr`, `nte_rr`) | runs for a binary outcome and reads `experimental`: law S0 has no ratio calibration row. The blocks of the same fit keep their label |
| three or more treatment levels, or an in-sample fit (`cross_fit=False`) | runs and reads `experimental` |
| a natural effect with $Z$ declared | refused: not identified |
| a confounder $Z$ with more than two values | refused, [F43](../roadmap.md#f43-mediation-with-a-non-binary-intermediate-confounder) |
| incremental (IPSI) mediation effects of Hejazi, Rudolph, van der Laan and Díaz (2023) | not built, [X5](../roadmap.md#x5-natural-and-interventional-mediation-effects) |

The [user guide](../user-guide/mediation.md) runs an analysis end to end, and
[the validation study](method-evidence/mediation-effects.md) gives the evidence and its limits.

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
$5 / (\sqrt n \log n)$. A continuous outcome is rescaled to $[0, 1]$ by its declared range,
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
111(2):723–726); it was not read, and this page does not rely on it.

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
not the pseudo-regressions $u$ and $v$ and not the rate condition. Every term of $R$ is a product
of two errors, and no nuisance regresses on an estimated index, so the remainder has no linear
term.

## Learners and the support label

The user picks the six learners: `treatment_learner` ($g$), `intermediate_learner` ($q$),
`outcome_learner` ($b$), `mediated_treatment_learner` ($h$), `mediated_intermediate_learner`
($r$), and `pseudo_learner`, which fits $u$ and $v$ on a real-valued target. Validating them is the
user's job; tools that check every model of a mediation fit are planned and not built. The
support label reads no learner. A fit reads `supported` when it is cross-fitted, has two treatment
levels, and its functional and outcome type are among those `MEDIATION_MEASURED` lists, on a scale
`MEDIATION_MEASURED_SCALES` lists for the functional:

| functional | outcome | study |
| --- | --- | --- |
| interventional | binary | `mediation-static`, laws S and Sv |
| interventional | bounded continuous | `mediation-static`, law S-cont, calibration cells only |
| natural | binary | `mediation-static`, law S0, difference scale only |

The natural effects on the ratio scale read `experimental`, with a reason that names the missing
ratio row; the blocks of that fit are measured and read `supported`. The registered study
validates the interval with correctly specified nuisances, so the label claims an interval that
holds under the rate conditions above, which a user checks for their own learners. Any other
configuration reads `experimental` with each reason.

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

R `medshift` at `0ae0572` implements the incremental effects of Hejazi et al. (2023) without an
intermediate confounder. `cleverly` does not ship those effects yet, so `medshift` compares against
nothing here. When they ship, its effects carry the paper's sign, natural course minus
intervention, which is the negative of the intervention-minus-natural sign `cleverly` uses for its
other incremental effects.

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
