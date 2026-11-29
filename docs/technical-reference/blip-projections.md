# Blip projections

## What this solves

`BlipProjection` estimates, at each declared node $t$, the weighted least-squares projection of the
blip $\gamma_t$ onto declared features of the history. The blip is the effect on the end-of-study
outcome of setting the node's treatment to a level instead of its reference, with treatment natural
before the node and every later node at its reference. The estimator assumes no model for the
blip: the coefficients are a summary of it, and the intervals do not assume that the blip is linear
in the features. They target the summary asymptotically, under the conditions of
[Identification](#identification), positivity among them, and the rate condition in
[The influence curve](#the-influence-curve); no validation study has measured their coverage
yet. `StructuralNestedMean` reports the same coefficients only when its linear blip model holds.

| question | estimator | what it assumes |
| --- | --- | --- |
| the best linear summary of how the effect at node $t$ varies with the history | `BlipProjection` | no model for the effect |
| the coefficients of a linear blip model, and the plan means it implies | `StructuralNestedMean` ([structural dynamic effects](structural-dynamic-effects.md)) | the linear blip model |
| a working model over the means of declared regimens | `LTMLE(msm=MSM(...))` ([MSM projections](msm-projections.md)) | no model for the means |

```python
from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import blip_projection

frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
result = blip_projection(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    features={2: ["L2"]},
    outcome_learner=GLM(family="binomial"),
    treatment_learner=GLM(family="binomial"),
    n_folds=2,
    random_state=0,
)
print(result.blip(2))
```

A coefficient is named `blip_projection[<treatment>:<level>:<feature>]`, so it maps by prefix to
the `blip[...]` name of a structural fit with the same features.

## The estimand

Write $H_t = (W, \bar L_t, \bar A_{t-1})$ for the history at node $t$ and $r_s$ for the reference
level of node $s$ (the first level unless `reference=` declares another). For a level $a \ne r_t$,
let $Y^{(t,a)}$ be the outcome with censoring prevented, treatment natural before $t$, $A_t = a$ and
$A_s = r_s$ for $s > t$. Then

$$
\mu_t(h, a) = E[Y^{(t,a)} \mid H_t = h], \qquad \gamma_t(h, a) = \mu_t(h, a) - \mu_t(h, r_t),
$$

$$
\beta_{t,a} = \arg\min_b E^\ast\big[w_t(H_t)\{\gamma_t(H_t, a) - b^\top\varphi_t(H_t)\}^2\big]
= M_t^{-1} E^\ast[w_t\varphi_t\gamma_t(\cdot, a)], \qquad M_t = E^\ast[w_t\varphi_t\varphi_t^\top],
$$

where $\varphi_t$ are the declared features with an intercept, $w_t$ is the declared weight (one
when none is declared) and $E^\ast$ is the law of $H_t$ with censoring before $t$ prevented. The
reported vector stacks $\beta_t = (\beta_{t,a})_{a \ne r_t}$ over the declared nodes; no restriction
links the nodes.

Three properties fix what the number means.

1. **It is defined off the blip model.** $\beta_{t,a}$ exists whenever $M_t$ is invertible. If
   $\gamma_t(\cdot, a) = \psi^\top\varphi_t$, then $\beta_{t,a} = \psi$ for every weight. Otherwise
   it depends on $w_t$.
2. **It depends on the law of the history before $t$.** The projection averages $\gamma_t$ over the
   histories as they occur under the observed treatment before $t$. A different treatment
   mechanism or covariate law before $t$ can move $\beta_{t,a}$, unless $\gamma_t$ lies in the span
   of $\varphi_t$. van der Laan, Petersen & Joffe (2005), pages 13 to 15, state this dependence for
   history-adjusted marginal structural models.
3. **It equals the structural blip coefficient where that model holds.** Under sequential
   ignorability at $t$, conditioning on $A_t$ does not change the blip (Vansteelandt & Joffe 2014,
   eq. (32)), so $\gamma_t$ is the blip of a structural nested mean model, and on a law where the
   linear blip model holds with features $\varphi_t$ the two estimators share their target.

## Identification

Under consistency, sequential exchangeability of $(A_s, C_s)$ for $s \ge t$ and of $C_s$ for
$s < t$, positivity of each cell's path from $t$ on and of remaining uncensored before $t$, an
invertible $M_t$, and a known bounded $w_t$ and $\varphi_t$, the post-node part is the
G-computation formula at node $t$ with $H_t$ as the baseline (van der Laan, Petersen & Joffe 2005,
Appendix 1, Theorem 1, eq. (9)). In sequential-regression form, $\bar Q^a_{K+1} = Y$,
$\bar Q^a_s(H_s) = E[\bar Q^a_{s+1} \mid H_s, A_s = d^a_s, C_s = 1]$ for $s = K, \dots, t$, with
$d^a_t = a$ and $d^a_s = r_s$ after, and $\mu_t(h, a) = \bar Q^a_t(h)$. Every regression conditions
on the whole $H_s$, not on $\varphi_t$ (Petersen et al. 2014, Section 3.4).

The projection is an MSM coefficient on the sub-panel at $t$. Take one cell per level $c$ of $A_t$,
the regimen "$c$ at $t$, reference after", and the identity-link working model
$m(c, H_t) = \alpha^\top\varphi_t + \sum_{a \ne r_t} 1\{c = a\}\,\beta_a^\top\varphi_t$ with the same
projection weight $w_t$ in every cell. Subtracting the normal equations of the $\beta_a$ and
$\alpha$ blocks gives $\alpha = \mathrm{Proj}_w\,\mu_t(\cdot, r_t)$ and
$\beta_a = \mathrm{Proj}_w\,\gamma_t(\cdot, a)$. The decoupling needs the identity link, the same
basis in every cell and the same weight in every cell: with a logit link the difference of the two
fitted arms is not a projection of $\gamma_t$, and with cell-specific weights it is a difference of
two projections. The estimator offers none of these. This reduction and the influence curve below
are this page's derivation; no source read states either.

## The estimator

One outer split is drawn on the full panel and shared by every node. For each declared node $t$:

1. **The sub-panel.** `LongitudinalData.from_node(t)` keeps the units in the study at $t$ and
   makes their history $H_t$ the baseline, encoded as `full_history_design(t)` encodes it and
   named by `full_history_names(t)`: $W$,
   $L_1, \dots, L_t$ and one block per earlier treatment. Under `markov_order` the encoding is not
   windowed, because $\varphi_t$ may read any part of $H_t$. Nodes $t, \dots, K$ become nodes
   $1, \dots, K - t + 1$; declared mechanisms are renumbered with them.
2. **The working-model fit.** The shipped pooled MSM pass (`LTMLE(cells, msm=MSM(...))`) runs on the
   sub-panel with the cells and design above, the weight $w_t$ in both blocks, and the outer split
   restricted to the sub-panel rows. Its observation weights are the fit's own. The fit is kept as
   `result.node_fit(t)`, and `result.node_fits` holds them all in node order.
3. **The coefficients.** From the targeted first-node values $\bar Q^{*c}_1$ of each cell
   (`cell_terms`),
   $\hat\beta_{t,a} = M_n^{-1} P_n[w^{\mathrm{obs}} w_t\varphi_t(\bar Q^{*a}_1 - \bar Q^{*r}_1)]$ with
   $M_n = P_n[w^{\mathrm{obs}} w_t\varphi_t\varphi_t^\top]$ on the sub-panel rows. The reference
   projection $\alpha_t$ is kept in `result.reference_projection` as a point value.

Censoring before a declared node makes $H_t$ partly unobserved, and the projection is then taken
over $E^\ast$, which needs a second targeting stage over the nodes before $t$. That stage is not
built in this version, so such a fit is refused (see [Refusals](#refusals)).

## The influence curve

With no censoring before $t$, the curve of $\hat\beta_{t,a}$ is

$$
\mathrm{IC}_{\beta_{t,a}} = M_t^{-1}\, w^{\mathrm{obs}} w_t\varphi_t
\big[\gamma_t - \varphi_t^\top\beta_{t,a} + D^a_{\mathrm{post}} - D^{r_t}_{\mathrm{post}}\big],
\qquad
D^a_{\mathrm{post}} = \sum_{s=t}^{K} \frac{I^a_{t:s}}{\bar\lambda^a_{t:s}}\big(\bar Q^a_{s+1} - \bar Q^a_s\big),
$$

where $I^a_{t:s} = \prod_{u=t}^{s} 1\{A_u = d^a_u\}C_u$ and $\bar\lambda^a_{t:s}$ is the product of the
treatment and censoring probabilities of the same nodes. The residual of node $s$ is weighted
through node $s$: $\bar Q^a_s$ conditions on the past through $A_s$ and $C_s$, so the weight stops
there. This is Section 3.5 of Petersen et al. (2014); their Appendix B prints the weight one node
late, and the shipped `_influence` docstring records the same note. The curve is the $\beta_a$ block
of their Corollary 1 for the two-cell model, which the decoupled design makes act on the difference
of the two cells' brackets. The model is nonparametric, so this gradient is the efficient influence
curve.

A row outside the sub-panel has a zero curve, and the stack's covariance is the covariance of
the stacked curves, so the nodes' coefficients are read jointly by `covariance()`, `contrast()` and
the simultaneous bands. With `id=` the variance sums the curve within clusters.

After the node the remainder is the shipped product of the outcome-regression and mechanism errors,
so a fit with either the regressions or the mechanisms right is exact on an exact law (test B11).
The Wald intervals are asymptotic. They need that remainder to be $o_P(n^{-1/2})$ at each node,
the Theorem 3 rate condition of Díaz, Williams, Hoffman and Schenck (2023) that the
[conditions row (av)](natural-extension-verdicts.md#the-conditions-each-part-inherits) records,
together with the identification conditions above. No linearity of the blip is needed.

## Refusals

[Blip projections](scope-and-refusals.md#blip-projections) lists every refusal with its reason.
A nonlinear link, a continuous dose at or after the first declared node, and a feature measured
at or after the node are refused because they change the estimand or break its identification.
Censoring before a declared node, survival and competing-risk outcomes, repeated outcomes,
`horizons=` and `eliminate=` are refused as `implementation_gap` until the later parts of
[X99](../roadmap.md#x99-history-dependent-treatment-effects-by-targeted-estimation) ship.

## Assessment

| operation | status |
| --- | --- |
| `diagnostics.support()` | each node fit's longitudinal support report and the smallest cumulative probability of each cell |
| `diagnostics.nuisance_models()` | each node fit's nuisance report |
| `diagnostics.score_equations()` | every stacked score of every node fit, against the fit's `tol` |
| `diagnostics.corrections()` | not applicable: no point-treatment correction system |
| `diagnostics.truncation_curve(bounds)` | refits every node at each cumulative bound on the fit's own split and seed; `result.truncation_report(bounds)` returns the same rows as a frame |
| `refute()` | refused, `implementation_gap` (X82): no refutation reference is derived for the projection |
| every sensitivity analysis | refused: the E-value as `different_estimand`, the rest as `implementation_gap` (X82) |

The overlap, weight, learner and calibration plots redirect to `result.node_fit(t)`, a
`LongitudinalResult` on which each draws. The forest and influence plots draw the coefficients.

## Status

No validation study covers a blip projection yet, so every coefficient and band reads
`experimental` under a support key with engine `blip_tmle` and the family flag `blip_projection`.
The key's options record the declared nodes, whether a feature reads a time-varying covariate, and
whether a unit is censored before a declared node.

## Validation

The exact-law tests lay finite laws out as rows weighted by their probabilities and fit them with
saturated learners, so every nuisance is the population one. The truths, the curves and the
structural limit are enumerated in `tests/discrete_law_blip.py`, which reads nothing from the
library.

| check | test |
| --- | --- |
| every coefficient equals the enumerated projection, in sample and at five folds, on four laws (B1) | `tests/unit/test_blip_projection_exact.py` |
| the curve equals the complex-step Gateaux derivative at every support point (B2) | the same |
| deliberate mutations of the history encoding, the later-node and node-$t$ curve terms, the Appendix B index, the cell weight, the continuation and the reference each fail (B3-B7) | the same, and `tests/unit/test_influence_gateaux_longitudinal_msm.py` for the index |
| node 1 equals the shipped `LTMLE(msm=)` fit, estimate and curve (B9) | `tests/unit/test_blip_projection_exact.py` |
| on a law whose blips are linear, every node equals `StructuralNestedMean`; on one whose blips are not, the two differ at every node by the projection less the enumerated g-estimation limit, which at the last node is the projection with weight $g(1-g)$ (B10) | the same |
| one right nuisance after the node is exact (B11, post-node part) | the same |
| the joint covariance, the shared split, the fold purity of each node's first-node fits, observation weights and clusters (B12-B14) | `tests/unit/test_blip_projection_stack.py` |
| the sub-panel's field rules, its encoding and its renumbered mechanisms (B15) | `tests/unit/test_blip_subpanel.py` |
| every refusal, before any learner (B16) | `tests/unit/test_blip_projection_refusals.py` |
| the support key, persistence, the summary and the truncation curve at the fit's own bound (B17) | `tests/unit/test_blip_projection_record.py` |
| the weight callable reads the history and no later treatment (B20) | `tests/unit/test_blip_projection_exact.py` |

## Sources

- van der Laan, Petersen & Joffe (2005): the history-adjusted parameter and its reduction to an MSM
  with the history as the baseline (Appendix 1, Theorem 1).
- Petersen, Schwab, Gruber, Blaser, Schomaker & van der Laan (2014): the TMLE of an MSM projection
  with the regressions on the whole baseline (Sections 2.3, 3.4 and 3.5) and its curve (Appendix B,
  Corollary 1, with the weight index of Section 3.5).
- Vansteelandt & Joffe (2014): the blip with later treatment at the reference, and why it does not
  depend on conditioning on the node's treatment (Section 5.1, eq. (32)).
- Lewis & Syrgkanis (2021): the structural estimator compared in B10.
- Díaz, Williams, Hoffman & Schenck (2023): the static dose refusal (Section 4) and the cross-fitted
  pooled construction (Section 5.2).

[References](../references.md) gives each source in full.
