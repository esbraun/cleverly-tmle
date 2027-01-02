# Blip projections

## What this solves

`BlipProjection` estimates, at each declared node $t$, the weighted least-squares projection of the
blip $\gamma_t$ onto declared features of the history. The blip is the effect on the outcome of
setting the node's treatment to a level instead of its reference, with treatment natural before
the node and every later node at its reference. The outcome is the end-of-study outcome, or, on a
survival, competing-risk or repeated outcome, the outcome at each declared horizon
([survival, competing-risk and repeated outcomes](#survival-competing-risk-and-repeated-outcomes)).
The estimator assumes no model for the blip: the coefficients are a summary of it, and the
intervals do not assume that the blip is linear in the features. They target the summary
asymptotically, under the conditions of [Identification](#identification), positivity among them,
and the rate conditions after and before the node in [The influence curve](#the-influence-curve);
the [blip projection study](method-evidence/blip-projection.md) measures their coverage
([Status](#status)). `StructuralNestedMean` reports the same
coefficients only when its linear blip model holds.

| question | estimator | what it assumes |
| --- | --- | --- |
| the best linear summary of how the effect at node $t$ varies with the history | `BlipProjection` | no model for the effect |
| the coefficients of a linear blip model, and the plan means it implies | `StructuralNestedMean` ([structural dynamic effects](structural-dynamic-effects.md)) | the linear blip model |
| a working model over the means of declared regimens | `LTMLE(msm=MSM(...))` ([MSM projections](msm-projections.md)) | no model for the means |

```python
from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import blip_projection

frame, _ = make_longitudinal(n=300, seed=0, censoring=True)
result = blip_projection(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    censoring=["C1", "C2"],
    features={2: ["L2"]},
    outcome_learner=GLM(family="binomial"),
    treatment_learner=GLM(family="binomial"),
    pseudo_learner=GLM(family="gaussian"),
    n_folds=2,
    random_state=0,
)
print(result.blip(2))
```

A coefficient is named `blip_projection[<treatment>:<level>:<feature>]`, so it maps by prefix to
the `blip[...]` name of a structural fit with the same features. On a curve outcome the name adds
the horizon, `blip_projection[A2:1:L2 @ t=3]`, and with competing causes the cause before it,
`blip_projection[A2:1:L2, Y @ t=3]`. Each coefficient needs a unique name across
nodes. Within a node, a nonreference level named `reference` would duplicate the
reference block's terms. Rename that level before fitting.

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
Appendix 1, Theorem 1, eq. (9)). An `eliminate=` fit also needs the same exchangeability and
positivity for each eliminated cause $D_s$, at every node before and after $t$, with $C_s$ read
as the composite of censoring and the eliminated causes (Young et al. 2020). In
sequential-regression form, $\bar Q^a_{K+1} = Y$,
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
   restricted to the sub-panel rows. Its observation weights are the fit's own. Read the node
   with `result.node_fit(t)` or iterate over `result.node_fits` in node order. The sub-panel's
   baseline is a full-history design, so the fit keeps one node's sub-panel alive at a time and the
   result keeps none: reading a node fit rebuilds its sub-panel from the parent panel, bit for bit
   the one it was fitted on. The fit is not slower for it (about 110 s against 270 s at 100,000
   rows and 100 covariates); the reports that read a sub-panel pay the rebuilds instead, about
   seven per node in one `assess()` call.
3. **The coefficients.** From the targeted first-node values $\bar Q^{*c}_1$ of each cell
   (`cell_terms`),
   $\hat\beta_{t,a} = M_n^{-1} P_n[w^{\mathrm{obs}} w_t\varphi_t(\bar Q^{*a}_1 - \bar Q^{*r}_1)]$ with
   $M_n = P_n[w^{\mathrm{obs}} w_t\varphi_t\varphi_t^\top]$ on the sub-panel rows. The reference
   projection $\alpha_t$ is kept in `result.reference_projection` as a point value. With
   censoring before $t$ it is the projection weighted by $1/\hat{\bar\pi}_{t-1}$, which is
   consistent only when the retention is right.

With no censoring before $t$, $E^\ast$ is the law of the sub-panel and step 3 is the estimate.

## Censoring before the node

Censoring before a declared node makes $H_t$ partly unobserved, and the projection is then taken
over $E^\ast$, the law with that censoring prevented. Write
$F = (w_t\varphi_t\gamma_t(\cdot, a))_{a \ne r_t}$ together with
$\mathrm{vech}(w_t\varphi_t\varphi_t^\top)$, so that $\beta_t$ is a smooth function of
$E^\ast[F]$. Each component of $E^\ast[F]$ is the censoring-only G-computation formula over the
nodes $1, \dots, t-1$, and a second targeting stage (stage B, in
`cleverly.longitudinal._prefix`) estimates it after the working-model fit of step 2 (stage A).

When the Gram matrix on the observed histories fails the raw
[working-model rank check](msm-projections.md), stage B forms the products in $F$ after
dividing each feature by its root mean square under the observation and projection weights.
The fit restores the feature units in the stored targets, predictions, ranges, means and
curves before solving for the coefficients. You choose the learners and
[check their predictions](validation-methods.md) separately.

1. **The retention.** The censoring mechanism of each earlier node is fitted on the full panel as
   the shipped mechanism is, cross-fitted on the outer split, by `censoring_learner`. Its cumulative
   product $\hat{\bar\pi}_s$ is bounded below by the lower end of `g_bounds`. A declared or
   tilted retention is read as declared. Under `markov_order` the retention model reads the
   window, as the shipped mechanism does, so the censoring is then assumed Markov.
2. **The stage-A weight.** Stage A projects with $\kappa = 1/\hat{\bar\pi}_{t-1}$ in the
   working model's weight, in the loss and the curve only. Its learners keep the observation
   weights, so a fold's initial fit reads no held-out censoring.
3. **The initial regressions.** Fold $k$'s first-node values (`MSMRegimenFit.fold_first`) give
   $F^{(k)}$, which is regressed down through the nodes $t-1, \dots, 1$ on fold $k$'s training
   rows by `pseudo_learner` and predicted on every row; the held-out predictions are stitched
   together. Each regression reads `full_history_design(s)`, which `markov_order` does not
   window, because $F$ may read any part of $H_t$. Each fold scales the components by the range
   of $F^{(k)}$ over its own training rows, so its regressions read nothing of its held-out rows.
   The targeting scales them by one range over every fold's $F^{(k)}$ and $F_n$, padded by
   $10\delta$ of its width on each side, $\delta = 10^{-3}$, and an initial value is clipped into
   $[\delta, 1 - \delta]$ before the fluctuation.
4. **Pooled targeting.** One logistic fluctuation per earlier node, stacked over the components
   and fitted on every row, with the component indicators as the design and loss weight
   $w^{\mathrm{obs}}/\hat{\bar\pi}_s$. A fluctuation per fold would leave the pooled score
   unsolved. The components are moments scaled by their own range, not event probabilities, so
   this fluctuation keeps the fixed interval $[0.0005, 0.9995]$ under `alpha="auto"`.
5. **The coefficients.** $b$ and $M$ are the $w^{\mathrm{obs}}$-weighted means of the targeted
   first-node values, and $\hat\beta_t = M^{-1}b$ per level.

`result.prefix_fits` holds each node's stage (`None` where none ran) and `result.retention` the
fitted retention.

## Survival, competing-risk and repeated outcomes

On these outcomes a cell is a (level, horizon) pair, and [the estimand](#the-estimand) is taken
at each declared horizon $h \ge t$ with $Y^{(t,a)}$ replaced by the outcome at $h$. That outcome
is the event indicator by $h$ on a survival outcome, the indicator that the cause occurred by $h$
for each cause of a competing-risk outcome, and $Y_h$ on a repeated outcome. `horizons=` declares
the horizons, nodes counted from one; `None` takes every horizon from each node on. A horizon
before a declared node is refused, since the outcome there is measured before the treatment the
blip would set.

- **The horizon blocks.** The working model uses the design
  $\varphi_t \otimes 1\{\text{horizon} = h\}$ in both blocks, so $\alpha_t$ and each
  $\beta_{t,a}$ have one block per horizon and cause. The normal equations split by horizon, and
  $\beta_{t,a,h}$ is the projection of the blip on the outcome at $h$; no coefficient pools
  horizons. The shipped pass fits one fluctuation over every horizon still open at a node, so the
  horizon blocks are what solve each horizon's score.
- **The at-risk projection.** $H_t$ exists only for a unit still at risk at $t$, so on a survival
  or competing-risk outcome the projection weight carries $1\{\text{at risk at } t\}$. The
  coefficient minimises
  $E^\ast[1\{T \ge t\}\,w_t\{\gamma_{t,h}(H_t, a) - b^\top\varphi_t\}^2]$ over $b$, where
  $T \ge t$ means no event of any remaining cause before $t$; under `eliminate=` the
  eliminated causes are prevented under $E^\ast$. The sub-panel at $t$ drops the units
  with an earlier event. In stage B, $F$ is zero on a row whose event fell at $s < t$, and the
  regressions at $s$ keep those rows with target zero. Whenever some unit's event fell before
  $t$, at any earlier node, stage B's scaling range and its constant-component rule read that
  zero too.
- **Repeated outcomes.** $Y_s$ for $s < t$ is part of $H_t$: it sits in the sub-panel's baseline,
  and a feature may read it.
- **`eliminate=`.** The named causes are prevented as an intervention, as
  [`LTMLE.fit`](longitudinal-tmle.md#eliminated-competing-events) reads them (Young, Stensrud,
  Tchetgen Tchetgen and Hernán 2020). After the node an eliminated event is a censoring event,
  and before it $E^\ast$ prevents both the censoring and the eliminated causes. The retention at
  $s$ is then the product of the censoring factor and the competing factor
  $P(D_s = 0 \mid H_s, A_s, C_s = 1)$, fitted by `competing_learner`; before the node `None`
  takes `censoring_learner`, then `treatment_learner`. `result.retention.competing` holds that
  factor, and the sub-panel keeps the declared censoring as `retained`. The eliminated causes
  add their own exchangeability and positivity conditions to [Identification](#identification).

`result.blip(t)` and `result.to_frame()` add the cause and horizon columns. The frame also carries
the simultaneous band and its label ([the band's columns](inference.md#simultaneous-bands)). The influence curve
of the next section holds slot by slot, with the indicator $1\{\text{at risk at } t\}$ inside
$w_t$ and $F$, and the slots of a node share $M_t$.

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

With censoring before $t$, the curve is

$$
\mathrm{IC}_{\beta_t} = w^{\mathrm{obs}} M_t^{-1}\big[D_{\mathrm{pre}}(F_\beta)
+ \kappa\, w_t\varphi_t (D^a_{\mathrm{post}} - D^{r_t}_{\mathrm{post}})\big],
\qquad
D_{\mathrm{pre}} = \bar R_1 - E^\ast[F_\beta]
+ \sum_{s=1}^{t-1} \frac{\bar C_s}{\bar\pi_s}\big(\bar R_{s+1} - \bar R_s\big),
$$

where $F_\beta$ is $F$ with $\varphi_t\varphi_t^\top\beta$ subtracted from each level's block,
$\bar R_s$ is the regression of $F_\beta$ at node $s$ with $\bar R_t = F_\beta$, and
$\bar C_s$ is the indicator of remaining uncensored through $s$. The post-node part is weighted
with the full panel's weights, which undoes the sub-panel's renormalisation. Exactness holds
when either the retention or the stage-B regressions are right (test B11, pre-node branches).

A row outside the sub-panel has a zero curve, and the stack's covariance is the covariance of
the stacked curves, so the nodes' coefficients are read jointly by `covariance()`, `contrast()` and
the simultaneous bands. With `id=` the variance sums the curve within clusters.

A blip coefficient rests on the rows where its feature varies among those at risk at the node. Its
curve carries the [leverage correction](inference.md#leverage-of-a-projection-coefficient) of those rows,
with one piece for each later node and one for the projection. The interval reads a Student $t$ on
their number when it is below 40, and fewer than 3 withhold it. [Rows of one outcome
value](inference.md#rows-of-one-outcome-value) at the stage that fits the node withhold it too. Under replicate weights the sampling
units are counted.

A contrast of two nodes'
coefficients reads the smaller count of the two, because no joint record links the nodes. A feature
value without a row of one treatment level at one node withholds what reads it there, and the other
nodes keep their intervals. With
censoring before the node, the regressions of the pre-node stage are held fixed by the correction.

After the node the remainder is the shipped product of the outcome-regression and mechanism errors,
so a fit with either the regressions or the mechanisms right is exact on an exact law (test B11).
The Wald intervals are asymptotic. They need that remainder to be $o_P(n^{-1/2})$ at each node,
the Theorem 3 rate condition of Díaz, Williams, Hoffman and Schenck (2023) that the
[conditions row (be)](natural-extension-verdicts.md#the-conditions-each-part-inherits) records,
together with the identification conditions above. No linearity of the blip is needed.

With censoring before $t$ the remainder has two more terms, each a product of two errors. The
pre-node remainder multiplies the retention error by the error of the stage-B regressions,
$E[(\bar\pi_0/\hat{\bar\pi} - 1)(R_0 - \hat R)]$ summed over the earlier nodes. The cross term
multiplies it by the error of stage A,
$E^\ast[(\bar\pi_{0,t-1}/\hat{\bar\pi}_{t-1} - 1)\,w_t\varphi_t(\gamma_t - \hat\gamma_t)]$. The
intervals need both to be $o_P(n^{-1/2})$ as well; test B11 checks the closed form of both on an
exact law. A correctly specified parametric retention does not excuse a stage-B library whose
limit misses the regressions: the pre-node remainder is then of order $n^{-1/2}$, and the curve
omits the estimation term of $\hat\pi$ that it carries. `markov_order` windows the retention
model, which is then assumed Markov, but not the stage-B regressions.

## Refusals

[Blip projections](scope-and-refusals.md#blip-projections) lists every refusal with its reason.
The design on the observed histories and the estimated matrix $M$ under prevented censoring
must each pass the rank check. If the estimated matrix needs column scaling, its scaled form
must also admit a Cholesky factorization. A feature that varies on the observed rows alone
therefore does not guarantee a unique projection under prevented censoring.

A nonlinear link, a continuous dose at or after the first declared node, and a feature measured
at or after the node are refused because they change the estimand or break its identification.
A horizon before a declared node, and `horizons=` on an end-of-study outcome, are refused as
declarations that name no blip.

## Memory

`BlipProjection(max_memory_bytes=)` sets the budget of one fit; `None` reads the memory available
when the fit starts. After every refusal above and before any learner, the fit runs each declared
node's stage-A checks, reads the counts of that node's working-model fit, predicts the peak of the
whole call and raises `LongitudinalMemoryError` when the prediction exceeds the budget.
`planned_fits` reports the same figure. The node fits run no memory check of their own.

The nodes fit one after another, so the peak is the largest of these phases, each beside what is
resident when it runs:

- **the retention**, before node 1, when a unit is censored before a declared node;
- **stage A of node $t$**: the node's working-model fit on its sub-panel, read from the
  longitudinal guard's prediction of that fit
  ([memory](longitudinal-tmle.md#memory)), its fold-first arrays and its working-model design;
- **the pre-node stage of node $t$**: the slot values and the $(n, q_t)$ targets of the
  pre-node regressions, with $q_t$ the blip coefficients and the upper triangle of $M_t$;
- **the correction of a node's coefficients**, with the original and mixed curves,
  the covariance matrices and the workspace for the [joint variance bound](inference.md#leverage-of-a-projection-coefficient)
  for one cause at a time;
- **the end**: the influence curves of the coefficients and the simultaneous band.

The retained curves and deciding records share the existing allowance. For up to 17 features a
node they are smaller than the pre-node targets the count already holds, and on 60,000 units the measured peak stayed below the prediction.

Resident throughout are the prepared panel, each node's features and weights, the retention
factors, and the record each earlier node keeps. Each term is a count the fit fixes before any
learner times a constant fitted to 86 measured fits with `GLM` learners
(`tests/diagnostics/x141_p3_memory/`, records in `blip.jsonl`). The prediction is 1.35 times the
largest phase, plus, when `n_jobs=` starts fold workers, the fixed allowance of a worker
process for each of the `n_jobs` processes loky starts, one allowance for their coordinator, and
a tenth of that phase for each busy worker (at most one a fold). It exceeds the measured peaks by at most 2 times.
Twelve more fits, at six settings that set no constant (one of them with scikit-learn's linear and
logistic learners), read 1.29 to 1.59 times their measured peaks.

The measured fits span 5,000 to
300,000 units, 1 to 8 declared nodes with the last at node 2 to 8, 11 to 102 history columns,
2 or 3 treatment levels, 2 to 8 features and 1 to 6 slots a node, 1 or 2 causes, 2 to 10 folds
and 1 to 4 workers; outside that range the refusal says the prediction is an extrapolation. On
49 of the 62 traced fits the pre-node stage of a censored node set the measured peak, the band
on 11 and stage A on 2. A learner's own working memory beyond the design it is handed and its
predictions is not counted.

Measured times and peaks (resident set above the start of the fit), on a 4-core cloud machine with
every library on one thread, `GLM` learners, three censored nodes, all declared, and ten folds:

| units | features a node | time | peak |
| --- | --- | --- | --- |
| 30,000 | 4 | 16 s | 0.5 GB |
| 30,000 | 8 | 35 s | 1.3 GB |
| 100,000 | 4 | 58 s | 1.6 GB |
| 100,000 | 8 | 149 s | 4.3 GB |
| 300,000 | 8 | 579 s | 12.7 GB |
| 1,000,000 (two folds) | 4 | 210 s | 8.0 GB |

The pre-node stage solves each node's targeting fluctuation over its $q$ components without
forming the stacked $(n q, q)$ design; that design alone would add about $3.75 \cdot 8 n q^2$
bytes during each solve (about 5.5 GB at 100,000 units and 8 features a node).
Without censoring there is no pre-node stage: on a panel of 100,000 units and 100 covariates, a
fit with linear and logistic learners took about 87 s, with a peak resident set of 1.9 GB.

## Assessment

| operation | status |
| --- | --- |
| `diagnostics.support()` | each node fit's longitudinal support report, the smallest cumulative probability of each cell and, after censoring before the node, the smallest $\hat{\bar\pi}_{t-1}$, which warns at the `g_bounds` floor |
| `diagnostics.nuisance_models()` | each node fit's nuisance report, and each pre-node stage's retention (with the competing factor of an `eliminate=` fit) and stage-B Super Learners, which warn on a failed candidate or a risk that is not finite, and the projection's inverse-weight members, read in one family over every node fit and the pre-node retention (a node fit's report carries no reading of its own); `result.nuisance_report()` adds the clipped shares and the regressed components |
| `diagnostics.score_equations()` | every stacked score of every node fit, stage A and stage B, against the fit's `tol` |
| `diagnostics.corrections()` | not applicable: no point-treatment correction system |
| `diagnostics.truncation_curve(bounds)` | refits every node at each cumulative bound on the fit's own split and seed; `result.truncation_report(bounds)` returns the same rows as a frame |
| `refute()` | refused, `implementation_gap` (X82): no refutation reference is derived for the projection |
| every sensitivity analysis | refused: the E-value as `different_estimand`, the rest as `implementation_gap` (X82) |

The overlap, weight, learner and calibration plots accept `result.node_fit(t)`. At two to
four realized folds it returns a `NodeSplit` with points and descriptive spreads. Otherwise
it returns a full fit. Use `result.node_fit(t).diagnostics.refute(...)` only on a full fit.
The forest and influence plots draw the coefficients.

`result.diagnostics.learners()` reads each node panel's learners as on a longitudinal fit, plus
the pre-node retention and stage-B regressions; its share refits keep whole panel units across
node panels, and the subsample ladder of `learners(checks=("subsample",))` draws whole units
([learner checks on the remaining families](validation-methods.md#refutation-operations)). Exact unit tests check the wiring, and no
rate is measured on a blip projection.

## Status

The registered, gated [blip projection study](method-evidence/blip-projection.md) passes all 75
of its gated cells, and the support rows `G66` cite it. A fit reads `supported` when its key
matches one of them. Each row is a cross-fitted fit of a binary outcome with known projection
weights and complete covariates. The end-of-study rows cover nodes 1 and 2 of three binary nodes,
the same with a three-level node 2, and three nodes with complete data. The pre-node rows cover
censoring before a declared node over three nodes, and over two on a law with continuous
covariates. The last row covers a survival outcome.

A number for `alpha` matches no row, and a node fit whose clipped
predictions rest on too [few events](point-treatment-tmle.md#the-outcome-floor) makes the fit read
`experimental`.

The key has engine `blip_tmle` and the family flag `blip_projection`; the family also holds the
outcome kind, the missingness axis records an `eliminate=` fit, and the options record the declared
nodes, whether a feature reads a time-varying covariate, whether a unit is censored before a
declared node, and [the realized fold count](cv-tmle.md#the-fold-count-in-the-support-label). The
two-node row with censoring before a declared node covers five folds or more, because its scene with
learned nuisances ran five. The other rows cover ten or more. No row names a learner: the
cross-fitted interval needs nuisance fits that meet the rate condition, which the analyst checks.

Each row states what the study found. The interval evidence with censoring before the node and
on a survival outcome is at $n$ = 16,000. At $n$ = 4,000, on 2,000 pilot draws, the joint Wald
coverage was 0.9325 on law Q and 0.927 on law V, a finite-sample shortfall that closes with $n$.
An in-sample fit reads `experimental`: on law P it under-reads its SE by 3.0 to 3.5% at
$n$ = 4,000 against the cross-fitted SE of the same draw, so the study reports that cell
without a verdict. Competing risks, repeated outcomes, `eliminate=`, clusters, observation
weights and other outcome types have exact-law evidence only and read `experimental`.

Each coefficient has its own [cumulative clipping decision](msm-projections.md#cumulative-clipping).
The projection keeps the status of the node fits before their new decisions. A refusal on
the internal node fit alone therefore leaves the outer projections alone. The generic warning above
5% of scored rows is independent of this decision.

For each slot and level, use the full panel and write $T$ for the rows at risk, $u$ for
projection weights, $G$ for the targeted Gram matrix and $l=[G^{-1}u\phi]_j$. For the
stack of cross moments and symmetric Gram entries put
$F(v)=[G^{-1}(v_b-v_G\beta)]_j$. At each earlier visit $s$, let $p_s$ be cumulative
retention including elimination, $b_s$ its lower-bounded value, $k_s=1/b_s$ and
$r_s=b_s/p_s$. Start both multipliers at one. On observed rows $I_s$ apply $F$ to
the targeted successor minus current moments, zeroing constant components, to obtain
$e_s$. Death gives a zero successor. Earlier observed increments survive later loss.
Using final $k,r$ and active minus reference differences gives

$$
O=w\left[\sum_{s<t} I_s k_s(r_s-1)e_s+
1_T k l\{(r-1)\Delta U+r\Delta o\}\right].
$$

Here $U,o$ are the bounded downstream residual sum and its restoration without subpanel
weights. The first-order curve combines $F$ applied to the prefix curve with $1_Tkl\Delta U$
before multiplying by $w$. With no prefix the first term becomes
$1_Tl(\Delta Q-\phi^T\beta)$. For incoming mass
$M_s=P[w1_{\mathrm{risk}}k_{s-1}(1-p_s/b_s)]$ use the four residual readings $d_s$
of $e_s$ with weights $wk_s$. Sum over the two downstream arms in

$$
E=\sum_{s<t}M_s\left(\sum_{v=s}^{t-1}d_v+\sum_c S_c(wk,l)\right)
+\sum_c B_c(wk|l|;n).
$$

The loading stays inside the first residual size because lost histories have no measured
features at the visit. A zero product on a scored positive-mass history with an active
moment or terminal loading makes restoration unknown even if the residual vanished.
A missing incoming factor or upper clip makes reach infinite.

The inner coefficient instead uses its subpanel of size $N$, with normalized weights and
$k$ already in $A$. Holding $\beta$ fixed, write $Z_c=Q_c-X_c^T\beta$,
$J_r=P w r\sum_c A_cX_c^T$, $L'_c=[J_r^{-1}rA_c]_j$ and $a_c=w|L'_c-L_c|$.
Then $D+O=w\sum_c L'_c(Z_c+U_c+o_c)$ and
$E=\sum_c[B_c(w|L_c|;N)+P(a_c|Z_c|)+(P a_c)S_c(a_c,1)]$.
A common finite ratio cancels. At a zero prefix product use one for the auxiliary solve
and mark each term reading that row unknown with infinite reach. A failed auxiliary solve
does this for the block. Replaying the inner fit holds prefix products fixed. Refit the
whole projection to change retention bounds too.

## Validation

The exact-law tests lay finite laws out as rows weighted by their probabilities and fit them with
saturated learners, so every nuisance is the population one. The truths, the curves and the
structural limit are enumerated in `tests/discrete_law_blip.py`, which reads nothing from the
library.

| check | test |
| --- | --- |
| every coefficient equals the enumerated projection, in sample and at five folds, on four end-of-study laws (B1) | `tests/unit/test_blip_projection_exact.py` |
| the curve equals the complex-step Gateaux derivative at every support point (B2) | the same |
| deliberate mutations of the history encoding, the later-node and node-$t$ curve terms, the Appendix B index, the cell weight, the continuation and the reference each fail (B3-B7) | the same, and `tests/unit/test_influence_gateaux_longitudinal_msm.py` for the index |
| node 1 equals the shipped `LTMLE(msm=)` fit, estimate and curve (B9) | `tests/unit/test_blip_projection_exact.py` |
| on a law whose blips are linear, every node equals `StructuralNestedMean`; on one whose blips are not, the two differ at every node by the projection less the enumerated g-estimation limit, which at the last node is the projection with weight $g(1-g)$ (B10) | the same |
| one right nuisance after the node is exact (B11, post-node part) | the same |
| with the retention, the stage-B regressions and stage A all wrong, the error equals the closed-form pre-node and cross remainders and falls by four when every error halves; at a nonzero stage-B fluctuation the curve has mean zero, and read off the untargeted values it does not (B11, M1 controls) | `tests/unit/test_blip_projection_prefix.py` |
| with censoring before the node: every coefficient equals the projection over $E^\ast$ and the curve its Gateaux derivative; dropping the pre-node curve, the retention one node early and the complete-case projection each fail (B1, B2, M9-M11 on law Q) | `tests/unit/test_blip_projection_prefix.py` |
| with no censoring before the node, stage B reduces to the sample mean and the shipped curve (B8) | the same |
| a wrong retention or wrong stage-B regressions alone are exact; with both wrong the error is the pre-node remainder and halves at the rate its product predicts; the unpadded clip breaks the first branch (B11, pre-node branches) | the same |
| the $\kappa$-weighted stage A is exact under a wrong initial fit and fails without $\kappa$ (M14); stage B weighted one node early fails (M15) | the same |
| under observation weights the curve is the derivative, and the post-node part scaled to the sub-panel or read with its renormalised weights fails (B18, M13) | the same |
| under `markov_order` the unwindowed stage B is exact, and a windowed one fails at the right retention and misses under a wrong one (B19, M16) | the same |
| the pre-node fold fits read no row of their own fold, under probability weights with GLMs and under uniform weights with a lasso, whose fit a scale read off the held-out rows would move; $\kappa$ in the learners or regressions from the targeted values break that, and the pooled pre-node score is solved where fold-local targeting leaves it unsolved (B13, stage B, M18, M19) | `tests/unit/test_blip_projection_stack.py` |
| the joint covariance, the shared split, the fold purity of each node's first-node fits, observation weights and clusters (B12-B14) | `tests/unit/test_blip_projection_stack.py` |
| the sub-panel's field rules, its encoding and its renumbered mechanisms; on El the eliminated fit keeps the declared censoring (B15) | `tests/unit/test_blip_subpanel.py` |
| on a survival outcome at two horizons (V), a repeated outcome (R), an eliminated cause (El) and a competing cause (Ec): every coefficient equals the enumerated projection, in sample and at five folds, and the curve its Gateaux derivative (B1, B2) | `tests/unit/test_blip_projection_curve.py` |
| on V under an initial error that differs by horizon the fit is exact, and a design pooled over horizons misses; keeping the units with an earlier event fails (M12); stage B without the rows whose event fell at the node fails | the same |
| on El at a nonzero stage-B fluctuation the fit is exact; the censoring factor alone (M17) or the competing factor alone (M20) in place of the product misses by the gap the law module computes, and moves the curve | the same |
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
- Young, Stensrud, Tchetgen Tchetgen & Hernán (2020): the eliminated cause as an intervention,
  estimand (5) and identification (20) to (23), as `eliminate=` reads it.

[References](../references.md) gives each source in full.
