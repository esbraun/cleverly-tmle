# Structural dynamic effects

## What this solves

`StructuralNestedMean` fits a linear structural nested mean model (SNMM) by cross-fitted
g-estimation. It reports the effect of each treatment node on the end-of-study outcome. It reports
that effect as a coefficient matrix, and it lets the effect vary with declared features. It also
reports the mean outcome at the reference level, and the mean and contrast of declared static
regimens.

The estimator is a separate method, not a second route to the `LTMLE` estimand. The coefficients
are the parameters of a restricted model. A regimen level or contrast has the same estimand as
the one `LTMLE` reports only when that model holds.

| question | estimator | what it assumes |
| --- | --- | --- |
| What is the effect of a dose or an arm at node $t$, with later treatment at the reference? | `StructuralNestedMean` | the linear blip model of this page |
| What is the best weighted linear summary of that effect at a categorical node, whatever its form? | `BlipProjection` ([blip projections](blip-projections.md)) | no model for the effect |
| What is the mean outcome under a static regimen, with no model for the effect? | `LTMLE`, `SDR` | no structural model |
| What is the value of a rule or a policy? | `LTMLE`, `SDR`, `IPSI` | no structural model |

```python
from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import snmm

frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
result = snmm(
    frame,
    outcome="Y",
    treatment=["A1", "A2"],
    baseline=["W1", "W2"],
    time_varying=[[], ["L2"]],
    regimens={"always": 1, "never": 0},
    reference="never",
    blip_features={1: ["W1"], 2: ["W1", "A1"]},
    outcome_learner=GLM(family="binomial"),
    treatment_learner=GLM(family="binomial"),
    n_folds=5,
    random_state=0,
)
print(result.summary())
print(result.blip(2))
print(result.check_model().summary())
```

`snmm()` is the one-call form. `result.blip(node)` returns the coefficient matrix of one node.
`result.check_model()` compares the structural contrasts with the contrasts of `LTMLE`.

The [model-based-over-time tutorial](../examples/model-based-over-time.ipynb) fits this estimator
on three binary nodes with a baseline feature in the first two blips, compares its gain of `always`
over `never` with the parametric g-formula and longitudinal TMLE, and reads `check_model()`.

## The model

Write $H_t$ for the history before the treatment $A_t$ of node $t$. The history holds the baseline
columns, the covariates through node $t$, and the earlier treatments. Write $Y(\bar a_t, 0)$ for the
outcome with treatment $a$ through node $t$ and the reference level afterwards. The blip is

$$
\gamma_t(h_t, a_t) = E[Y(\bar a_{t-1}, a_t, 0) - Y(\bar a_{t-1}, 0, 0) \mid H_t = h_t, A_t = a_t]
= c(a_t)^\top \Psi_t\, \phi_t(h_t).
$$

| symbol | meaning |
| --- | --- |
| $c(a_t)$ | the coding of the treatment. A binary node uses the indicator. A categorical node uses the indicators of the levels after the first sorted level. A continuous node uses the dose |
| $\phi_t$ | the declared feature map of node $t$. The intercept is always a feature |
| $\Psi_t$ | the matrix of constants that the fit estimates, with one row per coding component and one column per feature. `result.blip(t)` returns $\Psi_t^\top$, with one row per feature |
| $Z_t$ | $\phi_t(H_t) \otimes c(A_t)$. The vector $\psi_t$ is $\mathrm{vec}(\Psi_t)$. It lists one feature at a time, and each feature lists its coding components |

A feature $\phi_t$ may read the baseline columns, the covariates through node $t$, the earlier
treatments, and products of those. Result names have the form `blip[<treatment>:<component>:<feature>]`. The names list one coding
component at a time, and each component lists its features. The order of the names therefore
differs from the order of $\psi_t$ when a node has two or more components and two or more
features. Each name must identify one coefficient across all nodes. For example, level
`b:c` of `A` and level `c` of `A:b` would share `blip[A:b:c:intercept]`.
Renaming the second treatment column to `A-b` separates them.

Three assumptions apply. `LTMLE` shares the first. The estimator adds the second. The third is the
positivity condition in the form that this estimator needs.

| assumption | statement |
| --- | --- |
| sequential exchangeability | the potential outcome $Y(\bar A_{t-1}, 0)$ is independent of $A_t$ given $H_t$. `LTMLE` assumes the same |
| linear blip | the equation above holds with the declared features and constant $\Psi_t$. `LTMLE` assumes no such model |
| average positivity | $E[\tilde Z_{t,t} \tilde Z_{t,t}^\top]$ is positive definite, with the residuals of the estimating equation below. The estimator inverts no probability, so it truncates none |

The model is a restriction. A blip that depends on an undeclared earlier treatment or covariate
makes the coefficients answer a different question. Laws L and P in the validation table show the
size of that error.

## Identification of the static level and contrast

Take a static regimen $a = (a_1, \dots, a_K)$ and a feature map $\phi_t$ that reads the baseline
columns and the earlier treatments only.

| step | statement | reason |
| --- | --- | --- |
| 1 | $Y(a) - Y(0) = \sum_t [Y(\bar a_t, 0) - Y(\bar a_{t-1}, 0)]$ | the telescoping sum |
| 2 | $E[Y(\bar a_t, 0) - Y(\bar a_{t-1}, 0) \mid H_t] = \gamma_t(H_t, a_t)$ | exchangeability at node $t$ removes the conditioning on $A_t$ |
| 3 | the mean of the term is $E[\gamma_t(H_t(\bar a_{t-1}), a_t)]$ | the iterated expectation over the history under the regimen. This is the static case of Lewis and Syrgkanis (2021), supplement Lemma 6 |
| 4 | the mean is $c(a_t)^\top \Psi_t\, E[\phi_t(X_0, \bar a_{t-1})]$ | the earlier treatments are the constants $\bar a_{t-1}$, and treatment does not affect the baseline columns |
| 5 | $E[Y - \sum_t \gamma_t(H_t, A_t)] = E[Y(0)]$ | backward induction over the nodes with consistency and the blip definition |

The result is

$$
E[Y(a)] = E[Y(0)] + \sum_t c(a_t)^\top \Psi_t\, \bar\phi_t(a), \qquad
\bar\phi_t(a) = E[\phi_t(X_0, \bar a_{t-1})].
$$

A contrast is the difference of two such levels. A feature that reads a covariate $L_t$ needs
$E[\phi_t(H_t(\bar a))]$ in step 4. That mean depends on the law of $L_t$ under the regimen. The
estimator does not estimate that law, so it refuses the level. `LTMLE` and `SDR` estimate the
static value directly. Lewis and Syrgkanis (2021), arXiv version, Corollary 9, gives the inference
for a blip-based static value of this kind.

A static dose level is regular only under this model. The nonparametric model does not make a
point dose pathwise differentiable. The estimator therefore requires each static dose and the
reference dose 0 to lie in the observed range of its node.

## The estimating equation

Each fit cross-fits these nuisances on the full history $H_t$, one set per node $t$.

| nuisance | definition | learner |
| --- | --- | --- |
| $q_t$ | $E[Y \mid H_t]$ | `outcome_learner` as a classifier for a binary outcome. `regression_learner` as a regression for any other outcome |
| $m_{j,t}$ for $j \ge t$ | $E[Z_j \mid H_t]$ | `treatment_learner` as a classifier for a target in $\{0, 1\}$. `regression_learner` as a regression for any other target |

`regression_learner` defaults to `outcome_learner`. A binary outcome with a dose node or a
continuous feature needs it, because a classifier takes no target outside $\{0, 1\}$. A learner
that only classifies in the regression slot is refused (`invalid_declaration`): before any learner
when the outcome is not binomial, and when the first such regression is resolved otherwise.

For $j > t$ the feature map $\phi_j$ reads treatments that $H_t$ does not hold. The estimator
splits each feature into the factors that $H_t$ determines and the factors it does not. It
regresses the product of the undetermined factors and the coding on $H_t$. It then multiplies the
determined factors back in.

Each cross-fit builds $H_t$ for the rows it asks for, from the baseline and the time-varying
blocks, so a fit holds one node's history at a time rather than one design per node. Gathering the
rows costs time: at 100,000 rows and 100 covariates a fit took 1.5 to 1.8 times as long as one that
held every history (`tests/unit/test_structural_history_rows.py` checks that an earlier node's
history is released).

`n_jobs=` fits the folds of one regression in parallel worker processes, at most `n_jobs` at a
time, and the regressions one after another. Each worker holds its fold's training rows and
learner, so memory grows with `n_jobs`
([use more cores](../user-guide/run-time-and-memory.md#use-more-cores)). A learner failure that
redraws a split restarts the workers. With a thread count set and no learner that sets its own,
the estimates, standard errors, redrawn splits and kept learners equal the serial fit's bit for
bit (`tests/unit/test_structural_repeats.py`, at `threads_per_fit=1` with GLM learners).

The residuals are $\tilde Y_t = Y - q_t(H_t)$ and $\tilde Z_{j,t} = Z_j - m_{j,t}(H_t)$. The score
of node $t$ is

$$
s_t(\psi) = \tilde Z_{t,t}\Big(\tilde Y_t - \sum_{j \ge t} \tilde Z_{j,t}^\top \psi_j\Big).
$$

The estimator solves $E_n[s_t] = 0$ from the last node to the first. Node $t$ uses the solved
$\psi_j$ for $j > t$. At the true $\psi$, the quantity
$Y - \sum_{j \ge t} Z_j^\top \psi_j$ has mean $E[Y(\bar A_{t-1}, 0) \mid H_t, A_t]$. By
exchangeability that mean does not depend on $A_t$. The centered score therefore has mean zero
given $(H_t, A_t)$, and $\tilde Z_{t,t}$ is a function of $(H_t, A_t)$.

Every nuisance is a regression of an observed variable on $H_t$. No nuisance is fitted on an
estimated index. The linear-remainder pattern therefore does not apply to this estimator. The
remainder of node $t$ at the true $\psi$ is

$$
R_t = E[\delta_{t,t}\, \delta_q] - \sum_{j \ge t} E[\delta_{t,t}\, \delta_{j,t}^\top]\, \psi_j,
$$

where $\delta_q$ and $\delta_{j,t}$ are the out-of-fold errors of $q_t$ and $m_{j,t}$. Every
term holds the error of the own-node treatment nuisance. The point is consistent when every
own-node treatment nuisance converges, even if $q_t$ does not. A correct $q_t$ alone is not enough.

The instrument $\tilde Z_{t,t}$ is unweighted. The locally efficient estimator of the model weights
it by the conditional variance of the outcome residual. This estimator is not that one. This page
states no ranking of its variance against the variance of `LTMLE`, and the package does not plan
the weighted estimator.

## Influence curves

The Jacobian $G$ is block upper triangular. Block $(t, j)$ for $j \ge t$ is
$E_n[w\, \tilde Z_{t,t} \tilde Z_{j,t}^\top]$. It is the derivative of the score of node $t$ in
$\psi_j$. Write $S_i$ for the stacked scores of unit $i$.

| functional | estimate | influence curve of unit $i$ |
| --- | --- | --- |
| $\psi$ | the backward solution | $G^{-1} S_i$ |
| $\mu_0 = E[Y(0)]$ | $E_n[Y - \sum_t Z_t^\top \psi_t]$ | $(u_i - \mu_0) - \sum_t E_n[Z_t]^\top \mathrm{IC}_{\psi_t,i}$, with $u_i = Y_i - \sum_t Z_{t,i}^\top \psi_t$ |
| level of $a$ | $\mu_0 + \sum_t c(a_t)^\top \Psi_t \bar\phi_t(a)$ | the curve of $\mu_0$, plus $\sum_t c(a_t)^\top \Psi_t(\phi_{t,i} - \bar\phi_t(a))$, plus $\sum_t (\bar\phi_t(a) \otimes c(a_t))^\top \mathrm{IC}_{\psi_t,i}$ |
| contrast | a difference of two levels | the difference of the two level curves. The $\mu_0$ terms cancel |

The estimator divides the weights by their mean before it builds these curves. Write
$\bar w_i = w_i / E_n[w]$. A known weight enters each mean and each regression. The curve of unit
$i$ carries the factor $\bar w_i$. The feature term is $\bar w_i(\phi_{t,i} - \bar\phi_t(a))$. With
clusters, the variance sums the curve within a cluster, and the cluster is the unit.

These are the first-order curves. The reported variance, intervals, bands and `covariance()` read
the same curves with $\mathrm{IC}_{\psi,i}$ replaced by the leverage-corrected
$\mathrm{IC}^*_{\psi,i}$ of [the leverage correction](#the-leverage-correction). The variance is the
sample variance of the reported curve over $n$. With the first-order curve of $\psi$ that would be
the sandwich $G^{-1} \hat\Sigma G^{-\top} / n$ with $\hat\Sigma = E_n[S S^\top]$, times
$n / (n - 1)$. `result.psi_curve`, `result.repeats[r].psi_curve` and
`result.repeats[r].pure_curves` keep the first-order curves.

Two terms vanish at special laws. The feature term is zero when $\phi_t$ is constant. The term in
$E_n[Z_t]$ is zero when $E_n[Z_t] = \bar\phi_t(a) \otimes c(a_t)$. The validation table lists the
laws and the mutation controls that keep a nonzero witness for each.

### The leverage correction

This is the correction of [projection coefficients](inference.md#leverage-of-a-projection-coefficient)
for a stack of node equations. Both are exact at any weights, under one working covariance.

The equations are linear in $\psi$, so each unit pulls the fit toward itself and its fitted
residual is too small by its own leverage. Where a coefficient rests on $K$ exchangeable rows, the
sandwich is low by the factor $(K - 1)/K$, whatever $n$ is. Let $B_{t,i}$ be row $i$ of $\bar w_i \tilde Z_{t,t}$ and
$r_i = (r_{1,i}, \ldots, r_{T,i})^\top$ the node residuals. The score of row $i$ at node $t$ is
$B_{t,i}^\top r_{t,i}$.

**The working model.** With the nuisances held fixed, $r_i$ has mean zero and one covariance $\Sigma$
over the rows, and rows are independent. $\Sigma$ is any $T \times T$ matrix, so the residuals of two nodes
may correlate. Write $L_i$ for the $T \times P$ matrix that stacks the node rows of the design with a
column block for every node, so that the fitted residual is
$\hat r_i = r_i - L_i (\hat\psi - \psi)$. Then

$$
\hat r_i = r_i - \tfrac1n L_i G^{-1} \sum_k A_k^\top r_k, \qquad
\Omega_i = \mathrm{Var}(\hat r_i)
$$

with $A_k$ the matrix whose row $t$ holds $B_{t,k}$ in block $t$. $\Omega_i$ is a known function of the
design, the weights and $\Sigma$. The corrected score replaces $\hat r_i$ by $R_i \hat r_i$, where

$$
R_i = (\Sigma\, \Omega_i^{-1})^{1/2} \quad\text{is the principal root, so that}\quad
R_i \Omega_i R_i^\top = \Sigma .
$$

**What is exact.** The expected square of the corrected score of row $i$ equals the variance of its true
score, so the expected sum of squares of the corrected curve is the variance of $\hat\psi$. This holds
under the working model for any weights, any number of nodes and any correlation between them. With one
node and equal weights $R_i = (1 - h_i)^{-1/2}$ with the leverage $h_i$ of the row, and with one binary treatment the result
is the HC2 variance of the slope. The code puts the pooled $\hat\Sigma$ of the fitted residuals in place of
$\Sigma$. A scale of $\hat\Sigma$ cancels in $R_i$. Every $R_i - I$ is $O(1/n)$ under average positivity,
so the first-order limit theory is unchanged.

The expectation is that of the uncentred sum of squares at a
given $\Sigma$. The reported variance centres the curve and divides by $n - 1$, which moves it by a term of
order $1/n$, and $\hat\Sigma$ is itself an estimate.

| case | what the correction does |
| --- | --- |
| residuals whose covariance differs over rows, such as a binary outcome | approximate. $\Sigma$ is the pooled covariance |
| levels and `ey_reference` | approximate. Their own terms, beside the curve of $\psi$, also read the fitted blips and are not corrected |
| a data-adaptive learner | none for the learner's own error, which can lower coverage further on a thin cell |
| repeated splits | each split's curve is corrected before the median rule |

**Clusters.** The unit is the cluster. Its summed score $S_g$ has the working variance $V_g$ at the true
residuals and $F_g$ at the fitted ones, both $P \times P$ matrices under the same $\Sigma$ with independent
rows. Every row of the cluster takes the matrix $(V_g F_g^{-1})^{1/2}$, which makes the clustered sum of squares
exact under that model. The root is taken in the space of the scores, so its size does not grow with the
cluster.

The [clustered variance](inference.md#few-clusters) already divides the total of
cluster $g$ by one minus its share $s_g$ of the centring mass, so the corrected curve also takes the
factor $(1 - s_g)\sqrt{J/(J-1)}$, which cancels that divisor. The mass is the weights on a weighted
fit and the rows otherwise, and $J$ counts the clusters with positive mass. The re-centring of the clustered variance stays, and on unequal
clusters it leaves a small upward term.

Correlation within clusters breaks that model. The error can then
go either way: small when the thin rows are spread over clusters, and large when one cluster holds
most of them. `result.structural_diagnostics.largest_share` near 1 marks that case.

**The reference.** The correction repairs the variance and not the reference distribution. Where few rows
decide an estimate, its variance has few degrees of freedom, and the estimate reads a Student $t$ sized by
[those rows](#deciding-rows-and-clusters). A continuous outcome also reads the
[skew-widened $t$](inference.md#small-sample-scale), at the smaller of the two degrees of freedom.

**Rounding.** The curve of a blip intercept with a binary modifier is 0 by algebra on part of the rows, and
rounding leaves values near $10^{-16}$ of the largest there. The degrees of freedom count the rows that
carry a curve, so such values would make them depend on the order of the rows. The solve uses
orthonormal columns within each node, and sets an entry to 0 when it is below $10^{-9}$ of the sum of the
absolute terms that form it. Everywhere in the package a row counts only when its curve exceeds
$10^{-12}$ of the largest ([small-sample scale](inference.md#small-sample-scale)).

**One unit alone.** At an eigenvalue of 1 a single row or cluster identifies a direction of a blip,
its residual there is 0 whatever the outcome, and the correction does not exist. The fit
[refuses](#refusals) it. `result.structural_diagnostics.largest_share` reports the largest
eigenvalue at each node. A status that withholds every interval of the fit keeps the first-order curves as
diagnostics, and the refusal does not apply to it. An estimate that is withheld alone, because
[too few rows decide it](#deciding-rows-and-clusters), keeps its corrected curve.

### Deciding rows and clusters

A fit can hold thousands of rows while a blip coefficient rests on the few that contain a rare treatment
level, and with `id=` it can hold hundreds of clusters while a coefficient rests on a few of them. The variance of
that coefficient then has few degrees of freedom, whatever the size of the fit. So each estimate counts the
units that decide it. The unit is the cluster, and the row on data without clusters.

Hold the nuisances fixed. The first-order curve of an estimate in row $i$ is $H_i^\top x_i$, where
$x_i$ stacks the node residuals and the estimate's own term, and $H_i$ holds its weights on them.
Let $\hat\Sigma$ be the pooled weighted second moment of $x_i$. Unit $g$ then holds the share

$$
p_g = \frac{\sum_{i \in g} H_i^\top \hat\Sigma H_i}{\sum_i H_i^\top \hat\Sigma H_i}
$$

of a working variance with independent rows. The degrees of freedom are those of the scaled $\chi^2$
whose first two moments match the leverage-corrected variance (Bell and McCaffrey, 2002), when one
direction decides the estimate and each unit pulls on it by its share $p_g$:

$$
d = \Bigl(\sum_g p_g^2 + \sum_{g \ne h} c_g c_h\Bigr)^{-1}, \qquad c_g = \frac{p_g^2}{1 - p_g}.
$$

$K_e = d + 1$ is the number of units that decide the estimate. $K$ equal shares give $K_e = K$.
The working variance sets the degrees of freedom only. The reported variance stays the
robust one. The outcome enters through the pooled $\hat\Sigma$ alone, so one unit's own
residual cannot move the count much.

| $K_e$ | what the estimate reports |
| --- | --- |
| below 3 | no interval: `few_deciding_units_plugin`, for this estimate alone |
| 3 or more, and rounding below 40 | a Student $t$ at $d$ degrees of freedom, or at the [degrees of freedom of the whole fit](inference.md#few-clusters) when those are fewer |
| rounding to 40 or more | the reference of the whole fit |

`ParameterEstimate.reference_df` holds the result on a clustered fit and `deciding_df` on an unclustered one.
`result.contrast()` counts the units of the contrast itself, so the difference of two levels equals the
regimen contrast in every number. A repeated fit takes the smallest degrees of freedom of its splits. A fit
whose clusters all hold one row is a fit without clusters. The default simultaneous band is left out when any
estimate in it reads a $t$ ([few clusters](inference.md#few-clusters)). On data without clusters
`band_reference="t"` gives each estimate its own $t$. A clustered fit with such an estimate reports no band.

The [study of few deciding clusters](method-evidence/snmm-clustered-thin.md) gates this rule on clusters.
Estimates that about four to six of 150 to 250 clusters decide covered 0.951 to 0.955. At the
reference of the whole fit the same estimates covered 0.851 to 0.899. Its gate is an exact 99%
interval inside $[0.94, 0.97]$. The rule has five limits:

- **Skewed outcomes.** With centred exponential noise the thin estimates covered 0.933 and 0.935.
  The match assumes normal totals, and few clusters give no central limit theorem.
- **Uneven packing.** Where one cluster held 6 of 13 decisive rows, the root-mean-square standard
  error was about 9% short. Coverage stayed at 0.950 to 0.952, because the $t$ was wide enough on
  that law.
- **The switch at 40.** An estimate that rounds to 40 deciding clusters reads the normal reference.
  One at 39.99 covered 0.942. Every clustered estimate of the package has this switch, except a
  fold-evaluated one. Most estimates of a balanced fit of 40 equal clusters fall just below it:
  three of four targets were about 3% wider than at the reference of the whole fit, and the default
  band is left out.
- **Unequal weights.** The pull of a row on a weighted mean is its share of the weights, and its share of
  the variance goes with the squared weights. $d$ is then an approximation, also with one direction. With
  12 rows and lognormal weights of log SD 1 it reads 2% low at the median and at most a little high, and the
  coverage moves by 0.001.
- **Several directions.** $d$ is exact when one direction decides the estimate at equal weights. With several thin
  cells it is an approximation that can read high, which makes the interval slightly narrow. In
  `tests/unit/test_structural_deciding_clusters.py` it is within 3% with 6 thin rows of 400, and 5%
  high with 6 of 120.

### Rare events and constant cells

Take a binary outcome and a cell of 12 rows with no event. The blip fits the mean of the cell, the
residuals there nearly vanish, and the variance leaves the cell out. The estimate is near the truth less
often than its interval says: in simulations with a true risk of 0.05 to 0.14 in the cell, such intervals almost
never covered. No correction of the variance can repair this, because the data hold no sign of the size of the
error. So the estimate is withheld under two rules, and takes a label under a third. Let $v_i$ be the
share of row $i$ in the estimate's working variance above, with $\sum_i v_i = 1$.

| rule | statistic | consequence |
| --- | --- | --- |
| too few events | $e = \min_y \sum_{Y_i \ne y} v_i \big/ \sum_i v_i^2$, below 1/2 | no interval: `few_deciding_units_plugin` |
| constant cells | the share $s$ of the working variance in *silent* rows, above 0.10 | the same |
| constant cells | $s$ above 0.01 and at most 0.10 | `sparse_arm_plugin`: the interval is shown and experimental |

$1 / \sum_i v_i^2$ is the number of equal rows that would carry the same variance. One row of another outcome
value among $K$ equal deciding rows therefore gives $e = 1$ at every $K$. Under unequal weights several events
can give $e < 1/2$, when a few heavy rows of one value carry the variance. On a continuous outcome $e$ falls below
1/2 only where fewer than 3 rows decide the estimate.

A row is silent at node $t$ when its design row, the features and their products with the coding, reads a
direction that only rows of its outcome value read. A missing share $s$ shortens the standard error by $\sqrt{1 - s}$, so
a nominal 95% interval covers 0.944 at $s = 0.05$ and 0.937 at $s = 0.10$. A lower cut would hide many average
effects of rare outcomes that cover well.

Projection and working-model coefficients take the same two cuts of $s$, with
[a rule of their own](inference.md#rows-of-one-outcome-value) for the silent rows. No event count enters it.

The rates in this section and in [the model check](#the-model-check) that name no study come from simulations of 400 to
2,400 fits made while the rule was built. No committed artifact holds them.

**What the study gates.** The [study of few deciding rows](method-evidence/snmm-few-rows.md) checks each decision
against the outcomes of the decisive rows. No estimate was withheld or shown wrongly over 66,008 samples of five laws.
The shown intervals of a binary outcome cover 0.996 or more there. The samples with no event are one tail of the
estimate and report no interval, so almost no miss is left on that side. The standard error of the shown fits is also
1.1 to 1.5 times the SD of their estimates. The interval before this rule covered 0.655 to 0.921.

A cost that is 0 for nine rows in ten is the exception: with
12 decisive rows its shown intervals cover 0.906, which skewness explains and no label marks.

**The cost.** With several binary modifiers and a rare outcome an average effect over all rows can lose its
interval. In the study that happened to 20% of the samples with three modifiers and a risk of 0.02 to 0.03, and in
simulations to 35% with two modifiers and a risk of 0.01. With weights of log SD 1 and 20 to 30 rows at the rare
level, 8% to 42% of the estimates that rest on those rows were withheld. Fewer features or merged levels help.

Three inputs are known to pass both rules although their interval is too short, and
`tests/unit/test_structural_few_rows.py` pins each:

- **A continuous dose with few high doses and no event among them**, when events are common at the low
  doses. The low doses add enough events for $e$ to pass. With 12 high doses near 1, the others 0 to 0.1, and a risk
  that falls from 0.3 to 0.1, the shown intervals covered 0.89.
- **A direction that a cell with no event and a cell of events alone read together**, neither one alone.
- **An earlier node where the outcome varies but not after the later blips are removed**, such as $Y = A_2$ wherever
  $A_1 = 1$. The later blip is withheld or labelled, and the earlier one can be shown.

**The label for few rows.** With a binary outcome or unequal weights an estimate also takes `sparse_arm_plugin` when
fewer than 24 rows decide it, or 40 in an in-sample fit. These are the floors of the
[projection coefficients](inference.md#leverage-of-a-projection-coefficient). A continuous outcome with equal weights is exempt, because the studies measure
it down to 6 rows.

## Status

| fit | status | what the result reports |
| --- | --- | --- |
| cross-fitted (`n_folds > 1`) | `influence_curve` | the curve and the intervals |
| `n_folds=1` and every learner a `GLM` | `influence_curve` | the curve and the intervals |
| `n_folds=1` and another learner | `adaptive_baseline_plugin` | the point estimate, and a diagnostic curve under `plugin_std_error` |
| `weights_estimated=True` | `estimated_weight_plugin` | the plug-in interval with the weights held fixed, under the experimental label |
| 3 to 19 clusters | `few_cluster_plugin` | the plug-in interval on a Student t reference with $\max(K_{df} - 2, 1)$ degrees of freedom ($J - 2$ at equal cluster masses), under the experimental label, as for `LTMLE` |
| few rows decide one estimate of a binary or weighted fit, or 1% to 10% of its variance lies in cells whose outcome never varies | `sparse_arm_plugin`, on that estimate | the same interval, under the experimental label |
| fewer than 3 clusters | `no_cluster_variance_plugin` | the point estimate, and a diagnostic curve under `plugin_std_error` |
| fewer than 3 clusters or rows decide one estimate, or their outcomes cannot show its variance ([rare events](#rare-events-and-constant-cells)) | `few_deciding_units_plugin`, on that estimate | its point estimate, and a diagnostic curve under `plugin_std_error`. The other estimates keep their intervals |

The `influence_curve` status for a cross-fitted fit rests on Lewis and Syrgkanis (2021),
supplement Theorem 8. It asks that each nuisance converge faster than $n^{-1/4}$ and that average
positivity hold. The arXiv version, Theorem 4 and Theorem 8, states the product-rate form and the
variance estimator $\hat J^{-1} \hat\Sigma \hat J^{-\top}$. The [discrete-node checks](#refusals)
can detect some failures of overlap before fitting. For a dose node or a continuous
feature, no study verifies coverage under weak positivity.

A `GLM` fit in sample has an interval
only when every `GLM` is correct. The mechanism-score terms of an in-sample fit are not built.
No source read gives the condition for an in-sample data-adaptive fit.

Every estimate carries the label "valid under the linear structural nested mean model with the
declared blip features". The label appears in the summary, in the `model` column of
`to_frame()`, and on every level and contrast row. It survives `save()` and `load()`. The status
says the interval is an influence-curve interval. The label says what the interval is valid for.

### Repeated splits

`repeats=R` requests R splits into folds. Each split is a complete fit, nuisances
included, at its own seed: `random_state` when `R = 1`, else the seeds `CrossFitPlan` spawns
from `random_state`, or fresh seeds per split on an unseeded fit. Draw $r$ reports estimates
$\hat t_r$ with variances $\hat\sigma_r^2$. The fit reports, on each estimate's inference scale,

$$
\tilde t = \operatorname{median}_r \hat t_r, \qquad
\tilde\sigma^2 = \operatorname{median}_r\{\hat\sigma_r^2 + (\hat t_r - \tilde t)^2\},
$$

the rule of Chernozhukov et al. (2018, equation 3.14) that `LTMLE` applies too. A regimen level, a
regimen contrast and a `contrast()` are computed in each draw and combined by the same rule, so
a contrast is the median of the draws' contrasts and not the difference of the median levels.
`covariance()` is the matrix form of the rule. The degrees of freedom are those of the central
draw. `result.repeats[r]` holds draw $r$'s folds, seed, points, coefficients and diagnostics.
With several draws, only the combined result supplies tests and intervals.
`result.blip(node)` reads the median coefficients. The positivity diagnostics report the weakest
draw, and the learner record comes from draw 1.

A split whose training rows cannot identify a blip (the training-fold check of
[refusals](#refusals)) is drawn again with a new seed, and so is a split on which a nuisance
learner raises a `DataError` while fitting a fold's training rows (separation, a singular
information matrix). Both redraws re-randomize the partition given the data, and the data are
kept. The fit holds $2R$ replacement draws for both kinds, so at most $3R$ draws in all.
`result.repeats[r].fold_redraws` and `result.repeats[r].learner_redraws` count the draws split
$r$ replaced of each kind, and `redraws` is their sum. Past the cap the last error is raised.

A data check (the cell rule, the declaration checks) is never redrawn, and neither is the
positivity check on a split's fitted equations: a split that fails it fails the whole fit. A fit
of one split, and a refit with frozen folds or seeds, draws nothing again. The replacement seeds
form one pool for every split, and none repeats a planned seed or another replacement.

At two to four realized folds, the fit requires distinct partitions.
Two splits that hold out the same groups of rows count as one partition, whatever their
fold labels. Distinct seeds do not ensure
distinct partitions on clustered data. A grouped split cuts the permuted clusters into $K$ blocks
of near-equal size, so $G$ clusters admit only a few two-fold partitions: 1 for $G = 2$, 3 for
$G = 4$, 10 for $G = 6$, 35 for $G = 7$ and 8, and 126 for $G = 10$. So:

- a drawn split that repeats the partition of an earlier split, or of a split a learner redraw
  replaced, is drawn again from the same pool of $2R$ replacement draws and counted in
  `fold_redraws`;
- a fit at two to four realized folds whose clusters (or rows) admit fewer distinct partitions
  than the $R$ it combines is refused before any draw, with a message that names the cluster
  count. A fit whose pool is spent before it finds $R$ distinct splits is refused the same way;
- `frozen_folds` of which two are one partition are refused at two to four folds, and
  `frozen_seeds` that repeat a seed without `frozen_folds` at any fold count, since a refit
  cannot redraw a split the user froze. A refuter's slice of the fit's own splits is exempt, as
  it is from the fold floor;
- at five folds or more a split is valid on its own, so a repeat the data cannot avoid is kept,
  and so are frozen copies of one split. `n_folds=10` over five clusters puts each cluster in its
  own fold, so its eleven splits are one partition; eleven frozen copies of one five-fold split
  are one partition too. The [support key](#support-label) treats each case as a single split.
  In the deterministic `GLM` test on `G42.two_nodes`, the eleven copies reproduce each
  estimate, standard error and label. Always versus never reads `supported` while the plan
  `01` versus never reads `experimental`. Freezing the outer folds still allows different learner
  seeds across draws, so randomized learners can give different predictions, estimates and
  standard errors.

`refit()` and its preview of the learner fits apply the same rules before any learner.

`refit(frozen_folds=, frozen_seeds=)` takes one entry per split and reproduces the fit. The
refuters and the planned refits pass every split and seed, and `check_model()` reads the
recorded splits and refits no structural estimator, so it refuses an `n_splits` other than
$R$. The [support label](#support-label) depends on how the fit drew and combined the splits.

The few-fold study (`tests/studies/snmm_few_folds.py`, results in
`tests/canonical/snmm_few_folds/`) measured both routes around the five-fold floor:

- **Design.** The study used the cell-floor study's six laws at n = 500 and 2,000 and its bands
  from [5, 10) to [10, 20), with GLM and spline learners and 7,200 kept fits per cell. Each arm
  was paired with the same learner at ten folds on the same draws.
- **Five folds, one split.** All 48 cells of each learner passed the coverage rule (coverage
  0.934 to 0.954), so the floor at five folds equals the ten-fold floor. The paired coverage
  difference against ten folds at n = 500 was -0.0004 (GLM) and -0.0016 (spline), inside the
  margin of -0.005.
- **Two folds, 11 splits.** All cells also passed (0.938 to 0.960 with GLM, 0.946 to 0.972 with
  the spline). The paired differences were +0.0057 and +0.0232, so the rule is conservative: the
  spline interval's paired median width is 1.05 times the ten-fold one (1.01 to 1.13 by cell).
- **What repairs the split.** The median of the splits with the median split variance and no
  spread term already passed, at +0.0005 (GLM) and +0.0081 (spline). Aggregation over splits
  repairs the two-fold defect, and the spread term of equation 3.14 adds width on top.
- **Controls.** The first split of each repeated fit, read alone, and an unrepeated two-fold
  fit read paired coverage differences against ten folds of -0.006 to -0.007 (GLM) and -0.014
  (spline), and failed the gate as designed.

The study measured one estimate per law, the node-2 blip of the least-informed cell, and it is
a decision study: it tested the refusal constants `_MIN_SINGLE_SPLIT_FOLDS` and `_MIN_REPEATS`,
and no support row cites it.

The [repeated two-fold study](method-evidence/structural-nested-mean-repeated.md) measured every
estimate of laws `S2`, `H`, `P`, `M` and `L` at two folds with 11 splits: the calibration cells at
n = 2,000 and a ladder of `S2`, `H` and `L` at 500, 2,000 and 8,000. Every gated cell passed, and
every `indep` witness failed the band as declared. On these laws one two-fold split calibrates too,
so the study cannot tell 11 splits from one; the need for 11 splits rests on the few-fold study
above and on theory. When the fit combines more than one distinct partition, the two-node
and covariate-feature rows require an odd number of at least 11 drawn two-fold splits at
$n \ge 500$. A regimen mean or difference must also match a
[measured target](#support-label). With multiple partitions, three or more folds, an even
split count, frozen folds, doses, three treatment levels, three nodes, clusters or weights
each put the fit outside these rows.

With `id=`, the default longitudinal floor of 20 effective clusters applies; only `LTMLE` without repeated splits has lower measured floors ([few clusters](inference.md#few-clusters)). No study measures the floor for this estimator.

### Support label

Every estimate carries `.support`, as the estimates of the other estimators do. The label is
`supported` only when a support row of `src/cleverly/_support_rows.py` covers the key of the fit.
`structural_key` reads the key before the first nuisance fit. The engine is `("snmm",)`, and the
family holds `end_of_study`, `blips` and, with a declared regimen, `regimens` and `static`.

For the blip coefficients and `ey_reference`, the label depends on which `G42` row matches the
fit. For a static mean or a built-in difference, the study for that row must also have scored
that statistic for the requested plans. Checking each coefficient separately leaves the
covariances in a sum of blips unchecked. A difference also cancels the reference mean that
each static mean includes.

Every row requires cross-fitting, a Gaussian outcome and no declared bounds. Each covers point
estimates and Wald intervals. `G42.clustered` also covers the Student $t$ interval when few
clusters decide an estimate. A simultaneous band reads `experimental` because the studies
checked no bands. A match cannot establish treatment overlap in the sample or validate the
analyst's learners.

| row | key |
| --- | --- |
| `G42.two_nodes` | two binary nodes, with static regimens. Laws `S2`, `H`, `P` and `M` |
| `G42.three_nodes` | three binary nodes. Law `S3` |
| `G42.categorical` | two nodes of three levels. Law `K` |
| `G42.dose` | two dose nodes. Law `C` |
| `G42.covariate_feature` | a feature that reads a time-varying covariate, with no regimen. Law `L` |
| `G42.weighted` | two binary nodes with known weights. Law `S2W` |
| `G42.clustered` | two binary nodes with 200 or more equal clusters. Law `S2C`, and the cells `spread0`, `spread1` and `packed` of the [study of few deciding clusters](method-evidence/snmm-clustered-thin.md) |
| `G42.repeated` | the key of `G42.two_nodes` with drawn repeated splits: two folds, an odd number of at least 11 splits, and at least 500 units. Laws `S2`, `H`, `P` and `M` of the [repeated two-fold study](method-evidence/structural-nested-mean-repeated.md) |
| `G42.repeated_covariate_feature` | the key of `G42.covariate_feature` with the same repeated splits. Law `L` of the same study |

A single-split key also holds the realized fold count as `single_split_folds`, and a row covers its
own count and every larger one
([the fold count in the support label](cv-tmle.md#the-fold-count-in-the-support-label)).
`G42.two_nodes` and `G42.covariate_feature` cover five folds or more, because the repeated study
refits their estimates at five folds. The other single-split rows cover ten folds or more. The
study of few deciding clusters ran five folds, but it gates only the Student *t* intervals there, and
the Wald intervals of `G42.clustered` were measured at ten.

The table gives the plans in decision order at the final visit. Each digit is a fitted level
code. Dose pairs give the exact values. The last column compares each listed plan with zero
at every decision, in either direction. Plan names do not affect the match.

| row | static means | differences from the all-zero plan |
| --- | --- | --- |
| `G42.two_nodes`, `G42.repeated` | `11`, `10`, `01`, `00` | `11`, `10` |
| `G42.three_nodes` | `000` | `111`, `101` |
| `G42.categorical` | `12`, `00` | `12`, `21` |
| `G42.dose` | `(0.5, 0.25)`, `(0, 0)` | `(0.5, 0.25)`, `(1, -0.5)` |
| `G42.weighted`, `G42.clustered` | `11`, `00` | `11` |

An unlisted mean or difference keeps its estimate and inference and reads `experimental`.
For example, the three-node study checked always versus never but not the mean under always.
The mean under the all-zero plan is `ey_reference`: the coding of level or dose zero is the zero
vector, so every blip term of the level and of its curve vanishes on any fit. The checks of
`ey_reference` therefore score it. On `G42.clustered` those checks read the normal interval, and
the Student $t$ of this mean rests on the thin cells of the other estimates. Both covariate-feature rows omit regimens altogether.

A fit outside these rows reads `experimental`. Examples are an in-sample fit, estimated weights,
fewer than 200 clusters and a repeated fit on any other key or shape. The splitting of a fit of
more than one distinct split reads `("cross_fitted", "repeated")`.

No row names a learner: the analyst brings the outcome, treatment and regression learners and checks
them on their own data ([checks of one fit's learners](nuisance-learners.md#checks-of-one-fits-learners)). The study fits `GLM` learners on
laws where they are correct, and its law `N` one early-stopped booster, which passed. The row's
limits say so, and that the interval needs nuisance fits that meet the rate condition. An earlier
draft of the study found that a booster of fixed size kept a bias of 1.8 standard errors at $n$ =
512,000, so a fit with such a learner can read `supported` and still miss.

The repeated two-fold study used 11 drawn splits. It measured every estimate at
$n=2{,}000$ on all five laws and at $n=500$ and $8{,}000$ on S2, H and L.
For matching fits, support at other sample sizes from 500 upward and at larger odd
split counts rests on theory. The key of a repeated fit holds four options in
place of `single_split_folds`, so that a row can cover the repeated fits its study measured and no
others:

| option | value on the fit | a row covers |
| --- | --- | --- |
| `split_source` | `"drawn"` for splits the fit drew from seeds, its own or `frozen_seeds`; `"frozen"` for `frozen_folds`. A refuter's slice inherits the source of the fit it slices | the same source |
| `outer_folds` | the realized fold count of the splits | the same count |
| `repeats` | the number of splits the median combines: all distinct at two to four folds; at five or more a repeat the data cannot avoid is counted ([repeated splits](#repeated-splits)) | at least the row's count, and an odd count, so that one split is the central one: the median of an even count averages the two central influence curves |
| `units` | the number of units `n` | at least the row's count |

The repeated flag reads the distinct partitions, so a fit whose splits are one partition keys a
single split. A repeated fit outside the two repeated rows names its nearest row and the axes
that differ. When that row is a repeated row, the reason adds one sentence for each option the fit
falls outside. For example: "The fit combines
12 splits, an even count; the nearest row's study measured odd counts (one central split) only.",
"The fit has 499 units; the nearest row's study measured no fewer than 500.", "The fit's splits
have 3 folds; the nearest row's study measured repeated fits of 2 folds only." and "The fit's
splits were supplied as frozen folds; the rows cover splits the fit draws."

For a fit outside the rows, the reason names the nearest row and the axes that differ.
For an unmeasured mean or difference on a matching row, it lists the targets the study scored.
The summary prints a
`support` column, one `experimental:` note for each distinct reason, and the marker
`[experimental]` after the band. The frame carries `support` and `support_reason`, and the band's own label in
`simultaneous_support` and its reason. The label
survives `save()` and `load()`, and so does the key in `config.support_key`.

The label is separate from the status. A status that shows its interval adds its own reason to the
label. A status that withholds its interval raises on `ci`, as for the other estimators.
`tests/unit/test_structural_support.py` checks the labels of individual estimates
on matching fits and of fits that miss a row on one axis. Its class `TestTheRepeatedRowsComparisonsBite`
replaces each of the four comparisons against `G42.repeated` with a wrong one and shows that a
fit the comparison keeps `experimental` then reads `supported`.

## The model check

`check_model()` fits `LTMLE` on the same rows, weights, clusters and folds. Both estimators are
asymptotically linear, so the difference of the two contrast vectors is asymptotically normal.
Its mean is zero under the structural model. The check reports a joint Wald statistic on that
difference, with one degree of freedom per contrast.

A cross-fitted check refits both estimators on `n_splits` seeded sample splits (default 5). The
fit's own split is the first. The statistic reads the mean difference over the splits. Its
covariance is the mean cross-split covariance of the curves plus the between-split covariance
divided by `n_splits` (Chernozhukov et al. 2018, Section 3.4). On a clustered fit the first part is the
leveraged cluster matrix at the row weights ([unequal cluster sizes](inference.md#unequal-cluster-sizes)).

An in-sample check with many contrasts rejects slightly too often in small samples: with seven contrasts of
a binary outcome it rejected 0.062 to 0.068 at `n=1,000` and 0.055 at `n=4,000`, where the cross-fitted check rejected
0.033 at `n=1,000`. An estimate whose interval is withheld cannot enter the check.

One split leaves split noise out of
the covariance. At two folds and `n=1,000` that check rejected a correct model in 18% of 1,000
draws. With five splits it rejected in 2.2% of 500 draws. `tests/unit/test_structural_model_check.py`
holds the size checks. An in-sample check uses one fit.

The covariance is an estimate, and the p-value accounts for its error. The check computes the
Welch-Satterthwaite degrees of freedom `reference_df` of each diagonal entry (Satterthwaite 1946).
The first-order part uses the empirical variance of its per-unit terms. The between-split part has
`n_splits - 1` degrees of freedom.

The check takes the smallest value `nu` over the `k` contrasts.
It reads `T (nu - k + 1) / (nu k)` against `F(k, nu - k + 1)`, the Hotelling law. When `nu` is at
most `k - 1`, the check reports no test. Bell and McCaffrey (2002) and Imbens and Kolesar (2016)
apply the same correction to a robust variance with high-leverage rows.

Under weak positivity a few rows carry large inverse weights and most of the covariance. The
table gives the rejection rate at the 5% level on the law `SP` of the
[structural nested mean study](method-evidence/structural-nested-mean.md). The fits use
five splits, and the model is correct. The `r01` regimen has the cumulative probability
0.009 in the history `W = 1, L2 = 0`.

| n | folds | draws | chi-squared reference | Hotelling reference | median `nu` | `LTMLE` coverage of `r01` |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 10 | 294 | 18.4% | 2.7% | 5.5 | not recorded |
| 2,000 | 2 | 600 | 16.0% | 4.8% | 8.6 | 0.857 |
| 2,000 | 10 | 400 | 16.3% | 6.2% | 7.8 | 0.862 |
| 8,000 | 2 | 400 | 11.0% | 5.5% | 21.4 | 0.880 |
| 8,000 | 10 | 150 | 7.3% | 3.3% | 21.2 | not recorded |

The check refuses in three cases. The cumulative bound of its `LTMLE` fit clips more than 5% of a
scored node's rows. The bound `"auto"` admits a cumulative probability below 0.01 and few rows carry
a curve that reads it. Or a contrast carries a status that withholds its interval for another reason.

It does not refuse for a [bound ratio](longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm)
below 0.95 alone, because the check compares curves, not intervals. A bound that biases a contrast
enters the statistic in full, so the check can then reject a true model. No study measured the
check on such a contrast. The registered cell `sp_f10__model_check`, whose contrasts have almost no
such bias, rejects in about 12% of the draws whose bound ratio is below 0.6 and in 6% of the others.

At good positivity the Hotelling reference is more conservative. On `S2` and `H` at `n = 1,000` and two folds, the
Hotelling reference rejected 2.0% of 400 and 1.0% of 300 draws. The chi-squared reference rejected
3.0% and 3.7%. On the negative control `LU` at `n = 2,000` both references rejected every draw
at two folds (200) and at ten folds (150).

The excess of the chi-squared reference comes from the `LTMLE` side. Its `r01` interval
under-covers in every recorded row, and its Monte Carlo SD is 1.18 and 1.20 times its mean standard error.
The mean covariance entry of the `r01` difference is 0.65 of its Monte Carlo variance at both
sizes and two folds. The structural `r01` interval covers 0.95 and 0.93.

The Hotelling reference corrects the
reference law of the check. It does not correct the `LTMLE` interval. At few effective degrees of
freedom the check has little power, and `reference_df` reports how few.

| item on `SP` | value |
| --- | --- |
| model-check fit order | order 2 for the outcome and the treatment. The node-2 outcome regression is therefore inexact. The size null still holds by double robustness, because the treatment regression is exact |
| difference standard error | about 11% above its sampling SD. The ratio is 1.114 (SE 0.039) with outcome order 3 and 1.127 (SE 0.040) with outcome order 2. Each reading uses 400 draws at `n = 2,000` and two folds |
| reading | a non-rejection on `SP` carries less information than the nominal level suggests |

| item | rule |
| --- | --- |
| scope | discrete static regimens. The fit and the nonparametric fit must show an interval |
| continuous node | refused with `invalid_declaration`. A static dose has no nonparametric counterpart |
| feature that reads a covariate | refused with `api_redirection` |
| rank | when the smallest eigenvalue of the difference covariance is below `rank_floor` times the largest eigenvalue of the two contrast covariances, the check reports no test and names the reason |
| degrees of freedom | when `reference_df` is at most the number of contrasts less one, the check reports no test and names the reason |
| label | the check carries `.support`, the combination of the support of the two sets of contrasts it compares. The check is `supported` only when every contrast is supported on one row. No row covers the `LTMLE` side of a check on a Gaussian outcome with complete data, so such a check reads `experimental`. A fit with a shown status, such as `few_cluster_plugin`, runs the check under the experimental label |
| reading | a rejection says the model fails for these contrasts. A non-rejection does not confirm the model |

## Refusals

The rule for the [experimental label](scope-and-refusals.md#experimental-compositions) is that a composition which the code computes and no study covers runs and reads `experimental`.
A refusal stays for an invalid declaration, a different estimand, a gap with no code, and a case
that returns a misleading number. The last column classifies each refusal of this estimator.

| request | code | alternative | why it stays a refusal |
| --- | --- | --- | --- |
| a rule, a modified treatment policy or a known stochastic plan | `api_redirection` | `LTMLE` or `SDR` with the regimen | different estimand. The value needs the law of the history under the policy |
| an incremental policy | `api_redirection` | `IPSI` | different estimand. The policy depends on the observed treatment law |
| a censoring column, or a censored outcome | `api_redirection` | `LTMLE` or `SDR` | no code. The curve of the weighted g-estimator has derivative terms that this estimator does not build |
| a survival or competing-risk outcome | `api_redirection` | the survival paths of `LTMLE` | different estimand. The blip is a mean difference |
| a repeated outcome | `api_redirection` | `LTMLE` | no code. The estimator fits one end-of-study outcome |
| one baseline decision held over every node | `api_redirection` | `LTMLE` or `SDR` | invalid design. The later blips have no treatment variation to read |
| a declared treatment mechanism | `api_redirection` | `LTMLE` | no code. The estimator fits every treatment nuisance |
| `msm=` | `api_redirection` | `LTMLE(regimens, msm=...)` | no code. The blips are the structural model |
| a declared `markov_order` | `api_redirection` | omit `markov_order=`, or `LTMLE` or `SDR` | misleading. The Markov restriction names the regimen outcome regressions and the mechanisms. The g-estimation means $E[Y \mid H_t]$ and $E[Z_j \mid H_t]$ condition on the full history |
| a vector node with a continuous component | `invalid_declaration` | `LTMLE` or `SDR`, or separate nodes | no code. The blip of a flag with a dose has no coding |
| a static level, a contrast or `check_model` when a feature reads a covariate | `api_redirection` | `LTMLE` or `SDR`, or features that read baseline columns and earlier treatments | no code. The level needs the law of the covariate under the regimen |
| a static dose outside the observed range of its node | `invalid_declaration` | a dose inside the range | misleading. The level is regular under the model only inside the range |
| a dose node whose observed range excludes the reference dose 0 | `invalid_declaration` | recode the dose so that 0 is observed | invalid declaration. The blip is the effect against dose 0 |
| a diagonal Jacobian block below `min_eigenvalue` | `invalid_declaration` | drop a feature, merge levels, or check positivity | invalid design. The blip is not identified |
| a feature whose rows (where it is nonzero, with positive weight) never take some level of its node, the reference included | `invalid_declaration` | drop the feature, merge levels, or check positivity | invalid design. On the feature's rows the contrast against the missing level has no data, so the feature's coefficients are not identified. The count runs before any learner. The standardized eigenvalue above cannot see this case, because standardizing removes the scale of a column whose residual vanishes on its rows |
| treatment contrasts within cells fail to span the discrete blip design | `invalid_declaration` | drop the feature, merge levels, or check positivity | invalid design. Different coefficients can give the same contrasts at every observed pair of levels in each cell |
| a discrete node with fewer than `CELL_INFORMATION_FLOOR` effective rows for a cell contrast in the full sample | `invalid_declaration` | drop the feature, merge levels, or collect more data | misleading. A contrast based on very few rows risks separation in training and unstable intervals |
| training rows outside any held-out fold fail the per-feature count, lose a direction of the full design or fail the cell rank check | `invalid_declaration` | drop the feature, merge levels, or collect more data | invalid design. The training data lack a required contrast. The refusal names the fold on drawn and frozen splits alike |
| one row, or one cluster, that alone identifies a direction of a node's blip on a fit whose status reports an interval | `invalid_declaration` | drop the feature, merge levels, or check positivity | misleading. The fit passes through that unit, so its residual there is 0 and the interval would omit its variance. A fit whose status withholds the interval keeps its point estimate |
| a feature that reads a later covariate, a later treatment, or an unknown column | `invalid_declaration` | a feature of the history through node $t$ | invalid declaration |
| a feature on a column the covariate screen dropped (constant, or a duplicate of another column), or on a categorical column any of whose indicators it dropped | `invalid_declaration` | drop the feature, or name the column it duplicates | misleading. A dropped column has no coefficient, and fitting a categorical's remaining indicators folds the dropped levels into the intercept, a different feature from the one declared |
| a binomial or multinomial `GLM` regressing a target outside $[0, 1]$ (a non-binary outcome, a dose, or a product with a dose or a continuous feature) | `invalid_declaration` | a regressor as `regression_learner=` | invalid declaration. The family fits a mean on $[0, 1]$ only |
| `repeats` above 1 with `n_folds=1` | `invalid_declaration` (`ValueError`) | `n_folds > 1`, or `repeats=1` | invalid declaration. An in-sample fit has no split to draw again |
| `result.folds` or `result.fitted_learners` on a fit of more than one split | `invalid_declaration` (`CapabilityError`) | `result.repeats[r].folds` and `result.repeats[r].fitted_learners` | invalid declaration. No one split is the fit's |
| `check_model` on a status that withholds its interval | `inference_gap` | cross-fit | no interval to compare. A shown status runs the check under the experimental label |
| a cross-fitted split that realizes two to four folds, whether requested or capped by the row or cluster count (`n_folds=10` over three clusters realizes three), in a fit of fewer than 11 splits (`repeats`) | `invalid_declaration` (`MethodConfigurationError`) | `n_folds >= 5` with at least five clusters, `repeats >= 11`, or `n_folds=1` | misleading. One split with few folds adds variance that the influence-curve standard error and the Satterthwaite degrees of freedom do not see. In the few-fold study (`tests/studies/snmm_few_folds.py`) an unrepeated two-fold fit read paired coverage differences against ten folds of -0.0064 with `GLM` and -0.0142 with a spline learner at n = 500, outside the margin of -0.005, and Chernozhukov et al. (2018, Remark 3.1) find that few folds do worse than a moderate number. The library sets its floor for one split at five folds, the module constant `_MIN_SINGLE_SPLIT_FOLDS`, and the few-fold study measured that floor: on the same laws, five-fold cells covered as ten-fold cells did ([repeated splits](#repeated-splits)). At `_MIN_REPEATS` (11) splits the median rule carries the split spread into the variance ([repeated splits](#repeated-splits)), so the check passes. The check reads every realized split, in a fit and in a refit with frozen folds. A refuter's subset or clustered-resample refit is exempt: it keeps each drawn unit's fold, so a split of a valid fit can lose a fold, and the refit measures that fit rather than reporting an interval of its own. An in-sample fit runs |
| a repeated fit at two to four realized folds whose splits are not all distinct partitions: clusters (or rows) that admit fewer distinct partitions than the fit combines (two clusters admit one two-fold partition, four admit three), a pool of replacement draws spent before enough distinct splits, or `frozen_folds` of which two hold out the same groups of rows; and, at any fold count, `frozen_seeds` that repeat a seed without `frozen_folds` | `invalid_declaration` (`MethodConfigurationError`) | `n_folds >= 5` with at least five clusters, `n_folds=1`, or distinct frozen splits or seeds | misleading. Copies of one partition give no information about variation across partitions, even when the learners vary across draws ([repeated splits](#repeated-splits)). For data that cannot supply the splits the message names the cluster count and the distinct partitions it admits. A drawn split that repeats an earlier partition is drawn again, so the fit can also fail if it uses up the replacement draws before finding enough distinct partitions. The check runs before any learner, in a fit, a refit and the refit's preview. A refuter's slice of the fit's own splits is exempt |

The refusals that the data decide, from the per-feature count to the training-fold check, raise `DataError`. A refusal raised in a placebo or subset refit of `refute()` names the refit.

**Checks before fitting.** At a discrete treatment node, the fit first checks for every
treatment level among the positive-weight rows where each feature is nonzero. It then groups
rows by their joint values of the eligible blip features. These include the intercept and
products whose factors each take at most two finite values on the rows under consideration.
Dose factors never qualify. The fit repeats the count and rank checks on each training set.
Only the full sample must meet the information floor.

For example, let the blip be $\beta_0 + \beta_1 B$ for a binary modifier $B$. If everyone
with $B=1$ is treated, only the $B=0$ group supplies a contrast. Replacing $B$ by $B+1$
makes the feature nonzero in both groups, so the first check can pass. The varying group
still supplies only one contrast for two coefficients. Both codings fail before any learner
runs. The checks preserve the declared coding for the fit.

In general, let $\phi_c$ denote the eligible feature vector in cell $c$ and $K$ the number
of levels. Stack $\phi_c \otimes (e_s-e_r)$ for pairs of levels observed together in each
cell, with the reference vector set to zero. The required rank is $(K-1)$ times the rank of
the cell design. For a binary treatment the varying cells must span that design. With additive
features $1,B,D$ for two binary modifiers, three varying patterns can therefore identify
the fourth pattern's contrast even if everyone there receives the same treatment.

**Information in a cell contrast.** For weights $w$, use Kish counts
$n_{c,l}=(\sum w)^2/\sum w^2$ within each observed cell and level, zero for absent levels.
Write $n_c=\sum_l n_{c,l}$ and $p_c$ for the nonreference shares of that total. For the
contrast of level $l$ against the reference, set $v=\phi_c\otimes e_l$. The check uses

$$
J=\sum_c n_c\,\phi_c\phi_c^\top\otimes(\operatorname{diag}(p_c)-p_cp_c^\top),
\qquad k_{\mathrm{eff}}=1/(v^\top J^+v).
$$

This proxy uses the cell counts alone. The fitted weighted Jacobian can differ.
For a separate binary contrast in each group, the information is $n_{c,1}n_{c,0}/n_c$.
With equal weights, three untreated rows in the example therefore give less than five
effective rows however many treated rows there are. This calculation determines refusal.
It cannot tell how often an interval covers across samples.

The fixed floor of 5 is the smallest candidate supported by the calibration study
(`tests/studies/snmm_cell_floor.py`, results in `tests/canonical/snmm_cell_floor/`).
On six laws at $n=500$ and $2{,}000$, the study used a GLM in sample or with ten folds
and a spline learner with ten folds. Every cell in the bands $[5,10)$ and $[10,20)$ passed
the family-wise coverage rule. Coverage ranged from 0.934 to 0.960.

The study kept 2,400 fits
in 70 cells and extended two $[5,10)$ cells to 10,400 fits each. Both extensions used the
additive law at $n=2{,}000$. Coverage rounded to 0.939 for both the in-sample and ten-fold GLMs.

Below the floor, one $[2.5,5)$ cell of the product law at $n=500$ gave coverage of 0.884
on 3,000 confirmation fits, below nominal at the Bonferroni level. Single two-fold splits
did not set the floor. In the extended cell-floor pilot (`pilot/cells_extended.csv`), a single
two-fold split with a GLM at $n=500$ gave coverage of 0.91 in the $[6,12)$ band.

The study ran before the [leverage correction](#the-leverage-correction). Its rule tolerated
coverage from 0.92 to 0.98, so a pass is not evidence of coverage at 0.95. An audit then measured
0.93 on two laws near the floor, and the correction followed. The few-fold study predates it too. Refitting
some of its draws reproduced the committed first-order intervals exactly, and the corrected ones were
wider by about 7% in $[5,10)$ and 3% in $[10,20)$. The one-split cells of both studies are
expected to cover more often, so the floors of 5 and of five folds stand.

The [near-floor study](method-evidence/snmm-near-floor.md) then measured the corrected intervals. On
three laws with six or more rows at the rare level they covered 0.947 to 0.950, and the first-order
intervals of the same fits 0.932 to 0.935. On the six laws of the cell-floor study in $[5,10)$ they
covered 0.947 to 0.957. Its gates are exact 99% intervals inside $[0.94, 0.97]$ for the three laws and
$[0.92, 0.98]$ for the six. That run predates the Student $t$ of the deciding rows, which adds about 0.01.

The [study of few deciding rows](method-evidence/snmm-few-rows.md) gates the shipped interval. On the same three
laws it covers 0.957 to 0.960. With a binary outcome and 22 decisive rows it covers 0.946 to 0.951, and under
lognormal weights 0.958 to 0.977.

**After fitting.** For each coefficient, `result.structural_diagnostics.identification_ratio`
divides the weighted mean square of its treatment residual by the feature's second moment
times the marginal variance of the treatment coding. A finite ratio below `positivity_margin`
(0.01 by default) triggers a `PositivityWarning` without changing the support label.
Shrinkage by the treatment learner affects this ratio. Each column can have a large ratio
even when a combination of columns has little variation. A continuous history variable can
also determine treatment within a cell. Neither passing the checks nor seeing no warning
establishes conditional positivity.

`result.structural_diagnostics.limiting_cell` holds, for each discrete node, the cell with the
least $k_{\mathrm{eff}}$: its feature values, the contrast, the rows that decide it (`decided_by`), and
the share of each estimate's variance that those rows hold. The deciding rows are the fewest groups
(one cell at one level) whose shares of $v^\top J^+ v$ reach three quarters. A group with effective count $n$ holds the
share $n a^2 / v^\top J^+ v$, where $a = v^\top J^+ (\phi_c \otimes (e_l - p_c))$. With additive features they can lie
in another cell than the one the contrast names.

When $k_{\mathrm{eff}}$ is below 10 (`THIN_CELL_INFORMATION`, twice the floor) the fit raises a
`PositivityWarning` that names the deciding rows and the estimates that take more than half of their
reported variance from them. That share is read from the fitted curve, so near one half chance can leave
out a coefficient of the cell. An earlier blip can rest on a later cell: with $A_2 = 0$ rare at $A_1 = 1$ the blip
of $A_1$ does and the contrast of always against never does not, and with $A_2 = 1$ rare it is the
reverse. The threshold changes no number.

No refusal of this estimator is a composition that the code computes and no study covers, so the
classification of a fit collects no condition. The `Preflight` of the other estimators has no
counterpart here. Known weights, clusters, an in-sample fit, a dose node and a declared
regimen all run. A fit that no `G42` row covers reads `experimental`, and the
[support label](#support-label) says so.

`tests/unit/test_structural_nested_mean.py` (W7) pins the code of each refusal.

## Memory

`StructuralNestedMean(max_memory_bytes=)` sets the budget of one fit; `None` reads the memory
available when the fit starts. After every refusal above and before any learner, the fit
predicts its peak and raises `LongitudinalMemoryError` when the prediction exceeds the budget.
`planned_fits` reports the same figure.

The fit runs two phases one after the other, and its peak is the larger:

- **a draw**: the out-of-fold nuisances of every node and their residuals (one vector per node
  and per column of the treatment means over the pairs $t \le j$), the widest history design a
  learner is handed, one row block of a GLM's design with its information matrix, the per-fold
  state of a cross-fit, one block of the leverage correction's per-unit matrices (at
  most 16 MiB, or the largest cluster), and the record each earlier draw keeps;
- **the band**: the multiplier draws of the simultaneous band, and the influence curves it
  covers (one per regimen mean, contrast and blip coefficient), beside the record of every draw. The
  draws run over the rows, or over the clusters of a clustered fit.

The prepared panel and a fixed allowance are resident in both. Each term is a count the fit fixes
before any learner (units, nodes, history columns, blip coefficients, folds, repeats and
regimens) times a constant fitted to 86 measured fits with `GLM` learners
(`tests/diagnostics/x141_p3_memory/`, records in `structural.jsonl`). The prediction is 1.55
times the larger phase, plus the fold workers at `n_jobs > 1`, and is
at most 2.5 times any measured peak of 16 MiB or more. Twelve more fits, at six settings that set no constant (one of them with
scikit-learn's linear and logistic learners), read 1.22 to 2.34 times their measured peaks. The measured fits span 5,000 to 300,000 units, 3 to 8 nodes, 12 to 102
history columns, 3 to 90 blip coefficients, 1 to 10 folds, 1 to 3 repeats, up to 64 regimens,
2 or 3 treatment levels and up to 6 workers; outside that range the refusal says the prediction
is an extrapolation.

With `n_jobs > 1` (a negative value counts back from the CPU count), each nuisance regression
with two or more folds starts all `n_jobs` worker processes, and at most one a fold is busy at
once. Every started process counts its idle resident set (240 MiB), beside loky's two helper
processes (64 MiB), and each busy worker 3.2 times the widest history design's $8 n w$ bytes:
its fold's design, the learner's copies of it and its predictions. The share was measured on
eleven fits with 2 to 6 workers from 20,000 to 300,000 units, including 8 nodes, 8 regimens
with 3 repeats, and more workers than folds. A learner's own working memory beyond the design
it is handed and its predictions is not counted, nor are the fold learners that `keep_learners=True` keeps.
With ten history columns the band sets the peak below about 100,000 units, and the draw above;
`simultaneous=False` removes the band. On a panel of 100,000 units and 100 covariates without
censoring, a fit with linear and logistic learners and `n_jobs=1` took about 55 s, with a peak
resident set of 0.53 GB, on a 4-core cloud machine with every library on one thread.

## Assessment and refutation

The result declares the `structural` assessment family. `result.diagnostics` returns one row per
diagnostic operation, and `result.sensitivity` one row per sensitivity operation. Each row runs,
or refuses with its reason code. Each `implementation_gap` refusal names its roadmap item. The
fit's own positivity and learner record is `result.structural_diagnostics`, so the support and
nuisance rows redirect there, to its `smallest_eigenvalue`, `extreme_share`, `limiting_cell`,
`learner_diagnostics` and `n_constant_fits`. `learner_diagnostics` holds the inner cross-validated
risks of a Super Learner, of the first split only when the fit repeats, and is empty for a plain
learner. `n_constant_fits` counts the classification regressions with a fold of one class, and
does not check the outcome fits. The fit builds no held-out nuisance report, so compare the
learners on held-out rows yourself. `result.validate()` reports the three validation
rows (support, nuisance models and score equations) with their refusals, and `result.assess()` adds every diagnostic and sensitivity row. With
`include_refits=True` it runs `refute`, the one operation that runs on this fit. `planned_refits()`
prices the refits that `refute` would run, and the longitudinal memory guard does not cover this
estimator.

`cleverly.validation.refute` runs the placebo, `random_common_cause`, `subset`,
`bootstrap_stability`, and `negative_control_outcome` tests. The placebo and the negative control
read every blip coefficient and every regimen contrast against 0. The [refutation operations](validation-methods.md#refutation-operations) page gives
each draw, reference, and witness.

The cell SN1 of the
[longitudinal refutation study](method-evidence/refuter-calibration-longitudinal.md) calibrates
the placebo and negative-control rules on the regimen contrast; its subset row was withdrawn. Its scope is
intercept-only blips, five folds of one split, two static plans that differ at both decisions, no
censoring, unweighted rows, and $n \ge 1000$. The cell ran GLM nuisances; another learner is covered under the product-rate condition, which no cell measured.
Outside that scope, every test prints its numbers with `passed=None`.

The interval of this estimator has no linear-remainder exposure. Every nuisance regresses an
observed variable on $H_t$, and the remainder $R_t$ of [the estimating
equation](#the-estimating-equation) is a sum of products of nuisance errors. So a reading that uses
the fit's standard error, such as `subset` or the negative control, inherits no first-order bias
from a nuisance fitted on an estimated index. The theory admits a verdict for those two tests within
a calibrated scope. Cell SN1 registers one such scope.

## Comparator

The comparator is EconML 0.17.0 `DynamicDML`. It solves the same estimating equation with three
differences.

| item | `DynamicDML` | `StructuralNestedMean` |
| --- | --- | --- |
| conditioning set | one period row, the Markov state | the full history $H_t$ |
| effect modifiers | the first-period features only | baseline columns, earlier treatments and covariates |
| weights, clusters, censoring | weights ignored, no clusters, no censoring | known weights and clusters, no censoring |

The library and the test suite never install EconML. `tests/canonical/econml_dynamic_dml/` holds a
container, a hash-pinned `requirements.txt`, the generator, and a committed fixture of seven
cases. The committed fixture came from the container, and records that route under
`environment` (`"route": "container"`). The directory README reports that two container builds on
two hosts gave fixtures that agree within 8.9e-16. `tests/unit/test_structural_econml_parity.py`
(W2) refits each case on the folds and nuisances that EconML used.

| quantity | result |
| --- | --- |
| coefficients, binary, categorical and dose nodes, with and without features | equal to $10^{-8}$. The largest gap in the fixture is $10^{-14}$ |
| first-order coefficient covariance, scalar nodes | equal to $10^{-10}$ |
| first-order contrast error, scalar nodes, no features | equal to $10^{-9}$ |
| coefficient covariance, categorical nodes | differs. EconML fills the off-diagonal Jacobian blocks of a vector coding in the transposed order |
| contrast error, categorical case | `cleverly` 0.1967 (on the EconML scale), EconML 0.1769, and a fixed-residual bootstrap 0.1956 |

EconML ships the uncorrected sandwich, so the variance rows compare the first-order curves. The
reported standard errors also carry the [leverage correction](#the-leverage-correction), which
EconML does not have.

The generator recomputes both sandwiches from EconML's own residuals. The corrected block is
$E[\tilde Z_{t,t} \tilde Z_{j,t}^\top]$, the derivative of equation $t$ in $\psi_j$. The two
orientations agree for a scalar coding. `test_w2_applying_the_transposition_to_cleverly_reproduces_the_econml_covariance`
shows that applying the transposition to the `cleverly` source reproduces the EconML covariance.

The [structural nested mean study](method-evidence/structural-nested-mean.md) runs EconML on
1,600 samples of each paired law. The 21 paired points agree to 2.4e-14. On law `k` the mean SE
ratio of EconML over `cleverly` is 0.9747 and 1.0306 for the two contrasts, from the transposed
blocks.

## Validation

The evidence label is "comparator-backed", against EconML 0.17.0 `DynamicDML`. The [structural
nested mean study](method-evidence/structural-nested-mean.md) gives the repeated-sampling evidence,
the [repeated two-fold study](method-evidence/structural-nested-mean-repeated.md) gives it for two
folds with 11 splits (no comparator for repeated splits: `DynamicDML` has no repeat option), the
gated [near-floor study](method-evidence/snmm-near-floor.md) and [study of few deciding
rows](method-evidence/snmm-few-rows.md) give it where few rows or few events decide a blip,
the gated [study of few deciding clusters](method-evidence/snmm-clustered-thin.md) where few
clusters do, and the tests below give the exact-law evidence.

| id | what it checks | test |
| --- | --- | --- |
| W1 | on exact finite laws S2, S3, K, C, H and P, the coefficients, `ey_reference`, the levels and the contrasts equal the g-formula to $10^{-9}$ | `test_w1_exact_law_returns_the_truth` |
| W1 | the product nuisances equal the conditional means of the law | `test_w1_product_nuisances_equal_the_conditional_means_of_the_law` |
| W2 | the EconML parity fixture | `tests/unit/test_structural_econml_parity.py` |
| W3 | each curve is the derivative of the estimator in the observation weights, with the nuisances held fixed | `test_w3_curves_are_the_derivative_of_the_estimator_in_the_weights` |
| W4 | with too few declared features the structural contrast misses the regimen truth by a closed-form amount (laws L and P) | `test_w4_baseline_only_features_on_law_p_have_a_closed_form_limit`, `test_w4_an_undeclared_covariate_blip_has_a_closed_form_limit` |
| W5 | on law M the second treatment reads a covariate the period state omits, and the full history recovers the truth | `test_w5_the_full_history_removes_the_markov_restriction` |
| W6 | the structural label survives `save()` and `load()` | `test_w6_the_structural_label_survives_save_and_load` |
| W7 | each refusal carries its reason code, including the redirected designs, the dose and reference refusals, and the refusals of `check_model` | the `test_w7_*` tests |
| W8 | each standard error and the simultaneous bands sum the curve within a cluster. The data share a cluster effect, so a variance that ignores the clusters differs from the hand calculation | `test_w8_the_variance_sums_the_curve_within_a_cluster`, `test_w8_the_bands_and_the_joint_covariance_read_the_clusters`. A control that drops `cluster=` fails both: `test_w8_dropping_the_cluster_from_the_variance_fails_the_witness` |
| W9 | `check_model` reports the closed-form gap between the structural and the nonparametric contrasts on law L, and its covariance, degrees of freedom and p-value follow from the curves, at the cluster level | `test_check_model_statistic_on_exact_law_l`, `test_check_model_covariance_degrees_of_freedom_and_clusters` |
| W10 | the share of rows with an extreme class probability equals the mass of the extreme cell | `test_the_extreme_share_is_the_mass_of_the_cells_near_zero_or_one` |
| W11 | on `G42.two_nodes`, measured means and differences read `supported`. Other means and differences and the band read `experimental`. A fit that no row covers and the model check read `experimental`. The key covers a fit when a row names it, and the shown and withheld statuses keep their intervals | `tests/unit/test_structural_support.py` |
| W12 | with multiple partitions the key adds `split_source`, `outer_folds`, `repeats` and `units`. On `G42.repeated` the measured targets in drawn two-fold fits with 11 or 13 splits at n = 500 read `supported`. The difference of `01` from never, which no study scored, stays `experimental`. The row excludes 12 splits, 499 units, 3, 4, 5 and 10 folds, frozen folds, three levels, weights and clusters. A cluster-capped fit with one partition keys a single split | `TestARepeatedFitKeysItsSplits` and `TestTheSplitOptionsCompare` in `tests/unit/test_structural_support.py` |
| W12 | at two to four folds each split needs a distinct partition. Swapping fold labels keeps the same partition. Seven clusters allow 11 distinct two-fold splits after redraws counted in `fold_redraws`. The tests cover two and four clusters, a spent pool, frozen copies, swapped labels, distinct seeds giving one partition and learner redraws. Repeated frozen seeds alone fail even at five folds | the distinct-split tests of `tests/unit/test_structural_repeats.py` |
| W12 | eleven frozen copies of one five-fold partition keep its `G42.two_nodes` key. In this deterministic `GLM` test, the copies reproduce each estimate, standard error and label. In particular, the difference of `01` from never stays `experimental` | `test_frozen_copies_of_one_five_fold_split_are_that_split` in `tests/unit/test_structural_support.py` |
| W13 | the leverage correction equals its definition with an independent matrix root. In the working model the expected variance equals the true one to rounding, at unequal weights, for one to three nodes with correlated residuals, by row and by cluster, and equals HC2 for one binary node. The algebraic zeros of a curve stay 0 with a calendar year as a feature. The controls drop the later node, the weights or the covariance between nodes, and each fails | `tests/unit/test_structural_leverage.py` |
| W14 | the closed form of $d$ equals the two moments of the quadratic form, from explicit matrices. The count of every estimate equals a loop over the rows. The controls drop the cross-node covariance, the own term, the weights or the clusters, and each moves the count. A thin and a dense estimate of one fit read a $t$ and the unchanged normal interval, and `contrast()` equals the regimen contrast | `tests/unit/test_structural_deciding_clusters.py` |
| W15 | the statuses of few rows and rare events: silent cells at the reference, the treated, one of three levels and dose 0, the events of heavy rows, the shares that show, label and withhold, derived estimates, repeated splits, loaded results and the three known misses. Controls that drop either rule or the features from the design fail | `tests/unit/test_structural_few_rows.py` |
| M1 | dropping the adjustment for later blips fails W1 on S3 | `test_m1_dropping_the_later_blip_adjustment_misses_the_truth_by_its_limit` |
| M2 | residualizing on the period state fails W5 | `test_m2_a_period_state_treatment_nuisance_misses_by_the_limit` |
| M3 | a wrong reference level fails W1 on law K | `test_m3_the_wrong_reference_moves_the_level_blips_and_the_reference_mean` |
| M4 | transposed Jacobian blocks fail W3 on law K. A scalar law cannot see the mutation | `test_m4_transposed_jacobian_blocks_fail_the_curve_check_on_a_vector_node` |
| M5 | dropping the feature deviation term fails the contrast curve on law H | `test_m5_dropping_the_feature_mean_term_fails_the_contrast_curve` |
| M6 | dropping the $E_n[Z_t]$ derivative fails the level curve on law H | `test_m6_dropping_the_mean_of_z_derivative_fails_the_level_curve_only` |
| M7 | using the treatment mean in place of the product nuisance fails W1 on law P | `test_m7_the_treatment_mean_in_place_of_the_product_nuisance_fails_on_law_p` |
| M8 | without the duplicate redraw, seven clusters are refused by the check after the draws, and without that check too they keep a repeated partition; comparing raw labels instead of partitions accepts a label-swapped frozen copy; without the duplicate test a learner redraw keeps a copy | `test_without_the_redraw_seven_clusters_keep_a_repeated_partition`, `test_raw_labels_would_count_a_swapped_copy_twice`, `test_a_replacement_never_repeats_a_kept_partition` |
| M9 | a units comparison that always covers reads a 499-unit fit `supported`, and one read as an equality leaves a 600-unit fit `experimental`; an `outer_folds` comparison that always covers reads a three-fold repeated fit `supported`; a `repeats` comparison without the parity clause reads `2 x 12` `supported`, and one read as an equality leaves `2 x 13` `experimental`; a `split_source` comparison that always covers reads a frozen-fold fit `supported` | `TestTheRepeatedRowsComparisonsBite` in `tests/unit/test_structural_support.py` |

The exact-law tests give each saturated `GLM` the exact probabilities as weights. A saturated
learner then returns the population conditional means, so the fit returns the population solution.
The truths come from an independent g-formula in `tests/discrete_law_structural.py`.

The [structural nested mean study](method-evidence/structural-nested-mean.md) is registered.
All 61 primary tests, all 21 EconML truth tests, all 21 paired tests and all 237 gated property
cells pass. The model check has size cells on `S2`, `H` and `SP` and power cells on `LU`.

The paired tests cover laws
`S2`, `S3`, `K`, `C` and `M` only. The Markov comparisons are descriptive. Repeated fits
have no EconML comparator. The [support rows](#support-label) distinguish single and repeated splits.

The structural nested mean study's law `N` fits its nuisances with a gradient booster. The booster stops early on a validation
split. No general proof gives its rate. The claim that the rate suffices rests on a probe of this law.
At `n = 128,000` and `n = 512,000`, with 24 draws each, the bias over the standard error of each `N`
estimand is consistent with 0.

## Sources

| item | source |
| --- | --- |
| the model and the sequential exchangeability assumption | Lewis and Syrgkanis (2021), supplement, Appendix A, Assumption 1 and Assumption 2 |
| the identification of a policy value from the blips | Lewis and Syrgkanis (2021), supplement, Lemma 6, after Robins (2004) |
| the normal limit, with a linear blip | Lewis and Syrgkanis (2021), supplement, Theorem 8 |
| the variance estimator and product rates | Lewis and Syrgkanis (2021), arXiv version, Theorem 4 and Theorem 8 |
| the policy value inference for a covariate feature | Lewis and Syrgkanis (2021), arXiv version, Corollary 9 |
| the floor of five folds on one cross-fitted split | Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey and Robins (2018), *The Econometrics Journal* 21(1), C1-C68, Remark 3.1 |
| the degrees of freedom of the model-check covariance | Satterthwaite (1946), *Biometrics Bulletin* 2(6), 110-114 |
| the correction of a robust variance with high-leverage rows, and the degrees of freedom of a clustered estimate | Bell and McCaffrey (2002), *Survey Methodology* 28(2), 169-181; Imbens and Kolesar (2016), *Review of Economics and Statistics* 98(4), 701-712 |
