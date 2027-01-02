# Riesz-representer TMLE

A missing overlap count cannot establish overlap. See [cautions](../user-guide/reading-output.md#cautions).

## What this solves

`method="riesz_tmle"` (`RieszTMLEMethod`) estimates a linear functional of a chain of outcome
regressions, and targets each regression in the chain with the functional's Riesz representer:
the weight $\alpha$ for which $E[m(W, f)] = E[\alpha(X) f(X)]$ for every regression $f$. A TMLE
fitted with `method="tmle"` builds that weight from fitted treatment, censoring and missingness
probabilities. The Riesz engine either builds it the same way (`AnalyticRepresenter`) or learns it
directly by minimum distance, with no model of any of those probabilities (`DirectRiesz`, the
default). The governing sources are Balkus, Testa and Hejazi (2026), arXiv:2604.21721v2,
Theorems 1 and 2, Remark 2 and Algorithm 1, for the nested targeting, and Chernozhukov, Newey and
Singh (2022), *Econometrica* 90(3), read as arXiv:1809.05224v5, for the direct representer.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment

rng = np.random.default_rng(0)
n = 600
w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
a = rng.binomial(1, 1 / (1 + np.exp(-(0.6 * w1 - 0.4 * w2))))
y = rng.binomial(1, 1 / (1 + np.exp(-(-0.2 + 0.8 * a + w1 * w2))))
frame = pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})

study = CausalStudy(
    frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
)
result = study.identify(ATE()).estimate(
    method="riesz_tmle", outcome_learner=LogisticRegression(max_iter=1000), random_state=0
)
stage = result.stacks[0][0]
print(result.strategy, stage.paper_index, result.storage)
```

The fit prints `direct 1 innermost_first`. It fitted no treatment model: `result.stacks[0]` holds
one `RieszStageFit` per arm, with the learned representer at the observed state (`alpha`) and at
the intervention state (`alpha_star`). Pass explicit learners in a fit. The default learner
library takes 30 to 120 seconds per fit.

## Estimands and storage order

| estimand | stages | stage representer $\alpha_j$ | moment rows $A_j$ | residual rows $R_j$ |
| --- | --- | --- | --- | --- |
| point mean of arm $a$, the ATE, risk and odds ratios | 1 per arm | $1(A=a)/g(a \mid W)$ | every row | every row with an outcome |
| the same with the outcome missing at random | 1 per arm, two factors | $1(C=1)1(A=a)/\{g(a \mid W)\pi(a, W)\}$ | every row | $C = 1$ |
| modified treatment policy on a scalar dose | 1 per policy | $g^d(A \mid W)/g(A \mid W)$ | every row | every row with an outcome |
| regimen mean, end-of-study outcome | 1 per node | $1(C_t=0)1(A_t=d_t)/\{g_t(d_t \mid H_t)c_t(H_t)\}$ | uncensored followers through node $t-1$ | followers through node $t$ |
| contrasts of the rows above | the members' stages | the members' | | |

Identification is the shipped one for each estimand. Stages are stored **innermost first**: stored
stage $j = 0, \dots, J-1$ is stage $t = J - j$ of Balkus et al., who count outermost first, so
their prefix product is a suffix product here. Every stage record carries both indices
(`stage`, `paper_index`) and every result `storage="innermost_first"`. For stored stage $j$,

```text
omega_observed[j] = alpha[j] * alpha[j+1] * ... * alpha[J-1]
omega_plugin[j]   = alpha_star[j] * alpha[j+1] * ... * alpha[J-1]
```

`omega_plugin` changes only the current stage to its intervention state, which line 6 of
Algorithm 1 leaves implicit (D16). The engine fits each stage's regression on $A_j$, takes the
representer's moment over $A_j$, and sums the score over $R_j$; the cell factor of the
representer vanishes on $A_j$ outside $R_j$. Taking the moment over $R_j$ instead returns another
function: the constant $1/\text{mean}$ on regimen followers.

A custom functional declares the same pieces. Each `FunctionalStage` names its `plugin_map`, the
evaluations of the stage regression whose weighted sum is the plug-in, its `moment_rows` and
`residual_rows` ($A_j$ and $R_j$ as functions of the data), and its `residual_source`:
`"outcome"` for stored stage 0 and `"previous_stage"` for every later one, whose residual reads the
targeted plug-in of the stage before. `FunctionalStage.check_states()` evaluates every term on the
data and checks each state and weight before any learner runs. A `NestedFunctional` reports under
its `parameter_key`, its name by default, and a built-in functional carries the `evidence_id` of
the registry row behind it. A `ProvidedRepresenter` supplies one array per stage, aligned to the
data by `row_index`, and `n_stages` counts them; a fit with one is refused until roadmap item R2
(`implementation_gap`, [scope and refusals](scope-and-refusals.md#riesz-representer-tmle)). Each stored `RieszStageFit` keeps the
regression at the observed and the intervention states before (`initial_observed`,
`initial_plugin`) and after (`targeted_observed`, `targeted_plugin`) the fluctuation, and
`RieszResult.from_fit()` assembles a point result from the shipped result and those records.

## Targeting and the influence curve

Algorithm 1 runs in storage order. For $j = 0, \dots, J-1$, on $R_j$, the default covariate
submodel updates $\operatorname{logit} Q^*_j = \operatorname{logit} Q_j + \varepsilon_j^\top
\omega_{\text{observed}}[j]$ and the plug-in $\operatorname{logit} P^*_j = \operatorname{logit}
Q_j(X^*_j) + \varepsilon_j^\top \omega_{\text{plugin}}[j]$, with no intercept, and passes $P^*_j$
outward as the next stage's pseudo-outcome $Z_{j+1}$. The members that read one regression (the
arms of an ATE, the policies of an MTP effect) are fluctuated jointly, one coefficient each, with
$\varepsilon$ pooled over the folds (D9). `submodel="weighted"` regresses on
$\operatorname{sign}(\omega)$ with loss weight $w|\omega|$, the shipped weighted form; on a
regimen it is the intercept update of `LTMLE` (D15). Every stage is targeted once (D2).

Both submodels solve $\sum_{R_j} w\,\omega_{\text{observed}}[j](Z^*_j - Q^*_j) = 0$, so the
targeted curve

```text
D = w * ( P*_{J-1} + sum_j omega_observed[j] * 1(R_j) * (Z*_j - Q*_j) - psi* )
```

has empirical mean zero up to the solver's tolerance, and the reported standard error reads it
(D5). A residual is set to zero off $R_j$ before it is multiplied. Before each solve the engine
raises `CleverlyError` (D8) when a column of $\omega$ has a non-finite value or is identically zero on the positive-weight rows of $R_j$, or when the
logistic score has no root. The solve and this check read one [outcome floor](point-treatment-tmle.md#the-outcome-floor),
resolved per stage. The groups are the arms on a point fit, the followers on a regimen fit, and on a
nested functional the residual rows with a positive and with a negative representer. A solve that stops at its iteration limit warns as a shipped
TMLE does and withholds the interval under `riesz_score_unsolved` (D19).

## The direct representer

Only rows with positive observation weight contribute to training. At a point treatment,
these include rows with missing outcomes. At a regimen node, they include everyone still at
risk with positive weight, even those who depart from the regimen at this node. The outer
split and the stored moment and residual indicators retain every row.

The fit classifies history columns on these eligible rows across folds, respecting declared
continuous columns. Within each outer training set, eligible rows determine levels, ranks
(including all ties at the value), dictionary size and any declared schedule. An empty
eligible training set raises `DataError` before fitting. Inner folds split the eligible units
and reuse the outer dictionary. For either tuning method, $n$ in the penalty is the number
of eligible rows in that particular training set, including each inner training complement.

For stage $j$ and dictionary $b_j$ with $p$ columns, on the moment rows of the outer training
fold, with weights $w$, the learner solves CNS (3.7):

```text
s_k   = sqrt( sum w b_k^2 / sum w ),    bt_k = b_k / s_k                (scale, D18)
M     = sum w bt(X*) / sum w,           G = sum w bt(X) bt(X)' / sum w
rho   = argmin  rho' G rho - 2 M' rho + 2 r sum_k |rho_k|
r     = l(n) * c1 * Phi^{-1}(1 - c2 / (2p)) / sqrt(n),    c2 = 0.1
l(n)  = max(1, ln ln n / ln ln 1000)                                  (Assumption 5, D21)
alpha = bt(x)' rho,   alpha_star = bt(x*)' rho
```

The loss reads the functional's intervention map and never a propensity: no array $1/\hat g$
exists in the fit and no mechanism learner runs. Both $\alpha$ and $\alpha^*$ of a held-out row
come from that row's outer fold. The solver is coordinate descent with soft thresholding, warm
started along the $c_1$ grid (D23).

**Penalty scale.** No theory read fixes the scale: every fixed $c_1 > 0$ times $l(n)$ satisfies
CNS Assumption 5, and the printed $r$ alone is of the order of $\|\hat M - M\|_\infty$, so it
fails $\varepsilon_n = o(r)$, which $l(n)$ repairs. $l$ is 1 up to 1,000 training rows, 1.09 at
3,600, 1.17 at 16,000 and 1.36 at $10^6$. The scale is an empirical choice: $c_1$ is chosen from
$\{5/4, 1, 3/4, 1/2, 3/8, 1/4\}$, a grid that contains CNS's printed grid and three of the four
values of their replication code, which penalizes half the printed $r$ (D20). The choice is made
by the held-out Riesz loss on five inner folds of each outer training fold, drawn over cluster
units, so no row votes on the model that predicts it (D12). Every member of a stage shares
these inner folds, so relabelling the arms or reordering the policies changes nothing. Each candidate sequence meets
Assumption 5, and the selected fit's error is at most the largest candidate's, so it inherits
their common rate. `DirectRiesz(penalty=c1)` fixes $c_1$.

**Tuning.** The default is the configuration CNS Theorems 1 to 3 analyse: one scalar penalty on
unit-second-moment columns. `tuning="appendix"` adds CNS Appendix A.1.1's data-driven loadings,
the $+0.2I$ offset, $c_3 = 0.1$ on the cell column and at most ten reweighting passes by default, with A.1.2's
grid $\{5/4, 1, 3/4, 1/2\}$ and the replication code's start (D13, D22). No theorem read covers
the loadings, so the appendix tuning lacks calibration.

**Default dictionary.** $b_j = \text{cell}_j \cdot q_j(h)$, where $\text{cell}_j$ is the stage's
intervention-cell indicator and $q_j$ is the cell column followed by the full tensor product of the
cosine bases $\{1, \sqrt 2\cos(\pi u), \dots, \sqrt 2\cos(\pi(J-1)u)\}$ of each continuous history
column after its out-of-fold ECDF transform $u$, crossed with the indicators of the joint levels of
the categorical columns. Columns are scaled but not centered (D18) and no global constant is added
(D24), so off-cell rows carry no mass. The terms per column follow
$J(n) = \max(4, \lfloor n^{1/5} \rfloor)$: 4 up to 3,124 training rows, 5 up to 7,775 and 6 up to
16,806. Every tensor cosine column is bounded by $2^{d_c/2}$ for every $J$, which CNS
Assumptions 4 and 8 need; a B-spline tensor scaled to unit second moment is not uniformly bounded.

With $d_c$ continuous columns, $L$ joint categorical levels and $J$ terms, the dictionary has
$p = 1 + L J^{d_c}$ columns. The fit and `planned_fits` refuse before any learner when $p$ would
exceed 4,096 at any stage or node (R-D4):

| training rows | $J$ | largest $d_c$ at $L = 1$ | at $L = 2$ | at $L = 4$ | at $L = 7$ |
| --- | --- | --- | --- | --- | --- |
| up to 3,124 | 4 | 5 | 5 | 4 | 4 |
| 3,125 to 7,775 | 5 | 5 | 4 | 4 | 3 |
| 7,776 to 16,806 | 6 | 4 | 4 | 3 | 3 |

The limit is the solver's, so a declared dictionary above 4,096 columns at any stage or node is
refused the same way, before any learner, with its own text.

The studies reach two continuous columns with two levels, or one continuous column with four
levels, so $p \le 51$ per stage. A fit within the limit but beyond that dimension ships with the
same support condition, because the theory below does not depend on $d_c$ beyond the column bound.

**Dictionary kind (Assumption 1).** The fit records which case holds:

| kind | when | Assumption 1 | interval |
| --- | --- | --- | --- |
| `sieve` | the default dictionary | dense, columns bounded uniformly in $p$ | shown under the rate conditions |
| `saturated` | a full cell-indicator basis with declared levels for an all-categorical history, supplied directly | holds exactly | shown |
| `fixed` | every user `Sieve` and every other basis outside the two cases above | approximation not established | withheld under `riesz_fixed_dictionary_plugin` |

For a declared `Sieve`, the fit uses `dictionary.at(n_train)` on the raw history values.
Each stage counts its eligible outer training rows. A callable must return a deterministic
nonnegative integer at every required count. Planning and fitting may call it repeatedly
at the same count. A mapping uses the value at the largest key at or below the count and
must have such a key for every count. Direct learning refuses `size="cv"`.

Size zero selects a constant, even for a sieve of indicators. A positive size keeps indicators
whole and caps each tensor factor at its own maximum. The size counts nonconstant cosine
terms for `Cosine` and interior knots for `BSpline`. The default builds its basis afresh at
each training size.

For example, `{1: 3, 1024: 4}` and `lambda n: 3 if n < 1024 else 4` give the same columns.
Cross two cosine factors with intercepts and four available modes each with the indicators
of a binary variable. Including the cell column, the width rises from $1 + 2(1 + 3)^2 = 33$
at 1,023 rows to $1 + 2(1 + 4)^2 = 51$ at 1,024. With both maxima set to three, the width
stays at 33. Repeating an older fit can change the estimate if a callable previously expanded
the factors past their maxima.

**Nested stages.** Each stage learns its own factor $\alpha_t$ by the unconditional problem on
$A_j$, to which CNS Theorems 1 and 2 apply; the engine forms the products. The rate of the
product follows from the stage rates by telescoping over a fixed number of bounded factors. A
cumulative $\omega_t$ learned in one problem is refused (R-D2): its moment needs every dictionary
element pushed back through the earlier stages, and no rate result for it was read.

### Planned optimizer calls

The `representer` row of `planned_fits` counts calls to coordinate descent, including calls
that reach the sweep limit. A boundedness check alone contributes no call. The scope lists
penalty slots per member (or regimen node) and outer fold. Each slot pairs one penalty with
one training set. Cross-validation uses the inner training sets and the full outer training
set. A fixed penalty uses only the latter.

With the default tuning, the first unbounded loss stops that path before the optimizer runs
at that penalty or any smaller one. A successful search needs at least one call per training
set. Five inner folds and six penalties therefore give 6 to 36 calls. A fixed penalty gives
exactly one.

With appendix tuning, each penalty starts a new sequence of loading updates. Each pass that
clears the boundedness check calls the optimizer. For a pass limit of $M$
(`DirectRiesz.max_iter`, default 10), a successful fit needs at least $\min(2,M)$ calls per
training set because convergence compares successive passes. The maximum is $M$ times the
slot count. With five inner folds and four penalties the default limit gives 12 to 240 calls.
A fixed penalty with a limit of one or two takes exactly that many calls.

### Memory

The solver reads the rows in blocks of about 64 MiB and keeps, per member and inner fold, the
packed $p \times p$ moment triangles (policies read one observed state, so they share one set), so
no $n \times p$ array is formed; each outer fold is fitted in turn. A point fit runs the
point-treatment memory guard and a regimen fit the longitudinal one, each before any learner and
after R-D4 has sized every fold's dictionary (so a dictionary over the limit gets the R-D4 refusal
at any budget). The direct representer adds its phase:

- the live problems' unpacked Gram matrices and boundedness bases (one problem at a time under
  `tuning="theorem"`, every member's training sets at once under `tuning="appendix"`);
- each member's accumulator (an unpacked Gram and its packed copy) and packed triangles, which
  grow with the treatment's levels;
- one eigendecomposition (its copy of the matrix, the eigenvectors and LAPACK's workspace), one
  block per member and the per-row vectors;
- the stage's history and member states, counted exactly: a policy fit holds the history with the
  dose twice and one copy per policy, and a regimen fit every node's covariate history.

For an outer fold with $r$ training rows and $c$ continuous history columns, the solver holds
$8rk$ bytes of sorted training values. All members and inner folds share these vectors. The
default dictionary uses $k=c$ for the empirical CDFs. A declared basis reads raw values, so
$k=0$ under theorem tuning. Under appendix tuning its start uses the first
$k=\min(c,\ell-1)$ continuous columns in history order, where $\ell$ is the start width
(D13) and the constant takes the first place.

The guard prices each fold and node with its own columns, training rows, sorted values and cache
decision. It takes the largest cost, including a candidate combining the maximum width, training
size and sorted bytes. When any stage uses continuous columns the guard adds one hashing buffer
of $8\min(n,4096)$ bytes for $n$ observed rows. It also adds $32(c+V)$ bytes of SHA-256 digests
per stage with $c>0$ and $V$ outer folds, summed across draws and, for regimens, across plans
and the nodes included at each fitted horizon.

A policy's weighted sum over a truncated appendix start uses the same row stride as a slice
of the full start matrix. For full width $w$ (constant, continuous terms and categorical
indicators), the guard allows $8w\min(r,2b)$ bytes per policy when $1<\ell<w$, where $b$ is
the solver's block size in rows. For $\ell=1<w$ all policies share this allocation. The
previous block stays live while the next is built, and their rows are disjoint. The guard
includes the largest such allowance in the candidate that combines maxima.

Fitted dictionaries keep the observed history and training indices by reference. Their
`knots` sequence supports indexing, slicing and iteration in continuous-column order.
Each requested vector requires a fresh check of the observed column and fold indices against
the saved digests and a sort of the training values. Changes to these inputs raise
`ValueError` before reconstruction. The result retains no sorted copies, and the fit budget
excludes arrays requested during later inspection.

The fitted coefficients come from resident-set measurements of 42 calibration fits
(`tests/diagnostics/x141_riesz_memory/`, records in `records.jsonl`). The calibration held each
fully allocated term's coefficient at or above 1. The point guard's margin of 1.35 covered
each calibration cell's peak with the coefficients fitted without that cell. On those records
the margined prediction was at most 2.75 times the measured peak for peaks of at least 64 MiB.
That factor in the refusal describes the original calibration. The guard adds the sorted values,
hashing buffer and digests separately at their exact sizes before applying the margin.

`tuning="appendix"` keeps the evaluated rows between
its loading passes when they fit within a quarter of the budget, at most 2 GiB; the preview and
the fit read the same threshold, and the cache changes no value. `max_memory_bytes=` sets the
budget. An analytic representer runs the point or longitudinal model alone, checked against the
memory available when no budget is set.

The boundedness test's linear program is left out of that check, beyond up to 8 MiB that the phase
reserves for it. It runs only when a Gram is singular and the penalty falls between the test's
two certificates, and its size depends on the Gram's rank $k$, which only the fit learns. Its
constraints are a dense $2p \times (k + 1)$ block, and with the solver's conversion and copies it
peaks at up to 26.95 times their $16 p (k + 1)$ bytes (`program.jsonl`, 17 measurements of the
program alone from 500 to 4,096 columns, at ranks from 0.3 p to 0.99 p up to 2,000 columns and to
0.9 p beyond). Just before `linprog` runs, the fit prices it at its exact $p$ and $k$ with the
1.35 margin: under `max_memory_bytes=` beside the admitted phase, in place of the
eigendecomposition it follows and the reserved 8 MiB, and otherwise against the memory available
at that moment. A program that does not fit is refused there, during the fit, with the same
alternatives; the preview and the refusals say so.

## Remainder and the support condition

For a fit that solves the efficient influence function (EIF) equation,
[Remark 2 of Balkus et al.](https://arxiv.org/pdf/2604.21721v2#page=13) gives
$\psi^* - \psi_0 = P_n D(P_0) + (P_n - P_0)[D(P^*) - D(P_0)] + R$.
In storage order, write $e_j = \tilde Q_{n,j} - Q^*_{n,j}$ for the true conditional mean
of the fitted pseudo-outcome minus the targeted regression. Then
$R = \sum_j E_0[(\omega_n[j] - \omega_0[j])e_j]$.

On an **analytic** fit the cumulative weight error is the difference between two products
of stage weights. Telescoping gives a sum in which each term contains one stage error
multiplied by the remaining fitted or true factors.

On a **direct** fit, let $\bar\alpha_{p,k}$ be the projection of stage $k$'s representer
onto its dictionary span and $\bar\omega_p[j] = \prod_{k=j}^{J-1}\bar\alpha_{p,k}$.
Splitting the cumulative weight error at $\bar\omega_p[j]$ gives the approximation term
$A_n = \sum_j E_0[(\bar\omega_p[j] - \omega_0[j])e_j]$.
Persistent approximation error can leave a term linear in regression error. Exact
saturation at every stage makes $A_n$ zero.

In the two-factor example, take independent uniform inputs on their declared domains
and an independent binary variable. The fifth cosine of the first input is orthogonal to every tensor column
and has positive squared norm. Weight and regression errors along that same direction can
therefore give a nonzero product. A size rule can level off after any finite set of checks,
and even an unbounded rule cannot expand the declared basis past its limits. A `fixed`
dictionary at any stage leaves the approximation rate unverified, so the fit withholds
ordinary inference.

The interval of a direct fit rests on Remark 2 (i) to (iii), with each stage representer's rate
from CNS Theorem 1 and the variance as in D10. CNS numbering is arXiv v5; the published numbering
is unchecked. Stage by stage, on the law of $A_j$:

| CNS assumption | content | how the fit meets it |
| --- | --- | --- |
| 1 | the dictionary lies in, and spans, the regression class | $L^2(X_j)$; the tensor cosine system is complete |
| 2 | approximate sparsity of $\alpha_0$ | a smoothness condition on $\alpha_0$, stated |
| 3 | bounded largest eigenvalue of $E[bb']$; sparse eigenvalues of $\hat G$ | a bounded copula density gives the first; the second is a law condition, stated |
| 4 | $\sup_k \lvert b_k(X)\rvert \le C$ | by construction: $2^{d_c/2}/\sqrt{\eta f_{\min} \pi_{\min}}$ after scaling |
| 5 | $\varepsilon_n = o(r)$, $r = o(n^c \varepsilon_n)$, $p \le C n^C$ | $l(n)$, the polynomial schedule and the 4,096-column limit |
| 6 | $\lVert \hat M - M\rVert_\infty = O_p(\varepsilon_n)$ | from Assumption 8, $\varepsilon_n = \sqrt{\ln p / n}$ |
| 7 | $\bar\alpha$ has absolutely summable coefficients | a law condition, needed for the variance (D10) |
| 8 | $\max_k \lvert m(W, b_k)\rvert \le C$ | $m(W, b_k) = b_k(X^*)$, bounded as in 4 |
| 9 | bounded conditional outcome variance and $\bar\alpha$ | a bounded scaled outcome; positivity, or a bounded density ratio for a policy |
| 10 | $m(W, \gamma)$ square integrable and the outcome fit consistent at the intervention state | the outcome learner's condition, stated |
| 11 | the outcome fit's rate | the outcome learner's condition, stated |

For a fixed number of stages, Cauchy-Schwarz gives a sufficient condition for
$R = o_P(n^{-1/2})$. At each stage $j$, in $L^2(P_0)$, it suffices that
$\lVert\omega_n[j] - \omega_0[j]\rVert \cdot \lVert e_j\rVert = o_P(n^{-1/2})$.
For a direct fit one can bound the two parts separately. The approximation part uses
$\lVert\bar\omega_p[j] - \omega_0[j]\rVert \cdot \lVert e_j\rVert = o_P(n^{-1/2})$,
and the estimation part uses
$\lVert\omega_n[j] - \bar\omega_p[j]\rVert \cdot \lVert e_j\rVert = o_P(n^{-1/2})$.
A small product need not imply that both factors tend to zero.

Even with an inconsistent regression, if $\lVert e_j\rVert \le C$ at every stage then
$\lvert R\rvert \le C \sum_j \lVert\omega_n[j] - \omega_0[j]\rVert$.
Consistent cumulative weights then give $R = o_P(1)$. Consistency of the point estimate
also requires the other terms of the expansion to vanish in probability.

Remark 2 also assumes bounded representers and requires the empirical process term
$(P_n - P_0)[D(P^*) - D(P_0)]$ to be $o_P(n^{-1/2})$. One sufficient route combines
$L^2(P_0)$ consistency of the fitted EIF with cross-fitting or suitable Donsker
conditions. The remainder bounds alone establish neither EIF consistency nor control
of the empirical process term.

The finite $c_1$ grid chosen by inner cross-validation and the column scaling go beyond
the printed theorems. Part (bd) of the
[natural-extension verdicts](natural-extension-verdicts.md) records both steps.

## Diagnostics, assessment and persistence

`result.diagnostics.nuisance_models()` reports the outcome regressions as on a TMLE fit, and its
`representer_frame()` holds one row per member and stage: the largest and 99th-percentile
$|\omega|$ on the residual rows, the Kish effective sample share, the largest row's share of the
squared weight, the shares of targeted predictions at a solver bound, and on a direct fit the
held-out Riesz loss against the zero and cell-only representers, the largest standardized
held-out moment imbalance, the dictionary and the tuning of each fold. A direct fit fits no
treatment, censoring or missingness model, so the report has none, and no report or plot
constructs one. `plotting.weights` draws $|\omega|$ stage by stage, and `covariate_balance` of a
direct point fit weights each unit by its own arm's learned representer. Its table carries no
[null band](validation-methods.md#covariate-balance-and-its-null-bands), because no treatment
mechanism exists to draw treatments from; `band_note` redirects to `representer_frame()`.

Tail summaries use positive-weight residual rows with a nonzero representer. The observed
prediction and outcome clipping shares use positive-weight residual rows, while the plug-in
share uses all positive-weight rows. A validation fold with no positive weight contributes
nothing to the maximum imbalance. The score remains a mean over the full sample.

A direct fit has no propensity to truncate, so the shipped `PositivityWarning` never runs. Instead,
when a direct stage's learned weights meet the `extreme` flag (Kish share below 0.1, or one row
above 0.05 of the squared weight, the flag `riesz-weak-overlap` calibrated), the fit warns with
`PositivityWarning` and names each flagged member and stage with its largest weight, Kish share
and leverage.

[Validation and sensitivity methods](validation-methods.md#riesz-tmle-fits) say which assessment
operations read a Riesz fit and why the others refuse. A `RieszResult` saves through cloudpickle.
After loading, a validity check rejects stage records with a type outside the checked set, a
missing array, stages out of order, products that do not match the stored factors, or scores that
do not match their stored values. On a regimen fit each regimen's curve is recomputed from its
stages and compared with the stored curve. On a point fit the estimator's own assembly, run on the
stages' targeted arrays, rebuilds each draw's estimate and, with one draw, each influence curve,
and these must equal the stored ones. It runs after cloudpickle has executed the stream,
so it is not a security boundary: load only files you trust.

## Catalog, refusals and evidence

`effect.available_methods()` names the catalog row each question meets. The rows that ship and
every refusal record (R-G0 to R-G8, R-D1 to R-D4, R-L1, R-O1 to R-O4, R-X1 to R-X6) are in
[scope and refusals](scope-and-refusals.md#riesz-representer-tmle). A functional no row matches is
refused by default (R-G0), and each deferred target names roadmap item R2.

For longitudinal fits, both representers target one assignment per visit. A static regimen
or a fixed rule supplies that assignment. A stochastic policy needs a density-valued
representer even when it randomizes treatment at only one visit. Calling `RieszLTMLE`
directly checks the regimen before fitting any learner, as does `fit_regimen_riesz` for
a resolved plan (`tests/unit/test_riesz_refusals.py`).

Compare your configuration with the registered studies (`riesz-point`,
`riesz-direct`, `riesz-regimen` or `riesz-weak-overlap`). The interval assumes nuisance fits that
meet the rate and product condition above, which you check for your learner with
`result.diagnostics.nuisance_models()`, the `refute` simulated-outcome and plasmode checks, and
`CoverageStudy`, as [nuisance learners](nuisance-learners.md) describes. An analytic fit whose
numbers equal a shipped engine's shares its evidence. For example, the covariate point fit equals
`method="tmle"`, the weighted point fit equals `TMLE(target_weights=True)`, and the weighted
regimen fit equals `LTMLE`.

The four studies are registered, and each passed every primary verdict and every gated property
cell, with every control failing as designed.

| study | what it shows | verdict |
| --- | --- | --- |
| [`riesz-point`](method-evidence/riesz-point.md) | the arm means, ATE, RR and OR stay unbiased when either the outcome GLM or the representer is wrong, analytic and direct; the interval keeps its coverage floor with a wrong outcome GLM; both representers' intervals are calibrated, the direct SE slightly below the analytic one at n = 2,000; and a direct fit with a wrong outcome GLM stays well below the bias of a dictionary that misses the representer | 124/124 gated cells pass |
| [`riesz-regimen`](method-evidence/riesz-regimen.md) | the static and dynamic regimen means and the contrast stay unbiased when either the node-2 outcome GLM or the node representers are wrong (the analytic arm), and both representers' intervals are calibrated with both halves right | 53/53 gated cells pass |
| [`riesz-weak-overlap`](method-evidence/riesz-weak-overlap.md) | the shipped `Tails.extreme` flag fires under severe overlap and stays quiet under moderate overlap, and the interval keeps its coverage floor under moderate overlap | 8/8 gated cells pass |
| [`riesz-direct`](method-evidence/riesz-direct.md) | beside the `FLEX` sieve outcome fit, the direct fit's ATE on three laws and smooth-policy mean are unbiased at n = 1,000 to 4,000, its interval is calibrated at n = 4,000, its spread and reported SE contract at the root-n rate, and its learned representer's error stays below 0.20 where the default dictionary can approximate the truth | 32/32 gated cells pass |

The correctly specified arms isolate the estimator. The studies fitted GLMs and the `FLEX` sieve
and record what ran; none certifies a learner. `riesz-regimen` makes no claim that a direct fit
survives a wrong outcome regression: its D-Qwrong cells are reported with no verdict. The direct
interval's control-variate SE ratio sits below 1 at these sizes and rises with n, the
finite-sample shrinkage of a learned representer.

Study rows `RZ01` to `RZ03` cover a cross-fitted, unweighted, unclustered point fit with one
fold draw, the covariate submodel and the direct representer on the default dictionary and
tuning: the arm means, ATE, RR and OR of a binary outcome (`riesz-point`, `riesz-direct`,
`riesz-weak-overlap`), the binary arm mean with the outcome missing at random, and a modified
treatment policy whose `policy_form` is `single_covering_piece`, on a continuous outcome with
declared bounds (`riesz-direct`). Each row's condition is the
support condition above. Rows `RZ04` and `RZ05` cite `riesz-regimen` for a cross-fitted,
unweighted, unclustered censored two-node regimen fit with one fold draw, the covariate submodel
and the logistic fluctuation: `RZ04` with the analytic representer, `RZ05` with the direct
representer on the default dictionary and tuning, each for the regimen means and their contrast.
A longitudinal Riesz key names the representer, submodel, dictionary, tuning and fluctuation, so
a regimen fit on any other configuration falls outside that study. The analytic weighted fit is the
exact twin of `LTMLE` and takes the shipped row, and with it the
[`truncated_cumulative_plugin`](longitudinal-tmle.md#finite-sample-choices-that-are-part-of-the-algorithm)
status when its cumulative bound leaves too much out or its admitted weights are sparse. A direct fit divides by
no cumulative mechanism and never takes that status.

On point and regimen keys alike, the default tuning means `penalty="cv"`, `c2=0.1` and
`inner_folds=5`, the settings every registered direct arm ran. A theorem tuning that changes
any of them keys as `user`.

The dictionary key `declared_sieve` records a callable or mapping
schedule, including one on a partial tensor or spline. An integer size keys as `fixed`.
Both forms of user `Sieve` have fitted kind `fixed`. No study row covers these declarations
or the changed tuning. The fitted kind determines whether the
dictionary permits inference independently of that label.

The unit evidence is in `tests/unit/test_riesz_exact.py` (exact laws, Gateaux derivatives and
remainders with both errors nonzero), `test_riesz_parity.py` (analytic parity with the shipped
engines), `test_riesz_direct.py`, `test_riesz_nested.py`, `test_riesz_mar.py`,
`test_riesz_longitudinal.py`, `test_riesz_persistence.py` and `test_riesz_assessment.py`.

## Discrepancies between the sources

| id | between | what differs | decision |
| --- | --- | --- | --- |
| D1 | Balkus et al. v1 and v2, Theorem 2 | v1 never defines the outermost $\alpha_1$ | follow v2 |
| D2 | v1 and v2, Algorithm 1 | v1 never targets $Q_T$ | every stage targeted, innermost first |
| D3 | v1 and v2, Section 5.2 | v1 writes a cumulative, shifted index | stage factors; the engine forms products |
| D4 | v1 and v2, Section 5.3 | v1 says mediation fits Theorem 2 | no mediation estimand is added |
| D5 | paper and RieszCML | RieszCML's standard error reads the untargeted curve | the targeted curve |
| D6 | Algorithm 1 and RieszCML | RieszCML defaults to the sign-weighted submodel | covariate submodel by default |
| D7 | roadmap and RieszCML | a missing $\alpha^*$ falls back to $\alpha$ | refused |
| D8 | roadmap and RieszCML | a degenerate fluctuation warns and sets $\varepsilon = 0$ | `CleverlyError` |
| D9 | CNS (3.2) and Algorithm 1 | one $\varepsilon$ per fold | pooled per stage group |
| D10 | CNS Theorem 3 | $\hat V \to V$ needs Assumption 7 | stated in the support condition; no trimming option |
| D11 | roadmap and arXiv | the roadmap cited v1 | v2 |
| D12 | CNS A.1.2 | $c_1$ tuned over the outer folds, so a row votes on its own model | five inner folds of each outer training fold |
| D13 | CNS A.1.1 and code | `b^low` printed as `dim(b)/40`; the code uses `ceiling(p/4)` at $p \le 60$ | the code's rule, appendix tuning only |
| D14 | references and sources | RieszCML pinned at `45e8d277` | pinned at `892c9b0` |
| D15 | `LTMLE` and Algorithm 1 | `LTMLE` is an intercept update weighted by the cumulative weight | covariate default; `submodel="weighted"` reproduces `LTMLE` |
| D16 | Algorithm 1, line 6 | the intervention-state update is implicit | explicit `omega_plugin` |
| D17 | Algorithm 1, line 8 | averages with $1/n$ | declared mean-one weights |
| D18 | CNS Section 3 | columns centered and standardized, intercept added | divided by their root mean square, not centered |
| D19 | shipped engines | an unconverged fluctuation keeps its interval | `riesz_score_unsolved` withholds it |
| D20 | CNS A.1.1 and code | the code penalizes half the printed $r$ | printed formula, grid widened to six values |
| D21 | CNS Assumption 5 and A.1.1 | the tuned $r$ fails $\varepsilon_n = o(r)$ | $r$ times $l(n)$ |
| D22 | CNS Theorems 1 to 3 and A.1.1 | the appendix's loadings have no theorem | scalar penalty by default; loadings unmeasured |
| D23 | CNS A.1.1 and code | the text warm starts, the code restarts at zero | warm start; the problem is convex |
| D24 | CNS (3.3) and A.1.1 | (3.3) adds an unpenalized global constant | none; the cell column carries the constant |
