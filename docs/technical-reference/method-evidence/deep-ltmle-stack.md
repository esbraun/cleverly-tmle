# Stacked Deep LTMLE joint initial

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired reading of the first five samples at both versions leaves
every primary estimate equal, moves two secondary arms (`JS0` and `XS2`) by at most 0.0002 standard
errors, and changes the coverage of no interval, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run. The run also predates native thread restoration (X373).
The harness and built-in learner already requested one thread, so the verdict stands.
Restoring MKL removes a lingering limit after fit and can change runtime. Different pool
counts can also change rounding.

This study validates the stacked initial fit of the Deep LTMLE joint path,
`LTMLE(joint_learner=TDTransformer.full_path_ensemble(), joint_initial="stack")`, on a censored
five-node survival law. At each node $t$ the initial is
$\operatorname{expit}(w_t \operatorname{logit} N_t + (1 - w_t)\operatorname{logit} S_t)$: $N$ is
the network's sequential mean, $S$ the cross-fitted recursion of `outcome_learner` and
`pseudo_learner`, and $w_t$ is chosen on held-out risk against a common target. The treatment and
censoring mechanisms come from the network's heads, and the shipped pooled targeting step makes
the estimate. [The Deep LTMLE joint learner](../longitudinal-tmle.md#the-deep-ltmle-joint-learner)
gives the construction and its conditions.

The study validates the construction, not the network or the recursion's library: both are the
analyst's choice, and the study fixes one of each. Its arm `KS` fits the same stacked initial with
the true treatment and retention probabilities declared, so its remainder is zero whatever the
initial; that arm reads the construction alone, and the shipped arm `JS` reads it with the
network's mechanism.

**No canonical implementation is compared.** No maintained package fits a stacked Deep LTMLE
initial. A zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| law | the law of the part (c) study (`tests/studies/deep_ltmle_crossfit.py`): $W \in \mathbb{R}^3$ uniform on $[-1, 1]$, $f(W) = W_1^2 - 1/3$; $L_t = 0.5 L_{t-1} - 0.3 A_{t-1} + 0.3 W_2 + N(0, 1)$; $\operatorname{logit} P(A_1 = 1) = 0.5 \tanh L_1 + 2.5 f(W)$ and, from node 2, $\operatorname{logit} P(A_t = 1) = -2 + 4 A_{t-1} + 0.5 \tanh L_t + 0.5 f(W)$; $\operatorname{logit} P(\text{censored at } t) = -4 + 0.4 W_3^2$; among the observed, $\operatorname{logit} P(Y_t = 1) = -3.4 + 0.4 L_t + 0.3 L_t^2 + 1.5 f(W) + A_t(-0.5 + 2 f(W)) + 0.2 t / 5$ |
| targets | the always-treat and never-treat risks and their difference at horizons 3 and 5, six per fit. The truths come from one $10^7$-unit run of the hazard product |
| fit | `LTMLE(regimens, horizons=(3, 5), n_folds=5, joint_learner=TDTransformer.full_path_ensemble(), joint_initial="stack", outcome_learner=S, pseudo_learner=S)` at n = 2,000 |
| network | `TDTransformer.full_path_ensemble()`: full-path training targets (`td_lambda=1.0`) and five members |
| recursion $S$ | a quasibinomial GLM on the degree-2 polynomial basis of $(W_1, W_2, W_3, L_t)$, the set the law's outcome reads. The harness chose it; no library is certified |
| arms | `JS`, the shipped fit (gated); `KS`, `JS` with the true mechanism declared (gated); `JI`, the network's initial alone; `JS0`, the weight fixed at 0; `JSm`, a main-terms $S$ on the whole history; `JSn`, $S$ on $(W, L_{t-1}, L_t)$. Every arm fits the same draw with the same folds, and the ensemble arms share their fold networks |
| controls | `XS1` reads node $t + 1$'s stacked initial as node $t$'s; `XS2` forces each weight to the candidate of larger held-out risk; `XS3` chooses each weight against the network's own one-step target. Each acts inside the harness only |
| property budget | 3,600 draws for every arm, from the 1,597-draw pilot's sizing |
| primary budget | 1,000 fits of `JS` on their own stream |
| verdicts | the calibration band (SE ratio 0.93 to 1.07, coverage 0.92 to 0.98 on 99% intervals) and the bias margin of 0.25 SD for `JS` and `KS`; `XS1`'s coverage must fall below the band on every target; the paired shifts of `XS1` to `XS3` are gated in the design test |
| policy | `reporting`, declared before the run with the reading of each predicted red row |

The law, the learners, the margins, the budgets and the seeds were fixed before the run.
`tests/unit/test_deep_ltmle_stack_design.py` recomputes the budget and the gated controls from the
committed pilot rows, checks the arms, cells, roles and streams, checks each reading on synthetic
rows with controls, and reads every declared shift on the run's rows.

## Accuracy against known truth

The primary phase fits `JS` 1,000 times and reads each target against its truth.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| censored five-node survival law with three uniform baseline covariates, a normal time-varying covariate, a binary treatment that reads its last value, and an event at each node, n = 2,000 | `ate_regimen[always vs never @ t=3]` | the difference of the always-treat and never-treat risks by node 3 | `cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's heads, five outer folds | 0.0026 to 0.0058 | 0.9530 | 1.0182 | **fail** |
| censored five-node survival law with three uniform baseline covariates, a normal time-varying covariate, a binary treatment that reads its last value, and an event at each node, n = 2,000 | `ate_regimen[always vs never @ t=5]` | the difference of the always-treat and never-treat risks by node 5 | `cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's heads, five outer folds | 0.0036 to 0.0079 | 0.9350 | 0.9760 | **fail** |
| censored five-node survival law with three uniform baseline covariates, a normal time-varying covariate, a binary treatment that reads its last value, and an event at each node, n = 2,000 | `risk_regimen[always @ t=3]` | the risk of the event by node 3 under treatment at every node | `cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's heads, five outer folds | 0.000765 to 0.0027 | 0.9600 | 1.0563 | pass |
| censored five-node survival law with three uniform baseline covariates, a normal time-varying covariate, a binary treatment that reads its last value, and an event at each node, n = 2,000 | `risk_regimen[always @ t=5]` | the risk of the event by node 5 under treatment at every node | `cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's heads, five outer folds | 0.0015 to 0.0041 | 0.9440 | 1.0271 | **fail** |
| censored five-node survival law with three uniform baseline covariates, a normal time-varying covariate, a binary treatment that reads its last value, and an event at each node, n = 2,000 | `risk_regimen[never @ t=3]` | the risk of the event by node 3 under no treatment at any node | `cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's heads, five outer folds | -0.0038 to -0.0012 | 0.9570 | 1.0361 | pass |
| censored five-node survival law with three uniform baseline covariates, a normal time-varying covariate, a binary treatment that reads its last value, and an event at each node, n = 2,000 | `risk_regimen[never @ t=5]` | the risk of the event by node 5 under no treatment at any node | `cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's heads, five outer folds | -0.0046 to -0.0012 | 0.9400 | 0.9730 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | do the SE ratio and coverage of `JS` and of `KS` lie inside the calibration band at each target | `XS1` must cover below the band. `JI`, `JS0`, `JSm`, `JSn`, `XS2` and `XS3` are reported with no verdict |
| `standardized_bias` | does the 99% bias interval of `JS` and of `KS` lie inside 0.25 empirical SDs at each target | none; `XS1`'s calibration cells witness a wrong stack |

A red `JS` calibration row is read by `calibration_reading` and a red `JS` bias row by
`bias_reading`, both written by `tests/studies/deep_ltmle_stack_properties.py`. A red bias row
reads `remainder_limit` when `KS`'s bias row at that target passes and the paired `JS - KS`
interval lies wholly on the side of `JS`'s bias: the two arms fit the same draw with the same
network, so their difference is what estimating the mechanism adds.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `ate_t3__main_terms_library` | diagnostic | the risk difference by node 3: the stack with a main-terms quasibinomial recursion on the whole history (JSm) | reported with no verdict | coverage 0.9330 to 0.9531, SE ratio 1.0102 to 1.0752 | reported |
| `interval_calibration` | `ate_t3__network_initial` | diagnostic | the risk difference by node 3: the network's initial alone, with no stack (JI) | reported with no verdict | coverage 0.9333 to 0.9533, SE ratio 1.0108 to 1.0736 | reported |
| `interval_calibration` | `ate_t3__one_step_target_control` | diagnostic | the risk difference by node 3: control: each weight chosen against the network's own one-step target (XS3) | reported with no verdict; the design test gates its paired shift | coverage 0.9381 to 0.9574, SE ratio 1.0002 to 1.0632 | reported |
| `interval_calibration` | `ate_t3__previous_node_library` | diagnostic | the risk difference by node 3: the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set (JSn) | reported with no verdict | coverage 0.9396 to 0.9586, SE ratio 0.9975 to 1.0609 | reported |
| `interval_calibration` | `ate_t3__recursion_only` | diagnostic | the risk difference by node 3: the stack with the network's weight fixed at 0, the recursion alone with the network's mechanism (JS0) | reported with no verdict | coverage 0.9429 to 0.9614, SE ratio 0.9837 to 1.0451 | reported |
| `interval_calibration` | `ate_t3__shifted_read_control` | control | the risk difference by node 3: control: node t + 1's stacked initial read as node t's (XS1) | the coverage interval's upper end must lie below the calibration band | coverage 0.0078 to 0.0174, SE ratio 0.9931 to 1.0555 | pass |
| `interval_calibration` | `ate_t3__stacked_declared` | positive | the risk difference by node 3: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9399 to 0.9589, SE ratio 0.9691 to 1.0310 | pass |
| `interval_calibration` | `ate_t3__stacked_initial` | positive | the risk difference by node 3: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9609, SE ratio 0.9942 to 1.0558 | pass |
| `interval_calibration` | `ate_t3__worse_candidate_control` | diagnostic | the risk difference by node 3: control: each node's weight forced to the candidate of larger held-out risk (XS2) | reported with no verdict; the design test gates its paired shift | coverage 0.9420 to 0.9607, SE ratio 0.9866 to 1.0484 | reported |
| `interval_calibration` | `ate_t5__main_terms_library` | diagnostic | the risk difference by node 5: the stack with a main-terms quasibinomial recursion on the whole history (JSm) | reported with no verdict | coverage 0.9189 to 0.9410, SE ratio 1.0127 to 1.0765 | reported |
| `interval_calibration` | `ate_t5__network_initial` | diagnostic | the risk difference by node 5: the network's initial alone, with no stack (JI) | reported with no verdict | coverage 0.9174 to 0.9397, SE ratio 1.0105 to 1.0747 | reported |
| `interval_calibration` | `ate_t5__one_step_target_control` | diagnostic | the risk difference by node 5: control: each weight chosen against the network's own one-step target (XS3) | reported with no verdict; the design test gates its paired shift | coverage 0.9249 to 0.9462, SE ratio 1.0059 to 1.0708 | reported |
| `interval_calibration` | `ate_t5__previous_node_library` | diagnostic | the risk difference by node 5: the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set (JSn) | reported with no verdict | coverage 0.9300 to 0.9505, SE ratio 0.9987 to 1.0626 | reported |
| `interval_calibration` | `ate_t5__recursion_only` | diagnostic | the risk difference by node 5: the stack with the network's weight fixed at 0, the recursion alone with the network's mechanism (JS0) | reported with no verdict | coverage 0.9390 to 0.9581, SE ratio 0.9805 to 1.0456 | reported |
| `interval_calibration` | `ate_t5__shifted_read_control` | control | the risk difference by node 5: control: node t + 1's stacked initial read as node t's (XS1) | the coverage interval's upper end must lie below the calibration band | coverage 0 to 0.0015, SE ratio 1.1190 to 1.1936 | pass |
| `interval_calibration` | `ate_t5__stacked_declared` | positive | the risk difference by node 5: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9423 to 0.9609, SE ratio 0.9742 to 1.0364 | pass |
| `interval_calibration` | `ate_t5__stacked_initial` | positive | the risk difference by node 5: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9348 to 0.9546, SE ratio 0.9933 to 1.0593 | pass |
| `interval_calibration` | `ate_t5__worse_candidate_control` | diagnostic | the risk difference by node 5: control: each node's weight forced to the candidate of larger held-out risk (XS2) | reported with no verdict; the design test gates its paired shift | coverage 0.9324 to 0.9526, SE ratio 0.9854 to 1.0478 | reported |
| `interval_calibration` | `risk_always_t3__main_terms_library` | diagnostic | the always-treat risk by node 3: the stack with a main-terms quasibinomial recursion on the whole history (JSm) | reported with no verdict | coverage 0.9372 to 0.9566, SE ratio 1.0185 to 1.0810 | reported |
| `interval_calibration` | `risk_always_t3__network_initial` | diagnostic | the always-treat risk by node 3: the network's initial alone, with no stack (JI) | reported with no verdict | coverage 0.9375 to 0.9569, SE ratio 1.0179 to 1.0806 | reported |
| `interval_calibration` | `risk_always_t3__one_step_target_control` | diagnostic | the always-treat risk by node 3: control: each weight chosen against the network's own one-step target (XS3) | reported with no verdict; the design test gates its paired shift | coverage 0.9453 to 0.9634, SE ratio 1.0231 to 1.0854 | reported |
| `interval_calibration` | `risk_always_t3__previous_node_library` | diagnostic | the always-treat risk by node 3: the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set (JSn) | reported with no verdict | coverage 0.9517 to 0.9687, SE ratio 1.0280 to 1.0901 | reported |
| `interval_calibration` | `risk_always_t3__recursion_only` | diagnostic | the always-treat risk by node 3: the stack with the network's weight fixed at 0, the recursion alone with the network's mechanism (JS0) | reported with no verdict | coverage 0.9548 to 0.9712, SE ratio 1.0284 to 1.0911 | reported |
| `interval_calibration` | `risk_always_t3__shifted_read_control` | control | the always-treat risk by node 3: control: node t + 1's stacked initial read as node t's (XS1) | the coverage interval's upper end must lie below the calibration band | coverage 0 to 0.0015, SE ratio 0.8712 to 0.9269 | pass |
| `interval_calibration` | `risk_always_t3__stacked_declared` | positive | the always-treat risk by node 3: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9375 to 0.9569, SE ratio 0.9701 to 1.0309 | pass |
| `interval_calibration` | `risk_always_t3__stacked_initial` | positive | the always-treat risk by node 3: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9548 to 0.9712, SE ratio 1.0277 to 1.0903 | **fail** |
| `interval_calibration` | `risk_always_t3__worse_candidate_control` | diagnostic | the always-treat risk by node 3: control: each node's weight forced to the candidate of larger held-out risk (XS2) | reported with no verdict; the design test gates its paired shift | coverage 0.9466 to 0.9644, SE ratio 1.0095 to 1.0700 | reported |
| `interval_calibration` | `risk_always_t5__main_terms_library` | diagnostic | the always-treat risk by node 5: the stack with a main-terms quasibinomial recursion on the whole history (JSm) | reported with no verdict | coverage 0.9378 to 0.9571, SE ratio 1.0213 to 1.0842 | reported |
| `interval_calibration` | `risk_always_t5__network_initial` | diagnostic | the always-treat risk by node 5: the network's initial alone, with no stack (JI) | reported with no verdict | coverage 0.9369 to 0.9564, SE ratio 1.0191 to 1.0834 | reported |
| `interval_calibration` | `risk_always_t5__one_step_target_control` | diagnostic | the always-treat risk by node 5: control: each weight chosen against the network's own one-step target (XS3) | reported with no verdict; the design test gates its paired shift | coverage 0.9459 to 0.9639, SE ratio 1.0199 to 1.0844 | reported |
| `interval_calibration` | `risk_always_t5__previous_node_library` | diagnostic | the always-treat risk by node 5: the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set (JSn) | reported with no verdict | coverage 0.9508 to 0.9679, SE ratio 1.0225 to 1.0861 | reported |
| `interval_calibration` | `risk_always_t5__recursion_only` | diagnostic | the always-treat risk by node 5: the stack with the network's weight fixed at 0, the recursion alone with the network's mechanism (JS0) | reported with no verdict | coverage 0.9502 to 0.9674, SE ratio 1.0207 to 1.0834 | reported |
| `interval_calibration` | `risk_always_t5__shifted_read_control` | control | the always-treat risk by node 5: control: node t + 1's stacked initial read as node t's (XS1) | the coverage interval's upper end must lie below the calibration band | coverage 0 to 0.0015, SE ratio 0.9834 to 1.0445 | pass |
| `interval_calibration` | `risk_always_t5__stacked_declared` | positive | the always-treat risk by node 5: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9381 to 0.9574, SE ratio 0.9736 to 1.0328 | pass |
| `interval_calibration` | `risk_always_t5__stacked_initial` | positive | the always-treat risk by node 5: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9520 to 0.9689, SE ratio 1.0234 to 1.0858 | **fail** |
| `interval_calibration` | `risk_always_t5__worse_candidate_control` | diagnostic | the always-treat risk by node 5: control: each node's weight forced to the candidate of larger held-out risk (XS2) | reported with no verdict; the design test gates its paired shift | coverage 0.9453 to 0.9634, SE ratio 1.0063 to 1.0680 | reported |
| `interval_calibration` | `risk_never_t3__main_terms_library` | diagnostic | the never-treat risk by node 3: the stack with a main-terms quasibinomial recursion on the whole history (JSm) | reported with no verdict | coverage 0.9396 to 0.9586, SE ratio 1.0027 to 1.0664 | reported |
| `interval_calibration` | `risk_never_t3__network_initial` | diagnostic | the never-treat risk by node 3: the network's initial alone, with no stack (JI) | reported with no verdict | coverage 0.9390 to 0.9581, SE ratio 1.0023 to 1.0648 | reported |
| `interval_calibration` | `risk_never_t3__one_step_target_control` | diagnostic | the never-treat risk by node 3: control: each weight chosen against the network's own one-step target (XS3) | reported with no verdict; the design test gates its paired shift | coverage 0.9378 to 0.9571, SE ratio 0.9871 to 1.0489 | reported |
| `interval_calibration` | `risk_never_t3__previous_node_library` | diagnostic | the never-treat risk by node 3: the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set (JSn) | reported with no verdict | coverage 0.9372 to 0.9566, SE ratio 0.9784 to 1.0413 | reported |
| `interval_calibration` | `risk_never_t3__recursion_only` | diagnostic | the never-treat risk by node 3: the stack with the network's weight fixed at 0, the recursion alone with the network's mechanism (JS0) | reported with no verdict | coverage 0.9369 to 0.9564, SE ratio 0.9619 to 1.0219 | reported |
| `interval_calibration` | `risk_never_t3__shifted_read_control` | control | the never-treat risk by node 3: control: node t + 1's stacked initial read as node t's (XS1) | the coverage interval's upper end must lie below the calibration band | coverage 0 to 0.0015, SE ratio 1.2043 to 1.2800 | pass |
| `interval_calibration` | `risk_never_t3__stacked_declared` | positive | the never-treat risk by node 3: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9396 to 0.9586, SE ratio 0.9707 to 1.0305 | pass |
| `interval_calibration` | `risk_never_t3__stacked_initial` | positive | the never-treat risk by node 3: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9387 to 0.9579, SE ratio 0.9747 to 1.0366 | pass |
| `interval_calibration` | `risk_never_t3__worse_candidate_control` | diagnostic | the never-treat risk by node 3: control: each node's weight forced to the candidate of larger held-out risk (XS2) | reported with no verdict; the design test gates its paired shift | coverage 0.9375 to 0.9569, SE ratio 0.9728 to 1.0337 | reported |
| `interval_calibration` | `risk_never_t5__main_terms_library` | diagnostic | the never-treat risk by node 5: the stack with a main-terms quasibinomial recursion on the whole history (JSm) | reported with no verdict | coverage 0.9378 to 0.9571, SE ratio 0.9989 to 1.0608 | reported |
| `interval_calibration` | `risk_never_t5__network_initial` | diagnostic | the never-treat risk by node 5: the network's initial alone, with no stack (JI) | reported with no verdict | coverage 0.9369 to 0.9564, SE ratio 0.9978 to 1.0596 | reported |
| `interval_calibration` | `risk_never_t5__one_step_target_control` | diagnostic | the never-treat risk by node 5: control: each weight chosen against the network's own one-step target (XS3) | reported with no verdict; the design test gates its paired shift | coverage 0.9381 to 0.9574, SE ratio 0.9916 to 1.0518 | reported |
| `interval_calibration` | `risk_never_t5__previous_node_library` | diagnostic | the never-treat risk by node 5: the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set (JSn) | reported with no verdict | coverage 0.9396 to 0.9586, SE ratio 0.9785 to 1.0383 | reported |
| `interval_calibration` | `risk_never_t5__recursion_only` | diagnostic | the never-treat risk by node 5: the stack with the network's weight fixed at 0, the recursion alone with the network's mechanism (JS0) | reported with no verdict | coverage 0.9318 to 0.9520, SE ratio 0.9557 to 1.0145 | reported |
| `interval_calibration` | `risk_never_t5__shifted_read_control` | control | the never-treat risk by node 5: control: node t + 1's stacked initial read as node t's (XS1) | the coverage interval's upper end must lie below the calibration band | coverage 0 to 0.0015, SE ratio 1.3788 to 1.4715 | pass |
| `interval_calibration` | `risk_never_t5__stacked_declared` | positive | the never-treat risk by node 5: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9384 to 0.9576, SE ratio 0.9785 to 1.0388 | pass |
| `interval_calibration` | `risk_never_t5__stacked_initial` | positive | the never-treat risk by node 5: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9369 to 0.9564, SE ratio 0.9719 to 1.0317 | pass |
| `interval_calibration` | `risk_never_t5__worse_candidate_control` | diagnostic | the never-treat risk by node 5: control: each node's weight forced to the candidate of larger held-out risk (XS2) | reported with no verdict; the design test gates its paired shift | coverage 0.9384 to 0.9576, SE ratio 0.9693 to 1.0284 | reported |
| `standardized_bias` | `ate_t3__stacked_declared` | positive | the risk difference by node 3: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.000315 to 0.0013, margin 0.0048 | pass |
| `standardized_bias` | `ate_t3__stacked_initial` | positive | the risk difference by node 3: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | bias interval inside the equivalence margin of 0.25 empirical SDs | bias 0.0027 to 0.0043, margin 0.0049 | pass |
| `standardized_bias` | `ate_t5__stacked_declared` | positive | the risk difference by node 5: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.000971 to 0.0011, margin 0.0062 | pass |
| `standardized_bias` | `ate_t5__stacked_initial` | positive | the risk difference by node 5: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | bias interval inside the equivalence margin of 0.25 empirical SDs | bias 0.0044 to 0.0066, margin 0.0063 | **fail** |
| `standardized_bias` | `risk_always_t3__stacked_declared` | positive | the always-treat risk by node 3: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.000584 to 0.000375, margin 0.0028 | pass |
| `standardized_bias` | `risk_always_t3__stacked_initial` | positive | the always-treat risk by node 3: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | bias interval inside the equivalence margin of 0.25 empirical SDs | bias 0.000589 to 0.0016, margin 0.0029 | pass |
| `standardized_bias` | `risk_always_t5__stacked_declared` | positive | the always-treat risk by node 5: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.000875 to 0.000396, margin 0.0037 | pass |
| `standardized_bias` | `risk_always_t5__stacked_initial` | positive | the always-treat risk by node 5: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | bias interval inside the equivalence margin of 0.25 empirical SDs | bias 0.0017 to 0.0031, margin 0.0039 | pass |
| `standardized_bias` | `risk_never_t3__stacked_declared` | positive | the never-treat risk by node 3: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.0013 to 0.000072, margin 0.0040 | pass |
| `standardized_bias` | `risk_never_t3__stacked_initial` | positive | the never-treat risk by node 3: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.0031 to -0.0017, margin 0.0041 | pass |
| `standardized_bias` | `risk_never_t5__stacked_declared` | positive | the never-treat risk by node 5: the stacked fit with the true treatment and retention probabilities declared (KS), so the remainder is zero whatever the initial | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.0012 to 0.000539, margin 0.0051 | pass |
| `standardized_bias` | `risk_never_t5__stacked_initial` | positive | the never-treat risk by node 5: the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 recursion on (W, L_t), and the mechanism from the network's heads | bias interval inside the equivalence margin of 0.25 empirical SDs | bias -0.0040 to -0.0022, margin 0.0051 | pass |
<!-- /generated -->

## Result

The study registers under its declaration. Every `KS` row passes: the SE ratio reads 0.998 to
1.007, coverage 0.948 to 0.952, and the bias at most 0.038 SD. `XS1` covers at 0.000 to 0.012 on
every target, and every declared shift of `XS1` to `XS3` holds. So the stacked construction is
calibrated and unbiased under a known mechanism, and the controls show the instrument can see a
wrong stack.

`JS` passes four of six calibration rows and five of six bias rows. The three red rows have the
readings the declaration routes to a registration with stated limits.

| reading | value | source |
| --- | --- | --- |
| gated property cells passed | 27 of 30 | `properties.csv` |
| primary tests passed | 3 of 6 | `performance-tests.csv` |
| failed fits | 0 | `manifest.json` and the run log |
| `JS` calibration readings | `conservative` at both always-treat risks, `calibrated` elsewhere | `properties.csv`, `calibration_reading` |
| `JS` bias readings | `remainder_limit` at the risk difference by node 5, `within` elsewhere | `properties.csv`, `bias_reading` |

### Red cells of this study

Each red row has an owner in the [roadmap](../../roadmap.md#red-cell-owners) and a place in the
[red-cell ledger](red-cells.md). Both readings were declared before the run.

| owner | rows | reading |
| --- | --- | --- |
| `X94-stack-conservative-se` | `interval_calibration/risk_always_t3__stacked_initial` and `interval_calibration/risk_always_t5__stacked_initial` | `conservative`: SE ratio 1.058 (99% interval 1.028 to 1.090) and 1.053 (1.023 to 1.086), coverage 0.964 and 0.961. The same excess shows on `JS0` (1.058 and 1.051) and on every arm that estimates the mechanism, and not on `KS`, so it traces to the estimated mechanism |
| `X94-stack-learner-remainder` | `standardized_bias/ate_t5__stacked_initial`, and the primary rows of both risk differences and the always-treat risk by node 5 | `remainder_limit`: bias 0.218 SD. `KS`'s row passes on the same draws, and the paired `JS - KS` is 0.00541 (99% interval 0.00510 to 0.00572) against a bias of 0.00550. On 1,000 fits the three primary rows read 0.18 to 0.22 SD, and each 99% interval reaches past the margin. They borrow the property phase's basis: `KS` passes at `ate_t3`, `ate_t5` and `risk_always_t5`, and the paired `JS - KS` intervals are 0.00276 to 0.00322, 0.00510 to 0.00572 and 0.00247 to 0.00279 |

The bias is the learner remainder of `TDTransformer.full_path_ensemble()` as the stack selects it
with the degree-2 recursion, at n = 2,000 on this law. The stack still cuts the network's bias.
At the risk difference by node 5 the arms read, in SD: `JI` 0.52, `JSm` 0.51, `JSn` 0.28, `JS`
0.22 and `JS0` 0.02. These readings carry no verdict.

## Support label

The row `G68` of `cleverly._support_rows` covers `LTMLE(joint_learner=..., joint_initial="stack")`,
cross-fitted, on a censored five-node survival fit of static regimens. The key holds the options
`("joint_learner", "deep_ltmle")` and `("joint_initial", "stack")` and no network setting, so
another network or recursion library keeps the row. The row licenses the point estimate and the Wald
interval of the always and never risks and their difference at visits 3 to 5
([targets](../longitudinal-tmle.md#which-estimates-a-support-row-covers)), and its limits state the
conservative SE at the always-treat risks and the bias of the five-step risk difference.
`tests/studies/evidence/support_dispositions.py` holds the disposition of each red row.

A joint fit with the network's initial alone matches no row and stays `experimental`: the part (c)
study measured its interval as conservative beyond the band.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 2000 | observations per replication |
| `independent_tests_total` | 6 | parameter tests against the truth |
| `independent_tests_passed` | 3 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 30 | gated repeated-sampling property cells |
| `property_cells_passed` | 27 | cells whose own and family verdicts pass |
| `property_cells_reported` | 36 | cells reported and not gated |
| `subject_failures` | 0 | failed primary fits |
| `max_standardized_bias` | 0.2160 | largest absolute primary bias in error SDs |
| `min_coverage` | 0.9350 | lowest measured primary coverage |
| `min_se_ratio_ci_lower` | 0.9209 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.1216 | highest bootstrap primary SE-ratio endpoint |
| `properties[interval_calibration/risk_always_t3__stacked_initial]:se_ratio` | 1.0580 | `JS` SE ratio, always-treat risk by node 3 |
| `properties[interval_calibration/risk_always_t3__stacked_initial]:se_ratio_ci_lower` | 1.0277 | its interval, lower end |
| `properties[interval_calibration/risk_always_t3__stacked_initial]:se_ratio_ci_upper` | 1.0903 | its interval, upper end |
| `properties[interval_calibration/risk_always_t3__stacked_initial]:coverage` | 0.9636 | its coverage |
| `properties[interval_calibration/risk_always_t5__stacked_initial]:se_ratio` | 1.0533 | `JS` SE ratio, always-treat risk by node 5 |
| `properties[interval_calibration/risk_always_t5__stacked_initial]:se_ratio_ci_lower` | 1.0234 | its interval, lower end |
| `properties[interval_calibration/risk_always_t5__stacked_initial]:se_ratio_ci_upper` | 1.0858 | its interval, upper end |
| `properties[interval_calibration/risk_always_t5__stacked_initial]:coverage` | 0.9611 | its coverage |
| `properties[interval_calibration/risk_always_t3__stacked_declared]:se_ratio` | 0.9996 | `KS` SE ratio, always-treat risk by node 3 |
| `properties[interval_calibration/risk_always_t5__stacked_declared]:se_ratio` | 1.0023 | `KS` SE ratio, always-treat risk by node 5 |
| `properties[interval_calibration/risk_always_t3__recursion_only]:se_ratio` | 1.0583 | `JS0` SE ratio, always-treat risk by node 3 |
| `properties[interval_calibration/risk_always_t5__recursion_only]:se_ratio` | 1.0511 | `JS0` SE ratio, always-treat risk by node 5 |
| `properties[standardized_bias/ate_t5__stacked_initial]:standardized_bias` | 0.2177 | `JS` bias of the risk difference by node 5, in SDs |
| `properties[standardized_bias/ate_t5__stacked_initial]:bias` | 0.0055 | the same bias on the risk scale |
| `properties[standardized_bias/ate_t5__stacked_declared]:standardized_bias` | 0.0036 | `KS` bias at that target, in SDs |
| `properties[interval_calibration/ate_t5__network_initial]:standardized_bias` | 0.5237 | `JI` bias at that target, in SDs |
| `properties[interval_calibration/ate_t5__recursion_only]:standardized_bias` | 0.0235 | `JS0` bias at that target, in SDs |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:subject_failure_bound` | 0.0100 | the failed-fit bound of the committed run |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the family level of the rule |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:subject_failures_allowed` | 10 | `cleverly` fits a cell may lose |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations. No external comparison of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound. No external comparison of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound. No external comparison of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. No external comparison of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:type_i_ceiling` | 0.1000 | the rate a positive cell must bound and a control must exceed. No cell of this study reads it |

## Limitations

| limitation | what it means for use |
| --- | --- |
| No cross-implementation evidence | No maintained package fits a stacked Deep LTMLE initial. The row rests on accuracy against the truth, the true-mechanism arm and the controls |
| One law, one size, one network, one recursion | The study fits n = 2,000 on one censored five-node survival law, with five folds, `TDTransformer.full_path_ensemble()` and a degree-2 quasibinomial $S$ on the law's own Markov set. Neither the network nor $S$ is in the key, so another choice keeps the row and rests on the analyst's validation of the learners. `JSn` shows a library outside the Markov set: bias 0.28 SD at the risk difference by node 5 |
| A conservative interval at the always-treat risks | The SE runs about 5 to 6% above the spread of the estimates there (99% interval up to 9%), from the estimated mechanism. The interval over-covers slightly (0.961 to 0.964) |
| A learner-remainder bias | The bias runs about 0.15 to 0.22 SD at n = 2,000 on the always-treat risk by node 5 and both risk differences, from the network the stack selected. In the property phase the risk difference by node 5 reads 0.22 SD and the other targets 0.09 to 0.18 SD; in the primary phase the risk difference by node 3 reads 0.214 SD. The interval does not account for it |
| No theorem that the network meets the rate conditions | The interval rests on cross-fitting and the stated rate assumption. The study measures one network at one size and gives no rate |
| Static regimens and one cause | The study fits always and never treat with one event and censoring. Competing risks and a visit process stay refused on the joint path |

With the stacked initial fit the always-treated risk had SE ratio intervals of 1.0277 to 1.0903 at
visit 3 and 1.0234 to 1.0858 at visit 5.

In the `ate_t5__stacked_initial` bias check the upper limit for the always-minus-never risk
difference reached 0.0066 against a margin of 0.0063.

In the primary truth comparisons, the always versus never difference had bias intervals of
0.0026 to 0.0058 at visit 3 and 0.0036 to 0.0079 at visit 5. The always-treated risk at visit 5
had a bias interval of 0.0015 to 0.0041.

Measured on one censored five-node survival law at n = 2,000 with five outer folds, the
always-treat and never-treat regimens at horizons 3 and 5, the network
`TDTransformer.full_path_ensemble()` and a degree-2 quasibinomial recursion on the baseline and
the node's own covariate. The network and the recursion are the analyst's, and the study
validates the stacked construction, not either learner.

The interval is conservative at the always-treat risks: its standard error is about 5 to 6% above
the spread of the estimates (99% interval up to 9%), from the estimated mechanism. The same fits
with the true mechanism declared are calibrated.

The estimate carries a learner-remainder bias of about 0.15 to 0.22 empirical SDs on the
always-treat risk by node 5 and on both risk differences at n = 2,000, from the network the stack
selected, and the interval does not account for it. The fit with the true mechanism declared is
unbiased on the same draws.

The joint fit with only the network initial estimate falls outside this comparison.

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/deep_ltmle_stack/manifest.json)
records the seeds, the margins, the configuration, the twelve shards and their commit, the source
hashes and the result hashes. The [run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/deep_ltmle_stack/run.log)
records the runs. The [regeneration script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/deep_ltmle_stack/regenerate.py)
gives the sharded run form and `--merge`. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/deep_ltmle_stack/replicates.parquet)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/deep_ltmle_stack/properties.csv)
carry every published row.
