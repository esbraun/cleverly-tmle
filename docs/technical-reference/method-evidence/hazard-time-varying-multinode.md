# Covariates after baseline beside a treatment at several nodes on the hazard path

The interval for contrasts over several decisions changed. On the new
45,600 fits at `d1459992` all 93 gates passed and no fit failed. The old
calibration test applied to the reported interval fails for all three
contrasts below. In all, eight former checks fail on these same draws.
The new SE over SD, efficiency, slope and upper coverage
checks use the interval without the added variance.

A flagged contrast
reads `experimental`. Its reported interval is too long on average and has
no claim of calibrated length or coverage. The [limits of the 1.3
threshold](../inference.md#small-sample-scale) apply here.

Each visit-three comparison used 15,600 calibration fits of 2,000 subjects.
The length factor averages each fit's reported SE divided by its SE without
the addition. The limit applies to the upper 99% confidence bound on that mean.

| Contrast against never | Flagged | Reported coverage | Coverage when `supported` | Supported fits | Length factor (limit) | Reported SE over SD (old test) | SE over SD without addition (new test) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule | 63% | 0.984 | 0.961 | 5,768 | 1.387 (1.50) | 1.346 fail | 0.985 pass |
| Policy | 44% | 0.982 | 0.973 | 8,697 | 1.243 (1.35) | 1.179 fail | 0.968 pass |
| Cross-fitted policy | 48% | 0.987 | 0.979 | 8,142 | 1.268 (1.40) | 1.215 fail | 0.980 pass |

The reported band covered 0.947 of all draws and 0.946 of the 5,663 bands
labelled `supported`. Each conditional check requires at least 2,000 fits
and a 99% lower coverage bound of 0.92. The always versus never contrast
covered about 0.945 (0.94577) at 2,000 subjects. These averages do not
justify a one-sided reading after selection.

This study validates longitudinal TMLE with `survival_model="hazard"` and
`targeting="one_step"` when a binary treatment is decided at each of three nodes and a binary
covariate $L_k$ is measured before the treatment at every node after the first. Each regimen is
targeted by one backward pass. At each node the pass fluctuates the node's event hazard together
with a regression of the later events on the node's history, and it reads the hazard at the
observed history with only the current treatment set. The section on
[a treatment at several nodes with covariates after baseline](../longitudinal-tmle.md#a-treatment-at-several-nodes-with-covariates-after-baseline)
states the estimand, the slots and the exact-law evidence.

The 21 primary tests and 46 property rows with verdicts passed.
Nine comparisons with the iterated-mean fit are descriptive.

## The estimand and the law

For a regimen $r$ the target is $\psi_r(t) = E\,Q^r_1(H_1)$, the risk of an event by node $t$
when each node's treatment follows $r$. The regimens are always treating, never treating, a rule
(treat when $W_1 = 1$ at node 1 and when $L_k = +1$ after) and a known policy,
$q_1(1 \mid W_1) = 0.3 + 0.4\,[W_1 = 1]$ and
$q_k(1 \mid L_k, A_{k-1}) = 0.05 + 0.3\,[L_k = +1] + 0.6\,A_{k-1}$ after. A fit reports 21
estimates: each regimen's risk at each node and each of always, the rule and the policy against
never at each node. Identification needs sequential randomization of each $A_k$ given the
history, censoring at random given the history, and positivity of each regimen (Díaz, Williams,
Hoffman and Schenck 2023, Theorem 1).

$W_1 \in \{0, 1\}$ and $W_2 \in \{0, \dots, 3\}$ are independent and uniform. At node $k \ge 2$
the covariate $L_k$ is drawn first, logistic in $W_1$, $A_{k-1}$ and $L_{k-1}$. The treatment is
logistic in $W$ at node 1 and in $(W_1, A_{k-1}, L_k)$ after, dropout is logistic in
$(W, A_k, L_k)$, and the event hazard of a unit still followed is logistic in
$(k, W, A_{k-1}, A_k, L_k)$. The hazard reads the earlier treatment, so a slot that set it to
the current level, or read the treatment held from node 1, would miss. The law is Markov, so a
logistic regression on $(W_1, W_2, L_k, A_{k-1}, A_k)$ is a correctly specified hazard without
being saturated. Its coefficients are in `tests/studies/hazard_time_varying_multinode_law.py`.

| reading | value | requirement |
| --- | --- | --- |
| treatment probability, every node and history | 0.198 to 0.786 | within $[0.15, 0.85]$ |
| smallest cumulative mechanism over every treatment and covariate path | 0.0136 | above the default bound of 0.01 |
| event hazard, every node and history | 0.0033 to 0.940 | inside the fit's clip $[5 \times 10^{-4}, 0.9995]$ |
| smallest follower mass at node 3 | 0.072 (never) | at least 0.05 |

Every truth is an exact sum over the law's 928 support points, and every efficiency bound is
the exact standard deviation of the efficient influence function over the same support. Neither
calls the estimator. `tests/unit/test_hazard_time_varying_multinode_study_design.py` checks the
truths against an independent forward sum over every path to $10^{-14}$. It also checks that
the exact-sample fit with the true learners returns every truth within $10^{-8}$, and that its
influence curve is the efficient influence function.

The pilot's `ic_gap` label reads each fit's influence curve against the exact efficient influence
function. Over the two fit labels, the median gap of five fits at n = 2,000 runs from 0.087
(`crossfit` risk) to 0.133 (`crossfit` policy), against a bound of 0.3. At n = 20,000 the gap lies
between 0.022 and 0.041, against a bound of 0.1, and between 0.20 and 0.35 times its median at
n = 2,000, against the halving rule's 0.5. At n = 40,000 each fit's influence-curve SD is between
0.932 (`crossfit` policy) and 1.019 (`multinode` policy) times the efficiency bound. One fit's
ratio has a sampling SD of about $\sqrt{(\kappa - 1)/(4n)}$, with $\kappa$ the kurtosis of the
efficient influence function, and each reading lies within three of those SDs: 0.18 on the policy
arms, 0.09 to 0.12 on the rest.

| cell | estimand, by node 3 | truth | efficiency bound | kurtosis $\kappa$ of the influence function |
| --- | --- | --- | --- | --- |
| `multinode_contrast` | always minus never | -0.7276 | 1.040 | 195 |
| `multinode_rule` | the rule minus never | -0.3192 | 1.019 | 142 |
| `multinode_policy` | the policy minus never | -0.3370 | 0.597 | 599 |
| `multinode_risk` | always | 0.1290 | 0.748 | 242 |

The influence functions are heavy-tailed: a unit that follows a rarely followed path carries a
large inverse-probability weight. The policy's $\kappa$ of 599 compares with 7 to 17 on the arms of
[the study with one baseline treatment](hazard-time-varying.md).

## The fits

`multinode` fits in sample and is the primary scenario. `crossfit` fits the same law with five
outer folds and carries calibration cells only, since a five-fold fit predicts each support
point out of fold and has no exact-sample limit. The correct hazard learner is the logistic
regression above. The correct continuation learner is the weighted cell mean over every column
of the continuation design but the earlier covariates. The correct treatment and dropout
learners are logistic in their parents. Each wrong learner drops $L_k$. The configurations
combine them.

| configuration | hazard | continuation | mechanism |
| --- | --- | --- | --- |
| `both_correct` | correct | correct | correct |
| `outcome_correct` | correct | correct | without $L_k$ |
| `mechanism_correct` | without $L$ | without $L$ | correct |
| `continuation_wrong` | correct | without $L$ | correct |
| `both_wrong` | without $L$ | without $L$ | without $L_k$ |

No maintained package targets discrete-time hazards with covariates after baseline by a
backward pass. R `ltmle` and `lmtp` estimate the same estimand by the iterated-mean algorithm,
which the in-package iterated-mean fit already ties to `ltmle` in `canonical-ltmle-survival`.
The study names no comparator, so no canonical implementation is compared.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[always vs never @ t=1]` | the risk by node 1 under treatment at every node minus the risk under no treatment | `cleverly` | -0.000599 to 0.0010 | 0.9508 | 0.9957 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[always vs never @ t=2]` | the risk by node 2 under treatment at every node minus the risk under no treatment | `cleverly` | -0.000787 to 0.0015 | 0.9479 | 0.9836 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[always vs never @ t=3]` | the risk by node 3 under treatment at every node minus the risk under no treatment | `cleverly` | -0.000547 to 0.0019 | 0.9558 | 1.0025 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[policy vs never @ t=1]` | the risk by node 1 under the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1) minus the risk under no treatment | `cleverly` | -0.000344 to 0.000598 | 0.9467 | 0.9913 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[policy vs never @ t=2]` | the risk by node 2 under the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1) minus the risk under no treatment | `cleverly` | -0.000470 to 0.0010 | 0.9529 | 0.9732 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[policy vs never @ t=3]` | the risk by node 3 under the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1) minus the risk under no treatment | `cleverly` | -0.000295 to 0.0011 | 0.9542 | 0.9776 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[rule vs never @ t=1]` | the risk by node 1 under the known rule that treats at node 1 when W1 = 1 and later when the covariate is high minus the risk under no treatment | `cleverly` | -0.000484 to 0.000804 | 0.9504 | 0.9887 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[rule vs never @ t=2]` | the risk by node 2 under the known rule that treats at node 1 when W1 = 1 and later when the covariate is high minus the risk under no treatment | `cleverly` | -0.000900 to 0.0013 | 0.9496 | 0.9659 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `ate_regimen[rule vs never @ t=3]` | the risk by node 3 under the known rule that treats at node 1 when W1 = 1 and later when the covariate is high minus the risk under no treatment | `cleverly` | -0.000929 to 0.0015 | 0.9504 | 0.9800 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[always @ t=1]` | the risk of the event by node 1 under treatment at every node | `cleverly` | -0.000279 to 0.000356 | 0.9483 | 0.9866 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[always @ t=2]` | the risk of the event by node 2 under treatment at every node | `cleverly` | -0.000344 to 0.000617 | 0.9508 | 1.0050 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[always @ t=3]` | the risk of the event by node 3 under treatment at every node | `cleverly` | -0.000722 to 0.0010 | 0.9483 | 1.0019 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[never @ t=1]` | the risk of the event by node 1 under no treatment at any node | `cleverly` | -0.000922 to 0.000576 | 0.9483 | 0.9939 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[never @ t=2]` | the risk of the event by node 2 under no treatment at any node | `cleverly` | -0.0013 to 0.000822 | 0.9483 | 0.9766 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[never @ t=3]` | the risk of the event by node 3 under no treatment at any node | `cleverly` | -0.0014 to 0.000335 | 0.9463 | 0.9815 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[policy @ t=1]` | the risk of the event by node 1 under the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1) | `cleverly` | -0.000452 to 0.000360 | 0.9521 | 0.9970 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[policy @ t=2]` | the risk of the event by node 2 under the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1) | `cleverly` | -0.000492 to 0.000584 | 0.9525 | 0.9940 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[policy @ t=3]` | the risk of the event by node 3 under the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1) | `cleverly` | -0.000674 to 0.000456 | 0.9525 | 0.9998 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[rule @ t=1]` | the risk of the event by node 1 under the known rule that treats at node 1 when W1 = 1 and later when the covariate is high | `cleverly` | -0.000532 to 0.000506 | 0.9492 | 1.0002 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[rule @ t=2]` | the risk of the event by node 2 under the known rule that treats at node 1 when W1 = 1 and later when the covariate is high | `cleverly` | -0.000805 to 0.000800 | 0.9504 | 0.9893 | pass |
| three nodes, one cause, two baseline covariates, a binary covariate before the treatment at nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard that read the covariate and the last two arms | `risk_regimen[rule @ t=3]` | the risk of the event by node 3 under the known rule that treats at node 1 when W1 = 1 and later when the covariate is high | `cleverly` | -0.0013 to 0.000832 | 0.9487 | 0.9892 | pass |
<!-- /generated -->

The primary rows draw 2,400 samples of 2,000 rows from law (M) and report all 21 risks and
contrasts of the `multinode` fit. The shared primary rule (`repeated_sizing.primary_replicates`)
sets that count from the committed `multinode` calibration pilot, and at that pilot it gives
2,400.

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `double_robustness` | `multinode_contrast__both_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: correct logistic hazard, treatment and censoring learners and the correct cell-mean continuation | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000566 to 0.0029, margin 0.0057, SE ratio 1.0023 | pass |
| `double_robustness` | `multinode_contrast__both_wrong` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: hazard, continuation, treatment and censoring learners that all omit the covariate | bias interval must fall entirely outside the margin, with the reported standard error still on the scale of the empirical spread | bias 0.1616 to 0.1665, margin 0.0082, SE ratio 1.0170 | pass |
| `double_robustness` | `multinode_contrast__continuation_wrong` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: a correct hazard, treatment and censoring learners with a continuation that omits the earlier covariates; it witnesses the covariate term of the panel | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0023 to 0.0012, margin 0.0059, SE ratio 0.9633 | pass |
| `double_robustness` | `multinode_contrast__mechanism_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: a hazard and continuation that omit the covariate, with correct treatment and censoring learners | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000948 to 0.0028, margin 0.0063, SE ratio 1.0368 | pass |
| `double_robustness` | `multinode_contrast__outcome_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: a correct hazard and continuation with treatment and censoring learners that omit the covariate | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0019 to 0.0040, margin 0.0055, SE ratio 1.4135 | pass |
| `double_robustness` | `multinode_policy__both_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: correct logistic hazard, treatment and censoring learners and the correct cell-mean continuation | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000725 to 0.0012, margin 0.0033, SE ratio 0.9991 | pass |
| `double_robustness` | `multinode_policy__continuation_wrong` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: a correct hazard, treatment and censoring learners with a continuation that omits the earlier covariates; it witnesses the covariate term of the panel | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0014 to 0.000611, margin 0.0033, SE ratio 0.9761 | pass |
| `double_robustness` | `multinode_policy__mechanism_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: a hazard and continuation that omit the covariate, with correct treatment and censoring learners | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.000266 to 0.0020, margin 0.0039, SE ratio 1.0020 | pass |
| `double_robustness` | `multinode_policy__outcome_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: a correct hazard and continuation with treatment and censoring learners that omit the covariate | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0015 to 0.0027, margin 0.0031, SE ratio 1.4500 | pass |
| `double_robustness` | `multinode_policy__outcome_correct_untargeted` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the backward plug-in, with every targeting step removed, of a correct hazard and continuation with treatment and censoring learners that omit the covariate, on draws of 8,000 rows in place of 2,000; it carries the regimen's slots, which targeting would repair | bias interval inside the equivalence margin | bias -0.000125 to 0.000573, margin 0.0012, SE ratio 1.9446 | pass |
| `double_robustness` | `multinode_rule__both_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known rule against never by node 3: correct logistic hazard, treatment and censoring learners and the correct cell-mean continuation | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias -0.0013 to 0.0020, margin 0.0055, SE ratio 1.0241 | pass |
| `double_robustness` | `multinode_rule__outcome_correct` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known rule against never by node 3: a correct hazard and continuation with treatment and censoring learners that omit the covariate | bias interval inside the equivalence margin, with the reported standard error on the scale of the empirical spread | bias 0.0022 to 0.0044, margin 0.0056, SE ratio 1.6981 | pass |
| `double_robustness` | `multinode_rule__outcome_correct_untargeted` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known rule against never by node 3: the backward plug-in, with every targeting step removed, of a correct hazard and continuation with treatment and censoring learners that omit the covariate, on draws of 8,000 rows in place of 2,000; it carries the regimen's slots, which targeting would repair | bias interval inside the equivalence margin | bias -0.000198 to 0.000904, margin 0.0018, SE ratio 2.5726 | pass |
| `interval_calibration` | `crossfit_contrast__correctly_specified` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, five outer folds, n = 2,000, the risk difference of treating at every node against never by node 3: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9433 to 0.9525, SE ratio 0.9773 to 1.0065, empirical efficiency ratio 1.0002 to 1.0301, reported efficiency ratio 1.0037 to 1.0100 | pass |
| `interval_calibration` | `crossfit_contrast__noise_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, five outer folds, n = 2,000, the risk difference of treating at every node against never by node 3: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8226 to 0.8381, SE ratio 0.7009 to 0.7216, empirical efficiency ratio 1.3951 to 1.4367, reported efficiency ratio 1.0039 to 1.0100 | pass |
| `interval_calibration` | `crossfit_contrast__shrunken_se_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, five outer folds, n = 2,000, the risk difference of treating at every node against never by node 3: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8163 to 0.8321, SE ratio 0.6841 to 0.7047, empirical efficiency ratio 1.0000 to 1.0305, reported efficiency ratio 0.7026 to 0.7070 | pass |
| `interval_calibration` | `crossfit_policy__correctly_specified` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, five outer folds, n = 2,000, the risk difference of the known policy against never by node 3: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9520 to 0.9605, SE ratio 0.9651 to 0.9943, empirical efficiency ratio 0.9989 to 1.0311, reported efficiency ratio 0.9898 to 0.9987 | pass |
| `interval_calibration` | `crossfit_policy__noise_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, five outer folds, n = 2,000, the risk difference of the known policy against never by node 3: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8148 to 0.8306, SE ratio 0.6862 to 0.7066, empirical efficiency ratio 1.4071 to 1.4496, reported efficiency ratio 0.9896 to 0.9987 | pass |
| `interval_calibration` | `crossfit_policy__shrunken_se_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, five outer folds, n = 2,000, the risk difference of the known policy against never by node 3: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8157 to 0.8314, SE ratio 0.6760 to 0.6960, empirical efficiency ratio 0.9989 to 1.0306, reported efficiency ratio 0.6928 to 0.6991 | pass |
| `interval_calibration` | `multinode_contrast__correctly_specified` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9409 to 0.9503, SE ratio 0.9679 to 0.9968, empirical efficiency ratio 0.9931 to 1.0233, reported efficiency ratio 0.9873 to 0.9933 | pass |
| `interval_calibration` | `multinode_contrast__noise_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8170 to 0.8327, SE ratio 0.6872 to 0.7079, empirical efficiency ratio 1.3984 to 1.4412, reported efficiency ratio 0.9873 to 0.9932 | pass |
| `interval_calibration` | `multinode_contrast__shrunken_se_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8121 to 0.8280, SE ratio 0.6775 to 0.6978, empirical efficiency ratio 0.9931 to 1.0236, reported efficiency ratio 0.6911 to 0.6952 | pass |
| `interval_calibration` | `multinode_policy__correctly_specified` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9487 to 0.9575, SE ratio 0.9535 to 0.9822, empirical efficiency ratio 0.9932 to 1.0250, reported efficiency ratio 0.9722 to 0.9807 | pass |
| `interval_calibration` | `multinode_policy__noise_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8048 to 0.8209, SE ratio 0.6762 to 0.6965, empirical efficiency ratio 1.4019 to 1.4435, reported efficiency ratio 0.9720 to 0.9805 | pass |
| `interval_calibration` | `multinode_policy__shrunken_se_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8099 to 0.8258, SE ratio 0.6674 to 0.6875, empirical efficiency ratio 0.9931 to 1.0257, reported efficiency ratio 0.6804 to 0.6865 | pass |
| `interval_calibration` | `multinode_risk__correctly_specified` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk under treatment at every node by node 3: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9395 to 0.9490, SE ratio 0.9656 to 0.9945, empirical efficiency ratio 0.9932 to 1.0232, reported efficiency ratio 0.9847 to 0.9917 | pass |
| `interval_calibration` | `multinode_risk__noise_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk under treatment at every node by node 3: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8091 to 0.8251, SE ratio 0.6830 to 0.7031, empirical efficiency ratio 1.4061 to 1.4469, reported efficiency ratio 0.9849 to 0.9916 | pass |
| `interval_calibration` | `multinode_risk__shrunken_se_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk under treatment at every node by node 3: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8099 to 0.8259, SE ratio 0.6762 to 0.6964, empirical efficiency ratio 0.9929 to 1.0232, reported efficiency ratio 0.6893 to 0.6941 | pass |
| `interval_calibration` | `multinode_rule__correctly_specified` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known rule against never by node 3: both nuisances are correctly specified with an independently computed efficiency bound | SE ratio and coverage intervals both inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9473 to 0.9562, SE ratio 0.9707 to 0.9998, empirical efficiency ratio 0.9929 to 1.0226, reported efficiency ratio 0.9903 to 0.9950 | pass |
| `interval_calibration` | `multinode_rule__noise_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known rule against never by node 3: one efficiency-bound unit of independent noise is added to each estimate | the empirical efficiency ratio must rise above the band | coverage 0.8198 to 0.8354, SE ratio 0.6866 to 0.7071, empirical efficiency ratio 1.4039 to 1.4457, reported efficiency ratio 0.9903 to 0.9950 | pass |
| `interval_calibration` | `multinode_rule__shrunken_se_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known rule against never by node 3: the reported standard errors are multiplied by a declared factor below one | the SE-ratio interval must fall below the calibration band | coverage 0.8164 to 0.8321, SE ratio 0.6797 to 0.6995, empirical efficiency ratio 0.9931 to 1.0223, reported efficiency ratio 0.6932 to 0.6965 | pass |
| `iterated_mean_difference` | `multinode__iterated_curve_decrease` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, beside the iterated-mean fit of the same regimens on the same draw: the largest decrease of the iterated-mean risk curve of either arm between consecutive visits | no verdict; the share of draws whose curve decreases somewhere is reported | decreasing share 0, 99% interval 0 to 0.0066 | reported |
| `iterated_mean_difference` | `multinode_contrast__hazard_fit` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the hazard fit of the plans, against the exact value | no verdict; coverage and SE ratio are reported beside the iterated-mean fit's | coverage 0.9179 to 0.9616, SE ratio 0.9532 | reported |
| `iterated_mean_difference` | `multinode_contrast__isotonic_difference` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the hazard estimate minus the isotonic iterated-mean estimate of the same plans on the same draw | no verdict; the SD of the difference over the efficiency-bound standard error is reported | paired SD over bound 0.3865, mean difference -0.0054 to -0.0037 | reported |
| `iterated_mean_difference` | `multinode_contrast__iterated_fit` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the iterated-mean fit of the same plans on the same draw, against the exact value | no verdict; coverage and SE ratio are reported beside the hazard fit's | coverage 0.8738 to 0.9288, SE ratio 0.8684 | reported |
| `iterated_mean_difference` | `multinode_contrast__paired_difference` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the hazard estimate minus the iterated-mean estimate of the same plans on the same draw | no verdict; the SD of the difference over the efficiency-bound standard error is reported | paired SD over bound 0.3865, mean difference -0.0054 to -0.0037 | reported |
| `iterated_mean_difference` | `multinode_policy__hazard_fit` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the hazard fit of the plans, against the exact value | no verdict; coverage and SE ratio are reported beside the iterated-mean fit's | coverage 0.9282 to 0.9688, SE ratio 0.9504 | reported |
| `iterated_mean_difference` | `multinode_policy__isotonic_difference` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the hazard estimate minus the isotonic iterated-mean estimate of the same plans on the same draw | no verdict; the SD of the difference over the efficiency-bound standard error is reported | paired SD over bound 0.4719, mean difference -0.0040 to -0.0028 | reported |
| `iterated_mean_difference` | `multinode_policy__iterated_fit` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the iterated-mean fit of the same plans on the same draw, against the exact value | no verdict; coverage and SE ratio are reported beside the hazard fit's | coverage 0.9252 to 0.9667, SE ratio 1.0776 | reported |
| `iterated_mean_difference` | `multinode_policy__paired_difference` | diagnostic | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the hazard estimate minus the iterated-mean estimate of the same plans on the same draw | no verdict; the SD of the difference over the efficiency-bound standard error is reported | paired SD over bound 0.4719, mean difference -0.0040 to -0.0028 | reported |
| `power` | `multinode_contrast__alternative` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the same test applied to a law with a real effect | rejection lower bound clears the minimum power | rejection 1, 0.9997 to 1 | pass |
| `root_n_and_efficiency` | `multinode_contrast__n_1000` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: bias, coverage and SE calibration at n = 1,000, a rate rung that carries no claim | coverage interval lies below nominal or clears the declared floor | bias 0.0020, coverage 0.9238 to 0.9657, SE ratio 0.9704 | pass |
| `root_n_and_efficiency` | `multinode_contrast__n_2000` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.000573, coverage 0.9356 to 0.9737, SE ratio 1.0110 | pass |
| `root_n_and_efficiency` | `multinode_contrast__n_8000` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.000544, coverage 0.9150 to 0.9596, SE ratio 0.9604 | pass |
| `root_n_and_efficiency` | `multinode_policy__n_1000` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: bias, coverage and SE calibration at n = 1,000, a rate rung that carries no claim | coverage interval lies below nominal or clears the declared floor | bias 0.000494, coverage 0.9223 to 0.9647, SE ratio 0.9463 | pass |
| `root_n_and_efficiency` | `multinode_policy__n_2000` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: bias, coverage and SE calibration at n = 2,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.000455, coverage 0.9477 to 0.9815, SE ratio 0.9911 | pass |
| `root_n_and_efficiency` | `multinode_policy__n_8000` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: bias, coverage and SE calibration at n = 8,000 | bias inside the margin, coverage clears the floor, SE ratio inside the sanity band | bias 0.000211, coverage 0.9297 to 0.9698, SE ratio 0.9679 | pass |
| `root_n_rate` | `multinode_contrast__empirical_sd` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5269 to -0.4421 | pass |
| `root_n_rate` | `multinode_contrast__reported_se` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.5018 to -0.4855 | pass |
| `root_n_rate` | `multinode_policy__empirical_sd` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: log empirical spread of the estimates regressed on log n across three sizes | slope interval inside the root-n band and excluding -1/4 | slope -0.5306 to -0.4434 | pass |
| `root_n_rate` | `multinode_policy__reported_se` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of the known policy against never by node 3: the same regression applied to the mean reported standard error | slope interval inside the root-n band and excluding -1/4 | slope -0.4910 to -0.4696 | pass |
| `simultaneous_coverage` | `multinode_curve__pointwise_joint_control` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, every risk and risk difference of every regimen read as one joint set: the pointwise 95% intervals of the same fits, read jointly | joint coverage upper endpoint must fall below the nominal rate | joint coverage 0.5592 to 0.5797 | pass |
| `simultaneous_coverage` | `multinode_curve__simultaneous_band` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, every risk and risk difference of every regimen read as one joint set: the max-t multiplier band over every estimand the law reports, from the same-row centered influence curves | joint coverage interval inside the calibration coverage band | joint coverage 0.9379 to 0.9475 | pass |
| `targeting_necessity` | `multinode_contrast__targeted` | positive | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the estimator with a hazard and continuation that omit the covariate and correct treatment and censoring learners, so targeting does all the adjusting | bias interval inside the equivalence margin | bias -0.000948 to 0.0028, margin 0.0063 | pass |
| `targeting_necessity` | `multinode_contrast__untargeted` | control | the three-node law with a binary covariate before the treatment at nodes 2 and 3, n = 2,000, the risk difference of treating at every node against never by node 3: the same fit's backward plug-in with every targeting step removed | bias interval must fall entirely outside the margin | bias 0.1772 to 0.1808, margin 0.0060 | pass |
<!-- /generated -->

| family | cells | replicates and n | what fails it |
| --- | --- | --- | --- |
| `interval_calibration` | six arms (`multinode` contrast, rule, policy and risk; `crossfit` contrast and policy), each with the shrunken-SE and noise controls, which must fail | 15,600 per fit label at n = 2,000 | an SE ratio or coverage interval outside its band, or an efficiency ratio outside its band |
| `double_robustness` | the contrast under all five configurations, `both_wrong` as the control; the rule under `both_correct` and `outcome_correct`; the policy under every configuration but `both_wrong` | at n = 2,000: 2,800 for `outcome_correct`, 1,200 for each other configuration | a positive bias interval outside the margin, or a `both_wrong` interval inside it |
| `double_robustness`, untargeted | the untargeted rule and policy contrasts of `outcome_correct` draws of their own | 1,200 at n = 8,000 | a bias interval outside the margin |
| `targeting_necessity` | the targeted and the untargeted contrast of the `mechanism_correct` draws | the robustness fits | the targeted bias outside the margin, or the plug-in inside it |
| `root_n_and_efficiency`, `root_n_rate` | the contrast and the policy at n = 1,000, 2,000 and 8,000; the n = 1,000 rung carries no claim | 800 at each n | the shared root-n rules at n = 2,000 and 8,000, and the rate across all three |
| `power` | the contrast against zero | the `multinode` calibration fits | a rejection lower bound below the minimum power |
| `simultaneous_coverage` | the band over the 21 estimates and its pointwise control | the `multinode` calibration fits | joint coverage outside the calibration band |
| every family | `nonconverged_fits`: the fits that stopped short of `tol` with a final relative score at or below $10^{-6}$, beside each cell's count of unexpected warnings | as the cell | a non-converged fit above $10^{-6}$ is a lost replicate under the 0.01 failure bound; more than 1% non-converged fits makes the cell a defect suspect |
| `iterated_mean_difference` | the in-package iterated-mean TMLE without and with `isotonic=True`, each fit against the truth, their paired difference from the hazard fit, and the largest decrease of the iterated-mean curve | 800 at n = 2,000 | nothing: the family is reported with no verdict |

All kept fits converged to `tol` = $10^{-10}$. The rows record unexpected
warnings even on converged fits. The necessity cells use the `mechanism_correct`
robustness fits. Power and joint coverage use the calibration fits.
Pointwise intervals without added variance covered all 21 estimates in
56.9% of draws. The corresponding band covered in 94.3%.

Applying the old tests to the reported intervals on these draws would also
fail both primary rule and policy contrasts, the shrunken-SE control for the
rule, the policy rung at 2,000 and the slope of the policy SE. The smallest
rung is informative only. With 800 complete fits its coverage resolution
check cannot fail.

### Agreement with the iterated-mean fit

On 800 paired draws the SD of the difference divided by the efficiency-bound
standard error was 0.386 for the contrast and 0.472 for the policy. These
comparisons have no pass threshold.

## Conditional readings and interval checks

<!-- generated: intervals -->
The conditional estimates describe selected fits. A missing reading (n/a) has no applicable sample or limit. The two flagged columns give coverage before and after the addition.

| Contrast | Withheld or lost | Flagged share | Supported fits | SE / SD | SE / RMSE | Shift / SD | Below | Above | Flagged before | Flagged after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `primary-multinode__ate_regimen[always vs never @ t=1]` | 0 | 0 | 2400 | 0.9957 | 0.9958 | 0.0137 | 0.0304 | 0.0187 | n/a | n/a |
| `primary-multinode__ate_regimen[always vs never @ t=2]` | 0 | 0 | 2387 | 0.9843 | 0.9843 | 0.0188 | 0.0268 | 0.0256 | n/a | n/a |
| `primary-multinode__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 2400 | 0.9913 | 0.9914 | 0.0142 | 0.0358 | 0.0175 | n/a | n/a |
| `primary-multinode__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 2400 | 0.9732 | 0.9732 | 0.0193 | 0.0196 | 0.0275 | n/a | n/a |
| `primary-multinode__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 2400 | 0.9887 | 0.9889 | 0.0131 | 0.0300 | 0.0196 | n/a | n/a |
| `primary-multinode__ate_regimen[rule vs never @ t=2]` | 0 | 0.000417 | 2399 | 0.9659 | 0.9660 | 0.0108 | 0.0254 | 0.0250 | 1 | 1 |
| `primary_contrast` | 0 | 0 | 2391 | 1.0077 | 1.0072 | 0.0353 | 0.0213 | 0.0217 | n/a | n/a |
| `primary_policy` | 0 | 0.4442 | 1328 | 1.0763 | 1.0089 | 0.3728 | 0.0203 | 0.0105 | 0.9353 | 0.9934 |
| `primary_rule` | 0 | 0.6288 | 891 | 1.0412 | 0.9630 | 0.4126 | 0.0314 | 0.0067 | 0.9437 | 0.9967 |
| `interval_calibration-multinode__ate_regimen[always vs never @ t=1]` | 0 | 0 | 15600 | 1.0046 | 1.0046 | -0.0011 | 0.0249 | 0.0227 | n/a | n/a |
| `interval_calibration-multinode__ate_regimen[always vs never @ t=2]` | 0 | 0 | 15497 | 0.9983 | 0.9983 | 0.0061 | 0.0253 | 0.0257 | n/a | n/a |
| `interval_calibration-multinode__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 15600 | 1.0028 | 1.0028 | -0.0019 | 0.0249 | 0.0222 | n/a | n/a |
| `interval_calibration-multinode__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 15600 | 0.9964 | 0.9964 | 0.0036 | 0.0186 | 0.0287 | n/a | n/a |
| `interval_calibration-multinode__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 15600 | 1.0027 | 1.0028 | -0.0025 | 0.0258 | 0.0215 | n/a | n/a |
| `interval_calibration-multinode__ate_regimen[rule vs never @ t=2]` | 0 | 0.000321 | 15595 | 0.9965 | 0.9965 | 0.000991 | 0.0212 | 0.0265 | 1 | 1 |
| `multinode_contrast` | 0 | 0 | 15507 | 0.9874 | 0.9869 | 0.0347 | 0.0272 | 0.0253 | n/a | n/a |
| `multinode_policy` | 0 | 0.4393 | 8697 | 1.0737 | 1.0044 | 0.3779 | 0.0200 | 0.0074 | 0.9288 | 0.9945 |
| `multinode_rule` | 0 | 0.6296 | 5768 | 1.0738 | 0.9918 | 0.4151 | 0.0312 | 0.0075 | 0.9463 | 0.9980 |
| `crossfit_contrast` | 0 | 0 | 15599 | 0.9918 | 0.9918 | -0.000450 | 0.0228 | 0.0292 | n/a | n/a |
| `crossfit_policy` | 0 | 0.4781 | 8142 | 1.0982 | 1.0206 | 0.3974 | 0.0156 | 0.0054 | 0.9318 | 0.9956 |
| `crossfit_rule` | 0 | 0.6912 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9496 | 0.9976 |
| `interval_calibration-crossfit__ate_regimen[always vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `interval_calibration-crossfit__ate_regimen[always vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `interval_calibration-crossfit__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `interval_calibration-crossfit__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `interval_calibration-crossfit__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `interval_calibration-crossfit__ate_regimen[rule vs never @ t=2]` | 0 | 0.0012 | 0 | n/a | n/a | n/a | n/a | n/a | 0.8421 | 0.8947 |
| `double_robustness-both_correct__ate_regimen[always vs never @ t=1]` | 0 | 0 | 1200 | 1.0326 | 1.0329 | 0.0135 | 0.0317 | 0.0192 | n/a | n/a |
| `double_robustness-both_correct__ate_regimen[always vs never @ t=2]` | 0 | 0 | 1187 | 0.9943 | 0.9934 | 0.0520 | 0.0312 | 0.0219 | n/a | n/a |
| `double_robustness-both_correct__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 1200 | 1.0266 | 1.0268 | 0.0220 | 0.0342 | 0.0133 | n/a | n/a |
| `double_robustness-both_correct__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 1200 | 0.9898 | 0.9891 | 0.0462 | 0.0217 | 0.0267 | n/a | n/a |
| `double_robustness-both_correct__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 1200 | 1.0211 | 1.0211 | 0.0273 | 0.0317 | 0.0158 | n/a | n/a |
| `double_robustness-both_correct__ate_regimen[rule vs never @ t=2]` | 0 | 0.0033 | 1196 | 1.0037 | 1.0029 | 0.0492 | 0.0251 | 0.0209 | 0.2500 | 0.5000 |
| `double_robustness-both_correct__multinode_contrast` | 0 | 0 | 1193 | 1.0126 | 1.0111 | 0.0610 | 0.0344 | 0.0218 | n/a | n/a |
| `double_robustness-both_correct__multinode_policy` | 0 | 0.4475 | 662 | 1.1035 | 1.0365 | 0.3672 | 0.0166 | 0.0060 | 0.9348 | 0.9944 |
| `double_robustness-both_correct__multinode_rule` | 0 | 0.6342 | 439 | 1.1903 | 1.0818 | 0.4616 | 0.0114 | 0 | 0.9396 | 1 |
| `double_robustness-outcome_correct__ate_regimen[always vs never @ t=1]` | 0 | 0 | 2800 | 1.0120 | 1.0118 | -0.0290 | 0.0218 | 0.0239 | n/a | n/a |
| `double_robustness-outcome_correct__ate_regimen[always vs never @ t=2]` | 0 | 0 | 2789 | 1.1327 | 1.1329 | 0.0098 | 0.0147 | 0.0093 | n/a | n/a |
| `double_robustness-outcome_correct__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 2800 | 1.0042 | 1.0036 | -0.0391 | 0.0218 | 0.0225 | n/a | n/a |
| `double_robustness-outcome_correct__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 2800 | 1.1214 | 1.1215 | 0.0142 | 0.0146 | 0.0114 | n/a | n/a |
| `double_robustness-outcome_correct__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 2800 | 0.9964 | 0.9956 | -0.0440 | 0.0179 | 0.0254 | n/a | n/a |
| `double_robustness-outcome_correct__ate_regimen[rule vs never @ t=2]` | 0 | 0 | 2800 | 1.2115 | 1.2116 | 0.0119 | 0.0107 | 0.0068 | n/a | n/a |
| `double_robustness-outcome_correct__multinode_contrast` | 0 | 0 | 2793 | 1.4167 | 1.4040 | 0.1361 | 0.0079 | 0.000358 | n/a | n/a |
| `double_robustness-outcome_correct__multinode_policy` | 0 | 0 | 2791 | 1.4499 | 1.4305 | 0.1666 | 0.0064 | 0.000358 | n/a | n/a |
| `double_robustness-outcome_correct__multinode_rule` | 0 | 0.0039 | 2786 | 1.6980 | 1.6793 | 0.1508 | 0.000718 | 0 | 1 | 1 |
| `double_robustness-mechanism_correct__ate_regimen[always vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__ate_regimen[always vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__ate_regimen[rule vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__multinode_contrast` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-mechanism_correct__multinode_policy` | 0 | 0.0708 | 0 | n/a | n/a | n/a | n/a | n/a | 0.7765 | 0.9765 |
| `double_robustness-mechanism_correct__multinode_rule` | 0 | 0.1550 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9086 | 0.9892 |
| `double_robustness-continuation_wrong__ate_regimen[always vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-continuation_wrong__ate_regimen[always vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-continuation_wrong__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-continuation_wrong__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-continuation_wrong__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-continuation_wrong__ate_regimen[rule vs never @ t=2]` | 0 | 0.0042 | 0 | n/a | n/a | n/a | n/a | n/a | 0.6000 | 1 |
| `double_robustness-continuation_wrong__multinode_contrast` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-continuation_wrong__multinode_policy` | 0 | 0.4742 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9262 | 0.9947 |
| `double_robustness-continuation_wrong__multinode_rule` | 0 | 0.6308 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9564 | 1 |
| `double_robustness-both_wrong__ate_regimen[always vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__ate_regimen[always vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__ate_regimen[rule vs never @ t=2]` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__multinode_contrast` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__multinode_policy` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `double_robustness-both_wrong__multinode_rule` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `root_n_and_efficiency-n_1000__ate_regimen[always vs never @ t=1]` | 0 | 0 | 797 | 0.9846 | 0.9851 | 0.0166 | 0.0251 | 0.0251 | n/a | n/a |
| `root_n_and_efficiency-n_1000__ate_regimen[always vs never @ t=2]` | 0 | 0 | 48 | 0.8974 | 0.7876 | 0.5649 | 0.1458 | 0 | n/a | n/a |
| `root_n_and_efficiency-n_1000__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 800 | 0.9716 | 0.9721 | 0.0113 | 0.0275 | 0.0262 | n/a | n/a |
| `root_n_and_efficiency-n_1000__ate_regimen[policy vs never @ t=2]` | 0 | 0.0138 | 256 | 0.9997 | 0.9568 | 0.3091 | 0.0234 | 0.0078 | 0.9091 | 1 |
| `root_n_and_efficiency-n_1000__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 800 | 0.9752 | 0.9759 | 0.0028 | 0.0288 | 0.0238 | n/a | n/a |
| `root_n_and_efficiency-n_1000__ate_regimen[rule vs never @ t=2]` | 0 | 0.0850 | 240 | 1.0002 | 0.9643 | 0.2829 | 0.0500 | 0.0042 | 0.8529 | 1 |
| `root_n_and_efficiency-n_1000__multinode_contrast` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `root_n_and_efficiency-n_1000__multinode_policy` | 0 | 0.7475 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9331 | 1 |
| `root_n_and_efficiency-n_1000__multinode_rule` | 0 | 0.8812 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9461 | 1 |
| `root_n_and_efficiency-n_2000__ate_regimen[always vs never @ t=1]` | 0 | 0 | 800 | 1.0339 | 1.0341 | 0.0266 | 0.0225 | 0.0238 | n/a | n/a |
| `root_n_and_efficiency-n_2000__ate_regimen[always vs never @ t=2]` | 0 | 0 | 793 | 1.0165 | 1.0169 | -0.0224 | 0.0139 | 0.0290 | n/a | n/a |
| `root_n_and_efficiency-n_2000__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 800 | 1.0297 | 1.0298 | 0.0348 | 0.0288 | 0.0187 | n/a | n/a |
| `root_n_and_efficiency-n_2000__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 800 | 1.0328 | 1.0334 | 0.0112 | 0.0138 | 0.0262 | n/a | n/a |
| `root_n_and_efficiency-n_2000__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 800 | 1.0188 | 1.0187 | 0.0380 | 0.0250 | 0.0200 | n/a | n/a |
| `root_n_and_efficiency-n_2000__ate_regimen[rule vs never @ t=2]` | 0 | 0 | 800 | 1.0226 | 1.0225 | 0.0367 | 0.0175 | 0.0262 | n/a | n/a |
| `root_n_and_efficiency-n_2000__multinode_contrast` | 0 | 0 | 794 | 1.0201 | 1.0200 | 0.0373 | 0.0264 | 0.0139 | n/a | n/a |
| `root_n_and_efficiency-n_2000__multinode_policy` | 0 | 0.4288 | 453 | 1.0740 | 1.0084 | 0.3695 | 0.0243 | 0.0022 | 0.9592 | 0.9971 |
| `root_n_and_efficiency-n_2000__multinode_rule` | 0 | 0.6312 | 295 | 1.0513 | 0.9908 | 0.3594 | 0.0339 | 0.0102 | 0.9624 | 1 |
| `root_n_and_efficiency-n_8000__ate_regimen[always vs never @ t=1]` | 0 | 0 | 800 | 0.9720 | 0.9726 | 0.0054 | 0.0300 | 0.0213 | n/a | n/a |
| `root_n_and_efficiency-n_8000__ate_regimen[always vs never @ t=2]` | 0 | 0 | 800 | 0.9972 | 0.9976 | -0.0209 | 0.0213 | 0.0312 | n/a | n/a |
| `root_n_and_efficiency-n_8000__ate_regimen[policy vs never @ t=1]` | 0 | 0 | 800 | 0.9752 | 0.9755 | 0.0254 | 0.0312 | 0.0238 | n/a | n/a |
| `root_n_and_efficiency-n_8000__ate_regimen[policy vs never @ t=2]` | 0 | 0 | 800 | 0.9994 | 0.9999 | -0.0140 | 0.0088 | 0.0362 | n/a | n/a |
| `root_n_and_efficiency-n_8000__ate_regimen[rule vs never @ t=1]` | 0 | 0 | 800 | 0.9862 | 0.9859 | 0.0417 | 0.0338 | 0.0288 | n/a | n/a |
| `root_n_and_efficiency-n_8000__ate_regimen[rule vs never @ t=2]` | 0 | 0 | 800 | 0.9959 | 0.9966 | 0.0013 | 0.0175 | 0.0338 | n/a | n/a |
| `root_n_and_efficiency-n_8000__multinode_contrast` | 0 | 0 | 800 | 0.9604 | 0.9601 | 0.0450 | 0.0312 | 0.0288 | n/a | n/a |
| `root_n_and_efficiency-n_8000__multinode_policy` | 0 | 0.0950 | 724 | 0.9975 | 0.9925 | 0.1078 | 0.0180 | 0.0249 | 0.9079 | 0.9605 |
| `root_n_and_efficiency-n_8000__multinode_rule` | 0 | 0.1450 | 684 | 1.0332 | 1.0315 | 0.0688 | 0.0234 | 0.0234 | 0.9138 | 0.9828 |

The count is the size of a selected subset or the number checked against the independent calculation of the variance parts. The parts value counts matches. Bounds use 99% confidence.

| Cell | Check | Value | Count | Lower | Upper | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `primary_policy` | reported | 0.9800 | n/a | 0.9714 | n/a | pass |
| `primary_policy` | length | 1.2449 | n/a | n/a | 1.2615 | descriptive |
| `primary_policy` | supported | 0.9691 | 1328 | 0.9547 | n/a | descriptive |
| `primary_policy` | parts | 200 | 200 | n/a | n/a | descriptive |
| `primary_rule` | reported | 0.9838 | n/a | 0.9759 | n/a | pass |
| `primary_rule` | length | 1.3875 | n/a | n/a | 1.4061 | descriptive |
| `primary_rule` | supported | 0.9618 | 891 | 0.9421 | n/a | descriptive |
| `primary_rule` | parts | 200 | 200 | n/a | n/a | descriptive |
| `multinode_policy` | reported | 0.9821 | n/a | 0.9792 | n/a | descriptive |
| `multinode_policy` | length | 1.2432 | n/a | n/a | 1.2498 | pass |
| `multinode_policy` | supported | 0.9726 | 8697 | 0.9678 | n/a | pass |
| `multinode_policy` | parts | 200 | 200 | n/a | n/a | pass |
| `multinode_rule` | reported | 0.9844 | n/a | 0.9817 | n/a | descriptive |
| `multinode_rule` | length | 1.3868 | n/a | n/a | 1.3941 | pass |
| `multinode_rule` | supported | 0.9613 | 5768 | 0.9543 | n/a | pass |
| `multinode_rule` | parts | 200 | 200 | n/a | n/a | pass |
| `simultaneous_coverage` | reported | 0.9472 | n/a | 0.9424 | n/a | pass |
| `simultaneous_coverage` | supported | 0.9461 | 5663 | 0.9379 | n/a | pass |
| `crossfit_policy` | reported | 0.9869 | n/a | 0.9844 | n/a | descriptive |
| `crossfit_policy` | length | 1.2678 | n/a | n/a | 1.2746 | pass |
| `crossfit_policy` | supported | 0.9790 | 8142 | 0.9746 | n/a | pass |
| `crossfit_policy` | parts | 200 | 200 | n/a | n/a | pass |

The former and current tests use the same fits. The former test reads the reported interval. The current test omits the added variance.

| Test | Former | Current |
| --- | --- | --- |
| `multinode/ate_regimen[always vs never @ t=1]` | pass | pass |
| `multinode/ate_regimen[always vs never @ t=2]` | pass | pass |
| `multinode/ate_regimen[always vs never @ t=3]` | pass | pass |
| `multinode/ate_regimen[policy vs never @ t=1]` | pass | pass |
| `multinode/ate_regimen[policy vs never @ t=2]` | pass | pass |
| `multinode/ate_regimen[policy vs never @ t=3]` | **fail** | pass |
| `multinode/ate_regimen[rule vs never @ t=1]` | pass | pass |
| `multinode/ate_regimen[rule vs never @ t=2]` | pass | pass |
| `multinode/ate_regimen[rule vs never @ t=3]` | **fail** | pass |
| `multinode/risk_regimen[always @ t=1]` | pass | pass |
| `multinode/risk_regimen[always @ t=2]` | pass | pass |
| `multinode/risk_regimen[always @ t=3]` | pass | pass |
| `multinode/risk_regimen[never @ t=1]` | pass | pass |
| `multinode/risk_regimen[never @ t=2]` | pass | pass |
| `multinode/risk_regimen[never @ t=3]` | pass | pass |
| `multinode/risk_regimen[policy @ t=1]` | pass | pass |
| `multinode/risk_regimen[policy @ t=2]` | pass | pass |
| `multinode/risk_regimen[policy @ t=3]` | pass | pass |
| `multinode/risk_regimen[rule @ t=1]` | pass | pass |
| `multinode/risk_regimen[rule @ t=2]` | pass | pass |
| `multinode/risk_regimen[rule @ t=3]` | pass | pass |
| `double_robustness/multinode_contrast__both_correct` | pass | pass |
| `double_robustness/multinode_contrast__both_wrong` | pass | pass |
| `double_robustness/multinode_contrast__continuation_wrong` | pass | pass |
| `double_robustness/multinode_contrast__mechanism_correct` | pass | pass |
| `double_robustness/multinode_contrast__outcome_correct` | pass | pass |
| `double_robustness/multinode_policy__both_correct` | pass | pass |
| `double_robustness/multinode_policy__continuation_wrong` | pass | pass |
| `double_robustness/multinode_policy__mechanism_correct` | pass | pass |
| `double_robustness/multinode_policy__outcome_correct` | pass | pass |
| `double_robustness/multinode_policy__outcome_correct_untargeted` | pass | pass |
| `double_robustness/multinode_rule__both_correct` | pass | pass |
| `double_robustness/multinode_rule__outcome_correct` | pass | pass |
| `double_robustness/multinode_rule__outcome_correct_untargeted` | pass | pass |
| `interval_calibration/crossfit_contrast__correctly_specified` | pass | pass |
| `interval_calibration/crossfit_contrast__noise_control` | pass | pass |
| `interval_calibration/crossfit_contrast__shrunken_se_control` | pass | pass |
| `interval_calibration/crossfit_policy__correctly_specified` | **fail** | pass |
| `interval_calibration/crossfit_policy__noise_control` | pass | pass |
| `interval_calibration/crossfit_policy__shrunken_se_control` | pass | pass |
| `interval_calibration/multinode_contrast__correctly_specified` | pass | pass |
| `interval_calibration/multinode_contrast__noise_control` | pass | pass |
| `interval_calibration/multinode_contrast__shrunken_se_control` | pass | pass |
| `interval_calibration/multinode_policy__correctly_specified` | **fail** | pass |
| `interval_calibration/multinode_policy__noise_control` | pass | pass |
| `interval_calibration/multinode_policy__shrunken_se_control` | pass | pass |
| `interval_calibration/multinode_risk__correctly_specified` | pass | pass |
| `interval_calibration/multinode_risk__noise_control` | pass | pass |
| `interval_calibration/multinode_risk__shrunken_se_control` | pass | pass |
| `interval_calibration/multinode_rule__correctly_specified` | **fail** | pass |
| `interval_calibration/multinode_rule__noise_control` | pass | pass |
| `interval_calibration/multinode_rule__shrunken_se_control` | **fail** | pass |
| `power/multinode_contrast__alternative` | pass | pass |
| `root_n_and_efficiency/multinode_contrast__n_1000` | pass | pass |
| `root_n_and_efficiency/multinode_contrast__n_2000` | pass | pass |
| `root_n_and_efficiency/multinode_contrast__n_8000` | pass | pass |
| `root_n_and_efficiency/multinode_policy__n_1000` | pass | pass |
| `root_n_and_efficiency/multinode_policy__n_2000` | **fail** | pass |
| `root_n_and_efficiency/multinode_policy__n_8000` | pass | pass |
| `root_n_rate/multinode_contrast__empirical_sd` | pass | pass |
| `root_n_rate/multinode_contrast__reported_se` | pass | pass |
| `root_n_rate/multinode_policy__empirical_sd` | pass | pass |
| `root_n_rate/multinode_policy__reported_se` | **fail** | pass |
| `simultaneous_coverage/multinode_curve__pointwise_joint_control` | pass | pass |
| `simultaneous_coverage/multinode_curve__simultaneous_band` | pass | pass |
| `targeting_necessity/multinode_contrast__targeted` | pass | pass |
| `targeting_necessity/multinode_contrast__untargeted` | pass | pass |
<!-- /generated -->

## The pilot

The pilot (`tests/studies/hazard_time_varying_multinode_pilot.py`) draws from its own seed
streams and writes `tests/canonical/hazard_time_varying_multinode/pilot.csv.gz`. Every fit of
every label converged to `tol` = $10^{-10}$, no draw was refused or held, and no fit raised a
warning outside the expected `SparseInfluenceWarning`. The rows record each fit's accepted steps
over every node walk of every regimen, but not its time. The seconds below are each label's wall
time on the runner's 4 cores, times 4, over its draws; the n = 8,000 label's figure is one
thread's time for one fit.

| pilot label | draws, n | walk steps: mean (most) | core-seconds a draw |
| --- | --- | --- | --- |
| `calibration_multinode` (with the band) | 8,000, 2,000 | 1,407 (12,746) | 1.15 |
| `calibration_crossfit` | 8,000, 2,000 | 1,727 (8,930) | 1.53 |
| `wrong_learner_outcome_correct` | 800, 2,000 | 1,660 (3,571) | 1.22 |
| `wrong_learner_mechanism_correct` | 800, 2,000 | 5,230 (8,718) | 2.42 |
| `wrong_learner_continuation_wrong` | 800, 2,000 | 1,532 (4,408) | 1.26 |
| `wrong_learner_both_wrong` | 800, 2,000 | 2,182 (4,380) | 1.49 |
| `untargeted_outcome_correct_n8000` | 800, 8,000 | none: no walk | 0.41 |
| `fits_differ_multinode` | 200, 2,000 | 1,402 (3,312) | 1.54 |

A `wrong_learner` draw's time includes its untargeted pass, and a `fits_differ` draw's time its
two iterated-mean fits. The 14 `ic_gap` fits took 160 core-seconds. Node 1's walk moved its
estimates by a mean of 0.19 (`multinode`) and 0.21 (`crossfit`) of their standard errors, at most
2.1. The smallest Kish count of a calibration fit's influence curves had a median of 14 to 15, and its
largest predicted Wald coverage loss had median 0.009.

### Calibration

The calibration screen asks of each arm that its pilot SE ratio, mean SE over the SD of the
estimates, sit near the ratio a correct variance estimator would read. That ratio is not one
here. The reported SE is $\hat\sigma/\sqrt n$ with $\hat\sigma$ the SD of the influence curve, and
for a heavy-tailed curve $E\hat\sigma$ falls below $\sigma$ while $E\hat\sigma^2 = \sigma^2$. An
exact simulation of the law (40,000 multinomial samples of n = 2,000 from the support, scored
with the exact efficient influence function, no fit; `expected_se_ratio`) gives $E\hat\sigma/\sigma$
of 0.990, 0.994, 0.978 and 0.987 on the contrast, rule, policy and risk. The first-order
$1 - (\kappa - 1)/(8n)$ overstates the policy's deficit, at 0.963. The screen statistic also
divides by the estimates' SD, which the pilot reads at 1.003 to 1.026 times the bound, a
second-order excess the law alone does not give.

| arm | mean SE / SD | mean SE / bound | SD / bound | expected $E\hat\sigma/\sigma$ | RMS SE / SD | coverage |
| --- | --- | --- | --- | --- | --- | --- |
| `multinode_contrast` | 0.980 | 0.989 | 1.010 | 0.990 | 0.990 | 0.9458 |
| `multinode_rule` | 0.987 | 0.992 | 1.006 | 0.994 | 0.993 | 0.9473 |
| `multinode_policy` | 0.964 | 0.976 | 1.012 | 0.978 | 0.985 | 0.9449 |
| `multinode_risk` | 0.984 | 0.987 | 1.003 | 0.987 | 0.998 | 0.9465 |
| `crossfit_contrast` | 0.997 | 1.007 | 1.011 | 0.990 | 1.008 | 0.9438 |
| `crossfit_policy` | 0.970 | 0.996 | 1.026 | 0.978 | 0.994 | 0.9415 |

Of the `multinode` policy arm's deficit of 0.036, about 0.022 is the heavy-tail term and about
0.012 the SD excess. The screen is centred on each arm's expected ratio and counts the excess as
departure. Every arm lies within the screen's half-width of 0.032 of its centre, the largest
departure being -0.014 on the `multinode` policy, and the mean departure, -0.006, is inside the
off-mean bound of 0.015. Each arm's root-mean-square SE over the SD, which reads
$E[SE^2] = \mathrm{Var}\,\hat\psi$ with no approximation, lies within the same half-width of one.

The arms' expected ratios differ, so they are not pooled: the calibration count is the per-arm
rule of `mtp_study_tools.per_arm_replicates` at each arm's pilot ratio. It gives 15,600
replicates, with a smallest per-cell pass probability of 0.961 (the `multinode` policy) and a
family-wise probability of 0.951. At that count the shrunken-SE control leaves the SE-ratio band,
and the noise control the efficiency band, with probability above 0.999. A red calibration row
takes the finite-sample route only when the 99% interval of its SE ratio contains the arm's
expected ratio in the table, not 1 (`regenerate.py`), together with the coverage and diagnosis
conditions of the route.

The band covered all 21 estimates in 94.54% of the `multinode` pilot draws, with a standard
error of 0.25 points, and the pointwise intervals covered all at once in 56.2%. At the pilot's
joint coverage minus one standard error, the 99% interval of the declared cell at 15,600
replicates lies inside the band with probability above 0.9999, against the 0.95 the rule
requires. The shared primary rule gives 2,400 replicates at this pilot: the lowest pointwise
coverage is 0.9431 (never's risk by node 3), and the largest standardized bias 0.029 (the rule
against never by node 3).

### Robustness arms

Each wrong-learner configuration's count is the larger of 1,200 and the smallest multiple of 400
at which every targeted positive arm of the configuration passes with probability 0.99, read at
the arm's pilot standardized bias plus one standard error. The rule was fixed before the pilot was
read and stops the study above 4,000.

| configuration | arm readings: contrast, rule, policy | replicates |
| --- | --- | --- |
| `outcome_correct` | 0.105, 0.151, 0.134 | 2,800 |
| `mechanism_correct` | 0.108, none, 0.079 | 1,200 |
| `continuation_wrong` | 0.047, none, 0.036 | 1,200 |
| `both_wrong` | the control: 4.99 standard deviations, 7.02 efficiency SEs | 1,200 |

The `both_correct` arms read at most 0.040 in the calibration pilot. The untargeted
`mechanism_correct` plug-in, the necessity control, sits 7.35 standard deviations from the truth,
and the untargeted `mechanism_correct` and `continuation_wrong` plug-ins centre on their
exact-sample limits within 1.6 of their standard errors.

At n = 2,000 the untargeted `outcome_correct` rule and policy contrasts read standardized biases
of 0.267 and 0.254, or 0.302 and 0.289 with one standard error, above the margin of 0.25, so no
count would pass them there. Their limit is the truth, and the bias is finite-sample. On fresh
scratch draws it falls from 0.150 efficiency SEs at n = 2,000 to 0.023 at 8,000 and 0.009 at
32,000 on the rule contrast.

The fitted hazard does not carry the bias, since the law's own hazard in its
place leaves it unchanged. It comes from the continuation learner, a cell mean that answers a
history cell it has not seen with the mean over all its cells. The fits of never and of the
policy predict at cells that their followers rarely reach, such as an untreated unit with
$W_1 = 1$, so that fallback moves never's estimate in 19 of 20 draws at n = 2,000 and in 6 of 20
at n = 8,000. The always and rule risks do not move. The contrasts against never inherit the
bias, and targeting reduces it, to about 0.1 of the SD on the targeted `outcome_correct` arms. The
untargeted arms therefore run at n = 8,000, where the pilot reads 0.073 and 0.077 with one
standard error, so they take 1,200 replicates.

## The pilot's agreement reading

Over 200 draws, the SD of the paired difference between the hazard fit and the iterated-mean fit,
over the efficiency-bound standard error, is 0.399 for the contrast, 0.438 for the rule, 0.481 for
the policy and 0.230 for always's risk. No iterated-mean curve decreased (99% interval for the
share 0 to 0.026), so `isotonic=True` changed no estimate and its ratios equal these. The study
reports these readings with no floor.

## What each component is checked by

Exact-law checks cannot see a term that vanishes at the truth. The design test computes, before
any run, the exact limit that each such component moves. It also computes the probability that
the arm carrying the witness tells the mutation from the truth at the arm's 1,200 replicates,
by `sizing.bias_discriminated_probability` at a Monte Carlo spread of 1 to 1.5 times the bound.
Each gap is in efficiency SEs at the arm's n: 8,000 for the untargeted `outcome_correct` arms and
2,000 for the rest. An exact limit does not depend on n, so a gap at 8,000 is twice its value at
2,000.

| component | witness | gap | floor | discriminated |
| --- | --- | --- | --- | --- |
| the current-level slot | always minus never, from zero | -31.3 | 5 | 1.00 |
| the policy mixture at nodes 2 and 3 | the observed treatment in place of the mixture, `outcome_correct` policy contrast (policy risk 4.36) | 3.50 | 3 | 1.00 |
| the level plan | every node set to the slot's level, untargeted `outcome_correct` rule contrast | -8.37 | 3 | 1.00 |
| the held slot | the hazard at the treatment of node 1, untargeted `outcome_correct` policy contrast (untargeted rule 2.99, targeted policy 1.33) | 3.90 | 3 | 1.00 |
| the policy's prefix | the policy read at the level path, untargeted `outcome_correct` policy contrast (targeted 1.14) | 2.29 | 3, or 1 recorded | 1.00 |
| the hazard term and the walk | the untargeted `mechanism_correct` contrast | 7.68 | 3 | 1.00 |
| the covariate term of the panel | the untargeted `continuation_wrong` contrast | 0.80 | 1 | 1.00 |
| $L_k$ in the mechanism | the targeted `both_wrong` contrast | 7.03 | discriminated | 1.00 |
| $L_k$ as a confounder of later treatment | always and never fitted with $L$ dropped | 7.03 | 3 | 1.00 |

At a static or rule node the backward pass fits the slot hazard to the followers' events, so it
repairs a wrong slot under any mechanism. The targeted rule contrast therefore moves only 0.11
SEs under the level plan and -0.19 under the held slot, and is discriminated with probability 0.
The untargeted pass has no such repair, so the untargeted `outcome_correct` arms carry the rule's
slots. A defect of a policy slot changes the mixture the target averages, which no fit to the
events repairs, so the targeted policy contrast shows it too: 0.86 SEs under the level plan,
discriminated with probability 1.00.

The policy's prefix reaches its 1 SE fallback, the largest gap found inside the positivity,
hazard-clip and held-cell limits; the held slot meets 3. The covariate term is the one declared
shortfall, 0.80 SEs against a floor of 1. The current-level slot has no witness that reads the
observed treatment on a static arm, where the regimen's mixture is its level, so the contrast's
distance from zero stands in for it. Each component also keeps its deliberate-mutation control
in `tests/unit/test_hazard_time_varying_multinode.py`.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2400 | primary replications |
| `n` | 2000 | observations per replication of the record's reference size |
| `independent_tests_passed` | 21 | truth tests passing |
| `independent_tests_total` | 21 | truth tests reported |
| `property_cells_passed` | 46 | property cells passing |
| `property_cells_total` | 46 | property cells reported |
| `max_standardized_bias` | 0.0319 | largest primary standardized bias |
| `min_coverage` | 0.9463 | lowest primary coverage |
| `properties[interval_calibration/multinode_contrast__correctly_specified]:se_ratio` | 0.9820 | SE ratio of the `multinode` contrast's calibration cell |
| `properties[interval_calibration/multinode_policy__correctly_specified]:se_ratio` | 0.9676 | SE ratio of the `multinode` policy's calibration cell |
| `properties[interval_calibration/crossfit_contrast__correctly_specified]:se_ratio` | 0.9917 | SE ratio of the cross-fitted contrast calibration cell |
| `properties[interval_calibration/crossfit_contrast__correctly_specified]:failed_replicates` | 0 | lost replicates of the cross-fitted contrast calibration cell |
| `properties[double_robustness/multinode_contrast__both_wrong]:standardized_bias` | 4.9914 | standardized bias of the both-wrong control |
| `properties[double_robustness/multinode_contrast__outcome_correct]:standardized_bias` | 0.1332 | standardized bias of the `outcome_correct` contrast |
| `properties[targeting_necessity/multinode_contrast__untargeted]:standardized_bias` | 7.4684 | standardized bias of the plug-in control |
| `properties[simultaneous_coverage/multinode_curve__simultaneous_band]:coverage` | 0.9428 | joint coverage of the band |
| `properties[iterated_mean_difference/multinode_contrast__paired_difference]:paired_sd_over_bound` | 0.3865 | paired ratio of the contrast |
| `properties[iterated_mean_difference/multinode_policy__paired_difference]:paired_sd_over_bound` | 0.4719 | paired ratio of the policy |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound |
| `margin:root_n_slope` | -0.5000 | expected root-n slope |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:union_model_se_lower` | 0.1000 | union-model SE-ratio screen, lower limit |
| `margin:union_model_se_upper` | 10 | union-model SE-ratio screen, upper limit |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 24 | the same bound, in primary replications |
| `margin:efficiency_ratio_lower` | 0.9000 | exact-EIF ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | exact-EIF ratio upper bound |
| `margin:targeting_displacement` | 0.2500 | minimum targeting displacement |

## Limitations

| limit | what it means for use |
| --- | --- |
| one cause | the competing-risk path rests on the two-cause exact-law tests of `tests/unit/test_hazard_time_varying_multinode.py` |
| one binary Markov $L_k$ and a binary treatment at every node | a continuous, multivariate or non-Markov $L_k$, and unequal level counts across nodes, rest on the unit tests |
| no observation weights, clusters or `node_bounds=` | the unit tests fit weighted data, since every exact-law fit weights the support by its mass; clusters and `node_bounds=` are not measured on this design |
| declared factors and `markov_order=` | covered by the unit tests only |
| `targeting="one_step"` only | the per-horizon algorithm is refused on this design (H28) |
| static arms, a known rule and a known policy | a modified treatment policy or an odds tilt of a declared mechanism at any node is refused on this design (H27) |
| the witnesses below their floor | the policy's prefix sits between 1 and 3 SEs, and the covariate term at 0.80 SEs; each also rests on its unit-test mutation control |
| the untargeted arms at n = 8,000 | at n = 2,000 the untargeted `outcome_correct` plug-in carries a finite-sample bias of about a quarter of its SD, from the study's continuation learner (see [the pilot](#the-pilot)); the arms that read it run at n = 8,000 |
| support rows | the support key's `later_covariates` option on the unheld treatment axis keeps these fits off `G62` and `G63.held`. `G63.multinode.in_sample` licenses the in-sample fit and its band, and `G63.multinode.cross_fitted` the five-fold fit without a band, for the always and policy differences from never at visit 3 alone ([targets](../longitudinal-tmle.md#which-estimates-a-support-row-covers)) |
| no comparator | R `ltmle` and `lmtp` reach this estimand by the iterated-mean algorithm only, which `canonical-ltmle-survival` already ties to the in-package fit, so they would add transitive evidence only |

## Scope of the checks

The primary rows read coverage 0.936 to 0.959 over 2,400 draws, the calibration cells SE ratio
0.976 to 0.994 over 15,600, and the max-t band over all 21 risks and contrasts joint coverage
0.942.

Evidence covers one finite law: three nodes, W1 binary and W2 on four levels, one scalar binary
covariate per node after the first on a Markov law, a binary treatment at every node logistic in
W1, the previous arm and L_k, dropout and a logistic event hazard in W, L_k and the last two arms,
one cause. A continuous, multivariate or non-Markov L_k, competing causes and more than two
treatment levels rest on tests/unit/test_hazard_time_varying_multinode.py.

Evidence covers targeting='one_step' with correctly specified or misspecified logistic and
cell-mean learners at n = 2,000, without observation weights, clusters, node_bounds, declared
factors or markov_order. Regimens: always, never, a known rule of W1 and L_k, and a known policy
that reads L_k and the previous arm. No maintained package targets discrete-time hazards with
covariates after baseline by a backward pass.

The same law on five outer folds. The calibration cells read SE ratio 0.988 and 0.984 over 15,600
draws, one of them lost to a walk that stopped short. No band is validated on this fit.

## Reproduction

The smoke gate is `python -m tests.studies.canonical_hazard_time_varying_multinode`, which runs
`SMOKE_GATE()` on the pilot stream and writes
`tests/canonical/hazard_time_varying_multinode/smoke.json`. It fits two draws of every
configuration at n = 2,000, the five-fold fit, the n = 1,000 and n = 8,000 rungs, and the two
iterated-mean fits. It also fits the untargeted `mechanism_correct` pass at n = 2,000 and the
untargeted `outcome_correct` pass at n = 8,000. Every smoke fit must converge with every node score at most
$10^{-10}$, hold no cell and take at most twice its entry in `COST_SECONDS`: 1.3 s for an in-sample
configuration, 2.5 s for `mechanism_correct`, 1.5 s for `both_wrong`, 1.8 s for five folds, 1.0
and 4.5 s for the rungs, 0.4 s for an untargeted fit and 0.5 s for an iterated-mean fit. The
design test reads the committed record.

The pilot runs one label per run, as
`python -m tests.studies.hazard_time_varying_multinode_pilot --jobs N --labels LABEL`, and writes
`tests/canonical/hazard_time_varying_multinode/pilot.csv.gz`. Run
`python -m tests.canonical.hazard_time_varying_multinode.regenerate DIR --shard J`
for each J from 0 to 31, then use `--collect` in place of `--shard J`.
