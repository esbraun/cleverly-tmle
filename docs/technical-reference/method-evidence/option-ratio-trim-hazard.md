# Ratio trimming on the hazard LTMLE

**Recorded before** the row-block [`GLM`](../nuisance-learners.md) and the closed form of the hazard
walk's score scale (X137), which move numbers by rounding. Ten replicates on both versions agree
within 3e-11 relative, so the result stands. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates the point estimate of `LTMLE(survival_model="hazard", ratio_trim=q)`, which
caps every per-node factor $e_{r,s}(a) = q_{r,s}(a)/(g_s(a)\,c_s)$ of the hazard clever
covariate's weight at the regimen's threshold $Q_q$, at every arm. $Q_q$ is the type-7 quantile
$q$ of all $n \times T$ per-node density ratios of the regimen, zeros included, as `lmtp`
computes it. The [ratio trimming section](../longitudinal-tmle.md#ratio-trimming) states the
option on both survival models.

Trimming changes the estimator, not the estimand. With the true mechanisms, the trimmed fit's
limit $\bar\lambda$ misses the truth by

$$
\psi(\bar\lambda) - \psi_0 = \sum_{k \le t} P_0\Big[(\tilde w_k - w_k)(A, W)\, R_k
  \sum_l \bar\kappa_l(k)\,\big(dN_l(k) - \bar\lambda_l(k)\big)\Big],
$$

where $\tilde w_k$ and $w_k$ are the trimmed and untrimmed weights at node $k$, $R_k$ is the
at-risk indicator and $\bar\kappa_l$ the bracket of cause $l$. The term vanishes when every
node's hazard regression is correct, because each martingale increment has mean zero for any
weight, and it stays on the trimmed share when one is wrong. So the trimmed point estimate is
consistent when the hazard regressions are, and the trim removes double robustness on the
trimmed share. A trimmed fit withholds its standard error (`trimmed_ratio_plugin`):
the study reads the point estimate only. Under a binding trim each regimen is targeted by its
own walk, so a regimen's limit does not depend on the other regimens of the fit.

No canonical implementation is compared. `lmtp` trims its iterated-mean ratios and fits no
hazard, and no other package targets a trimmed hazard weight. The study rests on exact limits.

## What was fitted

Law LH draws $W \sim U(0, 1)$ and one baseline treatment
$A \sim \operatorname{Bernoulli}(\operatorname{expit}(-3 + 4W))$, held over three nodes. At
every node a unit stays under observation with probability $\operatorname{expit}(2.5 + 0.5 W)$,
and then has the event with hazard $\operatorname{expit}(-2.5 - 2W + 0.5A)$. Always-treat has
weak support at small $W$, so the node-1 factor is heavy-tailed. The targets are the risks by
node 3 under always-treat (0.1521), a known policy that treats with probability 0.7 (0.1357) and
never-treat (0.0974), at n = 2,000.

Every fit uses logistic treatment and censoring mechanisms by Newton, which are correct. The
correct hazard regression is a node-wise logistic regression in $(W, A)$, which contains the
hazards of LH. The wrong one drops $W$. The gated cells trim at 0.95, where the population
thresholds are 2.126 (always-treat) and 1.488 (the policy). The trim binds at node 1 only: a
later node's factor is $1/c_k$, at most 1.082, below every threshold of the law.

The fits run the
per-horizon and one-step algorithms, each in sample and cross-fitted over five folds. All fits of
a replicate read one draw, so two fits differ on the same data in the setting alone.

The law, learners and exact limits are in `tests/studies/_option_trim_hazard_law.py`. The exact
limits are weighted fits on a quadrature form of the law at the population threshold, split at
the kinks of the trimmed factor, and `tests/unit/test_option_ratio_trim_hazard_design.py`
recomputes them. The one-step limits depend on the walk's step size, so they are recomputed at
$2 \times 10^{-7}$ and the per-horizon ones at $10^{-8}$.
`tests/unit/test_option_ratio_trim_hazard_witness.py` checks the remainder identity on the
quadrature law, with mutation controls. Because LH never caps a later node, the cap at a later
node rests on the hand construction of
`tests/unit/test_longitudinal_ratio_trim_hazard.py`, whose threshold lies below one, and on its
mutation control that caps node 1 alone, for both algorithms.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95, the correct node-wise logistic hazards and logistic mechanisms, always-treat; the point estimate only | `risk_regimen[always @ t=3]` | cumulative risk under the plan treat at both times at horizon t = 3 | `cleverly` | -0.000351 to 0.0027 | 0.5450 | 0.3768 | pass |
<!-- /generated -->

The primary row is point-only, so it passes on its bias alone. Its coverage and SE ratio come
from the plug-in diagnostic standard error, which is not an interval the package reports.

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `hazard_trim_necessity` | `iterative_in_sample_always_trimmed` | control | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95 and hazards that ignore W, always-treat | the 99% interval of the standardized bias must lie wholly beyond the margin, and its interval about the exact limit wholly inside it | bias -0.0436 to -0.0416, margin 0.0034, bias around its limit -0.000785 to 0.0013, margin 0.0034 | pass |
| `hazard_trim_necessity` | `iterative_in_sample_always_untrimmed` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with no trim and hazards that ignore W, always-treat | bias interval inside the equivalence margin | bias -0.000991 to 0.0026, margin 0.0059 | pass |
| `hazard_trim_necessity` | `iterative_in_sample_policy_untrimmed` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with no trim and hazards that ignore W, the known policy (treat with probability 0.7) | bias interval inside the equivalence margin | bias -0.000723 to 0.0018, margin 0.0042 | pass |
| `hazard_trim_necessity` | `iterative_stacked_always_trimmed` | control | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and hazards that ignore W, always-treat | the 99% interval of the standardized bias must lie wholly beyond the margin, and its interval about the exact limit wholly inside it | bias -0.0436 to -0.0416, margin 0.0034, bias around its limit -0.000761 to 0.0013, margin 0.0034 | pass |
| `hazard_trim_necessity` | `one_step_in_sample_always_trimmed` | control | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.95 and hazards that ignore W, always-treat | the 99% interval of the standardized bias must lie wholly beyond the margin, and its interval about the exact limit wholly inside it | bias -0.0436 to -0.0416, margin 0.0034, bias around its limit -0.000784 to 0.0013, margin 0.0034 | pass |
| `hazard_trim_necessity` | `one_step_in_sample_always_untrimmed` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with no trim and hazards that ignore W, always-treat | bias interval inside the equivalence margin | bias -0.000992 to 0.0025, margin 0.0059 | pass |
| `hazard_trim_necessity` | `one_step_in_sample_policy_untrimmed` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with no trim and hazards that ignore W, the known policy (treat with probability 0.7) | bias interval inside the equivalence margin | bias -0.000723 to 0.0018, margin 0.0042 | pass |
| `hazard_trim_necessity` | `one_step_stacked_always_trimmed` | control | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and hazards that ignore W, always-treat | the 99% interval of the standardized bias must lie wholly beyond the margin, and its interval about the exact limit wholly inside it | bias -0.0436 to -0.0415, margin 0.0034, bias around its limit -0.000757 to 0.0013, margin 0.0034 | pass |
| `hazard_trim_point` | `iterative_in_sample_always` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95 and the correct node-wise logistic hazards, always-treat | bias interval inside the equivalence margin | bias 0.000256 to 0.0033, margin 0.0050 | pass |
| `hazard_trim_point` | `iterative_in_sample_policy` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95 and the correct node-wise logistic hazards, the known policy (treat with probability 0.7) | bias interval inside the equivalence margin | bias 0.000097 to 0.0022, margin 0.0035 | pass |
| `hazard_trim_point` | `iterative_stacked_always` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and the correct node-wise logistic hazards, always-treat | bias interval inside the equivalence margin | bias 0.000485 to 0.0035, margin 0.0051 | pass |
| `hazard_trim_point` | `iterative_stacked_policy` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and the correct node-wise logistic hazards, the known policy (treat with probability 0.7) | bias interval inside the equivalence margin | bias 0.000241 to 0.0023, margin 0.0035 | pass |
| `hazard_trim_point` | `one_step_in_sample_always` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.95 and the correct node-wise logistic hazards, always-treat | bias interval inside the equivalence margin | bias 0.000257 to 0.0033, margin 0.0050 | pass |
| `hazard_trim_point` | `one_step_in_sample_policy` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.95 and the correct node-wise logistic hazards, the known policy (treat with probability 0.7) | bias interval inside the equivalence margin | bias 0.000100 to 0.0022, margin 0.0035 | pass |
| `hazard_trim_point` | `one_step_stacked_always` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and the correct node-wise logistic hazards, always-treat | bias interval inside the equivalence margin | bias 0.000492 to 0.0035, margin 0.0051 | pass |
| `hazard_trim_point` | `one_step_stacked_policy` | positive | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and the correct node-wise logistic hazards, the known policy (treat with probability 0.7) | bias interval inside the equivalence margin | bias 0.000248 to 0.0024, margin 0.0035 | pass |
| `hazard_trim_reported` | `iterative_in_sample_right_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95 and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000584 to 0.000689, coverage 0.9192, SE ratio 0.9020, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_right_trim99_always` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.99 and the correct node-wise logistic hazards, always-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000394 to 0.0028, coverage 0.8383, SE ratio 0.7160, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_right_trim99_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.99 and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000700 to 0.000591, coverage 0.9292, SE ratio 0.9516, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_right_trim99_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.99 and the correct node-wise logistic hazards, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000319 to 0.0019, coverage 0.8475, SE ratio 0.7330, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_right_untrimmed_always` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with no trim and the correct node-wise logistic hazards, always-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0011 to 0.0025, coverage 0.9408, SE ratio 0.9938, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_right_untrimmed_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with no trim and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000723 to 0.000572, coverage 0.9325, SE ratio 0.9591, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_right_untrimmed_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with no trim and the correct node-wise logistic hazards, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000769 to 0.0017, coverage 0.9417, SE ratio 1.0015, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_in_sample_wrong_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95 and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias 0.0056 to 0.0070, coverage 0.8217, SE ratio 0.8603, exact bias 0.0063 | reported |
| `hazard_trim_reported` | `iterative_in_sample_wrong_trim95_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.95 and hazards that ignore W, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0336 to -0.0321, coverage 0.0225, SE ratio 0.6041, exact bias -0.0330 | reported |
| `hazard_trim_reported` | `iterative_in_sample_wrong_trim99_always` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.99 and hazards that ignore W, always-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0161 to -0.0133, coverage 0.8025, SE ratio 0.8127, exact bias -0.0148 | reported |
| `hazard_trim_reported` | `iterative_in_sample_wrong_trim99_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.99 and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000006 to 0.0013, coverage 0.9350, SE ratio 0.9504, exact bias 0.000688 | reported |
| `hazard_trim_reported` | `iterative_in_sample_wrong_trim99_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with ratio_trim=0.99 and hazards that ignore W, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0130 to -0.0110, coverage 0.7783, SE ratio 0.8295, exact bias -0.0121 | reported |
| `hazard_trim_reported` | `iterative_in_sample_wrong_untrimmed_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE in sample with no trim and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000722 to 0.000574, coverage 0.9317, SE ratio 0.9639, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_stacked_right_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000558 to 0.000716, coverage 0.9217, SE ratio 0.9029, exact bias 0 | reported |
| `hazard_trim_reported` | `iterative_stacked_wrong_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias 0.0056 to 0.0070, coverage 0.8242, SE ratio 0.8613, exact bias 0.0063 | reported |
| `hazard_trim_reported` | `iterative_stacked_wrong_trim95_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the per-horizon hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and hazards that ignore W, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0336 to -0.0321, coverage 0.0250, SE ratio 0.6045, exact bias -0.0330 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.95 and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000584 to 0.000689, coverage 0.9183, SE ratio 0.9021, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_trim99_always` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.99 and the correct node-wise logistic hazards, always-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000364 to 0.0028, coverage 0.8383, SE ratio 0.7166, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_trim99_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.99 and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000699 to 0.000591, coverage 0.9292, SE ratio 0.9516, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_trim99_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.99 and the correct node-wise logistic hazards, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000293 to 0.0019, coverage 0.8458, SE ratio 0.7337, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_untrimmed_always` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with no trim and the correct node-wise logistic hazards, always-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0010 to 0.0025, coverage 0.9425, SE ratio 0.9944, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_untrimmed_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with no trim and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000723 to 0.000572, coverage 0.9325, SE ratio 0.9591, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_right_untrimmed_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with no trim and the correct node-wise logistic hazards, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000763 to 0.0017, coverage 0.9417, SE ratio 1.0021, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_in_sample_wrong_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.95 and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias 0.0056 to 0.0070, coverage 0.8217, SE ratio 0.8603, exact bias 0.0063 | reported |
| `hazard_trim_reported` | `one_step_in_sample_wrong_trim95_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.95 and hazards that ignore W, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0335 to -0.0321, coverage 0.0225, SE ratio 0.6044, exact bias -0.0330 | reported |
| `hazard_trim_reported` | `one_step_in_sample_wrong_trim99_always` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.99 and hazards that ignore W, always-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0161 to -0.0133, coverage 0.8025, SE ratio 0.8138, exact bias -0.0149 | reported |
| `hazard_trim_reported` | `one_step_in_sample_wrong_trim99_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.99 and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000006 to 0.0013, coverage 0.9350, SE ratio 0.9504, exact bias 0.000688 | reported |
| `hazard_trim_reported` | `one_step_in_sample_wrong_trim99_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with ratio_trim=0.99 and hazards that ignore W, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0130 to -0.0110, coverage 0.7792, SE ratio 0.8303, exact bias -0.0121 | reported |
| `hazard_trim_reported` | `one_step_in_sample_wrong_untrimmed_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE in sample with no trim and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000722 to 0.000574, coverage 0.9317, SE ratio 0.9639, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_stacked_right_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and the correct node-wise logistic hazards, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.000557 to 0.000716, coverage 0.9217, SE ratio 0.9029, exact bias 0 | reported |
| `hazard_trim_reported` | `one_step_stacked_wrong_trim95_never` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and hazards that ignore W, never-treat, read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias 0.0056 to 0.0070, coverage 0.8242, SE ratio 0.8613, exact bias 0.0063 | reported |
| `hazard_trim_reported` | `one_step_stacked_wrong_trim95_policy` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the one-step hazard LTMLE five-fold cross-fitted with ratio_trim=0.95 and hazards that ignore W, the known policy (treat with probability 0.7), read against its exact-law limit | none. The row is a diagnostic and states no verdict | bias -0.0336 to -0.0321, coverage 0.0250, SE ratio 0.6049, exact bias -0.0330 | reported |
| `hazard_trim_reported` | `share_iterative_in_sample_right_trim95_always_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of always-treat's positive node-1 factors that ratio_trim=0.95 caps in the per-horizon fit in sample, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.5025 against 0.5022 | reported |
| `hazard_trim_reported` | `share_iterative_in_sample_right_trim95_never_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of never-treat's positive node-1 factors that ratio_trim=0.95 caps in the per-horizon fit in sample, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.2343 against 0.2341 | reported |
| `hazard_trim_reported` | `share_iterative_in_sample_right_trim95_policy_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of the known policy (treat with probability 0.7)'s positive node-1 factors that ratio_trim=0.95 caps in the per-horizon fit in sample, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.1597 against 0.1597 | reported |
| `hazard_trim_reported` | `share_iterative_in_sample_right_trim99_always_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of always-treat's positive node-1 factors that ratio_trim=0.99 caps in the per-horizon fit in sample, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.1005 against 0.1004 | reported |
| `hazard_trim_reported` | `share_iterative_in_sample_right_trim99_never_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of never-treat's positive node-1 factors that ratio_trim=0.99 caps in the per-horizon fit in sample, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.0469 against 0.0468 | reported |
| `hazard_trim_reported` | `share_iterative_in_sample_right_trim99_policy_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of the known policy (treat with probability 0.7)'s positive node-1 factors that ratio_trim=0.99 caps in the per-horizon fit in sample, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.0319 against 0.0319 | reported |
| `hazard_trim_reported` | `share_iterative_stacked_right_trim95_always_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of always-treat's positive node-1 factors that ratio_trim=0.95 caps in the per-horizon fit five-fold cross-fitted, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.5025 against 0.5022 | reported |
| `hazard_trim_reported` | `share_iterative_stacked_right_trim95_never_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of never-treat's positive node-1 factors that ratio_trim=0.95 caps in the per-horizon fit five-fold cross-fitted, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.2343 against 0.2341 | reported |
| `hazard_trim_reported` | `share_iterative_stacked_right_trim95_policy_node1` | diagnostic | law LH (W uniform, one binary treatment with weak support for always-treat at small W, censoring and one cause at three nodes), the risk at node 3, n = 2,000: the share of the known policy (treat with probability 0.7)'s positive node-1 factors that ratio_trim=0.95 caps in the per-horizon fit five-fold cross-fitted, read against its population value | none. The row is a diagnostic and states no verdict | mean share 0.1597 against 0.1597 | reported |
<!-- /generated -->

The eight `hazard_trim_point` cells are the claim: with correct hazard regressions the trimmed
fits are unbiased for always-treat and the policy, on both algorithms, in sample and
cross-fitted. The `hazard_trim_necessity` cells are its control. With hazards that drop $W$, the
trimmed always-treat fits miss by 3.09 to 3.10 SD, on their exact limit of -0.0428 in risk units, and
each one's interval about that limit lies inside the margin. The untrimmed fits with the same
hazards stay unbiased, because the untrimmed weight corrects the hazard error.

## Reported readings

These rows carry no verdict.

**The plug-in diagnostic.** The trimmed fits' plug-in standard error is 0.38 to 0.43 of the
spread of the trimmed estimate (0.377 on the primary row, 0.386 to 0.431 on the point cells), and
the nominal 95% interval built on it covers 0.53 to 0.59.
It is a diagnostic, not a standard error, which is why the interval is withheld.

**The 0.99 trim.** Trimmed at 0.99 with the hazards that drop $W$, the always-treat fits read
-0.78 SD against an exact limit of -0.0148. A smaller trimmed share leaves a smaller remainder,
below what the study gates as a control.

**Never-treat** is not gated. Its W-blind remainder at 0.95 is 0.0063, about 0.70 SD, below
the 1.5 SD a gated control must reach.

**The trimmed share at node 1** reads its population value: 0.502 of the always-treat entries at
0.95, against 0.5022.

## Sizing

Every cell and the primary phase run 1,200 replicates of one stream. The count comes from the
declared rule at the planning bias of 0.05 SD, and a 1,000-draw pilot of every fit
(`tests/studies/option_ratio_trim_hazard_pilot.py`, on a stream no declared cell reads) kept it:
every positive's pilot bias and every control's offset from its limit read inside 0.12 SD, and
the rule's count stayed at 1,200, below the cap of 4,600. The design test reads the committed
pilot summary and recomputes the rule.

## Red-cell route

The study is registered under `reporting`, and no cell is red. The declared reading is in
`tests/canonical/option_ratio_trim_hazard/regenerate.py`: its 17 gated rows are bias rows, so a
red one is a defect suspect and never an owner row.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1200 | primary replications |
| `n` | 2000 | observations per replication |
| `independent_tests_passed` | 1 | truth tests passing |
| `independent_tests_total` | 1 | truth tests reported |
| `property_cells_passed` | 16 | gated property cells passing |
| `property_cells_total` | 16 | gated property cells reported |
| `max_standardized_bias` | 0.0575 | largest primary standardized bias |
| `min_coverage` | 0.5450 | lowest primary coverage of the plug-in diagnostic |
| `properties[hazard_trim_necessity/iterative_in_sample_always_trimmed]:standardized_bias` | -3.0977 | trimmed per-horizon fit with hazards that drop W |
| `properties[hazard_trim_necessity/one_step_stacked_always_trimmed]:standardized_bias` | -3.0892 | trimmed cross-fitted one-step fit with hazards that drop W |
| `properties[hazard_trim_necessity/iterative_in_sample_always_trimmed]:exact_bias` | -0.0428 | exact limit of the trimmed control |
| `properties[hazard_trim_point/iterative_in_sample_always]:se_ratio` | 0.3856 | lowest plug-in SE ratio of a trimmed point cell |
| `properties[hazard_trim_point/one_step_stacked_policy]:se_ratio` | 0.4310 | highest plug-in SE ratio of a trimmed point cell |
| `properties[hazard_trim_point/one_step_stacked_always]:coverage` | 0.5267 | lowest plug-in coverage of a trimmed point cell |
| `properties[hazard_trim_point/one_step_stacked_policy]:coverage` | 0.5867 | highest plug-in coverage of a trimmed point cell |
| `properties[hazard_trim_reported/iterative_in_sample_wrong_trim99_always]:standardized_bias` | -0.7764 | the 0.99 trim with hazards that drop W |
| `properties[hazard_trim_reported/iterative_in_sample_wrong_trim99_always]:exact_bias` | -0.0148 | its exact limit |
| `properties[hazard_trim_reported/iterative_in_sample_wrong_trim95_never]:exact_bias` | 0.0063 | exact limit of the never-treat W-blind fit at 0.95 |
| `properties[hazard_trim_reported/iterative_in_sample_wrong_trim95_never]:standardized_bias` | 0.7029 | its standardized bias |
| `properties[hazard_trim_reported/share_iterative_in_sample_right_trim95_always_node1]:mean_estimate` | 0.5025 | mean trimmed share of the 0.95 trim at node 1 |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor. No cell of this study reads it |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold. No cell of this study reads it |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen. No cell of this study reads it |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen. No cell of this study reads it |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound. No cell of this study reads it |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 12 | the same bound, in primary replications |

## Limitations

- **Consistent only with correct hazard regressions.** The trim removes double robustness on
  the trimmed share, so a wrong hazard regression leaves a bias that the untrimmed fit would
  correct.
- **Measured with node-wise logistic hazards that are correct.** The `G65` rows cover the
  composition, not a learner: with another hazard learner the claim holds only as far as that
  learner is consistent.
- **The two plans' risks at the last visit.** The gated cells scored no earlier visit and no
  difference, so those point estimates read experimental
  ([targets](../longitudinal-tmle.md#which-estimates-a-support-row-covers)).
- **No interval.** The trimmed fit withholds its standard error because trimming removes the score correction on the trimmed share, and its plug-in
  diagnostic understates the spread.
- **One three-node single-cause law with a baseline treatment.** The trim binds at node 1 only;
  the cap at later nodes rests on the unit tests. Rule regimens, competing risks, `node_bounds=`,
  pooled hazards, a modified treatment policy, covariates after baseline, `msm=`, weights and
  clusters with the option read experimental. Separable regimens with the option are refused.
- **Quantiles 0.95 and 0.99 only.** The gated cells trim at 0.95; the 0.99 rows are reported.
- **No comparator.** No package targets a trimmed hazard weight.

The trimmed point estimate is consistent when every node's hazard regression is. The trim
removes the double robustness on the trimmed share: with hazards that ignore W the always-treat
fit trimmed at 0.95 is biased by 3.1 SD, on its exact limit, where the untrimmed fit is not
(study option-ratio-trim-hazard, cells `hazard_trim_necessity`). Measured only with node-wise
logistic hazard regressions on a law where they are correct. With any other hazard learner the
claim holds only as far as that learner is consistent. Trimming leaves first-order error from
the hazard regressions, so the interval is withheld and the plug-in standard error is a
diagnostic, 0.38 to 0.43 of the spread of the trimmed estimate, with coverage 0.53 to 0.59.

Measured at n = 2,000 on a three-node single-cause law with one baseline treatment, for the
risk at node 3 under always-treat and a known policy that treats with probability 0.7. The trim
binds at node 1 only on that law. The cap at a later node rests on the hand-construction unit
tests of `tests/unit/test_longitudinal_ratio_trim_hazard.py` and their node-1-only mutation
control. Rule regimens, competing risks, `node_bounds=`, pooled hazards, a modified treatment
policy, covariates after baseline and `msm=` are not measured under a trim.

## Reproduction

`tests/canonical/option_ratio_trim_hazard/regenerate.py` regenerates the study and states the run
form. It runs no reference process, because the study has no comparator. The manifest records the
seeds, the margins, the estimator configuration and the source and result hashes, and the run log
records the commit, the clean tree and the wall time.
