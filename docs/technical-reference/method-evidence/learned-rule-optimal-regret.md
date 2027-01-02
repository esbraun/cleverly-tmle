# Regret allowance of the optimal rule

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). The change withholds the interval as `separated_score_plugin` in 4
of 328 committed draws of the `small_constant_effect` cells, and in none of 570 draws of its other
settings. Those cells are diagnostics with no verdict, and no label rests on the study. Its reader now counts a
withheld interval as a miss, where the reader of the recorded run would have stopped, so the result
stands.
The [check for a constant treatment
level](../inference.md#a-difference-with-a-constant-treatment-level) (X385) came later too: in the
first 400 samples of each setting it withholds the interval of the difference between the learned
value and the value of treating everyone in 12, all in cells with a small effect and no gate. An
older check already withheld 4 of them.
The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study checks the 95% interval of the value of the best possible treatment rule. The estimate is
the average value of the rules that the folds learned, and those rules are a little worse than the
best one. The gap is the *regret*, and it biases the estimate downward. The interval adds [an estimate
of it](../point-treatment-tmle.md#the-value-of-the-optimal-rule) to its upper end: the *allowance*.
The allowance keeps the coverage at 0.957 to 0.971 in all six gated settings, where the interval
without it covers as little as 0.840.

A pass here does not change the support label. Every fit of the optimal value reads `experimental`,
because this study also finds cases in which the interval misses the best value most of the time.

**No canonical implementation is compared.** No maintained package computes this interval. A zero-row
equivalence artifact records the absence.

## What was tested

| setting | declaration |
| --- | --- |
| law | $W_1 \sim U(-1, 1)$, $W_2 \sim \operatorname{Bernoulli}(0.5)$, $\operatorname{logit} g_0(1 \mid W) = 0.3 W_1 - 0.2 W_2$, and $\operatorname{logit} \bar Q_0(a, W) = 0.2 + 0.5 W_1 - 0.3 W_2 + a\, b(W)$ with a binary outcome. The *blip* $b$ sets the treatment effect of each unit. It is $0.1 + W_1$ except where a cell says otherwise. Every covariate after the second is standard normal noise, unrelated to the treatment and the outcome (`tests/studies/_learned_rule_optimal_regret_law.py`) |
| fit | `TMLE(learned_rule=LearnedRule(), estimands=["ey_optimal_rule"], n_folds=10, cv_evaluation=True, targeting_scheme="pooled", g_bounds="auto")` on 2,000 rows with the treatment probabilities known, except where a cell says otherwise |
| outcome learner | a logistic model with the products of the treatment and every covariate, correct for the law, except where a cell says otherwise |
| truth | the value of the rule that treats where $b(W) > 0$, by the trapezoid rule on 4,001 points of $W_1$ for each $W_2$. Each draw also refits every fold's rule, requires it to equal the fit's rule on every row, and integrates its value, which gives the true regret of that draw |
| draws | 2,000 for the primary, 8,000 for each gated setting and 2,000 or 4,000 for each reported one, 98,000 in all. A pilot with its own seeds sized them so that all gated cells pass together with a chance of 0.90 or more |
| seeds | `seed=20331281` and `resampling_seed=20331282` |
| policy | `gated` |

A cell's name is its setting and its reading: `value`, `none` (the contrast with treating no one) or
`all` (the contrast with treating everyone). The design, its gates and what each failure would have
meant were fixed before the run, in `tests/studies/learned_rule_optimal_regret.py`.
`tests/unit/test_learned_rule_optimal_regret_design.py` checks them.

## Accuracy against known truth

The primary is the optimal value with 2 covariates. Its gate is a 99% lower coverage end of at least
0.90, a bias inside 0.25 error SDs and an SE ratio inside 0.80 to 1.20. The regret is small there, so
the primary checks the interval and not the allowance.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| learned-rule law with blip 0.1 + W1 and 2 covariates, known treatment mechanism | `ey_optimal_rule[learned rule]` | value of the optimal rule | `cleverly` fold-evaluated CV-TMLE of the optimal rule's value, its interval with the allowance for regret | -0.0023 to -0.000529 | 0.9570 | 0.9967 | pass |
<!-- /generated -->

## Theory properties

| family | what must hold |
| --- | --- |
| `regret_coverage` | the 99% coverage interval inside 0.92 to 0.98 |
| `regret_large_sample` | the 99% coverage interval at or above 0.92 |
| `allowance_necessity` | controls that must fail: the same fits without the allowance, and with it on the lower end, cover below 0.92 |
| `regret_compositions`, `regret_limits` | nothing. They are reported |

No gate reads the bias or the SE ratio of these cells. The estimate stays below the optimal value by
the regret, and the allowance moves the interval, not the estimate.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `allowance_necessity` | `covariates_20__value__no_allowance` | control | blip 0.1 + W1, 20 covariates: the optimal value, the same fits without the allowance | control: the 99% coverage interval below 0.92 | coverage 0.8791 to 0.8974, without the allowance 0.8885 | pass |
| `allowance_necessity` | `covariates_20__value__wrong_side` | control | blip 0.1 + W1, 20 covariates: the optimal value, the same fits with the allowance on the other end | control: the 99% coverage interval below 0.92 | coverage 0.8835 to 0.9015, without the allowance 0.8885 | pass |
| `regret_compositions` | `contrasts__all` | diagnostic | 20 covariates, contrasts with known regimes: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9552 to 0.9707, without the allowance 0.8710 | reported |
| `regret_compositions` | `contrasts__none` | diagnostic | 20 covariates, contrasts with known regimes: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9481 to 0.9648, without the allowance 0.8845 | reported |
| `regret_compositions` | `contrasts__value` | diagnostic | 20 covariates, contrasts with known regimes: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9538 to 0.9696, without the allowance 0.8825 | reported |
| `regret_compositions` | `contrasts_reversed__all` | diagnostic | 20 covariates, the learned rule as the reference of the contrasts: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9500 to 0.9664, without the allowance 0.8625 | reported |
| `regret_compositions` | `contrasts_reversed__none` | diagnostic | 20 covariates, the learned rule as the reference of the contrasts: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9470 to 0.9639, without the allowance 0.8712 | reported |
| `regret_compositions` | `contrasts_reversed__value` | diagnostic | 20 covariates, the learned rule as the reference of the contrasts: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9618 to 0.9761, without the allowance 0.8845 | reported |
| `regret_compositions` | `ep_learner__value` | diagnostic | 2 covariates, `LearnedRule(loss='ep')`: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9546 to 0.9703, without the allowance 0.9440 | reported |
| `regret_compositions` | `levels__value_z0` | diagnostic | 20 covariates, an intermediate held at each level: the optimal value at level 0 | none. The row is a diagnostic and states no verdict | coverage 0.9648 to 0.9785, without the allowance 0.9447 | reported |
| `regret_compositions` | `levels__value_z1` | diagnostic | 20 covariates, an intermediate held at each level: the optimal value at level 1 | none. The row is a diagnostic and states no verdict | coverage 0.9576 to 0.9727, without the allowance 0.9133 | reported |
| `regret_compositions` | `strata__value` | diagnostic | 20 covariates, baseline strata on W2: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9593 to 0.9741, without the allowance 0.8832 | reported |
| `regret_compositions` | `strata__value_w2_0` | diagnostic | 20 covariates, baseline strata on W2: the optimal value in the stratum W2 = 0 | none. The row is a diagnostic and states no verdict | coverage 0.9571 to 0.9723, without the allowance 0.9110 | reported |
| `regret_compositions` | `strata__value_w2_1` | diagnostic | 20 covariates, baseline strata on W2: the optimal value in the stratum W2 = 1 | none. The row is a diagnostic and states no verdict | coverage 0.9590 to 0.9738, without the allowance 0.9185 | reported |
| `regret_compositions` | `weights__value` | diagnostic | 20 covariates, observation weights: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9483 to 0.9651, without the allowance 0.8652 | reported |
| `regret_coverage` | `covariates_10_500_rows__value` | positive | blip 0.1 + W1, 10 covariates, 500 rows: the optimal value | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9529 to 0.9645, without the allowance 0.9077 | pass |
| `regret_coverage` | `covariates_20_5_folds__value` | positive | blip 0.1 + W1, 20 covariates, 5 folds: the optimal value | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9583 to 0.9691, without the allowance 0.8756 | pass |
| `regret_coverage` | `covariates_20__value` | positive | blip 0.1 + W1, 20 covariates: the optimal value | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9572 to 0.9682, without the allowance 0.8885 | pass |
| `regret_coverage` | `covariates_2__value` | positive | blip 0.1 + W1, 2 covariates: the optimal value | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9510 to 0.9627, without the allowance 0.9494 | pass |
| `regret_coverage` | `covariates_30__value` | positive | blip 0.1 + W1, 30 covariates: the optimal value | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9582 to 0.9690, without the allowance 0.8403 | pass |
| `regret_large_sample` | `covariates_40_10000_rows__value` | positive | blip 0.1 + W1, 40 covariates, 10,000 rows: the optimal value | the 99% coverage interval at or above 0.92 | coverage 0.9655 to 0.9754, without the allowance 0.8931 | pass |
| `regret_limits` | `bic_learner__all` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 5 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.5313 to 0.5721, without the allowance 0.5370 | reported |
| `regret_limits` | `bic_learner__none` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 5 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.1895 to 0.2227, without the allowance 0.1745 | reported |
| `regret_limits` | `bic_learner__value` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 5 folds: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.3053 to 0.3436, without the allowance 0.2740 | reported |
| `regret_limits` | `no_effect__value` | diagnostic | no effect, 20 covariates: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9536 to 0.9751, without the allowance 0.9430 | reported |
| `regret_limits` | `ridge_learner__value` | diagnostic | blip 0.1 + W1, 20 covariates, a ridge outcome model: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9261 to 0.9538, without the allowance 0.8635 | reported |
| `regret_limits` | `small_constant_effect__all` | diagnostic | constant blip 0.15: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9685 to 0.9814, without the allowance 0.9385 | reported |
| `regret_limits` | `small_constant_effect__none` | diagnostic | constant blip 0.15: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8990 to 0.9225, without the allowance 0.8908 | reported |
| `regret_limits` | `small_constant_effect__value` | diagnostic | constant blip 0.15: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9289 to 0.9486, without the allowance 0.9173 | reported |
| `regret_limits` | `very_small_constant_effect__all` | diagnostic | constant blip 0.05: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9582 to 0.9732, without the allowance 0.9377 | reported |
| `regret_limits` | `very_small_constant_effect__none` | diagnostic | constant blip 0.05: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8996 to 0.9229, without the allowance 0.8868 | reported |
| `regret_limits` | `very_small_constant_effect__value` | diagnostic | constant blip 0.05: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9461 to 0.9632, without the allowance 0.9413 | reported |
| `regret_limits` | `very_weak_effect__all` | diagnostic | blip 0.05 W1: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9337 to 0.9527, without the allowance 0.9120 | reported |
| `regret_limits` | `very_weak_effect__none` | diagnostic | blip 0.05 W1: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9448 to 0.9621, without the allowance 0.9190 | reported |
| `regret_limits` | `very_weak_effect__value` | diagnostic | blip 0.05 W1: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9472 to 0.9642, without the allowance 0.9467 | reported |
| `regret_limits` | `weak_effect__all` | diagnostic | blip 0.15 W1: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9096 to 0.9318, without the allowance 0.8868 | reported |
| `regret_limits` | `weak_effect__none` | diagnostic | blip 0.15 W1: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9102 to 0.9323, without the allowance 0.8900 | reported |
| `regret_limits` | `weak_effect__value` | diagnostic | blip 0.15 W1: the optimal value | none. The row is a diagnostic and states no verdict | coverage 0.9423 to 0.9601, without the allowance 0.9370 | reported |
<!-- /generated -->

## Result

The primary and all 8 cells with a verdict pass, the 2 controls included.

"The learned rules' own value" is the easier question that `LearnedRuleValue()` asks, and its coverage is
that of the interval without the allowance. The regret and the allowance are averages in standard errors.

| setting | coverage | without the allowance | the learned rules' own value | true regret | allowance |
| --- | --- | --- | --- | --- | --- |
| 2 covariates | 0.9571 | 0.9494 | 0.9533 | 0.09 | 0.10 |
| 20 covariates | 0.9630 | 0.8885 | 0.9525 | 0.71 | 0.60 |
| 30 covariates | 0.9639 | 0.8403 | 0.9577 | 0.94 | 0.77 |
| 20 covariates, 5 folds | 0.9640 | 0.8756 | 0.9554 | 0.76 | 0.61 |
| 10 covariates, 500 rows | 0.9590 | 0.9077 | 0.9486 | 0.58 | 0.47 |
| 40 covariates, 10,000 rows | 0.9708 | 0.8931 | 0.9524 | 0.70 | 0.66 |

**More covariates.** The regret grows from 0.09 standard errors with 2 covariates to 0.94 with 30.
The allowance finds 81% to 85% of it with 10 to 30 covariates, and 95% with 40 covariates and 10,000
rows. That is enough here. The estimate sits low, so the lower end misses in only 0.2% to 0.7% of
those draws, and the upper end misses in 2.5% to 3.4%.

**The price.** The upper end moves by 0.47 to 0.77 standard errors with 10 or more covariates, so the
interval is 12% to 20% longer. With 2 covariates it is 3% longer.

**The controls.** With 20 covariates the interval covers 0.8885 without the allowance and
0.8928 with it on the wrong end.

### Compositions

These cells carry no gate. Each has 20 covariates, except the EP rule learner.

| composition | coverage | without the allowance | the learned rules' own value | true regret | allowance |
| --- | --- | --- | --- | --- | --- |
| the value beside known regimes | 0.9623 | 0.8825 | 0.9530 | 0.71 | 0.60 |
| against treating no one | 0.9570 | 0.8845 | 0.9500 | 0.68 | 0.57 |
| against treating everyone | 0.9635 | 0.8710 | 0.9590 | 0.73 | 0.62 |
| treating no one against the rule | 0.9560 | 0.8712 | 0.9515 | 0.68 | 0.58 |
| treating everyone against the rule | 0.9587 | 0.8625 | 0.9560 | 0.73 | 0.62 |
| weights | 0.9573 | 0.8652 | 0.9570 | 0.76 | 0.62 |
| strata on $W_2$, the marginal | 0.9673 | 0.8832 | 0.9510 | 0.71 | 0.60 |
| $W_2 = 0$ | 0.9653 | 0.9110 | 0.9500 | 0.52 | 0.44 |
| $W_2 = 1$ | 0.9670 | 0.9185 | 0.9525 | 0.51 | 0.43 |
| an intermediate held at 0 | 0.9722 | 0.9447 | 0.9625 | 0.44 | 0.37 |
| an intermediate held at 1 | 0.9657 | 0.9133 | 0.9567 | 0.58 | 0.49 |
| EP rule learner, 2 covariates | 0.9630 | 0.9440 | 0.9525 | 0.15 | 0.32 |

A contrast that subtracts the optimal value moves its lower end, and it covers as the same contrast
the other way round does.

### Where the interval still misses

These cells carry no gate either. The entry in parentheses is the coverage without the allowance.
The outcome model holds the products of the treatment and the 2 covariates, except where a row says
otherwise.

| setting | the value | against treating no one | against treating everyone |
| --- | --- | --- | --- |
| blip $0.05 W_1$ | 0.9563 (0.9467) | 0.9540 (0.9190) | 0.9437 (0.9120) |
| blip $0.15 W_1$ | 0.9517 (0.9370) | 0.9217 (0.8900) | 0.9213 (0.8868) |
| constant blip 0.05 | 0.9553 (0.9413) | 0.9117 (0.8868) | 0.9663 (0.9377) |
| constant blip 0.15 | 0.9393 (0.9173) | 0.9113 (0.8908) | 0.9755 (0.9385) |
| constant blip 0.20, terms chosen by BIC, 5 folds | 0.3242 (0.2740) | 0.2057 (0.1745) | 0.5517 (0.5370) |
| no effect, 20 covariates | 0.9655 (0.9430) | not read | not read |
| blip $0.1 + W_1$, 20 covariates, a ridge outcome model | 0.9410 (0.8635) | not read | not read |

**Small effects.** With an outcome model that fits the law, the value covers 0.939 to 0.956 and its
contrasts 0.911 to 0.976. Two things go wrong. At a constant blip of 0.15 the allowance is too small on
average: 0.22 standard errors for a regret of 0.36. At 0.05 it is right on average, 0.23 for both, but it
does not follow the regret of the single draw. In the draws whose interval for the contrast with
treating no one ends too low, the regret averages 0.43 standard errors and the allowance 0.19.

**No effect.** The regret is then exactly 0, because every rule has the same value. The allowance is
still 0.66 standard errors, so the interval is longer than it needs to be.

**A model that chooses its terms.** The BIC learner keeps an effect only when the data support it.
The best rule at a constant blip of 0.20 treats everyone. In 58% of the draws the learner drops the
effect in all 5 folds, so every fold's rule treats no one, and the contrast with treating no one reads
0 with the interval $[0, 0]$. Over all draws the allowance averages 0.18 standard errors for a regret
of 2.02. The interval covers the best value in 0.3242 of the draws and
the contrast with treating no one in 0.2057. The value of the learned rules themselves is covered in
0.9175.

**Ridge.** With a penalized model of every term the interval covers 0.9410. The allowance averages
0.48 standard errors for a regret of 0.83, a smaller share than without the penalty.

**What the output shows.** The summary prints the share of rows on which the rule could go either way.
A large share is a warning. It averages 82% with the BIC learner: 100% in the 58% of draws in which every
fold drops the effect, and 56% in the others, where the folds disagree. In those 58% the contrast with
treating no one reads 0 with the interval $[0, 0]$, and the summary has a note for it. A small share does
not show that the interval is right. Take the draws with at most 35% of such rows and an allowance of at
most 0.8 standard errors. At a constant blip of 0.05 they cover 0.9233 for the value and 0.8779 against
treating no one, and all draws cover 0.9553 and 0.9117.

## Fitting failures

No fit failed, in the primary or in any property cell.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 1 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 1 | of those, passing |
| `property_cells_total` | 8 | property cells with a verdict |
| `property_cells_passed` | 8 | of those, passing |
| `property_cells_reported` | 30 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `max_standardized_bias` | 0.0924 | absolute primary bias in error SDs |
| `performance[cleverly-learned-rule-optimal-regret/non_exceptional/ey_optimal_rule[learned rule]]:coverage` | 0.9570 | primary coverage |
| `min_coverage_ci_lower` | 0.9439 | its exact 99% lower endpoint, against 0.90 |
| `performance[cleverly-learned-rule-optimal-regret/non_exceptional/ey_optimal_rule[learned rule]]:se_ratio` | 0.9967 | primary SE ratio |
| `properties[regret_coverage/covariates_2__value]:coverage` | 0.9571 | 2 covariates, coverage |
| `properties[regret_coverage/covariates_2__value]:coverage_ci_lower` | 0.9510 | its lower endpoint, against 0.92 |
| `properties[regret_coverage/covariates_2__value]:coverage_ci_upper` | 0.9627 | its upper endpoint, against 0.98 |
| `properties[regret_coverage/covariates_2__value]:coverage_without` | 0.9494 | the same fits without the allowance |
| `properties[regret_coverage/covariates_20__value]:coverage` | 0.9630 | 20 covariates, coverage |
| `properties[regret_coverage/covariates_20__value]:coverage_ci_lower` | 0.9572 | its lower endpoint, against 0.92 |
| `properties[regret_coverage/covariates_20__value]:coverage_ci_upper` | 0.9682 | its upper endpoint, against 0.98 |
| `properties[regret_coverage/covariates_20__value]:coverage_without` | 0.8885 | the same fits without the allowance |
| `properties[regret_coverage/covariates_30__value]:coverage` | 0.9639 | 30 covariates, coverage |
| `properties[regret_coverage/covariates_30__value]:coverage_ci_lower` | 0.9582 | its lower endpoint, against 0.92 |
| `properties[regret_coverage/covariates_30__value]:coverage_ci_upper` | 0.9690 | its upper endpoint, against 0.98 |
| `properties[regret_coverage/covariates_30__value]:coverage_without` | 0.8403 | the same fits without the allowance |
| `properties[regret_coverage/covariates_20_5_folds__value]:coverage` | 0.9640 | 20 covariates, 5 folds, coverage |
| `properties[regret_coverage/covariates_20_5_folds__value]:coverage_ci_lower` | 0.9583 | its lower endpoint, against 0.92 |
| `properties[regret_coverage/covariates_20_5_folds__value]:coverage_ci_upper` | 0.9691 | its upper endpoint, against 0.98 |
| `properties[regret_coverage/covariates_20_5_folds__value]:coverage_without` | 0.8756 | the same fits without the allowance |
| `properties[regret_coverage/covariates_10_500_rows__value]:coverage` | 0.9590 | 10 covariates, 500 rows, coverage |
| `properties[regret_coverage/covariates_10_500_rows__value]:coverage_ci_lower` | 0.9529 | its lower endpoint, against 0.92 |
| `properties[regret_coverage/covariates_10_500_rows__value]:coverage_ci_upper` | 0.9645 | its upper endpoint, against 0.98 |
| `properties[regret_coverage/covariates_10_500_rows__value]:coverage_without` | 0.9077 | the same fits without the allowance |
| `properties[regret_large_sample/covariates_40_10000_rows__value]:coverage` | 0.9708 | 40 covariates, 10,000 rows, coverage |
| `properties[regret_large_sample/covariates_40_10000_rows__value]:coverage_ci_lower` | 0.9655 | its lower endpoint, against 0.92 |
| `properties[regret_large_sample/covariates_40_10000_rows__value]:coverage_without` | 0.8931 | the same fits without the allowance |
| `properties[regret_coverage/covariates_30__value]:regret_in_se` | 0.9440 | 30 covariates, mean true regret in standard errors |
| `properties[regret_coverage/covariates_30__value]:allowance_in_se` | 0.7730 | 30 covariates, mean allowance in standard errors |
| `properties[allowance_necessity/covariates_20__value__no_allowance]:coverage_ci_upper` | 0.8974 | 20 covariates without the allowance, upper endpoint, which must lie below 0.92 |
| `properties[allowance_necessity/covariates_20__value__wrong_side]:coverage_ci_upper` | 0.9015 | 20 covariates with the allowance on the other end, upper endpoint, which must lie below 0.92 |
| `properties[regret_compositions/contrasts_reversed__none]:coverage` | 0.9560 | lowest coverage of a composition, reported |
| `properties[regret_limits/very_weak_effect__value]:coverage` | 0.9563 | blip 0.05 W1, the optimal value, coverage, reported |
| `properties[regret_limits/very_weak_effect__none]:coverage` | 0.9540 | blip 0.05 W1, the contrast with treating no one, coverage, reported |
| `properties[regret_limits/very_weak_effect__all]:coverage` | 0.9437 | blip 0.05 W1, the contrast with treating everyone, coverage, reported |
| `properties[regret_limits/weak_effect__value]:coverage` | 0.9517 | blip 0.15 W1, the optimal value, coverage, reported |
| `properties[regret_limits/weak_effect__none]:coverage` | 0.9217 | blip 0.15 W1, the contrast with treating no one, coverage, reported |
| `properties[regret_limits/weak_effect__all]:coverage` | 0.9213 | blip 0.15 W1, the contrast with treating everyone, coverage, reported |
| `properties[regret_limits/very_small_constant_effect__value]:coverage` | 0.9553 | constant blip 0.05, the optimal value, coverage, reported |
| `properties[regret_limits/very_small_constant_effect__none]:coverage` | 0.9117 | constant blip 0.05, the contrast with treating no one, coverage, reported |
| `properties[regret_limits/very_small_constant_effect__all]:coverage` | 0.9663 | constant blip 0.05, the contrast with treating everyone, coverage, reported |
| `properties[regret_limits/small_constant_effect__value]:coverage` | 0.9393 | constant blip 0.15, the optimal value, coverage, reported |
| `properties[regret_limits/small_constant_effect__none]:coverage` | 0.9113 | constant blip 0.15, the contrast with treating no one, coverage, reported |
| `properties[regret_limits/small_constant_effect__all]:coverage` | 0.9755 | constant blip 0.15, the contrast with treating everyone, coverage, reported |
| `properties[regret_limits/bic_learner__value]:coverage` | 0.3242 | terms chosen by BIC, the optimal value, coverage, reported |
| `properties[regret_limits/bic_learner__none]:coverage` | 0.2057 | terms chosen by BIC, the contrast with treating no one, coverage, reported |
| `properties[regret_limits/bic_learner__all]:coverage` | 0.5517 | terms chosen by BIC, the contrast with treating everyone, coverage, reported |
| `properties[regret_limits/bic_learner__value]:learned_coverage` | 0.9175 | terms chosen by BIC, coverage of the learned rules' own value |
| `properties[regret_limits/bic_learner__value]:regret_in_se` | 2.0184 | terms chosen by BIC, mean true regret in standard errors |
| `properties[regret_limits/bic_learner__value]:allowance_in_se` | 0.1820 | terms chosen by BIC, mean allowance in standard errors |
| `properties[regret_limits/no_effect__value]:coverage` | 0.9655 | no effect, 20 covariates, coverage, reported |
| `properties[regret_limits/ridge_learner__value]:coverage` | 0.9410 | ridge outcome model, coverage, reported |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in error SDs |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical SDs |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | the failed-fit bound of the committed run |
| `margin:subject_failures_allowed` | 20 | failed primary fits that bound allows per setting |

## Limitations

| limit | what it means for use |
| --- | --- |
| the label does not change | the gated cells have clear effects and an outcome model with a fixed set of terms that fits the law. No number of a fit shows whether both hold, so every fit of the optimal value reads `experimental` |
| the added covariates are noise | they change neither the outcome nor the treatment, so the best rule reads $W_1$ alone. A best rule that needs many covariates is not measured |
| the outcome model can express the best rule | with a model that cannot, the learned rules settle on a worse rule. The allowance does not see that gap, and the [optimal-value study](learned-rule-optimal-value.md) measures it |
| models that choose their terms | one kind is measured, at one effect. The reference file `tests/unit/test_optimal_rule_regret.py` shows the same shortfall at three effects |
| the allowance needs folds and two arms | an in-sample fit, more than two arms and the classification rule learner have none, and their intervals leave the regret out |
| known treatment probabilities | every cell declares them. A fit that estimates them is not measured here |
| compositions one at a time | each is measured at one law with 20 covariates and 10 folds. Clusters, the stacked report, fold targeting and several splits are not measured |
| a binary treatment and a binary outcome | a continuous outcome is not measured |
| no comparator | the study rests on the truth and on the controls |

## Reproduction

`tests/canonical/learned_rule_optimal_regret/regenerate.py` is the run, in three shards that one
command merges. The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_optimal_regret/manifest.json) records the commit, the seeds and the artifact hashes, and the
[run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_optimal_regret/run.log) the environment. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_optimal_regret/properties.csv) hold every cell's row, with the
coverage without the allowance, the coverage of the learned rules' own value, and the mean regret and
allowance. The [harness columns](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_optimal_regret/harness.csv.gz) hold the same readings of each
primary draw.
