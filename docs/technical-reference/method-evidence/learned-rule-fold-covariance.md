# Covariance between folds of a learned rule

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). The change withholds the interval as `separated_score_plugin` in
36 of 600 committed draws of the `fold_targeting` cells, 12 of 600 of the `levels` cells, 9 of 600
of the `strata` cells and 19 of 2,300 of the 500-row cells, and in none of 1,290 draws of its other
gated settings. The committed verdicts describe the intervals of the earlier code. They project to
the intervals that are still shown: 33 of the 36 withheld `fold_targeting` intervals had covered,
which leaves the coverage of the rest at about 0.940, against 0.939 for all. That is a projection
and not a verdict, and no SE ratio was projected. Counted as misses, the withheld intervals would
bring the 99% lower bound of the `fold_targeting`, `levels` and `strata` values below the gate of
0.92. The study's reader now counts a withheld interval as a miss. The
reader of the recorded run would have stopped there. No label rests on the study, because every
learned-rule value reads `experimental`, so the result stands. The
[check for a constant treatment level](../inference.md#a-difference-with-a-constant-treatment-level)
(X385) came later too. The 176,000 samples of eight settings, which decide 16 coverage gates, were
screened for a constant level, and the marked ones were fitted again with the check. It withholds
0.3% to 2.5% of their intervals. In the first screens of all settings, X337 already withheld 22 of the
65 marked samples. Over the shown intervals all 16 hold.
With the withheld ones as misses six fail: two of the 500-row setting, two of `strata`, one of
`levels` and `five_splits`. The study's gate for a floor is the reading with misses, so a new run
with the check would show these six red. The result stands, because the check changes no interval
that is still shown and no label rests on the study. The coverage over the shown intervals is a diagnostic without
a gate. The [recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study checks the 95% interval of a learned rule's value, and of its contrasts with treating no
one and everyone, where the rule is hard to learn. The variance of these estimates is the variance of the influence curve plus
$\max(0, C)$, where $C$ estimates [the covariance between the
folds](../point-treatment-tmle.md#the-covariance-between-the-folds). Without that term the interval
covers about 0.89 for the value and 0.85 for a contrast when the treatment has no effect.

A pass here does not change the support label. Every fit of the learned rule's own value reads
`experimental` ([the label](../point-treatment-tmle.md#the-label-of-a-learned-rules-value)).

**No canonical implementation is compared.** No maintained package computes this variance. A zero-row
equivalence artifact records the absence.

## What was tested

| setting | declaration |
| --- | --- |
| law | $W_1 \sim U(-1, 1)$, $W_2 \sim \operatorname{Bernoulli}(0.5)$, $\operatorname{logit} g_0(1 \mid W) = 0.3 W_1 - 0.2 W_2$, and $\operatorname{logit} \bar Q_0(a, W) = 0.2 + 0.5 W_1 - 0.3 W_2 + a\, b(W)$ with a binary outcome. The *blip* $b$ sets the treatment effect of each unit. The intermediate, cluster and weight cells add a main effect of the intermediate, a normal cluster effect and a weight of 2.5 where $W_1 > 0$ (`tests/studies/_learned_rule_fold_covariance_law.py`) |
| fit | `TMLE(learned_rule=LearnedRule(), n_folds=10, cv_evaluation=True, targeting_scheme="pooled", g_bounds="auto")` on 2,000 rows, with treating no one and everyone beside the rule, and the treatment probabilities known, except where a cell says otherwise |
| outcome learner | a logistic model with the products of its columns, correct for the law, except where a cell says otherwise |
| truth | the value of the fit's own fold rules. Each draw refits every fold's rule, requires it to equal the fit's rule on every row, and integrates its value by the trapezoid rule on 4,001 points of $W_1$ for each $W_2$ |
| draws | 2,000 for the primary and 432,000 for the properties, 2,000 to 100,000 to a setting. A pilot with its own seeds sized them so that all gated cells pass together with a chance of 0.90 or more |
| seeds | `seed=20332081` and `resampling_seed=20332082` |
| policy | `gated` |

A cell's name is its setting and its reading: `value`, `none` (the contrast with treating no one) or
`all` (the contrast with treating everyone). The design, its gates and what each failure would have
meant were fixed before the run, in `tests/studies/learned_rule_fold_covariance.py`.
`tests/unit/test_learned_rule_fold_covariance_design.py` checks them.

## Accuracy against known truth

The primary is the learned value where the treatment has no effect. Its gate is a 99% lower coverage end of at least
0.90, a bias inside 0.25 error SDs and an SE ratio inside 0.80 to 1.20.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| learned-rule law with no treatment effect for any unit, known treatment mechanism | `ey_learned_rule[learned rule]` | fold average of the value of the rule learned on each fold's training rows | `cleverly` fold-evaluated CV-TMLE of the learned-rule value, its variance with the covariance between the folds | -0.0013 to 0.000981 | 0.9355 | 0.9766 | pass |
<!-- /generated -->

## Theory properties

| family | what must hold |
| --- | --- |
| `unsettled_coverage` | the 99% coverage interval of the value and of both contrasts at or above 0.92, and the 99% SE-ratio interval inside 0.93 to 1.07. At 500 rows only the value reads the SE ratio |
| `contrast_calls` | the same coverage gate for the contrasts that `result.contrast()` forms |
| `settled_calibration` | where the rules settle, the 99% coverage interval inside 0.92 to 0.98 and the SE-ratio gate. With 20 covariates only the value reads the SE ratio |
| `rule_learner_coverage`, `composition_coverage` | the coverage and SE-ratio gates for the value |
| `term_necessity` | controls that must fail: the same fits without the term cover below 0.92, and the sum of the squares $(\omega_v T_{vu})^2$ in place of $C$ gives an SE ratio above 1.07 |
| `composition_contrasts`, `coverage_limits` | nothing. They are reported |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `composition_contrasts` | `clusters_200__all` | diagnostic | no effect, 200 clusters of 10 rows: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9303 to 0.9444, SE ratio 0.9522 to 0.9923 | reported |
| `composition_contrasts` | `clusters_200__none` | diagnostic | no effect, 200 clusters of 10 rows: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9253 to 0.9399, SE ratio 0.9422 to 0.9853 | reported |
| `composition_contrasts` | `estimated_mechanism__all` | diagnostic | no effect, treatment mechanism estimated by a correct model: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9281 to 0.9424, SE ratio 0.9521 to 0.9934 | reported |
| `composition_contrasts` | `estimated_mechanism__none` | diagnostic | no effect, treatment mechanism estimated by a correct model: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9248 to 0.9394, SE ratio 0.9456 to 0.9872 | reported |
| `composition_contrasts` | `five_splits__all` | diagnostic | no effect, the mean over five splits: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9253 to 0.9399, SE ratio 0.9515 to 0.9926 | reported |
| `composition_contrasts` | `five_splits__none` | diagnostic | no effect, the mean over five splits: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9351 to 0.9486, SE ratio 0.9669 to 1.0087 | reported |
| `composition_contrasts` | `fold_targeting__all` | diagnostic | no effect, `targeting_scheme='fold'`: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9307 to 0.9371, SE ratio 0.9588 to 0.9770 | reported |
| `composition_contrasts` | `fold_targeting__none` | diagnostic | no effect, `targeting_scheme='fold'`: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9304 to 0.9369, SE ratio 0.9580 to 0.9763 | reported |
| `composition_contrasts` | `levels__all_z0` | diagnostic | no effect, an intermediate held at each level: its contrast with treating everyone at level 0 | none. The row is a diagnostic and states no verdict | coverage 0.9330 to 0.9468, SE ratio 0.9272 to 0.9716 | reported |
| `composition_contrasts` | `levels__all_z1` | diagnostic | no effect, an intermediate held at each level: its contrast with treating everyone at level 1 | none. The row is a diagnostic and states no verdict | coverage 0.9357 to 0.9492, SE ratio 0.9445 to 0.9879 | reported |
| `composition_contrasts` | `levels__none_z0` | diagnostic | no effect, an intermediate held at each level: its contrast with treating no one at level 0 | none. The row is a diagnostic and states no verdict | coverage 0.9306 to 0.9446, SE ratio 0.9244 to 0.9707 | reported |
| `composition_contrasts` | `levels__none_z1` | diagnostic | no effect, an intermediate held at each level: its contrast with treating no one at level 1 | none. The row is a diagnostic and states no verdict | coverage 0.9299 to 0.9440, SE ratio 0.9292 to 0.9707 | reported |
| `composition_contrasts` | `stacked__all` | diagnostic | no effect, the stacked report: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9269 to 0.9413, SE ratio 0.9595 to 1.0017 | reported |
| `composition_contrasts` | `stacked__none` | diagnostic | no effect, the stacked report: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9259 to 0.9404, SE ratio 0.9513 to 0.9933 | reported |
| `composition_contrasts` | `strata__all` | diagnostic | no effect, baseline strata on W2: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9273 to 0.9391, SE ratio 0.9569 to 0.9908 | reported |
| `composition_contrasts` | `strata__all_w2_0` | diagnostic | no effect, baseline strata on W2: its contrast with treating everyone in the stratum W2 = 0 | none. The row is a diagnostic and states no verdict | coverage 0.9300 to 0.9416, SE ratio 0.8975 to 0.9315 | reported |
| `composition_contrasts` | `strata__all_w2_1` | diagnostic | no effect, baseline strata on W2: its contrast with treating everyone in the stratum W2 = 1 | none. The row is a diagnostic and states no verdict | coverage 0.9311 to 0.9426, SE ratio 0.9136 to 0.9473 | reported |
| `composition_contrasts` | `strata__none` | diagnostic | no effect, baseline strata on W2: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9240 to 0.9361, SE ratio 0.9473 to 0.9821 | reported |
| `composition_contrasts` | `strata__none_w2_0` | diagnostic | no effect, baseline strata on W2: its contrast with treating no one in the stratum W2 = 0 | none. The row is a diagnostic and states no verdict | coverage 0.9280 to 0.9398, SE ratio 0.8968 to 0.9311 | reported |
| `composition_contrasts` | `strata__none_w2_1` | diagnostic | no effect, baseline strata on W2: its contrast with treating no one in the stratum W2 = 1 | none. The row is a diagnostic and states no verdict | coverage 0.9313 to 0.9428, SE ratio 0.9071 to 0.9408 | reported |
| `composition_contrasts` | `weights__all` | diagnostic | no effect, observation weights: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9263 to 0.9329, SE ratio 0.9537 to 0.9725 | reported |
| `composition_contrasts` | `weights__none` | diagnostic | no effect, observation weights: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9281 to 0.9346, SE ratio 0.9525 to 0.9712 | reported |
| `composition_coverage` | `clusters_200__value` | positive | no effect, 200 clusters of 10 rows: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9355 to 0.9490, SE ratio 0.9641 to 1.0057 | pass |
| `composition_coverage` | `estimated_mechanism__value` | positive | no effect, treatment mechanism estimated by a correct model: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9295 to 0.9437, SE ratio 0.9628 to 1.0029 | pass |
| `composition_coverage` | `five_splits__value` | positive | no effect, the mean over five splits: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9328 to 0.9466, SE ratio 0.9828 to 1.0248 | pass |
| `composition_coverage` | `fold_targeting__value` | positive | no effect, `targeting_scheme='fold'`: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9354 to 0.9416, SE ratio 0.9792 to 0.9973 | pass |
| `composition_coverage` | `levels__value_z0` | positive | no effect, an intermediate held at each level: the learned value at level 0 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9367 to 0.9501, SE ratio 0.9702 to 1.0126 | pass |
| `composition_coverage` | `levels__value_z1` | positive | no effect, an intermediate held at each level: the learned value at level 1 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9380 to 0.9512, SE ratio 0.9722 to 1.0141 | pass |
| `composition_coverage` | `stacked__value` | positive | no effect, the stacked report: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9299 to 0.9440, SE ratio 0.9774 to 1.0196 | pass |
| `composition_coverage` | `strata__value` | positive | no effect, baseline strata on W2: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9319 to 0.9434, SE ratio 0.9721 to 1.0054 | pass |
| `composition_coverage` | `strata__value_w2_0` | positive | no effect, baseline strata on W2: the learned value in the stratum W2 = 0 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9270 to 0.9388, SE ratio 0.9745 to 1.0087 | pass |
| `composition_coverage` | `strata__value_w2_1` | positive | no effect, baseline strata on W2: the learned value in the stratum W2 = 1 | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9249 to 0.9369, SE ratio 0.9685 to 1.0022 | pass |
| `composition_coverage` | `weights__value` | positive | no effect, observation weights: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9311 to 0.9375, SE ratio 0.9780 to 0.9965 | pass |
| `contrast_calls` | `constant_effect__all` | positive | constant blip 0.05: its contrast with treating everyone from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9391 to 0.9430, SE ratio 0.9493 to 0.9614 | pass |
| `contrast_calls` | `constant_effect__none` | positive | constant blip 0.05: its contrast with treating no one from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9284 to 0.9325, SE ratio 0.9783 to 0.9902 | pass |
| `contrast_calls` | `no_effect_5_folds__all` | positive | no effect, 5 folds: its contrast with treating everyone from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9397 to 0.9528, SE ratio 0.9688 to 1.0115 | pass |
| `contrast_calls` | `no_effect_5_folds__none` | positive | no effect, 5 folds: its contrast with treating no one from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9293 to 0.9434, SE ratio 0.9586 to 0.9993 | pass |
| `contrast_calls` | `no_effect__all` | positive | no effect: its contrast with treating everyone from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9289 to 0.9364, SE ratio 0.9620 to 0.9841 | pass |
| `contrast_calls` | `no_effect__none` | positive | no effect: its contrast with treating no one from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9314 to 0.9388, SE ratio 0.9617 to 0.9839 | pass |
| `contrast_calls` | `weak_effect__all` | positive | blip 0.15 W1: its contrast with treating everyone from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9346 to 0.9434, SE ratio 0.9650 to 0.9915 | pass |
| `contrast_calls` | `weak_effect__none` | positive | blip 0.15 W1: its contrast with treating no one from `result.contrast()` | the 99% coverage interval at or above 0.92 | coverage 0.9322 to 0.9412, SE ratio 0.9614 to 0.9878 | pass |
| `coverage_limits` | `bic_10_folds__all` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 10 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.8649 to 0.9022, SE ratio 0.8396 to 0.9117 | reported |
| `coverage_limits` | `bic_10_folds__none` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 10 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8944 to 0.9276, SE ratio 0.5959 to 0.6976 | reported |
| `coverage_limits` | `bic_10_folds__value` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 10 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.8767 to 0.9124, SE ratio 0.9573 to 1.0578 | reported |
| `coverage_limits` | `bic_5_folds__all` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 5 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.8837 to 0.9184, SE ratio 0.8834 to 0.9583 | reported |
| `coverage_limits` | `bic_5_folds__none` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 5 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9473 to 0.9704, SE ratio 0.6584 to 0.7660 | reported |
| `coverage_limits` | `bic_5_folds__value` | diagnostic | constant blip 0.20, outcome terms chosen by BIC, 5 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9206 to 0.9493, SE ratio 1.0384 to 1.1399 | reported |
| `coverage_limits` | `boosting__value` | diagnostic | no effect, boosted trees on 4 covariates, 1,000 rows, 5 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9434 to 0.9674, SE ratio 1.0053 to 1.0901 | reported |
| `coverage_limits` | `clusters_30__value` | diagnostic | no effect, 30 clusters of 34 rows: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9338 to 0.9475, SE ratio 0.9542 to 0.9941 | reported |
| `coverage_limits` | `main_terms_05_10_folds__all` | diagnostic | constant blip 0.05, main-terms outcome model, 10 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9145 to 0.9300, SE ratio 0.5426 to 0.5745 | reported |
| `coverage_limits` | `main_terms_05_10_folds__none` | diagnostic | constant blip 0.05, main-terms outcome model, 10 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8513 to 0.8713, SE ratio 0.8435 to 0.8835 | reported |
| `coverage_limits` | `main_terms_05_10_folds__value` | diagnostic | constant blip 0.05, main-terms outcome model, 10 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.8839 to 0.9018, SE ratio 0.9580 to 1.0022 | reported |
| `coverage_limits` | `main_terms_05_5_folds__all` | diagnostic | constant blip 0.05, main-terms outcome model, 5 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9347 to 0.9483, SE ratio 0.5771 to 0.6109 | reported |
| `coverage_limits` | `main_terms_05_5_folds__none` | diagnostic | constant blip 0.05, main-terms outcome model, 5 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8861 to 0.9039, SE ratio 0.8561 to 0.8941 | reported |
| `coverage_limits` | `main_terms_05_5_folds__value` | diagnostic | constant blip 0.05, main-terms outcome model, 5 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9050 to 0.9213, SE ratio 0.9595 to 0.9996 | reported |
| `coverage_limits` | `main_terms_10_10_folds__all` | diagnostic | constant blip 0.10, main-terms outcome model, 10 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9512 to 0.9630, SE ratio 0.3763 to 0.4069 | reported |
| `coverage_limits` | `main_terms_10_10_folds__none` | diagnostic | constant blip 0.10, main-terms outcome model, 10 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8621 to 0.8815, SE ratio 0.9350 to 0.9778 | reported |
| `coverage_limits` | `main_terms_10_10_folds__value` | diagnostic | constant blip 0.10, main-terms outcome model, 10 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9046 to 0.9209, SE ratio 0.9800 to 1.0252 | reported |
| `coverage_limits` | `main_terms_10_5_folds__all` | diagnostic | constant blip 0.10, main-terms outcome model, 5 folds: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9638 to 0.9739, SE ratio 0.4193 to 0.4569 | reported |
| `coverage_limits` | `main_terms_10_5_folds__none` | diagnostic | constant blip 0.10, main-terms outcome model, 5 folds: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.8872 to 0.9049, SE ratio 0.9675 to 1.0103 | reported |
| `coverage_limits` | `main_terms_10_5_folds__value` | diagnostic | constant blip 0.10, main-terms outcome model, 5 folds: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9195 to 0.9345, SE ratio 1.0200 to 1.0661 | reported |
| `coverage_limits` | `no_effect_for_most__all` | diagnostic | no effect for 60% of units, a correct outcome model: its contrast with treating everyone | none. The row is a diagnostic and states no verdict | coverage 0.9233 to 0.9515, SE ratio 0.9167 to 0.9974 | reported |
| `coverage_limits` | `no_effect_for_most__none` | diagnostic | no effect for 60% of units, a correct outcome model: its contrast with treating no one | none. The row is a diagnostic and states no verdict | coverage 0.9372 to 0.9626, SE ratio 0.9598 to 1.0395 | reported |
| `coverage_limits` | `no_effect_for_most__value` | diagnostic | no effect for 60% of units, a correct outcome model: the learned value | none. The row is a diagnostic and states no verdict | coverage 0.9327 to 0.9591, SE ratio 0.9444 to 1.0273 | reported |
| `rule_learner_coverage` | `blip_learner__value` | positive | no effect, `LearnedRule(loss='blip')`: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9402 to 0.9509, SE ratio 0.9866 to 1.0199 | pass |
| `rule_learner_coverage` | `classification_learner__value` | positive | no effect, `LearnedRule(loss='weighted_classification')`: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9375 to 0.9485, SE ratio 0.9731 to 1.0069 | pass |
| `rule_learner_coverage` | `ep_learner__value` | positive | no effect, `LearnedRule(loss='ep')`: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9407 to 0.9500, SE ratio 0.9976 to 1.0273 | pass |
| `settled_calibration` | `settled_20_covariates__all` | positive | blip 0.1 + W1, 20 covariates: its contrast with treating everyone | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9477 to 0.9564, SE ratio 1.0107 to 1.0404 | pass |
| `settled_calibration` | `settled_20_covariates__none` | positive | blip 0.1 + W1, 20 covariates: its contrast with treating no one | the 99% coverage interval inside 0.92 to 0.98 | coverage 0.9468 to 0.9557, SE ratio 1.0039 to 1.0343 | pass |
| `settled_calibration` | `settled_20_covariates__value` | positive | blip 0.1 + W1, 20 covariates: the learned value | the 99% coverage interval inside 0.92 to 0.98; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9495 to 0.9581, SE ratio 1.0049 to 1.0340 | pass |
| `settled_calibration` | `settled__all` | positive | blip 0.1 + W1: its contrast with treating everyone | the 99% coverage interval inside 0.92 to 0.98; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9484 to 0.9605, SE ratio 0.9922 to 1.0328 | pass |
| `settled_calibration` | `settled__none` | positive | blip 0.1 + W1: its contrast with treating no one | the 99% coverage interval inside 0.92 to 0.98; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9407 to 0.9537, SE ratio 0.9851 to 1.0281 | pass |
| `settled_calibration` | `settled__value` | positive | blip 0.1 + W1: the learned value | the 99% coverage interval inside 0.92 to 0.98; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9427 to 0.9555, SE ratio 0.9802 to 1.0222 | pass |
| `term_necessity` | `no_effect__all__curve_alone` | control | no effect: its contrast with treating everyone, the same fits without the term | control: the 99% coverage interval below 0.92 | coverage 0.8400 to 0.8508, SE ratio 0.7662 to 0.7833 | pass |
| `term_necessity` | `no_effect__none__curve_alone` | control | no effect: its contrast with treating no one, the same fits without the term | control: the 99% coverage interval below 0.92 | coverage 0.8428 to 0.8535, SE ratio 0.7667 to 0.7836 | pass |
| `term_necessity` | `no_effect__value__curve_alone` | control | no effect: the learned value, the same fits without the term | control: the 99% coverage interval below 0.92 | coverage 0.8814 to 0.8909, SE ratio 0.7996 to 0.8168 | pass |
| `term_necessity` | `no_effect__value__squared_transfers` | control | no effect: the learned value, the same fits with the squares of the transfers as the term | control: the 99% SE-ratio interval above 1.07 | coverage 0.9823 to 0.9860, SE ratio 1.3511 to 1.3806 | pass |
| `unsettled_coverage` | `constant_effect__all` | positive | constant blip 0.05: its contrast with treating everyone | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9379 to 0.9418, SE ratio 0.9495 to 0.9613 | pass |
| `unsettled_coverage` | `constant_effect__none` | positive | constant blip 0.05: its contrast with treating no one | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9279 to 0.9320, SE ratio 0.9782 to 0.9901 | pass |
| `unsettled_coverage` | `constant_effect__value` | positive | constant blip 0.05: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9374 to 0.9413, SE ratio 0.9853 to 0.9970 | pass |
| `unsettled_coverage` | `no_effect_500_rows__all` | positive | no effect, 500 rows: its contrast with treating everyone | the 99% coverage interval at or above 0.92 | coverage 0.9289 to 0.9364, SE ratio 0.9555 to 0.9771 | pass |
| `unsettled_coverage` | `no_effect_500_rows__none` | positive | no effect, 500 rows: its contrast with treating no one | the 99% coverage interval at or above 0.92 | coverage 0.9302 to 0.9376, SE ratio 0.9611 to 0.9827 | pass |
| `unsettled_coverage` | `no_effect_500_rows__value` | positive | no effect, 500 rows: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9369 to 0.9440, SE ratio 0.9791 to 1.0006 | pass |
| `unsettled_coverage` | `no_effect_5_folds__all` | positive | no effect, 5 folds: its contrast with treating everyone | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9394 to 0.9525, SE ratio 0.9682 to 1.0120 | pass |
| `unsettled_coverage` | `no_effect_5_folds__none` | positive | no effect, 5 folds: its contrast with treating no one | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9292 to 0.9433, SE ratio 0.9580 to 0.9995 | pass |
| `unsettled_coverage` | `no_effect_5_folds__value` | positive | no effect, 5 folds: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9356 to 0.9491, SE ratio 0.9835 to 1.0230 | pass |
| `unsettled_coverage` | `no_effect__all` | positive | no effect: its contrast with treating everyone | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9288 to 0.9363, SE ratio 0.9622 to 0.9835 | pass |
| `unsettled_coverage` | `no_effect__none` | positive | no effect: its contrast with treating no one | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9311 to 0.9385, SE ratio 0.9622 to 0.9836 | pass |
| `unsettled_coverage` | `no_effect__value` | positive | no effect: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9339 to 0.9411, SE ratio 0.9806 to 1.0024 | pass |
| `unsettled_coverage` | `weak_effect__all` | positive | blip 0.15 W1: its contrast with treating everyone | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9342 to 0.9430, SE ratio 0.9650 to 0.9912 | pass |
| `unsettled_coverage` | `weak_effect__none` | positive | blip 0.15 W1: its contrast with treating no one | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9319 to 0.9409, SE ratio 0.9613 to 0.9881 | pass |
| `unsettled_coverage` | `weak_effect__value` | positive | blip 0.15 W1: the learned value | the 99% coverage interval at or above 0.92; the 99% SE-ratio interval inside 0.93 to 1.07 | coverage 0.9391 to 0.9476, SE ratio 0.9856 to 1.0127 | pass |
<!-- /generated -->

## Result

The primary and all 47 cells with a verdict pass, the 4 controls included. With no effect at 2,000 rows, coverage rises from
0.886 to 0.938 for the value and from 0.846 and 0.848 to 0.933 and 0.935 for the contrasts. It does not reach 0.95. Over
the gated cells where the rules do not settle, coverage is 0.930 to 0.947.

Each entry gives the coverage of the reported interval, and in parentheses that of the same fits
without the term, read as estimate plus or minus 1.96 standard errors. For 30 clusters it uses the $t$ quantile of
the reported interval.

| setting | the value | against treating no one | against treating everyone |
| --- | --- | --- | --- |
| no effect | 0.9376 (0.8862) | 0.9349 (0.8482) | 0.9326 (0.8455) |
| blip $0.15 W_1$ | 0.9435 (0.9002) | 0.9365 (0.8577) | 0.9387 (0.8621) |
| constant blip 0.05 | 0.9393 (0.8911) | 0.9300 (0.8682) | 0.9399 (0.8319) |
| no effect, 5 folds | 0.9426 (0.9016) | 0.9365 (0.8729) | 0.9463 (0.8824) |
| no effect, 500 rows | 0.9405 (0.8873) | 0.9340 (0.8479) | 0.9327 (0.8464) |
| blip $0.1 + W_1$ | 0.9494 (0.9456) | 0.9475 (0.9437) | 0.9547 (0.9485) |
| blip $0.1 + W_1$, 20 covariates | 0.9539 (0.9364) | 0.9514 (0.9369) | 0.9522 (0.9348) |

**Where the rules settle**, the interval covers 0.947 to 0.955, and it is 2% longer on average, or 7% to 8% with 20
covariates.

**`result.contrast()`** gives the same coverage as the reported contrasts, to within 0.002.

**Other rule learners.** With no effect the value covers 0.9457 under the blip learner, 0.9432 under the
classification learner and 0.9455 under the EP learner.

**Compositions**, each with no effect:

| composition | the value | against treating no one | against treating everyone |
| --- | --- | --- | --- |
| weights | 0.9343 | 0.9314 | 0.9296 |
| strata on $W_2$, the marginal | 0.9378 | 0.9303 | 0.9333 |
| strata on $W_2$, $W_2 = 0$ | 0.9331 | 0.9341 | 0.9360 |
| strata on $W_2$, $W_2 = 1$ | 0.9311 | 0.9373 | 0.9370 |
| an intermediate held at 0 | 0.9436 | 0.9379 | 0.9401 |
| an intermediate held at 1 | 0.9449 | 0.9373 | 0.9427 |
| 200 clusters of 10 rows | 0.9425 | 0.9329 | 0.9376 |
| `targeting_scheme="fold"` | 0.9386 | 0.9337 | 0.9339 |
| the stacked report | 0.9373 | 0.9334 | 0.9344 |
| an estimated treatment mechanism | 0.9369 | 0.9324 | 0.9355 |
| the mean over five splits | 0.9400 | 0.9421 | 0.9329 |

No contrast has its coverage interval wholly below 0.92, the reading that would have named its
composition as a miss. The simultaneous band of the strata covers all its targets in 0.935 of the draws, and
that of the two levels in 0.936. The SE ratio of the contrasts inside a stratum is 0.91 to 0.93. In about 7% of
those draws the rule gives the whole stratum the comparator's arm, and the reported SE is 0. Without those draws the
ratios are 0.945 to 0.962.

### Where the interval still misses

These cells carry no gate. They use a learner whose fold rules jump between two rules, or a harder
sample.

| setting | the value | against treating no one | against treating everyone |
| --- | --- | --- | --- |
| main terms alone, constant blip 0.05, 10 folds | 0.8931 (0.8792) | 0.8615 (0.8340) | 0.9225 (0.8949) |
| the same, 5 folds | 0.9134 (0.8999) | 0.8952 (0.8920) | 0.9417 (0.9367) |
| main terms alone, constant blip 0.10, 10 folds | 0.9130 (0.8994) | 0.8720 (0.8548) | 0.9574 (0.9350) |
| the same, 5 folds | 0.9273 (0.9191) | 0.8962 (0.8930) | 0.9691 (0.9593) |
| terms chosen by BIC, constant blip 0.20, 10 folds | 0.8955 (0.8785) | 0.9120 (0.9060) | 0.8845 (0.8215) |
| the same, 5 folds | 0.9360 (0.9275) | 0.9600 (0.9480) | 0.9020 (0.8795) |
| a correct model, no effect for 60% of units | 0.9470 (0.9080) | 0.9510 (0.9155) | 0.9385 (0.8670) |
| boosted trees on 4 covariates, no effect, 1,000 rows, 5 folds | 0.9565 (0.9185) | not read | not read |
| 30 clusters of 34 rows, no effect | 0.9409 (0.9283) | not read | not read |

A model with main terms alone gives everyone the same option in each fold, and that option flips
as a whole when the effect is small. Its interval covers as little as 0.862, and BIC as little as
0.885. The term is above 0 in 7% to 42% of those draws, against 86% to 89% for the learner with products at effects of 0 to 0.15, the same
size and 10 folds. High coverage of a contrast in these rows is partly the share of draws whose rule equals the comparator: the difference
and its interval are then exactly 0, which is also the truth of that draw.

The rule equals the comparator in 45% to 71% of the main-terms draws against treating everyone, and in 56% to 57%
of the BIC draws against treating no one. Among the other draws those contrasts cover 0.845 to 0.906 and 0.802 to 0.907.
An SE ratio is low where many reported SEs are 0: it falls to 0.39 for main terms and 0.65 for BIC.
Without those draws the ratios are 0.73 to 0.80 for main terms, still too low, and 0.97 to 1.08 for BIC.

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
| `property_cells_total` | 47 | property cells with a verdict |
| `property_cells_passed` | 47 | of those, passing |
| `property_cells_reported` | 45 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `max_standardized_bias` | 0.0080 | absolute primary bias in error SDs |
| `performance[cleverly-learned-rule-fold-covariance/exceptional/ey_learned_rule[learned rule]]:coverage` | 0.9355 | primary coverage |
| `min_coverage_ci_lower` | 0.9200 | its exact 99% lower endpoint, against 0.90 |
| `performance[cleverly-learned-rule-fold-covariance/exceptional/ey_learned_rule[learned rule]]:se_ratio` | 0.9766 | primary SE ratio |
| `properties[unsettled_coverage/no_effect__value]:coverage` | 0.9376 | no effect, the learned value, coverage |
| `properties[unsettled_coverage/no_effect__value]:coverage_ci_lower` | 0.9339 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect__none]:coverage` | 0.9349 | no effect, the contrast with treating no one, coverage |
| `properties[unsettled_coverage/no_effect__none]:coverage_ci_lower` | 0.9311 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect__all]:coverage` | 0.9326 | no effect, the contrast with treating everyone, coverage |
| `properties[unsettled_coverage/no_effect__all]:coverage_ci_lower` | 0.9288 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/weak_effect__value]:coverage` | 0.9435 | blip 0.15 W1, the learned value, coverage |
| `properties[unsettled_coverage/weak_effect__value]:coverage_ci_lower` | 0.9391 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/weak_effect__none]:coverage` | 0.9365 | blip 0.15 W1, the contrast with treating no one, coverage |
| `properties[unsettled_coverage/weak_effect__none]:coverage_ci_lower` | 0.9319 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/weak_effect__all]:coverage` | 0.9387 | blip 0.15 W1, the contrast with treating everyone, coverage |
| `properties[unsettled_coverage/weak_effect__all]:coverage_ci_lower` | 0.9342 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/constant_effect__value]:coverage` | 0.9393 | constant blip 0.05, the learned value, coverage |
| `properties[unsettled_coverage/constant_effect__value]:coverage_ci_lower` | 0.9374 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/constant_effect__none]:coverage` | 0.9300 | constant blip 0.05, the contrast with treating no one, coverage |
| `properties[unsettled_coverage/constant_effect__none]:coverage_ci_lower` | 0.9279 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/constant_effect__all]:coverage` | 0.9399 | constant blip 0.05, the contrast with treating everyone, coverage |
| `properties[unsettled_coverage/constant_effect__all]:coverage_ci_lower` | 0.9379 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect_5_folds__value]:coverage` | 0.9426 | no effect, 5 folds, the learned value, coverage |
| `properties[unsettled_coverage/no_effect_5_folds__value]:coverage_ci_lower` | 0.9356 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect_5_folds__none]:coverage` | 0.9365 | no effect, 5 folds, the contrast with treating no one, coverage |
| `properties[unsettled_coverage/no_effect_5_folds__none]:coverage_ci_lower` | 0.9292 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect_5_folds__all]:coverage` | 0.9463 | no effect, 5 folds, the contrast with treating everyone, coverage |
| `properties[unsettled_coverage/no_effect_5_folds__all]:coverage_ci_lower` | 0.9394 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect_500_rows__value]:coverage` | 0.9405 | no effect, 500 rows, the learned value, coverage |
| `properties[unsettled_coverage/no_effect_500_rows__value]:coverage_ci_lower` | 0.9369 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect_500_rows__none]:coverage` | 0.9340 | no effect, 500 rows, the contrast with treating no one, coverage |
| `properties[unsettled_coverage/no_effect_500_rows__none]:coverage_ci_lower` | 0.9302 | its lower endpoint, against 0.92 |
| `properties[unsettled_coverage/no_effect_500_rows__all]:coverage` | 0.9327 | no effect, 500 rows, the contrast with treating everyone, coverage |
| `properties[unsettled_coverage/no_effect_500_rows__all]:coverage_ci_lower` | 0.9289 | its lower endpoint, against 0.92 |
| `properties[settled_calibration/settled__value]:coverage` | 0.9494 | blip 0.1 + W1, the learned value, coverage |
| `properties[settled_calibration/settled_20_covariates__value]:coverage` | 0.9539 | the same with 20 covariates |
| `properties[settled_calibration/settled__none]:coverage` | 0.9475 | blip 0.1 + W1, the contrast with treating no one, coverage |
| `properties[settled_calibration/settled_20_covariates__none]:coverage` | 0.9514 | the same with 20 covariates |
| `properties[settled_calibration/settled__all]:coverage` | 0.9547 | blip 0.1 + W1, the contrast with treating everyone, coverage |
| `properties[settled_calibration/settled_20_covariates__all]:coverage` | 0.9522 | the same with 20 covariates |
| `properties[contrast_calls/no_effect__none]:coverage` | 0.9352 | `result.contrast()` at `no_effect`, the contrast with treating no one, coverage |
| `properties[contrast_calls/no_effect__all]:coverage` | 0.9327 | `result.contrast()` at `no_effect`, the contrast with treating everyone, coverage |
| `properties[contrast_calls/weak_effect__none]:coverage` | 0.9368 | `result.contrast()` at `weak_effect`, the contrast with treating no one, coverage |
| `properties[contrast_calls/weak_effect__all]:coverage` | 0.9391 | `result.contrast()` at `weak_effect`, the contrast with treating everyone, coverage |
| `properties[contrast_calls/constant_effect__none]:coverage` | 0.9304 | `result.contrast()` at `constant_effect`, the contrast with treating no one, coverage |
| `properties[contrast_calls/constant_effect__all]:coverage` | 0.9411 | `result.contrast()` at `constant_effect`, the contrast with treating everyone, coverage |
| `properties[contrast_calls/no_effect_5_folds__none]:coverage` | 0.9366 | `result.contrast()` at `no_effect_5_folds`, the contrast with treating no one, coverage |
| `properties[contrast_calls/no_effect_5_folds__all]:coverage` | 0.9465 | `result.contrast()` at `no_effect_5_folds`, the contrast with treating everyone, coverage |
| `properties[rule_learner_coverage/blip_learner__value]:coverage` | 0.9457 | `blip_learner`, coverage |
| `properties[rule_learner_coverage/classification_learner__value]:coverage` | 0.9432 | `classification_learner`, coverage |
| `properties[rule_learner_coverage/ep_learner__value]:coverage` | 0.9455 | `ep_learner`, coverage |
| `properties[composition_coverage/strata__value_w2_1]:coverage` | 0.9311 | lowest coverage of the learned value under a composition |
| `properties[composition_coverage/strata__value_w2_1]:coverage_ci_lower` | 0.9249 | its lower endpoint, against 0.92 |
| `properties[composition_coverage/strata__value]:joint_coverage` | 0.9352 | share of draws whose simultaneous band holds both strata and the marginal |
| `properties[composition_coverage/levels__value_z0]:joint_coverage` | 0.9360 | the same for the two levels |
| `properties[composition_contrasts/weights__all]:coverage` | 0.9296 | lowest coverage of a contrast under a composition |
| `properties[composition_contrasts/strata__none_w2_0]:se_ratio` | 0.9133 | lowest SE ratio of a contrast under a composition |
| `properties[coverage_limits/main_terms_05_10_folds__value]:coverage` | 0.8931 | `main_terms_05_10_folds`, the learned value, coverage, reported |
| `properties[coverage_limits/main_terms_05_10_folds__none]:coverage` | 0.8615 | `main_terms_05_10_folds`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/main_terms_05_10_folds__all]:coverage` | 0.9225 | `main_terms_05_10_folds`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/main_terms_05_5_folds__value]:coverage` | 0.9134 | `main_terms_05_5_folds`, the learned value, coverage, reported |
| `properties[coverage_limits/main_terms_05_5_folds__none]:coverage` | 0.8952 | `main_terms_05_5_folds`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/main_terms_05_5_folds__all]:coverage` | 0.9417 | `main_terms_05_5_folds`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/main_terms_10_10_folds__value]:coverage` | 0.9130 | `main_terms_10_10_folds`, the learned value, coverage, reported |
| `properties[coverage_limits/main_terms_10_10_folds__none]:coverage` | 0.8720 | `main_terms_10_10_folds`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/main_terms_10_10_folds__all]:coverage` | 0.9574 | `main_terms_10_10_folds`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/main_terms_10_5_folds__value]:coverage` | 0.9273 | `main_terms_10_5_folds`, the learned value, coverage, reported |
| `properties[coverage_limits/main_terms_10_5_folds__none]:coverage` | 0.8962 | `main_terms_10_5_folds`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/main_terms_10_5_folds__all]:coverage` | 0.9691 | `main_terms_10_5_folds`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/bic_10_folds__value]:coverage` | 0.8955 | `bic_10_folds`, the learned value, coverage, reported |
| `properties[coverage_limits/bic_10_folds__none]:coverage` | 0.9120 | `bic_10_folds`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/bic_10_folds__all]:coverage` | 0.8845 | `bic_10_folds`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/bic_5_folds__value]:coverage` | 0.9360 | `bic_5_folds`, the learned value, coverage, reported |
| `properties[coverage_limits/bic_5_folds__none]:coverage` | 0.9600 | `bic_5_folds`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/bic_5_folds__all]:coverage` | 0.9020 | `bic_5_folds`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/no_effect_for_most__value]:coverage` | 0.9470 | `no_effect_for_most`, the learned value, coverage, reported |
| `properties[coverage_limits/no_effect_for_most__none]:coverage` | 0.9510 | `no_effect_for_most`, the contrast with treating no one, coverage, reported |
| `properties[coverage_limits/no_effect_for_most__all]:coverage` | 0.9385 | `no_effect_for_most`, the contrast with treating everyone, coverage, reported |
| `properties[coverage_limits/boosting__value]:coverage` | 0.9565 | boosted trees, coverage, reported |
| `properties[coverage_limits/clusters_30__value]:coverage` | 0.9409 | 30 clusters, coverage, reported |
| `properties[term_necessity/no_effect__value__curve_alone]:coverage_ci_upper` | 0.8909 | the learned value without the term, upper coverage endpoint, which must lie below 0.92 |
| `properties[term_necessity/no_effect__none__curve_alone]:coverage_ci_upper` | 0.8535 | the contrast with treating no one without the term, upper coverage endpoint, which must lie below 0.92 |
| `properties[term_necessity/no_effect__all__curve_alone]:coverage_ci_upper` | 0.8508 | the contrast with treating everyone without the term, upper coverage endpoint, which must lie below 0.92 |
| `properties[term_necessity/no_effect__value__squared_transfers]:se_ratio_ci_lower` | 1.3511 | SE ratio with the squares, lower endpoint, which must lie above 1.07 |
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
| the label does not change | the study gates an outcome model that lets the effect vary and fits the law. No number of a fit shows whether that holds, so every fit of the value reads `experimental` |
| coverage stays below 0.95 | where the rules do not settle, the gates ask for 0.92 and the gated cells read 0.930 to 0.947 |
| learners whose rules jump | a main-terms model and a model that picks its terms by BIC cover 0.86 to 0.94 for the value and the contrast with treating no one, apart from one contrast at 0.96. They are reported, not gated |
| one mechanism with good overlap | the treatment probabilities lie between 0.38 and 0.57. Poor overlap is not measured |
| known treatment probabilities | every cell but `estimated_mechanism` declares them, and that cell fits a correct model |
| compositions one at a time | each is measured with no effect, on 2 covariates and 10 folds. Combinations are not measured |
| equal folds in the `stacked` cell | the folds have the same number of rows, so the weights $1/V$ and the fold shares agree and this cell cannot see a wrong fold weight. `tests/unit/test_learned_rule_fold_covariance.py` checks the weights on unequal folds |
| few clusters | 30 clusters are reported, with one size of cluster. Fewer are not measured |
| a binary treatment and a binary outcome | more than two arms, and a continuous outcome, are not measured |
| no comparator | the study rests on the truth of each draw and on the controls |

## Reproduction

`tests/canonical/learned_rule_fold_covariance/regenerate.py` is the run, in six shards that one
command merges. The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_fold_covariance/manifest.json) records the commit, the seeds and the artifact hashes, and the
[run log](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_fold_covariance/run.log) the environment. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_fold_covariance/properties.csv) hold every cell's row, with the
coverage without the term in `curve_coverage`, at the normal quantile throughout. The
[harness columns](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learned_rule_fold_covariance/harness.csv.gz) hold the standard error of each primary draw without the term.
