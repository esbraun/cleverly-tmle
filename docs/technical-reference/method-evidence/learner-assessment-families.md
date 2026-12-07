# Learner-assessment readings on the remaining families

**Rerun pending.** The committed run's law CS cells predate the change that fits the continuous-time
hazards only up to the last target time. Before it, every hazard was fitted on all follow-up, so the
CS rows below and the gates that read them describe that earlier fit. Laws S and L1 fit no
continuous-time engine and do not move.
[`reruns-pending.md`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/reruns-pending.md)
names the results that move and the row that owns the regeneration.

This study validates the readings that `cleverly` prints about a user's own learners on three
more families, not the learners themselves. The history test of `result.diagnostics.learners()`
(`checks=("history",)`) is read on the mechanisms of a static mediation fit, on the propensity of
a continuous-time survival fit and on the propensity of a point `TMLE` fit. The subsample ladder
of `refute` is read on a mediation fit and on a continuous-time survival fit, and the
training-size drift on both. [Learner checks on the remaining families](../validation-methods.md#refutation-operations)
defines the statistics, and [learners as nuisance models](../nuisance-learners.md) defines the
ladder and drift.

The study asks four questions. Does the history test hold its level when the true mechanisms are
fitted as learners and read through `learners()`? Does it detect a mechanism fitted without a
variable it depends on, more often than on a valid pipeline, while the weaker bases it replaces
do not? Does the ladder separate an in-sample mediation pipeline, whose standard error is known
to fall short, from a cross-fitted one? What do the continuous-survival ladder, the drift
readings and each pipeline's direct simulation look like? The last question has no verdict.

**No canonical implementation is compared.** No maintained package computes these readings. The
zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| laws | S, the `mediation-static` law: $W_1, W_2 \sim U(-1, 1)$, $W_3 \sim \mathrm{Bernoulli}(0.5)$, binary $A$, a binary mediator-outcome confounder $Z$, a binary mediator $M_1$, a normal mediator $M_2$ and a binary $Y$, every nuisance in closed form and every truth by quadrature; $n = 2000$, ten folds. CS, the `continuous-survival` law: $X_1, X_2$ from a three-level factor, $X_3 \sim N(0, 1)$, $X_4 = 1\{X_3 < 1\}$, $\operatorname{logit} P(Z = 1) = X_1 - X_2 + X_3$, two cause-specific hazards and censoring; $n = 1000$, five folds; the cells read the risk difference of cause 1 at $t = 1.12$. L1, the `learner-assessment-point` law: six covariates, ATE exactly 1.25; $n = 1000$ |
| pipelines | On S: P-ok-M, the registered correctly specified pipeline; P-hdrop, P-ok-M with $h$ a GLM without $M_1$ (a reduced $h$, with the estimate still consistent through $b$); P-hSL, $h$ a Super Learner on $(M, W)$; P-bSL, a cross-fitted Super Learner outcome regression $b$; P-ins-M, $b$ an in-sample 50-tree random forest, whose SE falls short; P-bslow, $b$ a $k$-nearest-neighbour classifier with $k = \operatorname{round}(n^{0.3})$; oracle-M, the true $g$, $h$, $q$ and $r$ fitted as learners. On CS: P-ok-CS, interaction Cox hazards per cause, a main-terms Cox censoring hazard and a main-terms logistic propensity; P-gdrop-CS, the propensity on $X_1, X_2$; P-gSL-CS, a Super Learner propensity on $X_1, \dots, X_4$; oracle-CS, the true propensity as the treatment learner. On L1: P-ok-L1, Part A's P-ok; P-gdrop-L1, its propensity without $W_1$; P-gSL-L1, a Super Learner propensity; oracle-L1, the true propensity as the treatment learner |
| labels | An adaptive pipeline is called valid adaptive only if its mean out-of-fold $\lVert \hat f - f \rVert_{2,P}$, over 1,000 direct draws, is at most twice the correctly specified pipeline's. A detection rule compares against the adaptive pipeline when it is labelled valid, and against the correctly specified one otherwise |
| history test | 200 data sets of each pipeline through `learners(checks=("history", "calibration"))`; on each reduced pipeline the same fit is also read on the own-input basis and the intercept-only basis (K1 to K6, and K5' printed); 200 data sets of P-hdrop at $n = 1000$, printed |
| oracle | 1,000 data sets of each oracle pipeline through `learners()`; the unadjusted 5% count at the law's target mechanism ($h$ on S, the propensity on CS and L1) |
| subsample ladder | 200 data sets each of P-ok-M, P-ins-M and P-bSL on the interventional direct effect, and of P-ok-CS on the risk difference: the 0.7 rung with 120 refits, its $\rho$ and its two-sided 5% test, and the same refits read with the fit's SE scaled by 0.8. The continuous-survival separation cell had no SE-short pipeline: no screened candidate read an SE ratio below 0.90, so it is printed |
| drift | 50 data sets each of P-ok-M, P-bslow and P-ok-CS, `learners(checks=("drift",))` with up to 80 refits |
| direct simulations | 1,000 draws of every non-oracle pipeline with its nuisance error against the closed-form truth |
| primary rows | P-ok-M's interventional direct effect on 1,000 draws of S, a sanity row on the law that no verdict reads |
| seeds | `seed=20271341` and `resampling_seed=20271342`; every family draws from its own labelled stream |
| policy | `reporting` |

The laws, pipelines, rules, counts and seeds were fixed before the run in
`tests/studies/learner_assessment_families.py` and
`tests/studies/_learner_assessment_families_rules.py`. A screen of the SE-short candidates and a
pilot set the guards' caps and decided which separation rules gate, before any declared row was
read; `tests/unit/test_learner_assessment_families_design.py` pins the design numbers and both
records.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law S of `mediation-static`: three baseline covariates, a binary treatment, a binary mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, n = 2,000 | `ide` | the interventional direct effect, theta(1,0) minus theta(0,0), by quadrature under law S | `cleverly` `MediationTMLE` of pipeline P-ok-M (the registered `mediation-static` correctly specified nuisances, ten folds), the primary phase of the families learner-assessment study: a sanity row on law S | -0.0026 to 0.0024 | 0.9490 | 0.9910 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `families_oracle` | on the true mechanisms, does the history test reject the target mechanism in 31 to 71 of 1,000 data sets (G1 on S, G5 on CS, G8 on L1) | a count outside its range. The family count is printed beside the exact family rate |
| `families_history` | does the history test flag the reduced mechanism in at least 172 of 200 data sets, with its 95% Clopper-Pearson interval above the comparison pipeline's (G2 on P-hdrop, G6 on P-gdrop-CS, G10 on P-gdrop-L1); does each adaptive pipeline stay under its pilot cap (G3a, G7a, G11a) | a detection below the floor or intervals that overlap; an adaptive pipeline above its cap; or the own-input or intercept-only basis (K1 to K6) passing the detection rule, which would mean the control sees the reduction. The slope, the nuisance errors and P-ok's counts are reported only |
| `families_history_small` | P-hdrop's detection at $n = 1000$ | reported with no verdict |
| `families_ladder` | at the 0.7 rung, does P-ins-M's count of rejections with $\rho > 1$ have a 95% Clopper-Pearson interval above P-ok-M's (G4); does the SE scaled by 0.8 move every $\rho$ by exactly 1.25 (G4') | intervals that overlap; any $\rho$ off the identity. P-bSL's and P-ok-CS's rates are reported only |
| `families_drift` | the drift readings on P-ok-M, P-bslow and P-ok-CS | reported with no verdict: drift ships as a reading |
| `families_direct` | each pipeline's bias, SE ratio, coverage and nuisance error by direct simulation | reported with no verdict |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `families_direct` | `P-bSL__calslope[b]` | diagnostic | P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b: the calibration slope of the outcome regression b on its direct draws | reported with no verdict | mean calibration slope 1.0224 | reported |
| `families_direct` | `P-bSL__error[b]` | diagnostic | P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b: the out-of-fold L2 error of the outcome regression b on its direct draws | reported with no verdict | mean L2 error 0.0563 | reported |
| `families_direct` | `P-bSL__n2000` | diagnostic | P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b: its estimate and SE on 1,000 direct draws at n = 2,000 | reported with no verdict | bias -0.0026 to 0.0023, coverage 0.9540, SE ratio 1.0262 | reported |
| `families_direct` | `P-bslow__calslope[b]` | diagnostic | P-bslow, P-ok-M with b a k-NN classifier, k = round(n^0.3): the calibration slope of the outcome regression b on its direct draws | reported with no verdict | mean calibration slope 0.7581 | reported |
| `families_direct` | `P-bslow__error[b]` | diagnostic | P-bslow, P-ok-M with b a k-NN classifier, k = round(n^0.3): the out-of-fold L2 error of the outcome regression b on its direct draws | reported with no verdict | mean L2 error 0.1409 | reported |
| `families_direct` | `P-bslow__n2000` | diagnostic | P-bslow, P-ok-M with b a k-NN classifier, k = round(n^0.3): its estimate and SE on 1,000 direct draws at n = 2,000 | reported with no verdict | bias -0.0037 to 0.0015, coverage 0.9470, SE ratio 1.0064 | reported |
| `families_direct` | `P-gSL-CS__calslope[propensity]` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: the calibration slope of the propensity on its direct draws | reported with no verdict | mean calibration slope 0.9763 | reported |
| `families_direct` | `P-gSL-CS__error[propensity]` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: the out-of-fold L2 error of the propensity on its direct draws | reported with no verdict | mean L2 error 0.0505 | reported |
| `families_direct` | `P-gSL-CS__n1000` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: its estimate and SE on 1,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0012 to 0.0040, coverage 0.9540, SE ratio 1.0897 | reported |
| `families_direct` | `P-gSL-L1__calslope[propensity]` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: the calibration slope of the propensity on its direct draws | reported with no verdict | mean calibration slope 0.9876 | reported |
| `families_direct` | `P-gSL-L1__error[propensity]` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: the out-of-fold L2 error of the propensity on its direct draws | reported with no verdict | mean L2 error 0.0755 | reported |
| `families_direct` | `P-gSL-L1__n1000` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: its estimate and SE on 1,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0066 to 0.0124, coverage 0.9150, SE ratio 0.8981 | reported |
| `families_direct` | `P-gdrop-CS__calslope[propensity]` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: the calibration slope of the propensity on its direct draws | reported with no verdict | mean calibration slope 0.9902 | reported |
| `families_direct` | `P-gdrop-CS__error[propensity]` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: the out-of-fold L2 error of the propensity on its direct draws | reported with no verdict | mean L2 error 0.1937 | reported |
| `families_direct` | `P-gdrop-CS__n1000` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: its estimate and SE on 1,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0047 to 0.000242, coverage 0.9170, SE ratio 0.9164 | reported |
| `families_direct` | `P-gdrop-L1__calslope[propensity]` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the calibration slope of the propensity on its direct draws | reported with no verdict | mean calibration slope 0.9232 | reported |
| `families_direct` | `P-gdrop-L1__error[propensity]` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the out-of-fold L2 error of the propensity on its direct draws | reported with no verdict | mean L2 error 0.2276 | reported |
| `families_direct` | `P-gdrop-L1__n1000` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: its estimate and SE on 1,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0058 to 0.0080, coverage 0.9480, SE ratio 1.0384 | reported |
| `families_direct` | `P-hSL__calslope[h]` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): the calibration slope of the mediated treatment mechanism h on its direct draws | reported with no verdict | mean calibration slope 0.9721 | reported |
| `families_direct` | `P-hSL__error[h]` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): the out-of-fold L2 error of the mediated treatment mechanism h on its direct draws | reported with no verdict | mean L2 error 0.0461 | reported |
| `families_direct` | `P-hSL__n2000` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): its estimate and SE on 1,000 direct draws at n = 2,000 | reported with no verdict | bias -0.0043 to 0.000817, coverage 0.9570, SE ratio 1.0203 | reported |
| `families_direct` | `P-hdrop__calslope[h]` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): the calibration slope of the mediated treatment mechanism h on its direct draws | reported with no verdict | mean calibration slope 0.9927 | reported |
| `families_direct` | `P-hdrop__error[h]` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): the out-of-fold L2 error of the mediated treatment mechanism h on its direct draws | reported with no verdict | mean L2 error 0.0793 | reported |
| `families_direct` | `P-hdrop__n2000` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): its estimate and SE on 1,000 direct draws at n = 2,000 | reported with no verdict | bias -0.0021 to 0.0026, coverage 0.9520, SE ratio 0.9894 | reported |
| `families_direct` | `P-ins-M__calslope[b]` | diagnostic | P-ins-M, P-ok-M with b an in-sample 50-tree random forest: the calibration slope of the outcome regression b on its direct draws | reported with no verdict | mean calibration slope 0.8262 | reported |
| `families_direct` | `P-ins-M__error[b]` | diagnostic | P-ins-M, P-ok-M with b an in-sample 50-tree random forest: the out-of-fold L2 error of the outcome regression b on its direct draws | reported with no verdict | mean L2 error 0.1169 | reported |
| `families_direct` | `P-ins-M__n2000` | diagnostic | P-ins-M, P-ok-M with b an in-sample 50-tree random forest: its estimate and SE on 1,000 direct draws at n = 2,000 | reported with no verdict | bias -0.0048 to -0.000025, coverage 0.9180, SE ratio 0.8869 | reported |
| `families_direct` | `P-ok-CS__calslope[propensity]` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: the calibration slope of the propensity on its direct draws | reported with no verdict | mean calibration slope 0.9878 | reported |
| `families_direct` | `P-ok-CS__error[propensity]` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: the out-of-fold L2 error of the propensity on its direct draws | reported with no verdict | mean L2 error 0.0340 | reported |
| `families_direct` | `P-ok-CS__n1000` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: its estimate and SE on 1,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0025 to 0.0027, coverage 0.9500, SE ratio 1.0192 | reported |
| `families_direct` | `P-ok-L1__calslope[propensity]` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): the calibration slope of the propensity on its direct draws | reported with no verdict | mean calibration slope 0.9498 | reported |
| `families_direct` | `P-ok-L1__error[propensity]` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): the out-of-fold L2 error of the propensity on its direct draws | reported with no verdict | mean L2 error 0.0713 | reported |
| `families_direct` | `P-ok-L1__n1000` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): its estimate and SE on 1,000 direct draws at n = 1,000 | reported with no verdict | bias -0.0105 to 0.0090, coverage 0.9500, SE ratio 1.0169 | reported |
| `families_drift` | `P-bslow__delta_half` | diagnostic | P-bslow, P-ok-M with b a k-NN classifier, k = round(n^0.3): the drift check's Delta(1/2) in SE and whether its interval lies beyond 0.1 | reported with no verdict | flag rate 0, 99% interval 0 to 0.1005 | reported |
| `families_drift` | `P-ok-CS__delta_half` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: the drift check's Delta(1/2) in SE and whether its interval lies beyond 0.1 | reported with no verdict | flag rate 0, 99% interval 0 to 0.1005 | reported |
| `families_drift` | `P-ok-M__delta_half` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the drift check's Delta(1/2) in SE and whether its interval lies beyond 0.1 | reported with no verdict | flag rate 0, 99% interval 0 to 0.1005 | reported |
| `families_history` | `P-gSL-CS__calslope[propensity]` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: the calibration slope of the propensity against its closed-form truth | reported with no verdict | mean calibration slope 0.9774 | reported |
| `families_history` | `P-gSL-CS__error[propensity]` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: the out-of-fold L2 error of the propensity against its closed-form truth | reported with no verdict | mean L2 error 0.0498 | reported |
| `families_history` | `P-gSL-CS__family` | positive | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: whether the history test flags any mechanism it tests | at most 27 of 200 data sets flagged (G7a, a reproducibility guard at the 0.999 predictive quantile of the pilot) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `families_history` | `P-gSL-CS__history` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: whether the history test flags the propensity (Bonferroni over the mechanisms tested), n = 1,000 | read by a detection rule as its comparison; the verdict is the rule's | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-gSL-CS__slope` | diagnostic | P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4: whether the calibration check's slope flags the propensity | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-gSL-L1__calslope[propensity]` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: the calibration slope of the propensity against its closed-form truth | reported with no verdict | mean calibration slope 0.9874 | reported |
| `families_history` | `P-gSL-L1__error[propensity]` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: the out-of-fold L2 error of the propensity against its closed-form truth | reported with no verdict | mean L2 error 0.0762 | reported |
| `families_history` | `P-gSL-L1__family` | positive | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: whether the history test flags any mechanism it tests | at most 27 of 200 data sets flagged (G11a, a reproducibility guard at the 0.999 predictive quantile of the pilot) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `families_history` | `P-gSL-L1__history` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: whether the history test flags the propensity (Bonferroni over the mechanisms tested), n = 1,000 | read by a detection rule as its comparison; the verdict is the rule's | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-gSL-L1__slope` | diagnostic | P-gSL-L1, P-ok-L1 with a Super Learner propensity on W: whether the calibration check's slope flags the propensity | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-gdrop-CS__K3` | positive | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: the history test of the propensity on the own-input basis (X1, X2) (K3) | fails the detection rule (a control that must fail) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `families_history` | `P-gdrop-CS__K4` | positive | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: the history test of the propensity on the intercept-only basis (K4) | fails the detection rule (a control that must fail) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `families_history` | `P-gdrop-CS__calslope[propensity]` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: the calibration slope of the propensity against its closed-form truth | reported with no verdict | mean calibration slope 0.9827 | reported |
| `families_history` | `P-gdrop-CS__error[propensity]` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: the out-of-fold L2 error of the propensity against its closed-form truth | reported with no verdict | mean L2 error 0.1937 | reported |
| `families_history` | `P-gdrop-CS__family` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: whether the history test flags any mechanism it tests | reported with no verdict | flag rate 1, 99% interval 0.9739 to 1 | reported |
| `families_history` | `P-gdrop-CS__history` | positive | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: whether the history test flags the propensity (Bonferroni over the mechanisms tested), n = 1,000 | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the comparison pipeline's (the adaptive pipeline when M2 labels it valid adaptive, else the correctly specified one) | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `families_history` | `P-gdrop-CS__slope` | diagnostic | P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only: whether the calibration check's slope flags the propensity | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-gdrop-L1__K5` | positive | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the history test of the propensity on the own-input window (W without W1) (K5) | fails the detection rule (a control that must fail) | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | pass |
| `families_history` | `P-gdrop-L1__K5'` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the history test of the propensity on the own-input window on the reduced propensity's own design, printed (K5') | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-gdrop-L1__K6` | positive | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the history test of the propensity on the intercept-only basis (K6) | fails the detection rule (a control that must fail) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `families_history` | `P-gdrop-L1__calslope[propensity]` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the calibration slope of the propensity against its closed-form truth | reported with no verdict | mean calibration slope 0.9182 | reported |
| `families_history` | `P-gdrop-L1__error[propensity]` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: the out-of-fold L2 error of the propensity against its closed-form truth | reported with no verdict | mean L2 error 0.2278 | reported |
| `families_history` | `P-gdrop-L1__family` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: whether the history test flags any mechanism it tests | reported with no verdict | flag rate 1, 99% interval 0.9739 to 1 | reported |
| `families_history` | `P-gdrop-L1__history` | positive | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: whether the history test flags the propensity (Bonferroni over the mechanisms tested), n = 1,000 | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the comparison pipeline's (the adaptive pipeline when M2 labels it valid adaptive, else the correctly specified one) | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `families_history` | `P-gdrop-L1__slope` | diagnostic | P-gdrop-L1, P-ok-L1 with the propensity fitted without W1: whether the calibration check's slope flags the propensity | reported with no verdict | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | reported |
| `families_history` | `P-hSL__calslope[h]` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): the calibration slope of the mediated treatment mechanism h against its closed-form truth | reported with no verdict | mean calibration slope 0.9734 | reported |
| `families_history` | `P-hSL__error[h]` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): the out-of-fold L2 error of the mediated treatment mechanism h against its closed-form truth | reported with no verdict | mean L2 error 0.0470 | reported |
| `families_history` | `P-hSL__family` | positive | P-hSL, P-ok-M with h a Super Learner on (M, W): whether the history test flags any mechanism it tests | at most 40 of 200 data sets flagged (G3a, a reproducibility guard at the 0.999 predictive quantile of the pilot) | flag rate 0.0100, 99% interval 0.000519 to 0.0455 | pass |
| `families_history` | `P-hSL__history` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): whether the history test flags h (Bonferroni over the mechanisms tested), n = 2,000 | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-hSL__slope` | diagnostic | P-hSL, P-ok-M with h a Super Learner on (M, W): whether the calibration check's slope flags h | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-hdrop__K1` | positive | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): the history test of h on the own-input basis (M2, W) (K1) | fails the detection rule (a control that must fail) | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | pass |
| `families_history` | `P-hdrop__K2` | positive | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): the history test of h on the intercept-only basis (K2) | fails the detection rule (a control that must fail) | flag rate 0, 99% interval 0 to 0.0261 | pass |
| `families_history` | `P-hdrop__calslope[h]` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): the calibration slope of the mediated treatment mechanism h against its closed-form truth | reported with no verdict | mean calibration slope 0.9959 | reported |
| `families_history` | `P-hdrop__error[h]` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): the out-of-fold L2 error of the mediated treatment mechanism h against its closed-form truth | reported with no verdict | mean L2 error 0.0795 | reported |
| `families_history` | `P-hdrop__family` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): whether the history test flags any mechanism it tests | reported with no verdict | flag rate 1, 99% interval 0.9739 to 1 | reported |
| `families_history` | `P-hdrop__history` | positive | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): whether the history test flags h (Bonferroni over the mechanisms tested), n = 2,000 | at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the comparison pipeline's (the adaptive pipeline when M2 labels it valid adaptive, else the correctly specified one) | flag rate 1, 99% interval 0.9739 to 1 | pass |
| `families_history` | `P-hdrop__slope` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): whether the calibration check's slope flags h | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-ok-CS__calslope[propensity]` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: the calibration slope of the propensity against its closed-form truth | reported with no verdict | mean calibration slope 0.9906 | reported |
| `families_history` | `P-ok-CS__error[propensity]` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: the out-of-fold L2 error of the propensity against its closed-form truth | reported with no verdict | mean L2 error 0.0339 | reported |
| `families_history` | `P-ok-CS__family` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: whether the history test flags any mechanism it tests | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-ok-CS__history` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: whether the history test flags the propensity (Bonferroni over the mechanisms tested), n = 1,000 | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-ok-CS__slope` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: whether the calibration check's slope flags the propensity | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-ok-L1__calslope[propensity]` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): the calibration slope of the propensity against its closed-form truth | reported with no verdict | mean calibration slope 0.9504 | reported |
| `families_history` | `P-ok-L1__error[propensity]` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): the out-of-fold L2 error of the propensity against its closed-form truth | reported with no verdict | mean L2 error 0.0716 | reported |
| `families_history` | `P-ok-L1__family` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): whether the history test flags any mechanism it tests | reported with no verdict | flag rate 0.0100, 99% interval 0.000519 to 0.0455 | reported |
| `families_history` | `P-ok-L1__history` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): whether the history test flags the propensity (Bonferroni over the mechanisms tested), n = 1,000 | reported with no verdict | flag rate 0.0100, 99% interval 0.000519 to 0.0455 | reported |
| `families_history` | `P-ok-L1__slope` | diagnostic | P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity): whether the calibration check's slope flags the propensity | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history` | `P-ok-M__calslope[b]` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the calibration slope of the outcome regression b against its closed-form truth | reported with no verdict | mean calibration slope 0.9840 | reported |
| `families_history` | `P-ok-M__calslope[g]` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the calibration slope of the propensity g against its closed-form truth | reported with no verdict | mean calibration slope 0.9884 | reported |
| `families_history` | `P-ok-M__calslope[h]` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the calibration slope of the mediated treatment mechanism h against its closed-form truth | reported with no verdict | mean calibration slope 1.0017 | reported |
| `families_history` | `P-ok-M__error[b]` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the out-of-fold L2 error of the outcome regression b against its closed-form truth | reported with no verdict | mean L2 error 0.0303 | reported |
| `families_history` | `P-ok-M__error[g]` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the out-of-fold L2 error of the propensity g against its closed-form truth | reported with no verdict | mean L2 error 0.0218 | reported |
| `families_history` | `P-ok-M__error[h]` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: the out-of-fold L2 error of the mediated treatment mechanism h against its closed-form truth | reported with no verdict | mean L2 error 0.0128 | reported |
| `families_history` | `P-ok-M__family` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: whether the history test flags any mechanism it tests | reported with no verdict | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | reported |
| `families_history` | `P-ok-M__history` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: whether the history test flags h (Bonferroni over the mechanisms tested), n = 2,000 | read by a detection rule as its comparison; the verdict is the rule's | flag rate 0.0050, 99% interval 0.000025 to 0.0366 | reported |
| `families_history` | `P-ok-M__slope` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: whether the calibration check's slope flags h | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_history_small` | `P-hdrop__history_n1000` | diagnostic | P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays consistent through b): whether the history test flags h at n = 1,000 | reported with no verdict | flag rate 0.6950, 99% interval 0.6047 to 0.7758 | reported |
| `families_ladder` | `P-bSL__downward` | diagnostic | P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b: whether the 0.7 rung (120 refits) rejects at 5% with rho below 1 | reported with no verdict | flag rate 0.0250, 99% interval 0.0054 to 0.0691 | reported |
| `families_ladder` | `P-bSL__scaled` | diagnostic | P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b: whether the 0.7 rung's rho, read again with the fit's SE scaled by 0.8, fails to move by exactly 1.25 | reported with no verdict | share whose rho did not move by 1.25: 0 | reported |
| `families_ladder` | `P-bSL__upward` | diagnostic | P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b: whether the 0.7 rung (120 refits) rejects at 5% with rho above 1 | reported with no verdict | flag rate 0.1100, 99% interval 0.0604 to 0.1790 | reported |
| `families_ladder` | `P-ins-M__downward` | diagnostic | P-ins-M, P-ok-M with b an in-sample 50-tree random forest: whether the 0.7 rung (120 refits) rejects at 5% with rho below 1 | reported with no verdict | flag rate 0, 99% interval 0 to 0.0261 | reported |
| `families_ladder` | `P-ins-M__scaled` | positive | P-ins-M, P-ok-M with b an in-sample 50-tree random forest: whether the 0.7 rung's rho, read again with the fit's SE scaled by 0.8, fails to move by exactly 1.25 | on every pipeline of the cell every rho moves by exactly 1.25 (relative tolerance 1e-9) (G4') | share whose rho did not move by 1.25: 0 | pass |
| `families_ladder` | `P-ins-M__upward` | positive | P-ins-M, P-ok-M with b an in-sample 50-tree random forest: whether the 0.7 rung (120 refits) rejects at 5% with rho above 1 (G4) | its rate of upward rejections has a 95% Clopper-Pearson interval above P-ok-M's | flag rate 0.5050, 99% interval 0.4122 to 0.5975 | pass |
| `families_ladder` | `P-ok-CS__downward` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: whether the 0.7 rung (120 refits) rejects at 5% with rho below 1 | reported with no verdict | flag rate 0.0950, 99% interval 0.0493 to 0.1609 | reported |
| `families_ladder` | `P-ok-CS__scaled` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: whether the 0.7 rung's rho, read again with the fit's SE scaled by 0.8, fails to move by exactly 1.25 | reported with no verdict | share whose rho did not move by 1.25: 0 | reported |
| `families_ladder` | `P-ok-CS__upward` | diagnostic | P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS: whether the 0.7 rung (120 refits) rejects at 5% with rho above 1 | reported with no verdict | flag rate 0.1100, 99% interval 0.0604 to 0.1790 | reported |
| `families_ladder` | `P-ok-M__downward` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: whether the 0.7 rung (120 refits) rejects at 5% with rho below 1 | reported with no verdict | flag rate 0.0400, 99% interval 0.0130 to 0.0905 | reported |
| `families_ladder` | `P-ok-M__scaled` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: whether the 0.7 rung's rho, read again with the fit's SE scaled by 0.8, fails to move by exactly 1.25 | reported with no verdict | share whose rho did not move by 1.25: 0 | reported |
| `families_ladder` | `P-ok-M__upward` | diagnostic | P-ok-M, the registered `mediation-static` correctly specified pipeline on law S: whether the 0.7 rung (120 refits) rejects at 5% with rho above 1 | read by G4's separation rule; the verdict is G4's, not one on this pipeline's SE | flag rate 0.0550, 99% interval 0.0219 to 0.1106 | reported |
| `families_oracle` | `oracle-CS__family` | diagnostic | oracle-CS, the true propensity of law CS fitted as the treatment learner: whether the history test flags any mechanism it tests, against the exact family rate | reported with no verdict | flag rate 0.0560, 99% interval 0.0389 to 0.0774 | reported |
| `families_oracle` | `oracle-CS__target` | positive | oracle-CS, the true propensity of law CS fitted as the treatment learner: whether the history test rejects the propensity at the unadjusted 5% level (G5) | at least 31 and at most 71 of 1,000 data sets rejected at the unadjusted 5% level | flag rate 0.0560, 99% interval 0.0389 to 0.0774 | pass |
| `families_oracle` | `oracle-L1__family` | diagnostic | oracle-L1, the true propensity of law L1 fitted as the treatment learner: whether the history test flags any mechanism it tests, against the exact family rate | reported with no verdict | flag rate 0.0570, 99% interval 0.0398 to 0.0786 | reported |
| `families_oracle` | `oracle-L1__target` | positive | oracle-L1, the true propensity of law L1 fitted as the treatment learner: whether the history test rejects the propensity at the unadjusted 5% level (G8) | at least 31 and at most 71 of 1,000 data sets rejected at the unadjusted 5% level | flag rate 0.0570, 99% interval 0.0398 to 0.0786 | pass |
| `families_oracle` | `oracle-M__family` | diagnostic | oracle-M, the true g, h, q and r of law S fitted as learners: whether the history test flags any mechanism it tests, against the exact family rate | reported with no verdict | flag rate 0.0480, 99% interval 0.0323 to 0.0682 | reported |
| `families_oracle` | `oracle-M__target` | positive | oracle-M, the true g, h, q and r of law S fitted as learners: whether the history test rejects h at the unadjusted 5% level (G1) | at least 31 and at most 71 of 1,000 data sets rejected at the unadjusted 5% level | flag rate 0.0460, 99% interval 0.0306 to 0.0658 | pass |
<!-- /generated -->

## Result

Every gated rule passed, and every control failed as required.

The history test holds its level on the true mechanisms. The oracle pipelines were rejected at
the target mechanism on 0.0460 of 1,000 data sets on S, 0.0560 on CS and 0.0570 on L1. On S,
where four mechanisms are tested, the family count was 0.0480 against an exact family rate of
0.0491. These level gates check the wiring of the extraction against gross errors (a wrong column,
bounded values, a wrong window); they are not built to resolve a small shift in level.

The history test detects a mechanism fitted without a variable it depends on. It flagged
P-hdrop's $h$ on all 200 data sets at $n = 2000$, against 0.0050 for P-ok-M. P-hSL's mean $h$
error of 0.0461 is more than twice P-ok-M's 0.0128, so P-hSL is not labelled valid adaptive and
G2 compares against P-ok-M. P-gdrop-CS's propensity was flagged on all 200, against 0 for
P-gSL-CS, whose error of 0.0505 is within twice P-ok-CS's 0.0340. P-gdrop-L1's was flagged on all
200, against 0 for P-gSL-L1 (error 0.0755, P-ok-L1 0.0713). At $n = 1000$ the test flagged
P-hdrop's $h$ on 0.6950 of data sets, so its detection on law S depends on $n$.

The calibration slope does not see these reductions. It flagged P-hdrop's $h$ on 0 of 200 data
sets, P-gdrop-CS's propensity on 0 and P-gdrop-L1's on 0.0050. A mechanism fitted on a subset of
its inputs is calibrated on those inputs, which is what the slope reads. Law L1's slope cells
are tested in the point fit's calibration family with its inverse-weight members, so a targeted
rerun refitted those 600 data sets and replayed every other row
(`tests/canonical/learner_assessment_families/family_regen/record.json`).

The controls behave as declared. The own-input basis flagged P-hdrop on 0.0050, P-gdrop-CS on 0 and P-gdrop-L1 on
0.0050. The intercept-only basis flagged each on 0. K5', the own-input window on the reduced
propensity's own design, flagged P-gdrop-L1 on 0.

The guards held. P-hSL's history test flagged some mechanism on 0.0100 of data sets, against a
cap of 40 of 200; P-gSL-CS's and P-gSL-L1's flagged none, against caps of 27. The valid pipelines'
target counts were 0.0050 for P-ok-M, 0 for P-ok-CS and 0.0100 for P-ok-L1, below the oracles'
levels: a parametric mechanism fitted on the right inputs reads conservative here.

The ladder separates the in-sample mediation pipeline from the cross-fitted one. At the 0.7 rung
P-ins-M rejected with $\rho > 1$ on 0.5050 of data sets and with $\rho < 1$ on 0. P-ok-M rejected
with $\rho > 1$ on 0.0550 and with $\rho < 1$ on 0.0400. The scaled-SE identity held on every
data set. The direct simulations confirm the status: P-ins-M covered 0.9180 with an SE ratio of
0.8869.

The readings with no verdict:

- **An adaptive outcome regression on the ladder.** P-bSL is labelled valid adaptive (mean $b$
  error 0.0563 against P-ok-M's 0.0303). It rejected with $\rho > 1$ on 0.1100 of data sets and
  with $\rho < 1$ on 0.0250. Its direct simulation covered 0.9540 with an SE ratio of 1.0262, so a
  rejection at this rate is not a finding that its SE is short.
- **The continuous-survival ladder.** P-ok-CS rejected with $\rho > 1$ on 0.1100 of data sets
  and with $\rho < 1$ on 0.0950, while its direct simulation covered 0.9500 with an SE ratio of
  1.0192. The registered subset rule's false-alarm rate of 0.080 to 0.095 on a continuous-time
  survival fit was measured with the default learners and ten folds. These pipelines fit five
  folds and interaction Cox hazards, so the two rates are not one configuration. No SE-short
  pipeline was found: no screened candidate read an SE ratio below 0.90, so the separation rule
  G9 had no pipeline and the ladder gives no verdict here.
- **Drift.** P-bslow's $\Delta(1/2)$ interval lay beyond 0.1 SE on 0.7600 of 50 data sets, P-ok-M's
  on 0 and P-ok-CS's on 0.0800. A continuous-survival share refit reruns the hazard library's
  selection on the thinned units, so its drift includes how that selection responds to the
  smaller sample.
- **The static pseudo-regression slopes on P-ok-M.** None flagged on 200 data sets. Their mean
  reported SE was about four times their spread over data sets (0.0508 against 0.0116 for the
  first), so these slopes read conservatively.
- **The adaptive mechanisms' direct simulations.** P-gSL-L1 covered 0.9150 with an SE ratio of
  0.8981, and P-gdrop-CS 0.9170 with 0.9164. P-hdrop covered 0.9520: a reduced $h$ leaves the
  estimate consistent through $b$, and the history test reads the mechanism, not the estimate.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `independent_tests_total` | 1 | primary tests against truth |
| `independent_tests_passed` | 1 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 17 | repeated-sampling property cells |
| `property_cells_passed` | 17 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0026 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9490 | lowest measured primary-study coverage |
| `properties[families_oracle/oracle-M__target]:rejection_rate` | 0.0460 | oracle-M at h (G1) |
| `properties[families_oracle/oracle-CS__target]:rejection_rate` | 0.0560 | oracle-CS at the propensity (G5) |
| `properties[families_oracle/oracle-L1__target]:rejection_rate` | 0.0570 | oracle-L1 at the propensity (G8) |
| `properties[families_oracle/oracle-M__family]:rejection_rate` | 0.0480 | oracle-M's family count |
| `printed[c_m1_oracle_family/exact]:value` | 0.0491 | the exact family rate of four tests |
| `properties[families_history/P-hdrop__history]:rejection_rate` | 1 | P-hdrop's h (G2) |
| `properties[families_history/P-ok-M__history]:rejection_rate` | 0.0050 | P-ok-M's h, G2's comparison |
| `properties[families_history/P-gdrop-CS__history]:rejection_rate` | 1 | P-gdrop-CS's propensity (G6) |
| `properties[families_history/P-gSL-CS__history]:rejection_rate` | 0 | P-gSL-CS's propensity, G6's comparison |
| `properties[families_history/P-gdrop-L1__history]:rejection_rate` | 1 | P-gdrop-L1's propensity (G10) |
| `properties[families_history/P-gSL-L1__history]:rejection_rate` | 0 | P-gSL-L1's propensity, G10's comparison |
| `properties[families_direct/P-hSL__error[h]]:mean_estimate` | 0.0461 | P-hSL's mean h error, direct draws |
| `properties[families_history/P-ok-M__error[h]]:mean_estimate` | 0.0128 | P-ok-M's mean h error |
| `properties[families_direct/P-gSL-CS__error[propensity]]:mean_estimate` | 0.0505 | P-gSL-CS's mean propensity error |
| `properties[families_direct/P-ok-CS__error[propensity]]:mean_estimate` | 0.0340 | P-ok-CS's mean propensity error |
| `properties[families_direct/P-gSL-L1__error[propensity]]:mean_estimate` | 0.0755 | P-gSL-L1's mean propensity error |
| `properties[families_direct/P-ok-L1__error[propensity]]:mean_estimate` | 0.0713 | P-ok-L1's mean propensity error |
| `properties[families_history_small/P-hdrop__history_n1000]:rejection_rate` | 0.6950 | P-hdrop's h at n = 1,000 |
| `properties[families_history/P-hdrop__slope]:rejection_rate` | 0 | the slope on P-hdrop's h |
| `properties[families_history/P-gdrop-CS__slope]:rejection_rate` | 0 | the slope on P-gdrop-CS's propensity |
| `properties[families_history/P-gdrop-L1__slope]:rejection_rate` | 0.0050 | the slope on P-gdrop-L1's propensity |
| `properties[families_history/P-hdrop__K1]:rejection_rate` | 0.0050 | own-input basis on P-hdrop (K1) |
| `properties[families_history/P-hdrop__K2]:rejection_rate` | 0 | intercept-only basis on P-hdrop (K2) |
| `properties[families_history/P-gdrop-CS__K3]:rejection_rate` | 0 | own-input basis on P-gdrop-CS (K3) |
| `properties[families_history/P-gdrop-CS__K4]:rejection_rate` | 0 | intercept-only basis on P-gdrop-CS (K4) |
| `properties[families_history/P-gdrop-L1__K5]:rejection_rate` | 0.0050 | own-input window on P-gdrop-L1 (K5) |
| `properties[families_history/P-gdrop-L1__K6]:rejection_rate` | 0 | intercept-only basis on P-gdrop-L1 (K6) |
| `properties[families_history/P-gdrop-L1__K5']:rejection_rate` | 0 | the own design's window on P-gdrop-L1 (K5') |
| `properties[families_history/P-hSL__family]:rejection_rate` | 0.0100 | P-hSL's family count (G3a) |
| `properties[families_history/P-gSL-CS__family]:rejection_rate` | 0 | P-gSL-CS's family count (G7a) |
| `properties[families_history/P-gSL-L1__family]:rejection_rate` | 0 | P-gSL-L1's family count (G11a) |
| `properties[families_history/P-ok-CS__history]:rejection_rate` | 0 | P-ok-CS's propensity |
| `properties[families_history/P-ok-L1__history]:rejection_rate` | 0.0100 | P-ok-L1's propensity |
| `properties[families_ladder/P-ins-M__upward]:rejection_rate` | 0.5050 | P-ins-M, rho > 1 at the 0.7 rung (G4) |
| `properties[families_ladder/P-ins-M__downward]:rejection_rate` | 0 | P-ins-M, rho < 1 |
| `properties[families_ladder/P-ok-M__upward]:rejection_rate` | 0.0550 | P-ok-M, rho > 1 |
| `properties[families_ladder/P-ok-M__downward]:rejection_rate` | 0.0400 | P-ok-M, rho < 1 |
| `properties[families_direct/P-ins-M__n2000]:coverage` | 0.9180 | P-ins-M's coverage, 1,000 direct draws |
| `properties[families_direct/P-ins-M__n2000]:se_ratio` | 0.8869 | P-ins-M's SE ratio |
| `properties[families_direct/P-bSL__error[b]]:mean_estimate` | 0.0563 | P-bSL's mean b error |
| `properties[families_history/P-ok-M__error[b]]:mean_estimate` | 0.0303 | P-ok-M's mean b error |
| `properties[families_ladder/P-bSL__upward]:rejection_rate` | 0.1100 | P-bSL, rho > 1 |
| `properties[families_ladder/P-bSL__downward]:rejection_rate` | 0.0250 | P-bSL, rho < 1 |
| `properties[families_direct/P-bSL__n2000]:coverage` | 0.9540 | P-bSL's coverage |
| `properties[families_direct/P-bSL__n2000]:se_ratio` | 1.0262 | P-bSL's SE ratio |
| `properties[families_ladder/P-ok-CS__upward]:rejection_rate` | 0.1100 | P-ok-CS, rho > 1 |
| `properties[families_ladder/P-ok-CS__downward]:rejection_rate` | 0.0950 | P-ok-CS, rho < 1 |
| `properties[families_direct/P-ok-CS__n1000]:coverage` | 0.9500 | P-ok-CS's coverage |
| `properties[families_direct/P-ok-CS__n1000]:se_ratio` | 1.0192 | P-ok-CS's SE ratio |
| `printed[c_m3_drift/P-bslow/beyond_tau]:value` | 0.7600 | P-bslow's share with Delta(1/2) beyond 0.1 SE |
| `printed[c_m3_drift/P-ok-M/beyond_tau]:value` | 0 | P-ok-M's share |
| `printed[c_s2_drift/beyond_tau]:value` | 0.0800 | P-ok-CS's share |
| `printed[c_m1_pseudo/pseudo u[0]/mean_se]:value` | 0.0508 | the first pseudo-regression slope's mean SE |
| `printed[c_m1_pseudo/pseudo u[0]/slope_sd]:value` | 0.0116 | its SD over data sets |
| `properties[families_direct/P-gSL-L1__n1000]:coverage` | 0.9150 | P-gSL-L1's coverage |
| `properties[families_direct/P-gSL-L1__n1000]:se_ratio` | 0.8981 | P-gSL-L1's SE ratio |
| `properties[families_direct/P-gdrop-CS__n1000]:coverage` | 0.9170 | P-gdrop-CS's coverage |
| `properties[families_direct/P-gdrop-CS__n1000]:se_ratio` | 0.9164 | P-gdrop-CS's SE ratio |
| `properties[families_direct/P-hdrop__n2000]:coverage` | 0.9520 | P-hdrop's coverage |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it; the detection floor of 172 of 200 is the study's own |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 10 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| The row publishes under the reporting policy, not gated | The fast tier recomputes each verdict and does not fail on a red one |
| There is no cross-implementation evidence | No maintained package computes these readings |
| Three laws, each at one size | Rates hold at law S ($n = 2000$, three covariates, two mediators), law CS ($n = 1000$, four baseline covariates) and law L1 ($n = 1000$, six covariates) and nowhere else. Natural and incremental mediation, more than two causes, restricted horizons, blip projections, effect modification, ATMLE, dose response, continuous longitudinal nodes and sampling designs are covered by exact unit tests only |
| Detection depends on $n$ | The history test flagged P-hdrop's $h$ on every data set at $n = 2000$ and on 0.6950 at $n = 1000$ |
| No flag is not a finding | The study measures how often a known defect is flagged, not that an unflagged learner is right. A parametric mechanism on the right inputs reads conservative here |
| The level gates check wiring only | They catch gross wiring errors, not a small shift in the test's level |
| The continuous-survival ladder gives no verdict | No SE-short pipeline was found on law CS, and P-ok-CS's rates were measured at five folds, not the registered refutation configuration's ten |
| Drift has no flag | The study reports the readings and leaves the judgement to the user |

## Reproduction

The [regeneration script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_families/regenerate.py)
gives the declared run's command. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_families/manifest.json)
records the seeds, margins, laws, source hashes, and result hashes. The
[replications](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_families/replicates.parquet)
and [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_families/properties.csv)
carry every published row, and the
[printed readings](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/learner_assessment_families/printed.csv)
hold every declared reading with no verdict. The screen's and the pilot's records are in the
`screen/` and `pilot/` folders beside them.
