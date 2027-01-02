# Targeted missingness tilt intervals

**Recorded before** X151's F5 and F18, the smaller sparse-arm leverage correction and the
calibrated variance propensity. A paired probe of one draw of both versions moves the standard
errors by factors of 0.986 to 1.059, and no passing verdict turns red when the committed rows are
rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.
The run also predates the interval for the tilted attributable risk that accounts for shared observations. Point estimates stand. That version could withhold a limit. The 8,400 affected fits were refitted, with a withheld limit counted as a miss. One of 25,200 limits is withheld and the three coverage values lie between 0.954 and 0.957. No verdict changes, so the result stands.

This run predates X433. The [independent interval](../inference.md#independent-attributable-intervals)
can widen for binary attributable effects when a group has no observed
followers. Points and curves stay fixed, with no evidence of a change in verdict. Clustered and replicate fits at nonzero tilt receive no attributable allowance.

The run also predates X399. The [tilted interval](../validation-methods.md#targeted-missingness-tilt)
can widen or return for PAR without changing the point. This favors the coverage
and tail checks. The property checks read ATE. Tilted PAF remains descriptive.
A [separate study](../validation-methods.md#targeted-missingness-tilt) measures coverage of
the restored limits.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). 661 committed draws were fitted at both versions:
600 ordinary ones, 300 of each cell read, and 61 chosen because they may come near the floor. The
change moves 3 of the chosen ones and no ordinary one, and shifts an estimate by less than 0.0001
standard errors. No sampled interval changes whether it covers, so the result stands.

This study measures the 95% Wald intervals that `missingness_tilt` reports off $\gamma = 0$. At
each declared $\gamma$ the function re-targets the tilted functional
$\psi_\gamma(a) = E_W[\pi_a \bar{Q}_a + (1 - \pi_a)\operatorname{expit}(\operatorname{logit}\bar{Q}_a + \gamma)]$
from the fit's own nuisances. It reads the interval from the tilted influence curve, which
[targeted missingness tilt](../validation-methods.md#targeted-missingness-tilt) derives. Each
interval resolves through the evidence registry with the instrument `missingness_tilt_interval`
and the rule that `_tilt_evidence` computes for the fit. A passing cell adds the registry row of
the rule it measured, so the 17 rules of `_tilt_rows()` in
[`validation/_interpretation.py`](https://github.com/esbraun/cleverly-tmle/blob/main/src/cleverly/validation/_interpretation.py)
cite this study.

**No canonical implementation is compared.** No published implementation reports this targeted
tilt. The zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| scenarios | `in_sample` (`TMLE(cross_fit=False)`), `in_sample_4k` (the same fit at $n = 4000$), `cross_fit` (stacked CV-TMLE at the default 10 folds), `cv_evaluation` (`cv_evaluation=True`, 10 folds), `weighted` (in sample, `weights="wt"` with $w = \exp(0.5 W_1)$) and `natural_course` (in sample) |
| targets | `ey1`, `ey0`, `ate`, `att` and `rr` in every scenario except two. `cv_evaluation` omits `rr`, because the fold-evaluated report forms no ratio. `natural_course` reports `ey_obs`, `ey0` and `par` |
| law | `tests/studies/missingness_tilt_law.py`: $W_1 \sim N(0, 1)$ and $W_2 \sim \text{Bernoulli}(0.5)$, a main-terms logistic propensity and response mechanism, and a logistic outcome regression with one $A W_1$ interaction. The binary outcome is missing at random given $(A, W)$, and is rare among the observed rows ($E\,\bar{Q}_0 \approx 0.23$) |
| learners | outcome: `PolynomialFeatures(2, interaction_only=True)`, `StandardScaler` and `LogisticRegression(C=1e4)`, which holds the $A W_1$ term. Treatment and response: main-terms `LogisticRegression(C=1e4)`. Every nuisance is correctly specified |
| primary estimands | each target at $\gamma \in \{-1, 1, 2\}$, named `<target>[gamma=<g>]`, 81 rows. `rr` is read on the log scale |
| primary interval | the targeted estimate plus or minus 1.959964 reported standard errors from the tilted curve |
| truth | the tilted functional of the observed-data law, by an 80-node Gauss-Hermite rule in $W_1$ and a two-point sum in $W_2$. `weighted` reads the truths of the weight-tilted covariate law, which differ from the unweighted ones by more than half an SD at $n = 1000$ for `ey1` and `ate` |
| size | 8,400 replications per scenario at $n = 1000$ ($n = 4000$ for `in_sample_4k`). The calibration family reads 4,000 draws and the targeting-necessity family 1,200 |
| Monte Carlo inference | 99% intervals around every declared endpoint |

The truths are values of the tilted functional of the observed-data law, not causal claims about
an unobserved outcome. At $\gamma = 2$ every target's truth moves from its missing-at-random value
by at least half its SD at $n = 1000$, so those cells test that the tilt is applied and targeted.
At $\gamma = -1$ the contrasts move little (`ate` moves 0.07 SD), so those cells test the
validity of the interval off $\gamma = 0$, not that the tilt was applied. The study module
[`tests/studies/missingness_tilt_inference.py`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/studies/missingness_tilt_inference.py)
fixed the cells, the learners, the size and the seeds from a pilot on separate seeds before any
run, and `regenerate.py` declares the red-cell readings.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=-1]` | tilted ATE at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000894 to 0.000556 | 0.9563 | 1.0211 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=1]` | tilted ATE at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0014 to 0.000428 | 0.9542 | 1.0191 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=2]` | tilted ATE at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0023 to -0.000357 | 0.9536 | 1.0194 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=-1]` | tilted ATT at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0011 to 0.000548 | 0.9538 | 1.0213 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=1]` | tilted ATT at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0017 to 0.000212 | 0.9523 | 1.0202 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=2]` | tilted ATT at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0026 to -0.000549 | 0.9512 | 1.0240 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=-1]` | tilted arm-0 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000714 to 0.000254 | 0.9560 | 1.0118 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=1]` | tilted arm-0 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.000106 to 0.0014 | 0.9551 | 1.0095 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=2]` | tilted arm-0 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0014 to 0.0029 | 0.9558 | 1.0168 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=-1]` | tilted arm-1 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000962 to 0.000165 | 0.9530 | 1.0177 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=1]` | tilted arm-1 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000378 to 0.000933 | 0.9517 | 1.0153 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=2]` | tilted arm-1 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.000092 to 0.0015 | 0.9514 | 1.0116 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=-1]` | tilted risk ratio, on the log scale at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0023 to 0.0106 | 0.9552 | 1.0160 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=1]` | tilted risk ratio, on the log scale at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0022 to 0.0054 | 0.9542 | 1.0144 | pass |
| stacked CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=2]` | tilted risk ratio, on the log scale at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0068 to -0.000068 | 0.9527 | 1.0176 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=-1]` | tilted ATE at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000989 to 0.000485 | 0.9508 | 1.0036 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=1]` | tilted ATE at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0014 to 0.000423 | 0.9526 | 1.0027 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=2]` | tilted ATE at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0024 to -0.000364 | 0.9551 | 1.0084 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=-1]` | tilted ATT at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0011 to 0.000657 | 0.9525 | 1.0125 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=1]` | tilted ATT at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0016 to 0.000447 | 0.9546 | 1.0149 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=2]` | tilted ATT at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0024 to -0.000280 | 0.9551 | 1.0235 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=-1]` | tilted arm-0 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000527 to 0.000447 | 0.9514 | 1.0062 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=1]` | tilted arm-0 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.000236 to 0.0015 | 0.9537 | 1.0060 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=2]` | tilted arm-0 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0015 to 0.0030 | 0.9535 | 1.0134 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=-1]` | tilted arm-1 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000859 to 0.000275 | 0.9574 | 1.0113 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=1]` | tilted arm-1 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000269 to 0.0010 | 0.9537 | 1.0101 | pass |
| fold-evaluated CV-TMLE, 10 folds, at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=2]` | tilted arm-1 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.000193 to 0.0016 | 0.9521 | 1.0105 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=-1]` | tilted ATE at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0010 to 0.000451 | 0.9512 | 0.9984 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=1]` | tilted ATE at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000928 to 0.000868 | 0.9520 | 1.0000 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=2]` | tilted ATE at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000479 to 0.0015 | 0.9500 | 0.9963 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=-1]` | tilted ATT at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0012 to 0.000481 | 0.9479 | 0.9977 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=1]` | tilted ATT at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000964 to 0.000982 | 0.9502 | 1.0008 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=2]` | tilted ATT at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000340 to 0.0017 | 0.9500 | 1.0006 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=-1]` | tilted arm-0 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000310 to 0.000665 | 0.9502 | 0.9882 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=1]` | tilted arm-0 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0013 to 0.000007 | 0.9512 | 0.9946 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=2]` | tilted arm-0 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0026 to -0.0012 | 0.9532 | 0.9969 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=-1]` | tilted arm-1 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000677 to 0.000472 | 0.9495 | 0.9899 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=1]` | tilted arm-1 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0013 to 0.000002 | 0.9490 | 0.9885 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=2]` | tilted arm-1 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0021 to -0.000664 | 0.9479 | 0.9848 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=-1]` | tilted risk ratio, on the log scale at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.000202 to 0.0086 | 0.9540 | 0.9959 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=1]` | tilted risk ratio, on the log scale at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0020 to 0.0096 | 0.9543 | 0.9993 | pass |
| in-sample TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=2]` | tilted risk ratio, on the log scale at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0032 to 0.0100 | 0.9506 | 0.9959 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=-1]` | tilted ATE at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000251 to 0.000469 | 0.9552 | 1.0117 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=1]` | tilted ATE at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000284 to 0.000605 | 0.9536 | 1.0098 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ate[gamma=2]` | tilted ATE at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000214 to 0.000762 | 0.9529 | 1.0063 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=-1]` | tilted ATT at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000350 to 0.000479 | 0.9511 | 1.0072 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=1]` | tilted ATT at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000362 to 0.000603 | 0.9506 | 1.0062 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `att[gamma=2]` | tilted ATT at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000244 to 0.000763 | 0.9508 | 1.0041 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=-1]` | tilted arm-0 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000138 to 0.000343 | 0.9511 | 1.0022 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=1]` | tilted arm-0 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000388 to 0.000248 | 0.9510 | 0.9992 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=2]` | tilted arm-0 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000716 to -0.000005 | 0.9494 | 0.9968 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=-1]` | tilted arm-1 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000073 to 0.000495 | 0.9504 | 0.9984 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=1]` | tilted arm-1 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000238 to 0.000418 | 0.9501 | 0.9985 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey1[gamma=2]` | tilted arm-1 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000435 to 0.000261 | 0.9487 | 0.9985 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=-1]` | tilted risk ratio, on the log scale at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000604 to 0.0035 | 0.9558 | 1.0113 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=1]` | tilted risk ratio, on the log scale at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000143 to 0.0036 | 0.9517 | 1.0084 | pass |
| in-sample TMLE at n = 4,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `rr[gamma=2]` | tilted risk ratio, on the log scale at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.000231 to 0.0036 | 0.9515 | 1.0049 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=-1]` | tilted arm-0 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000417 to 0.000549 | 0.9501 | 0.9969 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=1]` | tilted arm-0 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0012 to 0.000046 | 0.9508 | 0.9927 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey0[gamma=2]` | tilted arm-0 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0024 to -0.0010 | 0.9513 | 0.9910 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey_obs[gamma=-1]` | tilted observed-outcome mean under the natural course at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000467 to 0.000300 | 0.9507 | 1.0040 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey_obs[gamma=1]` | tilted observed-outcome mean under the natural course at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0011 to -0.000179 | 0.9499 | 0.9980 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `ey_obs[gamma=2]` | tilted observed-outcome mean under the natural course at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0020 to -0.000987 | 0.9495 | 0.9946 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `par[gamma=-1]` | tilted PAR, natural course versus arm 0 at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000557 to 0.000259 | 0.9499 | 0.9948 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `par[gamma=1]` | tilted PAR, natural course versus arm 0 at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000521 to 0.000426 | 0.9492 | 0.9913 | pass |
| in-sample natural-course TMLE at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs | `par[gamma=2]` | tilted PAR, natural course versus arm 0 at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000260 to 0.000726 | 0.9476 | 0.9903 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ate[gamma=-1]` | tilted ATE at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0014 to 0.000566 | 0.9520 | 0.9929 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ate[gamma=1]` | tilted ATE at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000701 to 0.0015 | 0.9556 | 0.9938 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ate[gamma=2]` | tilted ATE at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000055 to 0.0022 | 0.9554 | 0.9959 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `att[gamma=-1]` | tilted ATT at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0020 to 0.000353 | 0.9482 | 0.9958 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `att[gamma=1]` | tilted ATT at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0011 to 0.0015 | 0.9507 | 0.9971 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `att[gamma=2]` | tilted ATT at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000320 to 0.0023 | 0.9531 | 0.9999 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ey0[gamma=-1]` | tilted arm-0 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000076 to 0.0014 | 0.9479 | 0.9879 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ey0[gamma=1]` | tilted arm-0 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0015 to 0.000247 | 0.9514 | 0.9927 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ey0[gamma=2]` | tilted arm-0 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.0023 to -0.000459 | 0.9514 | 0.9953 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ey1[gamma=-1]` | tilted arm-1 mean at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000431 to 0.000925 | 0.9548 | 1.0014 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ey1[gamma=1]` | tilted arm-1 mean at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000926 to 0.000481 | 0.9512 | 0.9999 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `ey1[gamma=2]` | tilted arm-1 mean at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | -0.000986 to 0.000411 | 0.9510 | 0.9996 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `rr[gamma=-1]` | tilted risk ratio, on the log scale at gamma -1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0023 to 0.0118 | 0.9492 | 0.9789 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `rr[gamma=1]` | tilted risk ratio, on the log scale at gamma 1 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0052 to 0.0133 | 0.9537 | 0.9853 | pass |
| in-sample TMLE with weights exp(0.5 W1) at n = 1,000; binary outcome missing at random given A, W1, W2; correctly specified GLMs; truths of the weight-tilted covariate law | `rr[gamma=2]` | tilted risk ratio, on the log scale at gamma 2 | `cleverly` targeted missingness tilt (`missingness_tilt`) | 0.0053 to 0.0122 | 0.9556 | 0.9905 | pass |
<!-- /generated -->

## Theory properties

Both families fit the in-sample construction at $n = 1000$ and read the tilted `ate` at
$\gamma = 2$, the declared tilt farthest from missing at random. The calibration positive must put
its SE-ratio interval in $[0.93, 1.07]$, its coverage interval in $[0.92, 0.98]$, and both
efficiency ratios against the law's exact tilted efficient SD in $[0.90, 1.10]$. The
`shrunken_se_control` multiplies the reported standard error by 0.70, and the `noise_control`
adds one efficiency unit of independent noise to each estimate. The `mar_variance_control` is the
interval the tilt published before the targeted tilt: the untargeted tilted plug-in with the
fit's missing-at-random standard error. On the law the missing-at-random efficient SD of `ate` is
0.81 of the tilted one at $\gamma = 2$, so that control's SE-ratio interval must fall below the
band.

The targeting-necessity family drops the $A W_1$ term from the outcome regression and keeps both
mechanisms correctly specified. The targeted arm's remainder is second order in the regression
error, and its large-$n$ limit is $-0.019$ targeted-arm SDs at $n = 1000$, inside the 0.25
margin. The untargeted tilted plug-in carries a first-order bias, with a limit of $+0.379$ SDs.
The targeted arm's bias must be equivalent to zero, the untargeted arm's must be discriminated
from it, and the displacement must be at least 0.25 targeted-arm SDs.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `ate_gamma2__correctly_specified` | positive | the tilted ATE at gamma 2, in-sample fit at n = 1,000: the targeted tilt's Wald interval, every nuisance correctly specified, read with an independently computed efficiency bound | SE ratio and coverage intervals inside their calibration bands, with both efficiency-ratio intervals inside their bands | coverage 0.9402 to 0.9582, SE ratio 0.9694 to 1.0250, empirical efficiency ratio 0.9739 to 1.0300, reported efficiency ratio 0.9969 to 1.0002 | pass |
| `interval_calibration` | `ate_gamma2__mar_variance_control` | control | the tilted ATE at gamma 2, in-sample fit at n = 1,000: the untargeted tilted plug-in with the fit's missing-at-random standard error, the interval the tilt published before targeting | the SE-ratio interval must fall below the calibration band | coverage 0.8798 to 0.9052, SE ratio 0.8050 to 0.8509, empirical efficiency ratio 0.9579 to 1.0126, reported efficiency ratio 0.8141 to 0.8163 | pass |
| `interval_calibration` | `ate_gamma2__noise_control` | control | the tilted ATE at gamma 2, in-sample fit at n = 1,000: one efficiency unit of independent noise is added to each estimate | the empirical efficiency-ratio interval must rise above its band | coverage 0.8088 to 0.8400, SE ratio 0.6801 to 0.7198, empirical efficiency ratio 1.3875 to 1.4684, reported efficiency ratio 0.9970 to 1.0003 | pass |
| `interval_calibration` | `ate_gamma2__shrunken_se_control` | control | the tilted ATE at gamma 2, in-sample fit at n = 1,000: the reported standard error is multiplied by 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8049 to 0.8363, SE ratio 0.6790 to 0.7185, empirical efficiency ratio 0.9730 to 1.0295, reported efficiency ratio 0.6979 to 0.7002 | pass |
| `targeting_necessity` | `ate_gamma2__targeted` | positive | the tilted ATE at gamma 2, in-sample fit at n = 1,000: the outcome regression omits the A W1 term and the tilt is targeted | bias equivalent to zero within the margin | bias -0.0025 to 0.0027, margin 0.0088 | pass |
| `targeting_necessity` | `ate_gamma2__untargeted` | control | the tilted ATE at gamma 2, in-sample fit at n = 1,000: the same regression and the untargeted tilted plug-in | bias discriminated from the targeted arm, displaced by at least 0.25 SDs | bias 0.0117 to 0.0167, margin 0.0085 | pass |
<!-- /generated -->

## Result

Every primary test and every property cell passed. The registry gains one
`missingness_tilt_interval` row for each rule below. Each row cites the cells of its rule and the
calibration positive.

| rule | covered configuration |
| --- | --- |
| `level` | `ey1` and `ey0` of an in-sample fit (`in_sample`, `in_sample_4k`), and `ey0` of `natural_course` |
| `contrast` | `ate` of an in-sample fit |
| `conditional` | `att` of an in-sample fit |
| `ratio` | `rr` of an in-sample fit, on the log scale |
| `natural_course` | `ey_obs` of an in-sample fit |
| `par` | `par` of an in-sample fit |
| `level+cross_fit`, `contrast+cross_fit`, `conditional+cross_fit`, `ratio+cross_fit` | the same kinds on a stacked cross-fitted fit at 10 folds |
| `level+cv_evaluation`, `contrast+cv_evaluation`, `conditional+cv_evaluation` | the same kinds on a fold-evaluated fit at 10 folds |
| `level+weighted`, `contrast+weighted`, `conditional+weighted`, `ratio+weighted` | the same kinds on an in-sample fit with fixed observation weights |

Every row covers binary outcomes only: its scope names the outcome family `binomial`, so the
tilt interval of a continuous outcome reads descriptive. Every row also requires `TMLE`, two
arms, influence-curve inference, no declared treatment mechanism, $n \ge 1000$, and learners in
the Donsker classes when the fit is in sample. With $p$ covariates and $d$ covariate columns in the
widest nuisance model, $p^2/n$ may not exceed 0.004 and $d^2/n$ may not exceed 0.025, the cells' values
at 1,000 rows. The outcome model must have such a count, so a tree, a forest, boosting, a network or the
[default library](../validation-methods.md#learners-with-no-column-count) there reads descriptive.
Another treatment or response model is covered under the product-rate
condition, which no cell measured. No row covers `atc`, `or` or `paf`, so their intervals read descriptive.

Every row covers 95% intervals at $\gamma$ from $-1$ to 2. The three measured values are licensed
by their own cells. The values between them were not measured. They rest on the pointwise theory,
and are licensed only when the estimate itself reads `supported`.
[Targeted missingness tilt](../validation-methods.md#targeted-missingness-tilt) gives the argument.
A $\gamma$ below $-1$ or above 2, and any other confidence level, reads descriptive.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 8400 | primary replications per scenario |
| `n` | 1000 | observations per primary replication, except `in_sample_4k` |
| `independent_tests_total` | 81 | tilted-interval tests against truth |
| `independent_tests_passed` | 81 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 6 | repeated-sampling property cells |
| `property_cells_passed` | 6 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0881 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9476 | lowest measured primary-study coverage |
| `min_coverage_ci_lower` | 0.9410 | lowest exact 99% primary coverage endpoint |
| `min_se_ratio_ci_lower` | 0.9586 | lowest bootstrap primary SE-ratio endpoint |
| `max_se_ratio_ci_upper` | 1.0443 | highest bootstrap primary SE-ratio endpoint |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 84 | the same bound, in primary replications |
| `margin:shrunken_se_factor` | 0.7000 | factor the shrunken-SE control applies to each SE |
| `margin:efficiency_ratio_lower` | 0.9000 | exact-EIF ratio lower bound |
| `margin:efficiency_ratio_upper` | 1.1000 | exact-EIF ratio upper bound |
| `margin:targeting_displacement` | 0.2500 | minimum targeting displacement, in targeted-arm SDs |
| `margin:type_i_ceiling` | 0.1000 | largest size a one-sided type-I bound may establish |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power control must clear |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |

## Limitations

| limitation | what it means for use |
| --- | --- |
| There is no cross-implementation evidence | No published implementation reports the targeted tilt. The row rests on the truth tests and the property cells |
| Correctly specified GLM learners only | The tilted parameter is not doubly robust in $\bar{Q}$, so a flexible or misspecified outcome regression moves the target even with a correct $g$ and $\pi$. A row covers another treatment or response model under the product-rate condition, which no cell measured. An outcome model with [no column count](../validation-methods.md#learners-with-no-column-count), such as a tree, reads descriptive |
| One law, $n \ge 1000$ | A smaller fit reads descriptive. The law has two covariates and a rare binary outcome |
| Two covariates | The rows admit more only as the square root of $n$: 6 at 10,000 rows. The bias of a tilted interval grows with a model's columns over the square root of $n$. On this law with 20 covariates and all pairwise products at $n = 4000$, the cross-fitted 95% interval of `ey1` at $\gamma = 2$ covered 0.90 in a separate simulation, so such a fit reads descriptive. At the caps, with 100,000 rows, the bias was 0.03 standard errors, as in the cell |
| Three values of $\gamma$ | The cells are at $-1$, 1 and 2. A value between them rests on interpolation and needs a supported estimate. The default grid's $-2$ and $-1.5$ read descriptive |
| Outcome models inside the width limit | An in-sample fit whose outcome model has too many columns, or a number that could not be read, reads descriptive at every nonzero $\gamma$, by the [width limit](../inference.md#width-of-an-in-sample-outcome-model) of its estimate |
| 95% intervals only | Coverage at 95% does not determine coverage at another level, so an 80% or 99% interval reads descriptive |
| Binary outcomes only | Every row's scope names the outcome family `binomial`. The tilt interval of a continuous outcome (`+continuous`) reads descriptive |
| Binary treatment only | A multi-arm fit (`+multi_arm`) is covered by no row |
| One cross-fitting draw at the default 10 folds | A fit with `repeats` above 1 reads `+repeats`, which no row covers. The cross-fitted rows were measured at 10 folds only |
| No clusters, strata, estimated weights, `arm_gamma` or targeting variant | `+clustered`, `+stratified`, `+estimated_weights`, `+arm_direction` and `+targeting_variant` are covered by no row |
| `atc`, `or` and `paf` | The study measured `att` and `rr` only, and each row's scope names the estimand it measured. These three read descriptive |
| The settings that the cells ran | A declared `g_bounds=` or `nuisance_bound=`, one-step targeting or targeting looser than the default reads descriptive. A weighted fit is covered by the four `+weighted` rows only, in sample |
| Regime means and MSM coefficients | They keep the plug-in diagnostic under the `plugin_` names and have no interval off $\gamma = 0$ |
| `DRTMLE` and `CTMLE` | The targeted tilt excludes them, so they keep the diagnostic |
| The weighted cells cover the least | The eight lowest primary coverages are weighted cells, and `min_coverage` is one of them. Each still passed the declared floor |

## Reproduction

The [regeneration script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/missingness_tilt_inference/regenerate.py)
gives the declared run form and the red-cell readings:

```bash
python -m tests.canonical.missingness_tilt_inference.regenerate --output <empty scratch dir> --jobs <cores>
```

The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/missingness_tilt_inference/manifest.json)
records the seeds, margins, exact estimator configuration, source hashes, and result hashes. The
design test is `tests/unit/test_missingness_tilt_inference_design.py`.
