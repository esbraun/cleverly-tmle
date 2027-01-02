# DR-TMLE with one inconsistent nuisance

The scalar cubic reductions have four coefficients including the intercept. The in-sample
cells retain their guards, and the foldwise cells do not undergo a width check.
See the [complete arm rule](../dr-tmle/index.md#which-guard-runs).

**Recorded before** X151's F5, the smaller sparse-arm leverage correction. A paired probe of two
draws of both versions moves the standard errors by less than 0.1 percent, and no passing verdict
turns red when the committed rows are rescaled by them, so the result stands.
The [recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

X426 can widen binary mean, difference and ratio intervals with missing outcomes.
These reporting cells set no coverage floor.

The recorded run also predates the [outcome floor](../point-treatment-tmle.md#the-outcome-floor)
that targeting resolves from the outcome (X337). A paired probe of 300 committed draws of each cell
that the screen marked, at both versions, moves a cell's mean estimate by at most 0.002 standard
errors, one estimate by 0.54, and a cell's average standard error by at most 0.14 percent, and
changes whether 2 of 9,000 intervals cover; the committed rows, shifted by the probe's changes, keep
every verdict, so the result stands.

This study measures complete-data and randomized missing-outcome `DRTMLE` when one nuisance
converges to a wrong limit. The [case table](../dr-tmle/theorem.md#the-conditioning-terms-are-linear-in-one-error)
states three cases. The interval is valid for a declared mechanism, conservative for a correctly
specified parametric mechanism, and not established when the consistent nuisance converges slower
than root-n. This study puts each case on a law where the conditioning terms $R_{3,n}$ and
$\tilde R_{5,n}$ do not vanish.

The study has no external comparator. It uses the `reporting` policy.

## What was compared

| setting | value |
| --- | --- |
| law L | $W_1, W_2 \sim N(0, 1)$, $g_0 = \operatorname{expit}(0.6 W_1 + 0.3 W_2)$, $\bar Q_0(a, W) = \operatorname{expit}(-0.2 + 0.5 a - W_1 + 2 W_2)$ |
| law M | the covariates and outcome of law L. $A \sim \operatorname{Bernoulli}(0.5)$ is declared. $Y$ is recorded with probability $\pi_0(a, W) = \operatorname{expit}(0.4 + 0.2 a + 0.6 W_1 + 0.3 W_2)$ |
| truths | $\psi(1) = 0.5422909862$, $\psi(0) = 0.4717756171$, ATE $0.0705153691$, by 120-node Gauss-Hermite quadrature on both laws |
| fit | `DRTMLE(guard=("Q", "g"), reduction="univariate", g_bounds=(0.01, 0.99))`, in sample except the cross-fitted cells |
| reduced regressions | cubic polynomials in the scalar design: least squares for the outcome reductions, Newton logistic with ridge `1e-8` for the mechanism reduction |
| intervals | pointwise 95% Wald from the influence curve |

| setting | outcome regression | mechanism | case |
| --- | --- | --- | --- |
| `q_wrong_g_known` | logistic GLM on $(A, W_1)$, wrong | the declared $g_0$ | valid (H2) |
| `q_wrong_g_glm` | the same | logistic GLM on $(W_1, W_2)$, correct | conservative |
| `q_wrong_g_glm_cf` | the same, cross-fitted over the default folds | the same, cross-fitted | conservative |
| `q_wrong_g_slow` | the same | the correct GLM plus the logit offset $n^{-1/3} W_2$ | not established |
| `q_slow_g_wrong` | the correct GLM plus the logit offset $3 n^{-1/3}(2 W_1 + W_2)/\sqrt 5$ | logistic GLM on $W_2$, wrong | not established (mirror) |
| `mar_q_wrong_pi_slow` | logistic GLM on $(A, W_1)$, wrong | declared $A$. The observation mechanism is the correct GLM plus the logit offset $2 n^{-1/3} W_2$ | not established |

The offsets are constructed errors, not fitted learners. Each one converges at the rate
$n^{-1/3}$, so each conditioning term is of order $n^{-1/3}$. Its root-n scaled contribution grows
by $16^{1/6} = 1.59$ from $n = 1{,}000$ to $n = 16{,}000$. The design test computes each term's
sign by quadrature (`tests/unit/test_drtmle_one_wrong_design.py`).

`q_wrong_g_glm` and `q_wrong_g_known` read the same draws. The primary scenario is
`q_wrong_g_known`, so the accuracy table reads the valid case only.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law L, declared mechanism, outcome regression on A and W1 (wrong), n = 4,000 | `ate` | average treatment effect | `cleverly` DR-TMLE with guards Q and g and the univariate reduction | -0.000676 to 0.000537 | 0.9545 | 1.0239 | pass |
| law L, declared mechanism, outcome regression on A and W1 (wrong), n = 4,000 | `ey0` | counterfactual mean under no treatment | `cleverly` DR-TMLE with guards Q and g and the univariate reduction | -0.000180 to 0.000730 | 0.9517 | 1.0099 | pass |
| law L, declared mechanism, outcome regression on A and W1 (wrong), n = 4,000 | `ey1` | counterfactual mean under treatment | `cleverly` DR-TMLE with guards Q and g and the univariate reduction | -0.000244 to 0.000655 | 0.9507 | 1.0205 | pass |
<!-- /generated -->

The accuracy table reads the primary scenario, `q_wrong_g_known`, the valid case.
No canonical implementation is compared, so the page has no agreement table.

## Rules

| rule | kind | passes when |
| --- | --- | --- |
| C | `conservative` | the 99% bootstrap interval of the SE ratio lies wholly above 1.07, the coverage lower bound clears 0.90, and the bias interval lies inside 0.25 empirical SD |
| V | `valid` | the coverage lower bound clears 0.90, the bias interval lies inside the margin, and the SE ratio lies inside 0.8 to 1.2 |
| F | `first_order` | the bias interval lies wholly beyond the margin on the side of the declared sign, and the SE ratio lies inside 0.1 to 10 |
| G | `growth` | the 99% bootstrap interval of $s \cdot (\text{bias}/\text{SD})(16{,}000) - s \cdot (\text{bias}/\text{SD})(1{,}000)$ has a lower bound above 0, with $s$ the declared sign |

Rule C asserts a standard error that is too large. A projected variance would be a
result-determining change that re-declares the cell. A red C cell is finite-sample only when its
SE-ratio interval contains the planning ratio (1.1251 in sample, 1.138 cross-fitted), its coverage
interval contains the predicted coverage (0.972, 0.974), and the diagnosis finds no defect.

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `one_wrong_inference` | `mar_q_wrong_pi_slow__ey0__first_order` | control | arm-0 mean: law M, randomized missing outcome with the declared treatment probability 1/2, outcome regression on A and W1 (wrong), response mechanism a correct GLM plus the constructed logit offset 2 n^(-1/3) W2 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0082 to -0.0060, margin 0.0033, SE ratio 1.0202 | pass |
| `one_wrong_inference` | `mar_q_wrong_pi_slow__ey1__first_order` | control | arm-1 mean: law M, randomized missing outcome with the declared treatment probability 1/2, outcome regression on A and W1 (wrong), response mechanism a correct GLM plus the constructed logit offset 2 n^(-1/3) W2 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0081 to -0.0060, margin 0.0033, SE ratio 1.0078 | pass |
| `one_wrong_inference` | `q_slow_g_wrong__ate__growth` | control | ATE: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong) | the lower bound of the 99% interval of the signed growth of bias/SD from n = 1,000 to n = 16,000 lies above zero | growth 0.4690, 0.3266 to 0.6215 | pass |
| `one_wrong_inference` | `q_slow_g_wrong_n1000__ate__first_order` | control | ATE: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 1,000 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0245 to -0.0203, margin 0.0064, SE ratio 1.2921 | pass |
| `one_wrong_inference` | `q_slow_g_wrong_n16000__ate__first_order` | control | ATE: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 16,000 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0091 to -0.0080, margin 0.0016, SE ratio 0.9388 | pass |
| `one_wrong_inference` | `q_slow_g_wrong_n4000__ate__first_order` | control | ATE: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 4,000 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0145 to -0.0125, margin 0.0032, SE ratio 0.9454 | pass |
| `one_wrong_inference` | `q_wrong_g_glm__ate__conservative` | positive | ATE: law L, outcome regression on A and W1 (wrong), mechanism a correct logistic GLM, in sample | SE-ratio interval wholly above the calibration band, coverage clears the floor, bias inside the margin | bias -0.000966 to 0.000104, coverage 0.9682 to 0.9811, SE ratio 1.1623, 1.1297 to 1.1952 | pass |
| `one_wrong_inference` | `q_wrong_g_glm__ey0__valid` | positive | arm-0 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct logistic GLM, in sample | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.000176 to 0.000687, coverage 0.9582 to 0.9732, SE ratio 1.0656, 1.0371 to 1.0963 | pass |
| `one_wrong_inference` | `q_wrong_g_glm__ey1__valid` | positive | arm-1 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct logistic GLM, in sample | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.000613 to 0.000262, coverage 0.9511 to 0.9673, SE ratio 1.0478, 1.0193 to 1.0782 | pass |
| `one_wrong_inference` | `q_wrong_g_glm_cf__ate__conservative` | positive | ATE: law L, outcome regression on A and W1 (wrong), mechanism a correct logistic GLM, cross-fitted over the default folds | SE-ratio interval wholly above the calibration band, coverage clears the floor, bias inside the margin | bias -0.000212 to 0.0010, coverage 0.9740 to 0.9871, SE ratio 1.1822, 1.1457 to 1.2217 | pass |
| `one_wrong_inference` | `q_wrong_g_glm_cf__ey0__valid` | positive | arm-0 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct logistic GLM, cross-fitted over the default folds | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.000459 to 0.000527, coverage 0.9592 to 0.9760, SE ratio 1.0796, 1.0440 to 1.1175 | pass |
| `one_wrong_inference` | `q_wrong_g_glm_cf__ey1__valid` | positive | arm-1 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct logistic GLM, cross-fitted over the default folds | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.000072 to 0.000933, coverage 0.9558 to 0.9734, SE ratio 1.0584, 1.0244 to 1.0957 | pass |
| `one_wrong_inference` | `q_wrong_g_known__ate__valid` | positive | ATE: law L, outcome regression on A and W1 (wrong), declared mechanism, the draws of q_wrong_g_glm | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.0011 to 0.000112, coverage 0.9410 to 0.9589, SE ratio 1.0096, 0.9818 to 1.0415 | pass |
| `one_wrong_inference` | `q_wrong_g_known__ey0__valid` | positive | arm-0 mean: law L, outcome regression on A and W1 (wrong), declared mechanism, the draws of q_wrong_g_glm | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.000158 to 0.000761, coverage 0.9451 to 0.9623, SE ratio 1.0003, 0.9734 to 1.0286 | pass |
| `one_wrong_inference` | `q_wrong_g_known__ey1__valid` | positive | arm-1 mean: law L, outcome regression on A and W1 (wrong), declared mechanism, the draws of q_wrong_g_glm | coverage clears the floor, bias inside the margin, SE ratio inside the sanity band | bias -0.000662 to 0.000259, coverage 0.9407 to 0.9587, SE ratio 0.9949, 0.9667 to 1.0257 | pass |
| `one_wrong_inference` | `q_wrong_g_slow__ate__growth` | control | ATE: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2 | the lower bound of the 99% interval of the signed growth of bias/SD from n = 1,000 to n = 16,000 lies above zero | growth 0.5166, 0.3810 to 0.6621 | pass |
| `one_wrong_inference` | `q_wrong_g_slow_n1000__ate__first_order` | control | ATE: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 1,000 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0195 to -0.0151, margin 0.0067, SE ratio 1.1060 | pass |
| `one_wrong_inference` | `q_wrong_g_slow_n16000__ate__first_order` | control | ATE: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 16,000 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0083 to -0.0072, margin 0.0017, SE ratio 1.1322 | pass |
| `one_wrong_inference` | `q_wrong_g_slow_n4000__ate__first_order` | control | ATE: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 4,000 | bias interval wholly beyond the margin on the predicted negative side, SE ratio between 0.1 and 10 | bias -0.0123 to -0.0102, margin 0.0033, SE ratio 1.1428 | pass |
| `one_wrong_reported` | `mar_q_wrong_pi_slow__ate__reported` | diagnostic | ATE: law M, randomized missing outcome with the declared treatment probability 1/2, outcome regression on A and W1 (wrong), response mechanism a correct GLM plus the constructed logit offset 2 n^(-1/3) W2 | reported: bias, SE ratio and coverage, with no verdict | bias 0.0032 SD, coverage 0.9191 to 0.9586, SE ratio 1.0029 | reported |
| `one_wrong_reported` | `q_slow_g_wrong_n1000__ey0__reported` | diagnostic | arm-0 mean: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 1,000 | reported: bias, SE ratio and coverage, with no verdict | bias 0.5424 SD, coverage 0.8842 to 0.9318, SE ratio 1.2225 | reported |
| `one_wrong_reported` | `q_slow_g_wrong_n1000__ey1__reported` | diagnostic | arm-1 mean: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 1,000 | reported: bias, SE ratio and coverage, with no verdict | bias -0.5700 SD, coverage 0.8886 to 0.9353, SE ratio 1.2582 | reported |
| `one_wrong_reported` | `q_slow_g_wrong_n16000__ey0__reported` | diagnostic | arm-0 mean: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 16,000 | reported: bias, SE ratio and coverage, with no verdict | bias 0.8021 SD, coverage 0.8198 to 0.8788, SE ratio 0.9644 | reported |
| `one_wrong_reported` | `q_slow_g_wrong_n16000__ey1__reported` | diagnostic | arm-1 mean: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 16,000 | reported: bias, SE ratio and coverage, with no verdict | bias -0.8921 SD, coverage 0.8252 to 0.8833, SE ratio 0.9931 | reported |
| `one_wrong_reported` | `q_slow_g_wrong_n4000__ey0__reported` | diagnostic | arm-0 mean: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 4,000 | reported: bias, SE ratio and coverage, with no verdict | bias 0.6386 SD, coverage 0.8687 to 0.9194, SE ratio 0.9760 | reported |
| `one_wrong_reported` | `q_slow_g_wrong_n4000__ey1__reported` | diagnostic | arm-1 mean: law L, outcome regression a correct GLM plus the constructed logit offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong), at n = 4,000 | reported: bias, SE ratio and coverage, with no verdict | bias -0.6917 SD, coverage 0.8490 to 0.9033, SE ratio 0.9748 | reported |
| `one_wrong_reported` | `q_wrong_g_slow_n1000__ey0__reported` | diagnostic | arm-0 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 1,000 | reported: bias, SE ratio and coverage, with no verdict | bias 0.4107 SD, coverage 0.9295 to 0.9661, SE ratio 1.0789 | reported |
| `one_wrong_reported` | `q_wrong_g_slow_n1000__ey1__reported` | diagnostic | arm-1 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 1,000 | reported: bias, SE ratio and coverage, with no verdict | bias -0.4089 SD, coverage 0.9157 to 0.9560, SE ratio 1.0233 | reported |
| `one_wrong_reported` | `q_wrong_g_slow_n16000__ey0__reported` | diagnostic | arm-0 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 16,000 | reported: bias, SE ratio and coverage, with no verdict | bias 0.7519 SD, coverage 0.8709 to 0.9212, SE ratio 1.0358 | reported |
| `one_wrong_reported` | `q_wrong_g_slow_n16000__ey1__reported` | diagnostic | arm-1 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 16,000 | reported: bias, SE ratio and coverage, with no verdict | bias -0.6698 SD, coverage 0.8775 to 0.9265, SE ratio 1.0220 | reported |
| `one_wrong_reported` | `q_wrong_g_slow_n4000__ey0__reported` | diagnostic | arm-0 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 4,000 | reported: bias, SE ratio and coverage, with no verdict | bias 0.5386 SD, coverage 0.9191 to 0.9586, SE ratio 1.0869 | reported |
| `one_wrong_reported` | `q_wrong_g_slow_n4000__ey1__reported` | diagnostic | arm-1 mean: law L, outcome regression on A and W1 (wrong), mechanism a correct GLM plus the constructed logit offset n^(-1/3) W2, at n = 4,000 | reported: bias, SE ratio and coverage, with no verdict | bias -0.5336 SD, coverage 0.9055 to 0.9483, SE ratio 1.0360 | reported |
<!-- /generated -->

## Result

<!-- generated: result -->
3 of 3 primary checks passed. 19 of 19 scored property checks passed both individually and within their family. 9 of 9 positive checks passed. 10 of 10 control checks passed. The other 13 rows are diagnostics without a verdict.

With a wrong outcome regression, the known mechanism tests validity. The two fitted
mechanisms test whether the reported standard error is conservative. A pass there
means the interval is wider than needed. Projection is a diagnostic calculation.

| ATE mechanism | SE ratio | 99% interval | projected ratio | coverage | nonconverged | rule |
| --- | --- | --- | --- | --- | --- | --- |
| Known | 1.0096 | 0.9818 to 1.0415 | n/a | 0.9505 | 1/4000 | pass |
| In-sample GLM | 1.1623 | 1.1297 to 1.1952 | 0.9941 | 0.9752 | 4/4000 | pass |
| Cross-fitted GLM | 1.1822 | 1.1457 to 1.2217 | 1.0155 | 0.9813 | 5/3000 | pass |

The controls test whether bias persists when one regression converges slowly.
A pass detects the predicted error. It gives no assurance of valid inference.
The growth interval is the change in standardized bias from the smallest to the largest size,
signed so that a positive value is growth in the predicted direction.

| Setting | target | n | bias in SDs or 99% growth interval | coverage | nonconverged | rule |
| --- | --- | --- | --- | --- | --- | --- |
| Slow mechanism | ATE | 1000 | -0.6473 | 0.9360 | 3 | pass |
| Slow mechanism | ATE | 4000 | -0.8623 | 0.9170 | 0 | pass |
| Slow mechanism | ATE | 16000 | -1.1640 | 0.8430 | 0 | pass |
| Slow mechanism | ATE growth | all | 0.3810 to 0.6621 | n/a | n/a | pass |
| Slow outcome regression | ATE | 1000 | -0.8791 | 0.8260 | 130 | pass |
| Slow outcome regression | ATE | 4000 | -1.0696 | 0.7880 | 106 | pass |
| Slow outcome regression | ATE | 16000 | -1.3481 | 0.6860 | 63 | pass |
| Slow outcome regression | ATE growth | all | 0.3266 to 0.6215 | n/a | n/a | pass |
| Slow response mechanism | Arm 0 | 4000 | -0.5319 | 0.9220 | 24 | pass |
| Slow response mechanism | Arm 1 | 4000 | -0.5378 | 0.9260 | 24 | pass |

For missing outcomes the two arm means are controls. The ATE is descriptive.
Fits that did not converge remain in the reported results.
<!-- /generated -->

The two conservative cells measure the case that the
[projection derivation](../dr-tmle/theorem.md#a-parametric-mechanism-makes-the-interval-conservative)
predicts. The projected ratio divides a projected standard error by the empirical SD. That error is
the standard error of the influence curve after its projection on the score columns of the
mechanism GLM. A projected ratio near 1 beside a reported ratio above 1 means that the projection
accounts for the excess.

The sign that each first-order control must show comes from the population conditioning term. Each
control row also reports a remainder proxy: the conditioning term evaluated on the fit's own rows,
over the empirical SD. The proxy is reported, not gated.

Most fits that do not converge stall. A few reach the outer cap of the alternation.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 4000 | primary replications |
| `n` | 4000 | observations per primary replication |
| `independent_tests_total` | 3 | primary tests against truth |
| `independent_tests_passed` | 3 | of those, passing |
| `paired_tests_total` | 0 | external comparisons declared |
| `paired_tests_passed` | 0 | external comparisons passing |
| `property_cells_total` | 19 | repeated-sampling property cells |
| `property_cells_passed` | 19 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.0246 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9507 | lowest measured primary-study coverage |
| `properties[one_wrong_inference/q_wrong_g_known__ate__valid]:se_ratio` | 1.0096 | declared-mechanism ATE SE ratio |
| `properties[one_wrong_inference/q_wrong_g_known__ate__valid]:coverage` | 0.9505 | its coverage |
| `properties[one_wrong_inference/q_wrong_g_glm__ate__conservative]:se_ratio` | 1.1623 | in-sample GLM-mechanism ATE SE ratio |
| `properties[one_wrong_inference/q_wrong_g_glm__ate__conservative]:se_ratio_ci_lower` | 1.1297 | its 99% lower endpoint |
| `properties[one_wrong_inference/q_wrong_g_glm__ate__conservative]:se_ratio_ci_upper` | 1.1952 | its 99% upper endpoint |
| `properties[one_wrong_inference/q_wrong_g_glm__ate__conservative]:coverage` | 0.9752 | its coverage |
| `properties[one_wrong_inference/q_wrong_g_glm__ate__conservative]:projected_se_ratio` | 0.9941 | its projected SE over the empirical SD |
| `properties[one_wrong_inference/q_wrong_g_glm__ate__conservative]:paired_sd_ratio` | 0.8704 | its empirical SD over the declared-mechanism fit's, on the same draws |
| `properties[one_wrong_inference/q_wrong_g_glm_cf__ate__conservative]:se_ratio` | 1.1822 | cross-fitted GLM-mechanism ATE SE ratio |
| `properties[one_wrong_inference/q_wrong_g_glm_cf__ate__conservative]:se_ratio_ci_lower` | 1.1457 | its 99% lower endpoint |
| `properties[one_wrong_inference/q_wrong_g_glm_cf__ate__conservative]:se_ratio_ci_upper` | 1.2217 | its 99% upper endpoint |
| `properties[one_wrong_inference/q_wrong_g_glm_cf__ate__conservative]:coverage` | 0.9813 | its coverage |
| `properties[one_wrong_inference/q_wrong_g_glm_cf__ate__conservative]:projected_se_ratio` | 1.0155 | its projected SE over the empirical SD |
| `properties[one_wrong_inference/q_wrong_g_slow_n1000__ate__first_order]:standardized_bias` | -0.6473 | slow-mechanism bias in SD, n = 1,000 |
| `properties[one_wrong_inference/q_wrong_g_slow_n4000__ate__first_order]:standardized_bias` | -0.8623 | the same, n = 4,000 |
| `properties[one_wrong_inference/q_wrong_g_slow_n16000__ate__first_order]:standardized_bias` | -1.1640 | the same, n = 16,000 |
| `properties[one_wrong_inference/q_wrong_g_slow_n1000__ate__first_order]:coverage` | 0.9360 | slow-mechanism coverage, n = 1,000 |
| `properties[one_wrong_inference/q_wrong_g_slow_n4000__ate__first_order]:coverage` | 0.9170 | the same, n = 4,000 |
| `properties[one_wrong_inference/q_wrong_g_slow_n16000__ate__first_order]:coverage` | 0.8430 | the same, n = 16,000 |
| `properties[one_wrong_inference/q_wrong_g_slow__ate__growth]:growth` | 0.5166 | signed growth of the slow-mechanism bias |
| `properties[one_wrong_inference/q_wrong_g_slow__ate__growth]:growth_ci_lower` | 0.3810 | its 99% lower endpoint |
| `properties[one_wrong_inference/q_slow_g_wrong_n1000__ate__first_order]:standardized_bias` | -0.8791 | mirror bias in SD, n = 1,000 |
| `properties[one_wrong_inference/q_slow_g_wrong_n4000__ate__first_order]:standardized_bias` | -1.0696 | the same, n = 4,000 |
| `properties[one_wrong_inference/q_slow_g_wrong_n16000__ate__first_order]:standardized_bias` | -1.3481 | the same, n = 16,000 |
| `properties[one_wrong_inference/q_slow_g_wrong_n1000__ate__first_order]:coverage` | 0.8260 | mirror coverage, n = 1,000 |
| `properties[one_wrong_inference/q_slow_g_wrong_n4000__ate__first_order]:coverage` | 0.7880 | the same, n = 4,000 |
| `properties[one_wrong_inference/q_slow_g_wrong_n16000__ate__first_order]:coverage` | 0.6860 | the same, n = 16,000 |
| `properties[one_wrong_inference/q_slow_g_wrong__ate__growth]:growth` | 0.4690 | signed growth of the mirror bias |
| `properties[one_wrong_inference/q_slow_g_wrong__ate__growth]:growth_ci_lower` | 0.3266 | its 99% lower endpoint |
| `properties[one_wrong_inference/mar_q_wrong_pi_slow__ey0__first_order]:standardized_bias` | -0.5319 | law M arm-0 bias in SD |
| `properties[one_wrong_inference/mar_q_wrong_pi_slow__ey1__first_order]:standardized_bias` | -0.5378 | law M arm-1 bias in SD |
| `properties[one_wrong_inference/mar_q_wrong_pi_slow__ey0__first_order]:coverage` | 0.9220 | its arm-0 coverage |
| `properties[one_wrong_inference/mar_q_wrong_pi_slow__ey1__first_order]:coverage` | 0.9260 | its arm-1 coverage |
| `properties[one_wrong_reported/q_slow_g_wrong_n1000__ey0__reported]:nonconverged_fits` | 130 | mirror fits that did not converge, n = 1,000 |
| `properties[one_wrong_reported/q_slow_g_wrong_n4000__ey0__reported]:nonconverged_fits` | 106 | the same, n = 4,000 |
| `properties[one_wrong_reported/q_slow_g_wrong_n16000__ey0__reported]:nonconverged_fits` | 63 | the same, n = 16,000 |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | the line that a C cell's SE-ratio interval must clear |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No rule of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No rule of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound. This study has no comparator |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. Rule C reads the upper limit only |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound. This study has no comparator |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude. No rule of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No rule of this study reads it |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound. This study has no comparator |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No rule of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit. No rule of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit. No rule of this study reads it |
| `margin:type_i_ceiling` | 0.1000 | the rate a positive cell must bound and a control must exceed. No rule of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 40 | the same bound, in primary replications |

## Limitations

| limit | what it means for use |
| --- | --- |
| a binary outcome and two Gaussian covariates | the study does not measure other outcome types or covariate laws |
| the univariate reduction with `guard=("Q", "g")` | the bivariate reduction and other guards have no witness here |
| GLM and polynomial learners with constructed offsets | no off-the-shelf flexible learner is measured here. A probe with a gradient-boosting mechanism and a wrong outcome regression gave an ATE bias of −2.28 SD in sample and +2.01 SD cross-fitted at n = 4,000. [A data-adaptive mechanism](../dr-tmle/theorem.md#a-data-adaptive-mechanism) gives the cause and the numbers |
| no strata, clusters, weights or more arms | those routes inherit the case table without a witness |

With a slow response mechanism and a wrong outcome model the arm-0 and arm-1 bias controls
covered 0.922 and 0.926. The ATE was diagnostic. See the [randomized
study](randomized-missing-outcome-dr-tmle.md) for randomized missing outcomes.

## Reproduction

The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_one_wrong/manifest.json)
records the seeds, the margins, the estimator configuration, the source hashes and the result
hashes. Run `python -m tests.canonical.drtmle_one_wrong.regenerate --output <scratch>` to
regenerate the artifacts under the declared run form. The
[property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/drtmle_one_wrong/properties.csv)
carry every published row. The design test, `tests/unit/test_drtmle_one_wrong_design.py`, pins
the truths, the limits, the predicted signs and the pass probabilities.
