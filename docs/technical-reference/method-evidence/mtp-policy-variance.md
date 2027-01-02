# Policy-weighted variance for heavy density ratios

## Reported intervals for policy contrasts

**At five visits the reported interval is far too long.** For the price reduction
against natural prices, it covers the truth in more than 99% of samples even
when nothing is flagged. The policy-weighted standard error already averages
1.14 times the empirical SD with `LTMLE` and 1.11 times with `SDR`.
Before adding variance, the normal interval covers 0.982 and 0.981
(about 0.982 pooled). The asymmetric interval without the addition covers
0.985 for both estimators. Flagged fits get a further increase in standard error.

The interval for several treatment decisions changed, so the study repeated
all eight primary and 21 property fit sets. No fit was lost in 82,400.
All 130 gates pass. The limits on length bound the mean increase in standard
error, so passing them does not establish nominal coverage.

| Contrast with natural treatment | Fits | Flagged | Reported coverage | Coverage in selected fits | Mean reported / unadjusted SE (limit) |
| --- | ---: | ---: | ---: | --- | ---: |
| Five pricing visits, `LTMLE` | 6,000 | 46% | 0.996 | 0.993 unflagged | 1.239 (1.35) |
| Five pricing visits, `SDR` | 6,000 | 46% | 0.997 | 0.993 `supported` | 1.239 (1.35) |
| Four boundaries, `LTMLE` | 3,600 | 0.5% | 0.970 | 0.970 `supported` | 1.002 (1.10) |
| Four boundaries, `SDR` | 3,600 | 0.5% | 0.974 | 0.973 `supported` | 1.002 (1.10) |

At two pricing visits no fit was flagged. For `LTMLE` and `SDR` respectively,
the normal interval covers 0.946 and 0.948. The reported asymmetric interval
covers 0.948 and 0.953.

Four former checks fail on the reported intervals on these same draws.
At five visits the lower 99% limits for SE over SD are 1.363 and 1.328,
both above 1.25. Both coverage-floor controls also fail to push coverage
low enough. The current SE over SD and nominal coverage checks and their
controls use the policy-weighted normal interval without the added variance.
All four pass. The Wald control uses the influence curve alone.

A flagged contrast reads `experimental` and is too long on average at
ordinary risks. No calibrated length or coverage is claimed for it.
The [limits of the 1.3 threshold](../inference.md#small-sample-scale) apply.

The upper 99% limit for the mean ratio of reported to unadjusted SE
must be at most 1.35 at five pricing decisions and 1.10 on both boundary
contrasts. The coverage floor on at least 2,000 selected fits is 0.92.
For pricing `LTMLE` the study uses unflagged fits because its outcome submodel
already makes every fit `experimental`. For pricing `SDR` and both boundary
contrasts it uses `supported` fits.

Run `python -m tests.canonical.mtp_policy_variance.regenerate DIR --shard J`
for J from 0 to 127, then replace `--shard J` with `--collect`.

<!-- generated: intervals -->
The conditional estimates describe selected fits. A missing reading (n/a) has no applicable sample or limit. The two flagged columns give coverage before and after the addition.

| Contrast | Withheld or lost | Flagged share | Supported fits | SE / SD | SE / RMSE | Shift / SD | Below | Above | Flagged before | Flagged after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pricing_ltmle_tau5__ate__option` | 0 | 0.4572 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9745 | 0.9989 |
| `pricing_sdr_tau5__ate__option` | 0 | 0.4632 | 3221 | 1.2468 | 1.1265 | -0.4745 | 0.000931 | 0.0056 | 0.9745 | 1 |
| `pricing_ltmle_tau2__ate__option` | 0 | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| `pricing_sdr_tau2__ate__option` | 0 | 0 | 3600 | 1.0092 | 1.0094 | -0.000315 | 0.0261 | 0.0214 | n/a | n/a |
| `boundaries_ltmle_p4__ate__option` | 0 | 0.0053 | 3581 | 1.0598 | 1.0598 | 0.0171 | 0.0165 | 0.0140 | 1 | 1 |
| `boundaries_sdr_p4__ate__option` | 0 | 0.0050 | 3582 | 1.0450 | 1.0452 | -0.0075 | 0.0117 | 0.0148 | 0.9444 | 1 |
| `pricing_learned_ltmle_tau5__ate__option` | 0 | 0.5240 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9771 | 0.9981 |
| `pricing_learned_sdr_tau5__ate__option` | 0 | 0.5530 | 447 | 1.2286 | 1.0662 | -0.5745 | 0 | 0.0179 | 0.9801 | 1 |
| `p4_ltmle__option` | 0 | 0.0131 | 3553 | 1.0829 | 1.0830 | 0.0108 | 0.0135 | 0.0107 | 0.8936 | 1 |
| `p4_sdr__option` | 0 | 0.0106 | 3562 | 1.0928 | 1.0929 | 0.0142 | 0.0118 | 0.0124 | 0.9474 | 1 |

The count is the size of a selected subset or the number checked against the independent calculation of the variance parts. The parts value counts matches. Bounds use 99% confidence.

| Cell | Check | Value | Count | Lower | Upper | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `pricing_ltmle_tau5__ate__option` | reported | 0.9958 | n/a | 0.9932 | n/a | pass |
| `pricing_ltmle_tau5__ate__option` | length | 1.2390 | n/a | n/a | 1.2486 | pass |
| `pricing_ltmle_tau5__ate__option` | unflagged | 0.9932 | 3257 | 0.9886 | n/a | pass |
| `pricing_ltmle_tau5__ate__option` | parts | 200 | 200 | n/a | n/a | pass |
| `pricing_sdr_tau5__ate__option` | reported | 0.9965 | n/a | 0.9940 | n/a | pass |
| `pricing_sdr_tau5__ate__option` | length | 1.2394 | n/a | n/a | 1.2490 | pass |
| `pricing_sdr_tau5__ate__option` | supported | 0.9935 | 3221 | 0.9889 | n/a | pass |
| `pricing_sdr_tau5__ate__option` | parts | 200 | 200 | n/a | n/a | pass |
| `boundaries_ltmle_p4__ate__option` | reported | 0.9697 | n/a | 0.9616 | n/a | pass |
| `boundaries_ltmle_p4__ate__option` | length | 1.0024 | n/a | n/a | 1.0038 | pass |
| `boundaries_ltmle_p4__ate__option` | supported | 0.9696 | 3581 | 0.9614 | n/a | pass |
| `boundaries_ltmle_p4__ate__option` | parts | 200 | 200 | n/a | n/a | pass |
| `boundaries_sdr_p4__ate__option` | reported | 0.9736 | n/a | 0.9659 | n/a | pass |
| `boundaries_sdr_p4__ate__option` | length | 1.0022 | n/a | n/a | 1.0036 | pass |
| `boundaries_sdr_p4__ate__option` | supported | 0.9735 | 3582 | 0.9658 | n/a | pass |
| `boundaries_sdr_p4__ate__option` | parts | 200 | 200 | n/a | n/a | pass |

The former and current tests use the same fits. The former test reads the reported interval. The current test omits the added variance.

| Test | Former | Current |
| --- | --- | --- |
| `atom_ltmle_tail/ate_regimen[p5 vs natural]` | pass | pass |
| `atom_sdr_tail/ate_regimen[p5 vs natural]` | pass | pass |
| `p4_ltmle_tail/ate_regimen[p4 vs natural]` | pass | pass |
| `p4_ltmle_tail/ey_regimen[p4]` | pass | pass |
| `p4_sdr_tail/ate_regimen[p4 vs natural]` | pass | pass |
| `p4_sdr_tail/ey_regimen[p4]` | pass | pass |
| `pricing_ltmle_tau3_tail/ate_regimen[price_down vs natural_prices]` | pass | pass |
| `pricing_ltmle_tau3_tail/ey_regimen[price_down]` | pass | pass |
| `pricing_ltmle_tau5_tail/ate_regimen[price_down vs natural_prices]` | pass | pass |
| `pricing_ltmle_tau5_tail/ey_regimen[price_down]` | pass | pass |
| `pricing_sdr_tau3_tail/ate_regimen[price_down vs natural_prices]` | pass | pass |
| `pricing_sdr_tau3_tail/ey_regimen[price_down]` | pass | pass |
| `pricing_sdr_tau5_tail/ate_regimen[price_down vs natural_prices]` | pass | pass |
| `pricing_sdr_tau5_tail/ey_regimen[price_down]` | pass | pass |
| `interval_calibration/p4_sdr_twin__correctly_specified` | pass | pass |
| `interval_calibration/p4_sdr_twin__noise_control` | pass | pass |
| `interval_calibration/p4_sdr_twin__shrunken_se_control` | pass | pass |
| `interval_calibration/p4_twin__correctly_specified` | pass | pass |
| `interval_calibration/p4_twin__noise_control` | pass | pass |
| `interval_calibration/p4_twin__shrunken_se_control` | pass | pass |
| `interval_calibration/p5_sdr_twin__correctly_specified` | pass | pass |
| `interval_calibration/p5_sdr_twin__noise_control` | pass | pass |
| `interval_calibration/p5_sdr_twin__shrunken_se_control` | pass | pass |
| `interval_calibration/p5_twin__correctly_specified` | pass | pass |
| `interval_calibration/p5_twin__noise_control` | pass | pass |
| `interval_calibration/p5_twin__shrunken_se_control` | pass | pass |
| `interval_calibration/up_oracle_tau5_twin__correctly_specified` | pass | pass |
| `interval_calibration/up_oracle_tau5_twin__noise_control` | pass | pass |
| `interval_calibration/up_oracle_tau5_twin__shrunken_se_control` | pass | pass |
| `policy_calibration/p4_ltmle__coverage_floor_control` | pass | pass |
| `policy_calibration/p4_ltmle__inflated_se_control` | pass | pass |
| `policy_calibration/p4_ltmle__noise_control` | pass | pass |
| `policy_calibration/p4_ltmle__option` | pass | pass |
| `policy_calibration/p4_ltmle__shrunken_se_control` | pass | pass |
| `policy_calibration/p4_sdr__coverage_floor_control` | pass | pass |
| `policy_calibration/p4_sdr__inflated_se_control` | pass | pass |
| `policy_calibration/p4_sdr__noise_control` | pass | pass |
| `policy_calibration/p4_sdr__option` | pass | pass |
| `policy_calibration/p4_sdr__shrunken_se_control` | pass | pass |
| `policy_variance/boundaries_ltmle_p4__ate__coverage_floor_control` | pass | pass |
| `policy_variance/boundaries_ltmle_p4__ate__option` | pass | pass |
| `policy_variance/boundaries_ltmle_p4__ey__coverage_floor_control` | pass | pass |
| `policy_variance/boundaries_ltmle_p4__ey__option` | pass | pass |
| `policy_variance/boundaries_sdr_p4__ate__coverage_floor_control` | pass | pass |
| `policy_variance/boundaries_sdr_p4__ate__option` | pass | pass |
| `policy_variance/boundaries_sdr_p4__ey__coverage_floor_control` | pass | pass |
| `policy_variance/boundaries_sdr_p4__ey__option` | pass | pass |
| `policy_variance/pricing_ltmle_tau2__ate__coverage_floor_control` | pass | pass |
| `policy_variance/pricing_ltmle_tau2__ate__option` | pass | pass |
| `policy_variance/pricing_ltmle_tau2__ey__coverage_floor_control` | pass | pass |
| `policy_variance/pricing_ltmle_tau2__ey__option` | pass | pass |
| `policy_variance/pricing_ltmle_tau5__ate__coverage_floor_control` | **fail** | pass |
| `policy_variance/pricing_ltmle_tau5__ate__inflated_se_control` | pass | pass |
| `policy_variance/pricing_ltmle_tau5__ate__option` | **fail** | pass |
| `policy_variance/pricing_ltmle_tau5__ate__wald` | pass | pass |
| `policy_variance/pricing_ltmle_tau5__ey__coverage_floor_control` | pass | pass |
| `policy_variance/pricing_ltmle_tau5__ey__inflated_se_control` | pass | pass |
| `policy_variance/pricing_ltmle_tau5__ey__option` | pass | pass |
| `policy_variance/pricing_ltmle_tau5__ey__wald` | pass | pass |
| `policy_variance/pricing_sdr_tau2__ate__coverage_floor_control` | pass | pass |
| `policy_variance/pricing_sdr_tau2__ate__option` | pass | pass |
| `policy_variance/pricing_sdr_tau2__ey__coverage_floor_control` | pass | pass |
| `policy_variance/pricing_sdr_tau2__ey__option` | pass | pass |
| `policy_variance/pricing_sdr_tau5__ate__coverage_floor_control` | **fail** | pass |
| `policy_variance/pricing_sdr_tau5__ate__inflated_se_control` | pass | pass |
| `policy_variance/pricing_sdr_tau5__ate__option` | **fail** | pass |
| `policy_variance/pricing_sdr_tau5__ate__wald` | pass | pass |
| `policy_variance/pricing_sdr_tau5__ey__coverage_floor_control` | pass | pass |
| `policy_variance/pricing_sdr_tau5__ey__inflated_se_control` | pass | pass |
| `policy_variance/pricing_sdr_tau5__ey__option` | pass | pass |
| `policy_variance/pricing_sdr_tau5__ey__wald` | pass | pass |
<!-- /generated -->

## Policy-weighted variance

This study validates `variance="policy_weighted"` on `LTMLE` and `SDR` for a modified treatment
policy, and it checks the default Wald interval in the regime where its tail-size rule says the
interval can be read. The option keeps the default estimate. Its standard error comes from
$\max(\hat\sigma^2_{IC}, \hat\sigma^2_{pw})$, where $\hat\sigma^2_{pw}$ is a sequential plug-in of
the variance of the efficient influence curve that reads the density ratio at each row's policy
dose (`cleverly.longitudinal.policy_variance`). The corresponding normal interval therefore contains the identity Wald
interval in every sample. The
[interval under heavy cumulative density ratios](../longitudinal-tmle.md#the-interval-under-heavy-cumulative-density-ratios)
section states the estimator, its guarantee and its conditions.

R `lmtp` has no such variance, so the study has no comparator and no pending reference. The
publication policy is `gated`: every gated row passes. A red cell of the default interval stays red
in the [red-cell ledger](red-cells.md), with the owner row that names it.

| part | what it is | status |
| --- | --- | --- |
| Python property evidence | the option on the heavy-ratio cells of [`mtp-pricing`](mtp-pricing.md) and [`mtp-boundaries`](mtp-boundaries.md), with four controls per positive, and calibration twins of the default interval | the tables below give the verdicts. It decides where the option is supported |
| tail-size twins | the default Wald interval at the least multiple of 400 at or above twice the tail size of each quantity it gates | the accuracy table below. Each twin's reading is quoted where its source row is published |
| comparator runs | none | no implementation computes this variance, so the row rests on the other two columns |

## What was compared

The tail-size rule of
[`X39-below-tail-size`](red-cells.md) reads a Wald interval only at n of at least $2 n_\kappa$,
with $n_\kappa = \lceil (\kappa - 1) / 0.25^2 \rceil$ and $\kappa$ the kurtosis of the efficient
influence curve under the law. Several passing rows of the two source studies sit below that size,
and the five-node `price_down` rows of `mtp-pricing` sit far below it. The primary phase draws
1,800 samples of each twin at its own size. The `tau = 3` and atom twins also fit the option and
publish its rows from the same fits.

| scenario | n | source rows twinned |
| --- | --- | --- |
| `pricing_ltmle_tau5_tail` | 72,800 | `mtp-pricing` `pricing_ltmle_tau5`, `price_down` |
| `pricing_sdr_tau5_tail` | 73,600 | `pricing_sdr_tau5`, `price_down` |
| `pricing_ltmle_tau3_tail` | 5,600 | `pricing_ltmle_tau3`, `price_down` |
| `pricing_sdr_tau3_tail` | 5,600 | `pricing_sdr_tau3`, `price_down` |
| `atom_ltmle_tail` | 6,400 | `mtp-boundaries` `atom_ltmle`, `ate_regimen[p5 vs natural]` |
| `atom_sdr_tail` | 6,400 | `atom_sdr`, `ate_regimen[p5 vs natural]` |
| `p4_ltmle_tail` | 104,400 | `boundaries_ltmle`, plan `p4`, the exact law-B ratio |
| `p4_sdr_tail` | 104,400 | `boundaries_sdr`, plan `p4`, the exact law-B ratio |

The laws, plans and truths are those of the source studies (`tests/studies/mtp_pricing_common.py`
for law P, `tests/studies/mtp_boundaries_common.py` for law B and law B'). The twin sizes are
derived in the design test from the committed tail-size tables of
`tests/diagnostics/fix5_heavy_ratios/`, never typed in. A twin passes on its bias interval and the
0.90 coverage floor.

The regressions inside $\hat\sigma^2_{pw}$ are boosted trees of depth 5. A screen chose that depth
before any gated cell ran, on 400 draws of each of 16 held-out configurations: the largest SE-ratio
point was 1.106 at depth 5 against 1.162 at depth 3, and both stayed inside the band
(`tests/studies/mtp_policy_variance_screen.csv.gz`). The gated laws were held out of the screen.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law B' (law B with a declared atom at the second dose), LTMLE, the mtp-boundaries primary learners, n = 6,400: the coverage twin of the p5 contrast rows, default Wald interval | `ate_regimen[p5 vs natural]` | difference in mean outcome between the plans "set the second dose to the larger of 3 and 0.65 times the dose" against "leave the observed dose unchanged at both times" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000366 to 0.0013 | 0.9511 | 0.9825 | pass |
| the same law B' fits at n = 6,400, LTMLE, read with variance='policy_weighted' | `ate_regimen[p5 vs natural]` | difference in mean outcome between the plans "set the second dose to the larger of 3 and 0.65 times the dose" against "leave the observed dose unchanged at both times" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000366 to 0.0013 | 0.9617 | 1.0211 | pass |
| the same law B' fits at n = 6,400, LTMLE, read with variance='policy_weighted' | `ey_regimen[p5]` | mean outcome under the plan set the second dose to the larger of 3 and 0.65 times the dose | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000499 to 0.0013 | 0.9556 | 1.0200 | pass |
| law B' (law B with a declared atom at the second dose), SDR, the mtp-boundaries primary learners, n = 6,400: the coverage twin of the p5 contrast rows, default Wald interval | `ate_regimen[p5 vs natural]` | difference in mean outcome between the plans "set the second dose to the larger of 3 and 0.65 times the dose" against "leave the observed dose unchanged at both times" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0015 to 0.000070 | 0.9572 | 1.0425 | pass |
| the same law B' fits at n = 6,400, SDR, read with variance='policy_weighted' | `ate_regimen[p5 vs natural]` | difference in mean outcome between the plans "set the second dose to the larger of 3 and 0.65 times the dose" against "leave the observed dose unchanged at both times" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0015 to 0.000070 | 0.9656 | 1.0801 | pass |
| the same law B' fits at n = 6,400, SDR, read with variance='policy_weighted' | `ey_regimen[p5]` | mean outcome under the plan set the second dose to the larger of 3 and 0.65 times the dose | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0017 to 0.000022 | 0.9700 | 1.0772 | pass |
| two-node law B with a truncated-normal dose on a history-dependent support, LTMLE, the mtp-boundaries primary learners, exact ratio on the classifier route, n = 104,400: the coverage twin of the p4 rows, default Wald interval | `ate_regimen[p4 vs natural]` | difference in mean outcome between the plans "add 1 to a dose below 3 and subtract 1.5 from a dose at or above 3, at both times" against "leave the observed dose unchanged at both times" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000394 to 0.000251 | 0.9500 | 0.9867 | pass |
| two-node law B with a truncated-normal dose on a history-dependent support, LTMLE, the mtp-boundaries primary learners, exact ratio on the classifier route, n = 104,400: the coverage twin of the p4 rows, default Wald interval | `ey_regimen[p4]` | mean outcome under the plan add 1 to a dose below 3 and subtract 1.5 from a dose at or above 3, at both times | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000413 to 0.000260 | 0.9500 | 0.9887 | pass |
| two-node law B with a truncated-normal dose on a history-dependent support, SDR, the mtp-boundaries primary learners, exact ratio on the classifier route, n = 104,400: the coverage twin of the p4 rows, default Wald interval | `ate_regimen[p4 vs natural]` | difference in mean outcome between the plans "add 1 to a dose below 3 and subtract 1.5 from a dose at or above 3, at both times" against "leave the observed dose unchanged at both times" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000412 to 0.000230 | 0.9517 | 0.9933 | pass |
| two-node law B with a truncated-normal dose on a history-dependent support, SDR, the mtp-boundaries primary learners, exact ratio on the classifier route, n = 104,400: the coverage twin of the p4 rows, default Wald interval | `ey_regimen[p4]` | mean outcome under the plan add 1 to a dose below 3 and subtract 1.5 from a dose at or above 3, at both times | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000394 to 0.000278 | 0.9472 | 0.9920 | pass |
| 3-node pricing law P with engagement feedback on the declared price support, LTMLE, exact ratio on the classifier route, n = 5,600: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ate_regimen[price_down vs natural_prices]` | difference in mean outcome between the plans "multiply each price by 0.85, holding a price within 15% of the support's lower end" against "leave every observed price unchanged" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000715 to 0.000559 | 0.9539 | 1.0234 | pass |
| 3-node pricing law P with engagement feedback on the declared price support, LTMLE, exact ratio on the classifier route, n = 5,600: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ey_regimen[price_down]` | mean outcome under the plan multiply each price by 0.85, holding a price within 15% of the support's lower end | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000744 to 0.000599 | 0.9517 | 1.0210 | pass |
| the same 3-node fits at n = 5,600, LTMLE, read with variance='policy_weighted' | `ate_regimen[price_down vs natural_prices]` | difference in mean outcome between the plans "multiply each price by 0.85, holding a price within 15% of the support's lower end" against "leave every observed price unchanged" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000715 to 0.000559 | 0.9672 | 1.0619 | pass |
| the same 3-node fits at n = 5,600, LTMLE, read with variance='policy_weighted' | `ey_regimen[price_down]` | mean outcome under the plan multiply each price by 0.85, holding a price within 15% of the support's lower end | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000744 to 0.000599 | 0.9650 | 1.0611 | pass |
| 5-node pricing law P with engagement feedback on the declared price support, LTMLE, exact ratio on the classifier route, n = 72,800: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ate_regimen[price_down vs natural_prices]` | difference in mean outcome between the plans "multiply each price by 0.85, holding a price within 15% of the support's lower end" against "leave every observed price unchanged" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000321 to 0.000324 | 0.9494 | 0.9995 | pass |
| 5-node pricing law P with engagement feedback on the declared price support, LTMLE, exact ratio on the classifier route, n = 72,800: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ey_regimen[price_down]` | mean outcome under the plan multiply each price by 0.85, holding a price within 15% of the support's lower end | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000416 to 0.000227 | 0.9556 | 1.0115 | pass |
| 3-node pricing law P with engagement feedback on the declared price support, SDR, exact ratio on the classifier route, n = 5,600: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ate_regimen[price_down vs natural_prices]` | difference in mean outcome between the plans "multiply each price by 0.85, holding a price within 15% of the support's lower end" against "leave every observed price unchanged" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0011 to 0.000166 | 0.9467 | 0.9948 | pass |
| 3-node pricing law P with engagement feedback on the declared price support, SDR, exact ratio on the classifier route, n = 5,600: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ey_regimen[price_down]` | mean outcome under the plan multiply each price by 0.85, holding a price within 15% of the support's lower end | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0011 to 0.000238 | 0.9422 | 0.9929 | pass |
| the same 3-node fits at n = 5,600, SDR, read with variance='policy_weighted' | `ate_regimen[price_down vs natural_prices]` | difference in mean outcome between the plans "multiply each price by 0.85, holding a price within 15% of the support's lower end" against "leave every observed price unchanged" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0011 to 0.000166 | 0.9578 | 1.0304 | pass |
| the same 3-node fits at n = 5,600, SDR, read with variance='policy_weighted' | `ey_regimen[price_down]` | mean outcome under the plan multiply each price by 0.85, holding a price within 15% of the support's lower end | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.0011 to 0.000238 | 0.9539 | 1.0295 | pass |
| 5-node pricing law P with engagement feedback on the declared price support, SDR, exact ratio on the classifier route, n = 73,600: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ate_regimen[price_down vs natural_prices]` | difference in mean outcome between the plans "multiply each price by 0.85, holding a price within 15% of the support's lower end" against "leave every observed price unchanged" | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000252 to 0.000383 | 0.9583 | 1.0119 | pass |
| 5-node pricing law P with engagement feedback on the declared price support, SDR, exact ratio on the classifier route, n = 73,600: the coverage twin of the mtp-pricing price_down rows, default Wald interval | `ey_regimen[price_down]` | mean outcome under the plan multiply each price by 0.85, holding a price within 15% of the support's lower end | `cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted' | -0.000288 to 0.000356 | 0.9550 | 1.0057 | pass |
<!-- /generated -->

Passing the floor alone cannot establish a change in coverage. The study
reads each `pricing_*_tau5_tail` row against the n = 5,000 Wald control of the same estimator and
quantity, with a 99% Newcombe interval on the difference (`regime_contrast` in
`tests/studies/canonical_mtp_policy_variance.py`, recomputed from the committed rows by
`tests/unit/test_mtp_policy_variance_registration.py`).

| twin | estimand | twin coverage | n = 5,000 Wald coverage | difference (99% interval) | reading |
| --- | --- | --- | --- | --- | --- |
| `pricing_ltmle_tau5_tail` | `ey_regimen[price_down]` | 0.956 | 0.922 | 0.034 (0.017, 0.048) | gain in regime |
| `pricing_ltmle_tau5_tail` | `ate_regimen[price_down vs natural_prices]` | 0.949 | 0.924 | 0.025 (0.008, 0.040) | gain in regime |
| `pricing_sdr_tau5_tail` | `ey_regimen[price_down]` | 0.955 | 0.925 | 0.030 (0.013, 0.044) | gain in regime |
| `pricing_sdr_tau5_tail` | `ate_regimen[price_down vs natural_prices]` | 0.958 | 0.925 | 0.033 (0.017, 0.047) | gain in regime |

At the larger sample sizes all four Wald intervals meet the 0.90 floor.
All four differences in coverage have positive lower confidence limits.

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation computes a
policy-weighted variance. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `p4_sdr_twin__correctly_specified` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the exact ratio on the classifier route and a unit-range pseudo learner, n = 104,400: the default Wald interval at twice the tail size | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9445 to 0.9619, SE ratio 0.9867 to 1.0467 | pass |
| `interval_calibration` | `p4_sdr_twin__noise_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the exact ratio on the classifier route and a unit-range pseudo learner, n = 104,400: independent noise of one SD unit of the law (the noise SD of its source study) added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8261 to 0.8561, SE ratio 0.7042 to 0.7456 | pass |
| `interval_calibration` | `p4_sdr_twin__shrunken_se_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the exact ratio on the classifier route and a unit-range pseudo learner, n = 104,400: the Wald standard error times 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8232 to 0.8534, SE ratio 0.6910 to 0.7326 | pass |
| `interval_calibration` | `p4_twin__correctly_specified` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the exact ratio on the classifier route, n = 104,400: the default Wald interval at twice the tail size | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9465 to 0.9622, SE ratio 0.9826 to 1.0332 | pass |
| `interval_calibration` | `p4_twin__noise_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the exact ratio on the classifier route, n = 104,400: independent noise of one SD unit of the law (the noise SD of its source study) added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8274 to 0.8548, SE ratio 0.7015 to 0.7407 | pass |
| `interval_calibration` | `p4_twin__shrunken_se_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the exact ratio on the classifier route, n = 104,400: the Wald standard error times 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8197 to 0.8476, SE ratio 0.6875 to 0.7235 | pass |
| `interval_calibration` | `p5_sdr_twin__correctly_specified` | positive | law B' (law B with a declared atom at the second dose), p5 contrast, SDR with the correct outcome model, the density ratio and a unit-range pseudo learner, n = 6,400: the default Wald interval at twice the tail size | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9342 to 0.9532, SE ratio 0.9741 to 1.0320 | pass |
| `interval_calibration` | `p5_sdr_twin__noise_control` | control | law B' (law B with a declared atom at the second dose), p5 contrast, SDR with the correct outcome model, the density ratio and a unit-range pseudo learner, n = 6,400: independent noise of one SD unit of the law (the noise SD of its source study) added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8098 to 0.8409, SE ratio 0.6744 to 0.7140 | pass |
| `interval_calibration` | `p5_sdr_twin__shrunken_se_control` | control | law B' (law B with a declared atom at the second dose), p5 contrast, SDR with the correct outcome model, the density ratio and a unit-range pseudo learner, n = 6,400: the Wald standard error times 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8152 to 0.8460, SE ratio 0.6816 to 0.7229 | pass |
| `interval_calibration` | `p5_twin__correctly_specified` | positive | law B' (law B with a declared atom at the second dose), p5 contrast, LTMLE with the correct outcome model and the density ratio, n = 6,400: the default Wald interval at twice the tail size | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9394 to 0.9575, SE ratio 0.9727 to 1.0300 | pass |
| `interval_calibration` | `p5_twin__noise_control` | control | law B' (law B with a declared atom at the second dose), p5 contrast, LTMLE with the correct outcome model and the density ratio, n = 6,400: independent noise of one SD unit of the law (the noise SD of its source study) added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.8085 to 0.8397, SE ratio 0.6781 to 0.7184 | pass |
| `interval_calibration` | `p5_twin__shrunken_se_control` | control | law B' (law B with a declared atom at the second dose), p5 contrast, LTMLE with the correct outcome model and the density ratio, n = 6,400: the Wald standard error times 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8085 to 0.8397, SE ratio 0.6811 to 0.7213 | pass |
| `interval_calibration` | `up_oracle_tau5_twin__correctly_specified` | positive | 5-node pricing law P with engagement feedback on the declared price support, the mean under price_up, LTMLE with the mtp-pricing exact-ratio calibration learners, n = 4,000: the default Wald interval at twice the tail size | SE ratio and coverage intervals both inside their calibration bands | coverage 0.9349 to 0.9500, SE ratio 0.9689 to 1.0132 | pass |
| `interval_calibration` | `up_oracle_tau5_twin__noise_control` | control | 5-node pricing law P with engagement feedback on the declared price support, the mean under price_up, LTMLE with the mtp-pricing exact-ratio calibration learners, n = 4,000: independent noise of one SD unit of the law (the noise SD of its source study) added to each estimate | the SE-ratio interval must fall below the calibration band | coverage 0.7924 to 0.8181, SE ratio 0.6555 to 0.6860 | pass |
| `interval_calibration` | `up_oracle_tau5_twin__shrunken_se_control` | control | 5-node pricing law P with engagement feedback on the declared price support, the mean under price_up, LTMLE with the mtp-pricing exact-ratio calibration learners, n = 4,000: the Wald standard error times 0.70 | the SE-ratio interval must fall below the calibration band | coverage 0.8065 to 0.8314, SE ratio 0.6782 to 0.7092 | pass |
| `policy_calibration` | `p4_ltmle__coverage_floor_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the oracle hazard, n = 4,000: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7786 to 0.8134, SE ratio 0.6229 to 0.6634 | pass |
| `policy_calibration` | `p4_ltmle__inflated_se_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the oracle hazard, n = 4,000: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | coverage 0.9948 to 0.9993, SE ratio 1.4548 to 1.5500 | pass |
| `policy_calibration` | `p4_ltmle__noise_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the oracle hazard, n = 4,000: independent noise of one SD unit of the law (the noise SD of its source study) added to each option estimate | the 99% SE-ratio upper bound must fall below 0.93 | coverage 0.8459 to 0.8759, SE ratio 0.7290 to 0.7746 | pass |
| `policy_calibration` | `p4_ltmle__option` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the oracle hazard, n = 4,000: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9619 to 0.9768, SE ratio 1.0401 to 1.1067, lowest-SE-quartile coverage 0.9622 (0.9427 to 0.9767), reads conservative | pass |
| `policy_calibration` | `p4_ltmle__shrunken_se_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the oracle hazard, n = 4,000: the policy-weighted standard error times 0.70 | the 99% SE-ratio upper bound must fall below 0.93 | coverage 0.8497 to 0.8793, SE ratio 0.7277 to 0.7738 | pass |
| `policy_calibration` | `p4_ltmle__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, LTMLE with the correct outcome model and the oracle hazard, n = 4,000: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9327 to 0.9528, SE ratio 0.9330 to 0.9933, lowest-SE-quartile coverage 0.9167 (0.8901 to 0.9387) | reported |
| `policy_calibration` | `p4_sdr__coverage_floor_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7863 to 0.8207, SE ratio 0.6300 to 0.6712 | pass |
| `policy_calibration` | `p4_sdr__inflated_se_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | coverage 0.9945 to 0.9991, SE ratio 1.4709 to 1.5653 | pass |
| `policy_calibration` | `p4_sdr__noise_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: independent noise of one SD unit of the law (the noise SD of its source study) added to each option estimate | the 99% SE-ratio upper bound must fall below 0.93 | coverage 0.8593 to 0.8880, SE ratio 0.7572 to 0.8036 | pass |
| `policy_calibration` | `p4_sdr__option` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9638 to 0.9783, SE ratio 1.0515 to 1.1187, lowest-SE-quartile coverage 0.9633 (0.9440 to 0.9775), reads conservative | pass |
| `policy_calibration` | `p4_sdr__shrunken_se_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: the policy-weighted standard error times 0.70 | the 99% SE-ratio upper bound must fall below 0.93 | coverage 0.8602 to 0.8888, SE ratio 0.7358 to 0.7835 | pass |
| `policy_calibration` | `p4_sdr__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9282 to 0.9490, SE ratio 0.9244 to 0.9829, lowest-SE-quartile coverage 0.9122 (0.8851 to 0.9348) | reported |
| `policy_variance` | `boundaries_ltmle_p4__ate__coverage_floor_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4, LTMLE, the mtp-boundaries primary learners and density ratio, n = 5,000, the contrast against natural: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7780 to 0.8129, SE ratio 0.6138 to 0.6526 | pass |
| `policy_variance` | `boundaries_ltmle_p4__ate__option` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4, LTMLE, the mtp-boundaries primary learners and density ratio, n = 5,000, the contrast against natural: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9557 to 0.9719, SE ratio 1.0232 to 1.0887, lowest-SE-quartile coverage 0.9556 (0.9348 to 0.9714), reads conservative | pass |
| `policy_variance` | `boundaries_ltmle_p4__ate__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4, LTMLE, the mtp-boundaries primary learners and density ratio, n = 5,000, the contrast against natural: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9276 to 0.9485, SE ratio 0.9257 to 0.9857, lowest-SE-quartile coverage 0.9122 (0.8851 to 0.9348), RMS ratio 0.9557 to 1.0163, reads rms: contains 1 (the committed shortfall reads as chance) | reported |
| `policy_variance` | `boundaries_ltmle_p4__ey__coverage_floor_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4, LTMLE, the mtp-boundaries primary learners and density ratio, n = 5,000, the mean under p4: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7669 to 0.8024, SE ratio 0.6077 to 0.6459 | pass |
| `policy_variance` | `boundaries_ltmle_p4__ey__option` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4, LTMLE, the mtp-boundaries primary learners and density ratio, n = 5,000, the mean under p4: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9523 to 0.9692, SE ratio 1.0131 to 1.0767, lowest-SE-quartile coverage 0.9456 (0.9230 to 0.9632), reads conservative | pass |
| `policy_variance` | `boundaries_ltmle_p4__ey__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4, LTMLE, the mtp-boundaries primary learners and density ratio, n = 5,000, the mean under p4: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9234 to 0.9449, SE ratio 0.9244 to 0.9830, lowest-SE-quartile coverage 0.9022 (0.8740 to 0.9261), RMS ratio 0.9506 to 1.0110, reads rms: contains 1 (the committed shortfall reads as chance) | reported |
| `policy_variance` | `boundaries_sdr_p4__ate__coverage_floor_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4, SDR, the mtp-boundaries primary learners and density ratio, n = 5,000, the contrast against natural: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7729 to 0.8080, SE ratio 0.6056 to 0.6453 | pass |
| `policy_variance` | `boundaries_sdr_p4__ate__option` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4, SDR, the mtp-boundaries primary learners and density ratio, n = 5,000, the contrast against natural: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9557 to 0.9719, SE ratio 1.0096 to 1.0754, lowest-SE-quartile coverage 0.9578 (0.9374 to 0.9731), reads conservative | pass |
| `policy_variance` | `boundaries_sdr_p4__ate__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4, SDR, the mtp-boundaries primary learners and density ratio, n = 5,000, the contrast against natural: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9324 to 0.9526, SE ratio 0.9158 to 0.9745, lowest-SE-quartile coverage 0.9278 (0.9027 to 0.9482), RMS ratio 0.9484 to 1.0069, reads rms: contains 1 (the committed shortfall reads as chance) | reported |
| `policy_variance` | `boundaries_sdr_p4__ey__coverage_floor_control` | control | two-node law B with a truncated-normal dose on a history-dependent support, p4, SDR, the mtp-boundaries primary learners and density ratio, n = 5,000, the mean under p4: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7689 to 0.8043, SE ratio 0.6066 to 0.6457 | pass |
| `policy_variance` | `boundaries_sdr_p4__ey__option` | positive | two-node law B with a truncated-normal dose on a history-dependent support, p4, SDR, the mtp-boundaries primary learners and density ratio, n = 5,000, the mean under p4: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9557 to 0.9719, SE ratio 1.0110 to 1.0756, lowest-SE-quartile coverage 0.9589 (0.9387 to 0.9740), reads conservative | pass |
| `policy_variance` | `boundaries_sdr_p4__ey__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4, SDR, the mtp-boundaries primary learners and density ratio, n = 5,000, the mean under p4: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9330 to 0.9531, SE ratio 0.9240 to 0.9826, lowest-SE-quartile coverage 0.9244 (0.8989 to 0.9454), RMS ratio 0.9531 to 1.0122, reads rms: contains 1 (the committed shortfall reads as chance) | reported |
| `policy_variance` | `pricing_learned_ltmle_tau5__ate__option` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, the screened quadratic logistic classifier learns the ratio, n = 5,000, the contrast against natural: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9631 to 0.9882, SE ratio 1.0609 to 1.2005, reads learned: as declared | reported |
| `policy_variance` | `pricing_learned_ltmle_tau5__ate__wald` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, the screened quadratic logistic classifier learns the ratio, n = 5,000, the contrast against natural: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.8898 to 0.9362, SE ratio 0.8881 to 1.0037 | reported |
| `policy_variance` | `pricing_learned_ltmle_tau5__ey__option` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, the screened quadratic logistic classifier learns the ratio, n = 5,000, the mean under price_down: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9631 to 0.9882, SE ratio 1.0671 to 1.2109, reads learned: as declared | reported |
| `policy_variance` | `pricing_learned_ltmle_tau5__ey__wald` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, the screened quadratic logistic classifier learns the ratio, n = 5,000, the mean under price_down: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.8931 to 0.9388, SE ratio 0.8886 to 1.0096 | reported |
| `policy_variance` | `pricing_learned_sdr_tau5__ate__option` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, the screened quadratic logistic classifier learns the ratio, n = 5,000, the contrast against natural: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9643 to 0.9889, SE ratio 1.0334 to 1.1649, reads learned: departs from the declared reading | reported |
| `policy_variance` | `pricing_learned_sdr_tau5__ate__wald` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, the screened quadratic logistic classifier learns the ratio, n = 5,000, the contrast against natural: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.8965 to 0.9414, SE ratio 0.8719 to 0.9845 | reported |
| `policy_variance` | `pricing_learned_sdr_tau5__ey__option` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, the screened quadratic logistic classifier learns the ratio, n = 5,000, the mean under price_down: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9606 to 0.9867, SE ratio 1.0260 to 1.1668, reads learned: departs from the declared reading | reported |
| `policy_variance` | `pricing_learned_sdr_tau5__ey__wald` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, the screened quadratic logistic classifier learns the ratio, n = 5,000, the mean under price_down: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.8831 to 0.9309, SE ratio 0.8630 to 0.9817 | reported |
| `policy_variance` | `pricing_ltmle_tau2__ate__coverage_floor_control` | control | 2-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7301 to 0.7676, SE ratio 0.5749 to 0.6086 | pass |
| `policy_variance` | `pricing_ltmle_tau2__ate__option` | positive | 2-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9351 to 0.9548, SE ratio 0.9566 to 1.0156, reads calibrated | pass |
| `policy_variance` | `pricing_ltmle_tau2__ate__wald` | diagnostic | 2-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9282 to 0.9490, SE ratio 0.9472 to 1.0036 | reported |
| `policy_variance` | `pricing_ltmle_tau2__ey__coverage_floor_control` | control | 2-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7329 to 0.7703, SE ratio 0.5852 to 0.6192 | pass |
| `policy_variance` | `pricing_ltmle_tau2__ey__option` | positive | 2-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9441 to 0.9624, SE ratio 0.9738 to 1.0323, reads calibrated | pass |
| `policy_variance` | `pricing_ltmle_tau2__ey__wald` | diagnostic | 2-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9381 to 0.9574, SE ratio 0.9618 to 1.0193 | reported |
| `policy_variance` | `pricing_ltmle_tau5__ate__coverage_floor_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.8170 to 0.8421, SE ratio 0.6694 to 0.7030 | pass |
| `policy_variance` | `pricing_ltmle_tau5__ate__inflated_se_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | coverage 0.9982 to 0.9999, SE ratio 1.5619 to 1.6395 | pass |
| `policy_variance` | `pricing_ltmle_tau5__ate__option` | positive | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above), and the 99% coverage upper bound reaches 0.95 | coverage 0.9775 to 0.9864, SE ratio 1.1148 to 1.1707, lowest-SE-quartile coverage 0.9587 (0.9436 to 0.9708), reads conservative | pass |
| `policy_variance` | `pricing_ltmle_tau5__ate__wald` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the contrast against natural: the default Wald interval on the same fits | the 99% coverage upper bound must fall below 0.95 | coverage 0.9153 to 0.9330, SE ratio 0.9505 to 0.9983, lowest-SE-quartile coverage 0.7360 (0.7056 to 0.7649) | pass |
| `policy_variance` | `pricing_ltmle_tau5__ey__coverage_floor_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.8182 to 0.8433, SE ratio 0.6666 to 0.6995 | pass |
| `policy_variance` | `pricing_ltmle_tau5__ey__inflated_se_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | coverage 0.9982 to 0.9999, SE ratio 1.5560 to 1.6332 | pass |
| `policy_variance` | `pricing_ltmle_tau5__ey__option` | positive | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above), and the 99% coverage upper bound reaches 0.95 | coverage 0.9764 to 0.9855, SE ratio 1.1109 to 1.1667, lowest-SE-quartile coverage 0.9520 (0.9360 to 0.9651), reads conservative | pass |
| `policy_variance` | `pricing_ltmle_tau5__ey__wald` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, LTMLE, exact ratio on the classifier route, n = 5,000, the mean under price_down: the default Wald interval on the same fits | the 99% coverage upper bound must fall below 0.95 | coverage 0.9127 to 0.9307, SE ratio 0.9443 to 0.9927, lowest-SE-quartile coverage 0.7267 (0.6960 to 0.7559) | pass |
| `policy_variance` | `pricing_sdr_tau2__ate__coverage_floor_control` | control | 2-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7460 to 0.7827, SE ratio 0.5878 to 0.6241 | pass |
| `policy_variance` | `pricing_sdr_tau2__ate__option` | positive | 2-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9381 to 0.9574, SE ratio 0.9796 to 1.0410, reads calibrated | pass |
| `policy_variance` | `pricing_sdr_tau2__ate__wald` | diagnostic | 2-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9348 to 0.9546, SE ratio 0.9679 to 1.0288 | reported |
| `policy_variance` | `pricing_sdr_tau2__ey__coverage_floor_control` | control | 2-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.7455 to 0.7822, SE ratio 0.5939 to 0.6304 | pass |
| `policy_variance` | `pricing_sdr_tau2__ey__option` | positive | 2-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above) | coverage 0.9438 to 0.9622, SE ratio 0.9898 to 1.0504, reads calibrated | pass |
| `policy_variance` | `pricing_sdr_tau2__ey__wald` | diagnostic | 2-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: the default Wald interval on the same fits | none. The row is a diagnostic and states no verdict | coverage 0.9402 to 0.9591, SE ratio 0.9772 to 1.0341 | reported |
| `policy_variance` | `pricing_sdr_tau5__ate__coverage_floor_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.8096 to 0.8352, SE ratio 0.6519 to 0.6847 | pass |
| `policy_variance` | `pricing_sdr_tau5__ate__inflated_se_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | coverage 0.9976 to 0.9998, SE ratio 1.5211 to 1.5958 | pass |
| `policy_variance` | `pricing_sdr_tau5__ate__option` | positive | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above), and the 99% coverage upper bound reaches 0.95 | coverage 0.9762 to 0.9854, SE ratio 1.0864 to 1.1406, lowest-SE-quartile coverage 0.9533 (0.9375 to 0.9662), reads conservative | pass |
| `policy_variance` | `pricing_sdr_tau5__ate__wald` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the contrast against natural: the default Wald interval on the same fits | the 99% coverage upper bound must fall below 0.95 | coverage 0.9160 to 0.9337, SE ratio 0.9308 to 0.9777, lowest-SE-quartile coverage 0.7407 (0.7104 to 0.7693) | pass |
| `policy_variance` | `pricing_sdr_tau5__ey__coverage_floor_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: the policy-weighted standard error times 0.60 | the 99% coverage upper bound must fall below 0.90 | coverage 0.8136 to 0.8389, SE ratio 0.6561 to 0.6892 | pass |
| `policy_variance` | `pricing_sdr_tau5__ey__inflated_se_control` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: the policy-weighted standard error times 1.40 | the 99% SE-ratio lower bound must lie above 1.25 | coverage 0.9979 to 0.9999, SE ratio 1.5318 to 1.6088 | pass |
| `policy_variance` | `pricing_sdr_tau5__ey__option` | positive | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: variance='policy_weighted' | bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, conservative above), and the 99% coverage upper bound reaches 0.95 | coverage 0.9765 to 0.9857, SE ratio 1.0933 to 1.1484, lowest-SE-quartile coverage 0.9513 (0.9352 to 0.9645), reads conservative | pass |
| `policy_variance` | `pricing_sdr_tau5__ey__wald` | control | 5-node pricing law P with engagement feedback on the declared price support, price_down, SDR, exact ratio on the classifier route, n = 5,000, the mean under price_down: the default Wald interval on the same fits | the 99% coverage upper bound must fall below 0.95 | coverage 0.9158 to 0.9335, SE ratio 0.9331 to 0.9817, lowest-SE-quartile coverage 0.7327 (0.7022 to 0.7617) | pass |
| `reporting_calibration` | `up_learned_classifier_tau5_twin__wald` | diagnostic | 5-node pricing law P with engagement feedback on the declared price support, the mean under price_up, LTMLE with the mtp-pricing learned classifier, n = 4,000: the default Wald interval at twice a lower bound of the tail size | none. The row is a diagnostic and states no verdict | coverage 0.9318 to 0.9472, SE ratio 0.9551 to 1.0005 | reported |
| `sdr_default_pseudo` | `p4_sdr__superlearner__option` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: SDR with its default SuperLearner pseudo-outcome learner in place of the unit-range one: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9509 to 0.9786, SE ratio 1.0165 to 1.1264, lowest-SE-quartile coverage 0.9633 (0.9256 to 0.9855) | reported |
| `sdr_default_pseudo` | `p4_sdr__superlearner__wald` | diagnostic | two-node law B with a truncated-normal dose on a history-dependent support, p4 contrast, SDR with the correct outcome model, the oracle hazard and a unit-range first-node pseudo learner, n = 4,000: SDR with its default SuperLearner pseudo-outcome learner in place of the unit-range one: the default Wald interval | none. The row is a diagnostic and states no verdict | coverage 0.9201 to 0.9563, SE ratio 0.9124 to 1.0105, lowest-SE-quartile coverage 0.9233 (0.8750 to 0.9576) | reported |
| `tail_option` | `p4_ltmle_tail__ate__option` | diagnostic | the law B p4 twin, LTMLE, n = 104,400, the contrast, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.8996 to 0.9646, SE ratio 0.8957 to 1.1061 | reported |
| `tail_option` | `p4_ltmle_tail__ate__wald` | diagnostic | the law B p4 twin, LTMLE, n = 104,400, the contrast, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8996 to 0.9646, SE ratio 0.8669 to 1.0726 | reported |
| `tail_option` | `p4_ltmle_tail__ey__option` | diagnostic | the law B p4 twin, LTMLE, n = 104,400, the mean under p4, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.8996 to 0.9646, SE ratio 0.8858 to 1.1058 | reported |
| `tail_option` | `p4_ltmle_tail__ey__wald` | diagnostic | the law B p4 twin, LTMLE, n = 104,400, the mean under p4, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8935 to 0.9608, SE ratio 0.8629 to 1.0687 | reported |
| `tail_option` | `p4_sdr_tail__ate__option` | diagnostic | the law B p4 twin, SDR, n = 104,400, the contrast, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9118 to 0.9720, SE ratio 0.9140 to 1.0877 | reported |
| `tail_option` | `p4_sdr_tail__ate__wald` | diagnostic | the law B p4 twin, SDR, n = 104,400, the contrast, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.9057 to 0.9683, SE ratio 0.8826 to 1.0491 | reported |
| `tail_option` | `p4_sdr_tail__ey__option` | diagnostic | the law B p4 twin, SDR, n = 104,400, the mean under p4, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9026 to 0.9664, SE ratio 0.9039 to 1.0784 | reported |
| `tail_option` | `p4_sdr_tail__ey__wald` | diagnostic | the law B p4 twin, SDR, n = 104,400, the mean under p4, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8935 to 0.9608, SE ratio 0.8769 to 1.0468 | reported |
| `tail_option` | `pricing_ltmle_tau5_tail__ate__option` | diagnostic | the 5-node law P twin, LTMLE, n = 72,800, the contrast, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9406 to 0.9875, SE ratio 0.9849 to 1.1607 | reported |
| `tail_option` | `pricing_ltmle_tau5_tail__ate__wald` | diagnostic | the 5-node law P twin, LTMLE, n = 72,800, the contrast, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8996 to 0.9646, SE ratio 0.9187 to 1.0837 | reported |
| `tail_option` | `pricing_ltmle_tau5_tail__ey__option` | diagnostic | the 5-node law P twin, LTMLE, n = 72,800, the mean under price_down, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9307 to 0.9826, SE ratio 0.9592 to 1.1433 | reported |
| `tail_option` | `pricing_ltmle_tau5_tail__ey__wald` | diagnostic | the 5-node law P twin, LTMLE, n = 72,800, the mean under price_down, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8965 to 0.9627, SE ratio 0.8938 to 1.0647 | reported |
| `tail_option` | `pricing_sdr_tau5_tail__ate__option` | diagnostic | the 5-node law P twin, SDR, n = 73,600, the contrast, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9212 to 0.9774, SE ratio 0.9550 to 1.1269 | reported |
| `tail_option` | `pricing_sdr_tau5_tail__ate__wald` | diagnostic | the 5-node law P twin, SDR, n = 73,600, the contrast, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8905 to 0.9588, SE ratio 0.8860 to 1.0469 | reported |
| `tail_option` | `pricing_sdr_tau5_tail__ey__option` | diagnostic | the 5-node law P twin, SDR, n = 73,600, the mean under price_down, 400 draws: variance='policy_weighted' | none. The row is a diagnostic and states no verdict | coverage 0.9373 to 0.9859, SE ratio 0.9696 to 1.1472 | reported |
| `tail_option` | `pricing_sdr_tau5_tail__ey__wald` | diagnostic | the 5-node law P twin, SDR, n = 73,600, the mean under price_down, 400 draws: the default Wald interval on the same draws | none. The row is a diagnostic and states no verdict | coverage 0.8996 to 0.9646, SE ratio 0.9005 to 1.0678 | reported |
<!-- /generated -->

| family | cells | what it reads |
| --- | --- | --- |
| `policy_variance` | the option on `pricing_{ltmle,sdr}_tau5` and `_tau2` (n = 5,000, 6,000 and 3,600 draws) and on `boundaries_{ltmle,sdr}_p4` (n = 5,000, 3,600 draws). Each option positive has a coverage-floor control, and the `tau5` cells an inflated-SE control | the option row passes on its bias, the 0.90 coverage floor and the SE-ratio clause, and the `tau5` rows also need a coverage upper bound of at least 0.95. The Wald rows of the same fits are controls at `tau5` (they must miss 0.95) and diagnostics elsewhere |
| `policy_calibration` | the option on `p4_{ltmle,sdr}` at n = 4,000, with shrunken-SE, noise, coverage-floor and inflated-SE controls | the same clause |
| `interval_calibration` | the default Wald interval on the five calibration twins `p4_twin`, `p4_sdr_twin` (n = 104,400), `p5_twin`, `p5_sdr_twin` (6,400) and `up_oracle_tau5_twin` (4,000), each with a shrunken-SE and a noise control | the calibration band: SE ratio 0.93 to 1.07 and coverage 0.92 to 0.98 |
| `sdr_default_pseudo`, `reporting_calibration`, `tail_option` | the `SDR` default `SuperLearner` pseudo learner on `p4` (1,200 draws), the learned-classifier `up_learned_classifier_tau5` twin, and the option on the large twins at 400 draws | reported with no verdict |

The SE-ratio clause reads the 99% bootstrap interval of the SE ratio. A lower end below 0.93 reads
red and too narrow, a lower end above 1.25 reads red and too wide, and an upper end above 1.07 with
the floor met reads `conservative`. The coverage-floor control multiplies the unadjusted SE by 0.60
on the option cells and 0.65 on the twins, and must fail the floor. The inflated-SE control
multiplies it by 1.40 and must leave the clause. Every control fails as designed.

With an exact or known ratio, the option normal interval has the following properties.
With a learned ratio the coverage claim also needs a correct outcome model.

- At five pricing visits the option reads `conservative`. Across means and contrasts
  the SE ratio is 1.113 to 1.143 and coverage is 0.981 to 0.982.
  In the lowest SE quartile coverage is 0.951 to 0.959. The identity Wald
  controls cover 0.922 to 0.925 overall and 0.727 to 0.741 in their lowest quartile.
- At two pricing visits the option reads `calibrated`, with SE ratios of
  0.985 to 1.019 and coverage of 0.946 to 0.954.
- The `p4` and `boundaries_*_p4` option rows read `conservative`, with SE ratios
  of 1.042 to 1.084 and coverage of 0.961 to 0.972. The boundary Wald rows'
  RMS ratio intervals include 1. The `p4_sdr` Wald row at n = 4,000 covers
  0.939 with an SE ratio of 0.952 (0.924 to 0.983).
- With a learned classifier at five visits, the option covers 0.976 to 0.979.
  The SE ratios are 1.128 to 1.134 for `LTMLE` and 1.093 to 1.096 for `SDR`,
  the latter below the expected 1.10 to 1.50. The Wald intervals cover
  0.909 to 0.921. These 1,000-draw results are descriptive.
- With the default `SuperLearner` pseudo learner on `p4`, the `SDR` Wald interval
  covers 0.940 (0.920 to 0.956) and the option covers 0.967. The Wald
  SE ratio is 0.9585. Neither the coverage nor SE-ratio upper limit falls
  below its follow-up threshold of 0.95 or 0.93 respectively.

The 400-draw option rows on the large twins carry no clause reading; their intervals are too wide
to read one.

## Measured values and declared margins

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1800 | primary replications per twin |
| `n` | 5600 | observations in the smallest twin |
| `independent_tests_passed` | 22 | truth tests passing |
| `independent_tests_total` | 22 | truth tests reported |
| `property_cells_passed` | 57 | property cells passing |
| `property_cells_total` | 57 | property cells reported |
| `max_standardized_bias` | 0.0592 | largest primary standardized bias |
| `min_coverage` | 0.9422 | lowest primary coverage |
| `margin:alpha` | 0.0500 | test size |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude |
| `margin:minimum_power` | 0.8000 | power lower bound |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound |
| `margin:root_n_slope` | -0.5000 | expected root-n slope |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound |
| `margin:se_ratio_sanity_lower` | 0.1000 | twin SE-ratio lower screen, the union-model band: a twin is read on its bias and coverage |
| `margin:se_ratio_sanity_upper` | 10 | twin SE-ratio upper screen, the same band |
| `margin:shrunken_se_factor` | 0.7000 | shrunken-SE control multiplier of the calibration twins and the `p4` option cells |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 18 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound |

## Limits

| limit | what it means for use |
| --- | --- |
| the option is validated with an exact or known ratio | with a learned ratio the outcome model must be consistent. The learned-classifier rows report conservative coverage and gate nothing |
| two laws, binary or bounded outcomes | law P at two, three and five nodes and law B or B' at two nodes. The study has no size ladder, so it claims no rate |
| no gated option cell at three nodes | that configuration was held out for the learner screen. `G39.*.tau3` keeps the option experimental |
| the option can be wider than it needs to be | at five visits reported coverage exceeds 0.99 even on unflagged contrasts |
| the default interval below its tail size is still the default | the option does not change the default. The five-node default rows stay red, with the measured numbers |
| there is no external comparator | no other implementation computes this variance |

## Scope of the checks

For continuous LTMLE, `variance='policy_weighted'` was conservative under plan p4, SE ratio 1.044
to 1.072, coverage 0.961 to 0.970, with the correct or the primary outcome learners and the oracle
hazard. Validated with an exact or known ratio. With a learned ratio the outcome model must be
consistent.

For in-sample SDR, `variance='policy_weighted'` was conservative under plan p4, SE ratio 1.042 to
1.084, coverage 0.964 to 0.972, with a UnitRangePseudo or LinearRegression first node. Validated
with an exact or known ratio. With a learned ratio the outcome model must be consistent. With the
default SuperLearner pseudo learner the option covers 0.967 (reported).

For two-node SDR, `variance='policy_weighted'` was calibrated, SE ratio 1.009 to 1.019, coverage
0.948 to 0.954. Validated with an exact or known ratio. With a learned ratio the outcome model
must be consistent.

For five-node LTMLE, `variance='policy_weighted'` was conservative, SE ratio 1.118 to 1.125,
coverage 0.974 to 0.982. Validated with an exact or known ratio. With a learned ratio the outcome
model must be consistent. With a learned classifier ratio, at submodel_alpha=0.99999,
mtp-policy-variance reads coverage 0.978 and SE ratio 1.128 to 1.134 (reported, not gated). These
read the normal interval. The reported interval of a contrast is longer and covers 0.996.

For five-node SDR, `variance='policy_weighted'` was conservative, SE ratio 1.113 to 1.120 (99%
intervals 1.086 to 1.148), coverage 0.981 to 0.982. Validated with an exact or known ratio. With a
learned ratio the outcome model must be consistent. With a learned classifier ratio it reads
coverage 0.976 to 0.979 and SE ratio 1.093 to 1.096 (reported, not gated). These read the normal
interval. The reported interval of a contrast is longer and covers 0.997.
