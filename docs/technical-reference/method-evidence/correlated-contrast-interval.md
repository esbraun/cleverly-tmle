# Correlated contrast interval

The [interval for a difference of bounded means](../inference.md#small-sample-scale)
passed all 107 checks on 88,000 fits at `d1459992`. The previous study at `d68f6ab2`
passed its primary checks and 15 property cells under a superseded rule.
The new run passed all 17 property cells. No fit failed. Seven fits of
`empty_side` withheld their intervals and counted as misses.

At `thin_tilt`, coverage was 0.9711. Its 99% interval of 0.9679 to 0.9741
lies below the 0.98 ceiling but above 0.95. The intervals are somewhat too long there.
The primary comparison covered in 0.95625 of fits.

## Several treatment decisions

For these contrasts the calibration checks omit the added variance. A flagged
contrast reads `experimental` and its reported interval is too long on average
at ordinary risks. There is no claim of calibrated length or coverage for flagged
fits. The [limits of the 1.3 threshold](../inference.md#small-sample-scale)
also apply to estimates selected by the absence of a flag.

| Law | Coverage without added variance | Reported coverage | Unflagged coverage | Required result |
| --- | ---: | ---: | ---: | --- |
| `two_stochastic` | 0.69175 | 1.00000 | No conditional check | Fail the first floor and pass the reported floor |
| `half_hidden` | 0.81275 | 0.99975 | 0.99958 | Fail the first floor and pass both reported and unflagged floors |
| `none_hidden` | 0.95900 | 0.97250 | 0.96485 | Pass the first and unflagged checks |
| `policy_pair` | 0.95475 | 0.95550 | 0.95518 | Pass the first and unflagged checks |

All four passed. The upper 99% limit on the share flagged at `none_hidden`
was 0.2931 against 0.45. The mean reported SE divided by the SE without
added variance was 1.1123 there and 1.0027 at `policy_pair`. The upper
99% limits cleared 1.25 and 1.10 respectively. The conditional checks
require at least 2,000 intervals and a 99% coverage lower limit of 0.92.
All four laws have separate reasons for experimental status.

## Conditional readings and interval checks

<!-- generated: intervals -->
The conditional estimates describe selected fits. A missing reading (n/a) has no applicable sample or limit. The two flagged columns give coverage before and after the addition.

| Contrast | Withheld or lost | Flagged share | Supported fits | SE / SD | SE / RMSE | Shift / SD | Below | Above | Flagged before | Flagged after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `primary` | 0 | 0 | 3993 | 0.9903 | 0.9902 | -0.0172 | 0.0203 | 0.0235 | n/a | n/a |
| `rare_tilt` | 0 | 0 | 3995 | 1.0015 | 1.0013 | 0.0237 | 0.0193 | 0.0230 | n/a | n/a |
| `rare_tilt_down` | 0 | 0 | 3099 | 1.0181 | 1.0149 | 0.0816 | 0.0261 | 0.0126 | n/a | n/a |
| `small_tilt` | 0 | 0 | 4000 | 0.9930 | 0.9931 | 0.0053 | 0.0283 | 0.0245 | n/a | n/a |
| `thin_tilt` | 0 | 0 | 19979 | 0.9951 | 0.9951 | 0.0021 | 0.0106 | 0.0181 | n/a | n/a |
| `subset_pair` | 0 | 0 | 4000 | 0.9696 | 0.9695 | 0.0216 | 0.0250 | 0.0160 | n/a | n/a |
| `hidden_side` | 0 | 0 | 4000 | 1.1068 | 1.1067 | 0.0195 | 0.000250 | 0.0013 | n/a | n/a |
| `graded_pair` | 0 | 0 | 4000 | 1.1073 | 1.1074 | -0.0080 | 0 | 0.0010 | n/a | n/a |
| `empty_side` | 7 | 0 | 3993 | 1.0482 | 1.0473 | 0.0445 | 0.000250 | 0.0015 | n/a | n/a |
| `low_correlation` | 0 | 0 | 3152 | 1.1596 | 1.1336 | -0.2160 | 0.000317 | 0.0019 | n/a | n/a |
| `policy_pair` | 0 | 0.0073 | 0 | n/a | n/a | n/a | n/a | n/a | 0.8966 | 1 |
| `static_pair` | 0 | 0 | 4000 | 0.9758 | 0.9757 | 0.0196 | 0.0267 | 0.0295 | n/a | n/a |
| `two_parts` | 0 | 0 | 3844 | 1.5113 | 1.5107 | -0.0321 | 0 | 0.0039 | n/a | n/a |
| `tied_parts` | 0 | 0 | 4000 | 1.7359 | 1.7359 | 0.0152 | 0 | 0.0013 | n/a | n/a |
| `two_ways` | 0 | 0 | 4000 | 0.9998 | 0.9998 | 0.0110 | 0.0265 | 0.0232 | n/a | n/a |
| `two_stochastic` | 0 | 0.9950 | 0 | n/a | n/a | n/a | n/a | n/a | 0.6902 | 1 |
| `half_hidden` | 0 | 0.4015 | 0 | n/a | n/a | n/a | n/a | n/a | 0.5342 | 1 |
| `none_hidden` | 0 | 0.2745 | 0 | n/a | n/a | n/a | n/a | n/a | 0.9435 | 0.9927 |

The count is the size of a selected subset or the number checked against the independent calculation of the variance parts. The parts value counts matches. Bounds use 99% confidence.

| Cell | Check | Value | Count | Lower | Upper | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `primary` | parts | 200 | 200 | n/a | n/a | pass |
| `rare_tilt` | parts | 200 | 200 | n/a | n/a | pass |
| `rare_tilt_down` | parts | 200 | 200 | n/a | n/a | pass |
| `small_tilt` | length | 1.8668 | n/a | n/a | n/a | pass |
| `small_tilt` | parts | 200 | 200 | n/a | n/a | pass |
| `thin_tilt` | parts | 200 | 200 | n/a | n/a | pass |
| `subset_pair` | parts | 200 | 200 | n/a | n/a | pass |
| `hidden_side` | length | 1.3991 | n/a | n/a | n/a | pass |
| `hidden_side` | parts | 200 | 200 | n/a | n/a | pass |
| `graded_pair` | parts | 200 | 200 | n/a | n/a | pass |
| `empty_side` | parts | 200 | 200 | n/a | n/a | pass |
| `low_correlation` | parts | 200 | 200 | n/a | n/a | pass |
| `policy_pair` | reported | 0.9555 | n/a | 0.9464 | n/a | descriptive |
| `policy_pair` | length | 1.0027 | n/a | n/a | 1.0040 | pass |
| `policy_pair` | unflagged | 0.9552 | 3971 | 0.9460 | n/a | pass |
| `policy_pair` | parts | 200 | 200 | n/a | n/a | pass |
| `static_pair` | parts | 200 | 200 | n/a | n/a | pass |
| `two_parts` | parts | 200 | 200 | n/a | n/a | pass |
| `tied_parts` | parts | 200 | 200 | n/a | n/a | pass |
| `two_ways` | length | 1.0180 | n/a | n/a | n/a | pass |
| `two_ways` | parts | 200 | 200 | n/a | n/a | pass |
| `two_stochastic` | reported | 1 | n/a | 0.9987 | n/a | pass |
| `two_stochastic` | parts | 200 | 200 | n/a | n/a | pass |
| `half_hidden` | reported | 0.9998 | n/a | 0.9981 | n/a | pass |
| `half_hidden` | unflagged | 0.9996 | 2394 | 0.9969 | n/a | pass |
| `half_hidden` | parts | 200 | 200 | n/a | n/a | pass |
| `none_hidden` | flag share | 0.2745 | n/a | n/a | 0.2931 | pass |
| `none_hidden` | reported | 0.9725 | n/a | 0.9651 | n/a | descriptive |
| `none_hidden` | length | 1.1123 | n/a | n/a | 1.1200 | pass |
| `none_hidden` | unflagged | 0.9649 | 2902 | 0.9551 | n/a | pass |
| `none_hidden` | parts | 200 | 200 | n/a | n/a | pass |
<!-- /generated -->

## Design

The primary law compares a doubling of treatment odds
with the known natural course. The two risks are 0.045 and 0.0045, with treatment
probability 0.5. A second independent stream repeats that comparison.

Each cell has 4,000 replicates except `thin_tilt`, which has 20,000. Lost and withheld fits miss coverage.
Each lost fit also counts against each tail separately and cannot help a
control fail. More than 1% failed fits fails a cell. A withheld interval
stays in the rows and does not count toward that limit. Every kept fit in
a cell with a control must use the skew-widened $t$.

The 99% Clopper-Pearson interval for coverage must lie within [0.92, 0.98].
Each tail's 99% lower limit must be at most 0.040. The six single-decision cells designed to
expose hidden variance require only the coverage floor, since widening can be
conservative by design. On those draws the interval without the supplement must
fail the floor. The low-correlation cell also checks MOVER. The two-node
stochastic cell checks summing plain residual squares across groups.

The remaining comparisons test the direction of the skew correction, excess
length under small changes in odds and the cost of widening when policies
differ on few rows. The hidden-side and two-direction cells limit the mean
of the per-fit length ratios to 1.5 and 1.03, respectively. Each ratio
divides the reported length by the length without the supplement.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rare outcome with known treatment probability 0.5 | `difference` | Risk under doubled treatment odds minus natural risk | `cleverly` | -0.000046 to 0.000020 | 0.9563 | 0.9900 | pass |
<!-- /generated -->

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `contrast_interval` | `empty_side` | positive | Few followers on one side | Coverage clears 0.92 and fails that floor without added variance. | floor 0.9933, none 0.4476 | pass |
| `contrast_interval` | `graded_pair` | positive | Static treatment against a graded rule | Coverage clears 0.92 and fails that floor without added variance. | floor 0.9969, none 0.8440 | pass |
| `contrast_interval` | `half_hidden` | control | Two stochastic decisions with partially hidden variance | Without added variance the lower bound falls below 0.92. Reported coverage clears the floor. | floor 0.7964 | pass |
| `contrast_interval` | `hidden_side` | positive | Rare outcomes on the differing subset | Coverage clears 0.92 and fails that floor without added variance. Mean length factor at most 1.5 | floor 0.9961, none 0.8367, length 1.3991 | pass |
| `contrast_interval` | `low_correlation` | positive | Known policy against a rule at low correlation | Coverage clears 0.92 and fails that floor without added variance. MOVER also fails the floor | floor 0.9950, none 0.9078, mover 0.8630 | pass |
| `contrast_interval` | `none_hidden` | positive | Three stochastic decisions without hidden variance | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. | floor 0.9502, ceiling 0.9667, below 0.0143, above 0.0160 | pass |
| `contrast_interval` | `policy_pair` | positive | Static and dynamic regimens at two visits | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. | floor 0.9456, ceiling 0.9628, below 0.0135, above 0.0206 | pass |
| `contrast_interval` | `rare_tilt` | positive | Double treatment odds, independent repeat | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. MOVER misses below too often | floor 0.9489, ceiling 0.9655, below 0.0141, above 0.0173, mover 0.1264 | pass |
| `contrast_interval` | `rare_tilt_down` | positive | Halve treatment odds | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. MOVER misses above too often | floor 0.9516, ceiling 0.9678, below 0.0189, above 0.0105, mover 0.0698 | pass |
| `contrast_interval` | `small_tilt` | positive | Multiply treatment odds by 1.05 | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. Mean MOVER length exceeds 1.5 times mean length | floor 0.9375, ceiling 0.9559, below 0.0219, above 0.0186, length 1.8668 | pass |
| `contrast_interval` | `static_pair` | positive | Static arms with correlated means | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. | floor 0.9337, ceiling 0.9527, below 0.0206, above 0.0230 | pass |
| `contrast_interval` | `subset_pair` | positive | Rules differing on a tenth of the population | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. | floor 0.9502, ceiling 0.9667, below 0.0191, above 0.0113 | pass |
| `contrast_interval` | `thin_tilt` | positive | Multiply odds by 1.25 at treatment probability 0.05 | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. Paired upper miss gains over Wald and reversed skew exceed 0.015 and 0.010 | floor 0.9679, ceiling 0.9741, below 0.0089, above 0.0159, wald above 0.0307, reverse above 0.0223 | pass |
| `contrast_interval` | `tied_parts` | positive | Equal treatment chances with distinct risks | Coverage clears 0.92 and fails that floor without added variance. | floor 0.9965, none 0.7391 | pass |
| `contrast_interval` | `two_parts` | positive | Two groups with unequal treatment chances | Coverage clears 0.92 and fails that floor without added variance. | floor 0.9926, none 0.8550 | pass |
| `contrast_interval` | `two_stochastic` | control | Stochastic regimens differing at both visits | Without added variance the lower bound falls below 0.92. Reported coverage clears the floor. Plain squares also fail | floor 0.6726, plain 0.6817 | pass |
| `contrast_interval` | `two_ways` | positive | Rules differing in both directions | Coverage interval within [0.92, 0.98] and both tail lower limits at most 0.04. Mean length factor at most 1.03 | floor 0.9407, ceiling 0.9587, below 0.0204, above 0.0176, length 1.0180 | pass |
<!-- /generated -->

## Measured values and declared margins

The table includes the framework defaults. Only the checks described above
decide this study. In particular, it has no power or rate experiment.

| quantity | value | source |
| --- | --- | --- |
| `max_standardized_bias` | 0.0159 | absolute standardized primary bias |
| `min_coverage` | 0.9563 | primary coverage |
| `independent_tests_total` | 1 | reported primary comparison |
| `replicates` | 4000 | primary fits |
| `n` | 4000 | subjects per primary fit |
| `property_cells_passed` | 17 | cells passing |
| `property_cells_total` | 17 | cells with a verdict |
| `properties[contrast_interval/thin_tilt]:coverage_ci_lower` | 0.9679 | lower coverage limit |
| `properties[contrast_interval/thin_tilt]:coverage_ci_upper` | 0.9741 | upper coverage limit |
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
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 40 | the same bound, in primary replications |

## Limitations

Under the earlier bound, among the `subset_pair` draws with a constant treatment level whose differences
retain intervals, only **21 of 26** covered. In 25,000 fresh draws, 149 of 175
such intervals covered (0.851). All 26 misses were on one side and accounted
for 0.1% of all draws. Coverage over the whole law does not guarantee coverage
conditional on observing a constant level.

**Recorded before** the [constant-level check](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md).
The earlier check withheld the previously covering `policy_pair` interval on
draw 1955 because the increase fell below the cutoff. The
[full level calculation](../inference.md#a-difference-with-a-constant-treatment-level)
removes that cutoff for affected pairs and gives this interval back.

The 1,953 registered pairs that the change could reach were fitted again with the
new calculation. None lost its interval and none got a shorter one. All 107
checks hold with the new rows in place. In `half_hidden` the 828 affected intervals
became 1.71 times as long at the median, because the plans already part at the
first visit and both allowances are paid. The `policy_pair` interval that came back
is 23% longer than the one in the recorded run, [0.0253, 0.0629] in place of
[0.0287, 0.0592]. No other interval grew by more than 1%. The table above
keeps the recorded run.

A separate two-visit example shows what the earlier calculation missed. Among
2,400 people, both plans give positive probability to the same eight
followers with no events at the last treatment level. At the first visit the
plans assign treatment with probabilities .999 and .001 in the relevant
group. At the second they use 1 and .5. With balanced treatment assignments
the shared prefix contributes .002 to the coefficient on each row. The
difference actually uses 3.994 on four and −1.994 on four.

The earlier groups contain both outcomes, so their cuts add nothing. The final group
alone missed most of the variation these eight rows can hide. The full
group now uses all eight absolute coefficients, counting the set once.

A similar gap can arise for an [adaptive difference](../adaptive-iptw.md#validation)
when the policy probabilities agree but the targeted mechanisms differ. This example
is outside the registered cells. Check treatment histories even when the
difference has an interval.

These simulations do not establish calibration for weights, clustering,
missing outcomes, cross-fitting or flexible nuisance learners.
The rows retain the support label. In design checks, every fit of
`policy_pair` and `two_stochastic` read `experimental`, as did about 25%
of `rare_tilt_down` and 23% of `low_correlation`. Coverage on those laws
does not establish support for the route.

Unit tests and design pilots supply the evidence for ordering by the
probability before bounding and for the second set of cuts, which orders
followers by full path weight. The study cells do not isolate those two
parts of the rule.

The targets are analytic except for the dynamic regimen, evaluated by quadrature.
No canonical implementation is compared. No independent implementation of
this interval for a TMLE curve is known.

## Reproduction

Run `python -m tests.canonical.correlated_contrast_interval.regenerate DIR --shard J`
for each J from 0 to 7. Replace `--shard J` with `--collect` to read all shards.
