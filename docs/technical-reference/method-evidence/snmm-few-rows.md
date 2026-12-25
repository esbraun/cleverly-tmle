# Structural nested mean model with few deciding rows

This study checks the 95% intervals of {class}`~cleverly.longitudinal.StructuralNestedMean` where few
rows, or few events, decide an estimate. A fit can hold 2,000 rows while a blip coefficient rests on
the 6 to 40 that take a rare treatment level. Each estimate then reads a Student $t$ sized by
[the rows that decide it](../structural-dynamic-effects.md#deciding-rows-and-clusters), on a curve
whose [leverage correction](../structural-dynamic-effects.md#the-leverage-correction) allows for
unequal weights. It reports no interval where fewer than 3
rows decide it, or where the outcomes of those rows
[cannot show its variance](../structural-dynamic-effects.md#rare-events-and-constant-cells). At equal
weights the second case is that those rows hold one outcome value.

The study asks two questions. Does an interval that is shown cover? And is an estimate withheld
exactly where the outcome never varies in its deciding rows? No canonical implementation is compared.
EconML `DynamicDML` reports a sandwich variance without a leverage correction, and the zero-row
equivalence artifact records the absence.

## What was tested

Every sample has 2,000 rows and every fit uses `GLM` learners, five folds and one split. A2 is balanced
where A1 = 0. Where A1 = 1 it takes one level except in the *thin rows*, which are chosen before the
outcome is drawn. `saturated` and `silent_dose` randomize both treatments, and the thin rows of
`silent_dose` are its high doses. A *kept fit* is a sample whose fit returns and shows the interval of every estimate
the cell reads. Samples are redrawn until one is kept, so coverage is conditional on that event.

| cell | outcome | thin rows | kept fits | gated |
| --- | --- | --- | --- | --- |
| `rare0`, `rare1`, `r04b` | continuous, the laws of the [near-floor study](snmm-near-floor.md) | 6 or more | 30,000 each | coverage, SE ratio, control |
| `binary0`, `binary1` | binary, risk 0.3 to 0.75 | 22 | 60,000 each | coverage, SE ratio |
| `weighted34` | continuous, lognormal weights with log SD 0.5 | 34 | 30,000 | coverage, SE ratio |
| `weighted12` | continuous, log SD 1 | 12 | 20,000 | coverage from below, SE ratio, control on the blip of A1 |
| `silent0`, `silent1` | binary, risk 0.05 to 0.14 | 12 | 10,000 each | coverage from below, decision, control |
| `silent40` | binary, risk 0.02 to 0.065 | 40 | 10,000 | as `silent0` |
| `silent_dose` | binary, a dose of 0.9 to 1.1 in the thin rows and at most 0.02 elsewhere | 12 | 10,000 | as `silent0` |
| `silent_continuous` | a cost that is positive with chance 0.1 | 12 | 10,000 | decision |
| `saturated` | binary, risk 0.02 to 0.03, eight coefficients of three binary modifiers | none | 10,000 | none |
| `weighted_binary` | binary, risk 0.3 to 0.75, log SD 1 | 30 | 10,000 | none |
| `weighted_events` | binary, risk 0.1 to 0.235, log SD 1 | 20 | 10,000 | none |
| `skewed` | centred exponential noise | 12 | 10,000 | none |

| gate | rule |
| --- | --- |
| coverage | the exact 99% interval lies inside [0.94, 0.97]. Where the interval is expected to cover too much (`weighted12` and the silent cells), its lower end is at least 0.94 |
| SE ratio | the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies inside [0.93, 1.07] |
| decision | over every sample whose fit returned, the estimate is withheld if and only if the thin rows hold one outcome value |
| cases | at least 5% of those samples hold one outcome value, and at least 5% do not |
| control | the 99% upper limit of the control's coverage lies below 0.95, and its value below that of the reported interval |
| refusals | at most 1% of the attempts refuse for a reason the study does not name |

The *control* on `rare0`, `rare1` and `r04b` is the same fit without the leverage correction. On the blip
of A1 of `weighted12`, and on `silent0`, `silent1`, `silent40` and `silent_dose`, it is the interval that
`cleverly` reported before this rule, read on the first
sample whose fit returned, whether or not the rule withholds it.

The verdicts are in
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_few_rows/gates.csv).
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_few_rows/attempts.csv)
holds what the kept fits leave out, by reason.
[`decisions.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_few_rows/decisions.csv)
holds what the rule did on every sample whose fit returned.

## What the gates cannot see

- **The control of a silent cell tests the withholding alone.** It fails through the samples with one
  outcome value. On the others the earlier interval covers as much as the reported one.
- **Only `weighted12` can tell the Student $t$ of the deciding rows from the earlier reference**, a $t$ at the
  degrees of freedom of the curve. The earlier interval covers 0.947 to 0.950 on the laws of `rare0`,
  `rare1` and `r04b` ([near-floor study](snmm-near-floor.md)) and 0.945 to 0.955 on the other three
  calibrated laws, so it would pass the coverage gate there too. The control of `weighted12` changes the
  leverage correction and the reference together, so it cannot tell which one repairs the coverage.
- **The coverage of a silent cell is that of its shown intervals.** A kept fit has an event in the thin
  rows, and that moves the mean of the estimate by 0.14 to 0.67 of its standard deviation. It says
  nothing about the samples that were withheld.

## Accuracy against known truth

The primary phase reads the six calibrated laws on their own seeds. It adds a check of the bias, and its
coverage floor of 0.90 is weaker than the gates below.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0016 to 0.0107 | 0.9535 | 1.0222 | pass |
| binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0107 to 0.0016 | 0.9560 | 1.0370 | pass |
| binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0040 to 0.0076 | 0.9465 | 0.9673 | pass |
| binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0023 to 0.0096 | 0.9420 | 0.9701 | pass |
| continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0242 to 0.0222 | 0.9645 | 0.9700 | pass |
| continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0227 to 0.0238 | 0.9650 | 0.9695 | pass |
| continuous outcome, A2 = 0 on six or more rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0340 to 0.0146 | 0.9560 | 0.9364 | pass |
| continuous outcome, A2 = 0 on six or more rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0135 to 0.0350 | 0.9600 | 0.9370 | pass |
| continuous outcome, A2 = 1 on six or more rows where A1 = 1, n = 2,000 | `ate_regimen[a vs n]` | difference in counterfactual means, treat at both nodes against treat at neither | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0286 to 0.0189 | 0.9540 | 0.9579 | pass |
| continuous outcome, A2 = 1 on six or more rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0297 to 0.0182 | 0.9560 | 0.9503 | pass |
| continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where A1 = 1, n = 2,000 | `blip[A1:1:intercept]` | blip of treatment A1 at level 1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0085 to 0.0155 | 0.9620 | 0.9867 | pass |
| continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where A1 = 1, n = 2,000 | `blip[A2:1:A1]` | blip of treatment A2 at level 1, coefficient of A1 | `cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split | -0.0132 to 0.0110 | 0.9580 | 0.9740 | pass |
<!-- /generated -->

## Theory properties

The SE ratio printed here divides the mean SE by the SD. On a few degrees of freedom it reads below
the gated root-mean-square ratio, because the mean of a square root is below the root of the mean.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `few_rows_calibration` | `binary0__first__former` | diagnostic | binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1, n = 2,000; the blip of A1: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9424 to 0.9472, mean-SE ratio 0.9928 | reported |
| `few_rows_calibration` | `binary0__first__shipped` | positive | binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9443 to 0.9491, mean-SE ratio 0.9928 | pass |
| `few_rows_calibration` | `binary0__modifier__former` | diagnostic | binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9423 to 0.9471, mean-SE ratio 0.9946 | reported |
| `few_rows_calibration` | `binary0__modifier__shipped` | positive | binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9440 to 0.9488, mean-SE ratio 0.9947 | pass |
| `few_rows_calibration` | `binary1__contrast__former` | diagnostic | binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1, n = 2,000; the always against never contrast: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9463 to 0.9510, mean-SE ratio 0.9892 | reported |
| `few_rows_calibration` | `binary1__contrast__shipped` | positive | binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9490 to 0.9535, mean-SE ratio 0.9925 | pass |
| `few_rows_calibration` | `binary1__modifier__former` | diagnostic | binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9456 to 0.9503, mean-SE ratio 0.9920 | reported |
| `few_rows_calibration` | `binary1__modifier__shipped` | positive | binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9482 to 0.9528, mean-SE ratio 0.9953 | pass |
| `few_rows_calibration` | `r04b__first__shipped` | positive | continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9544 to 0.9604, mean-SE ratio 0.9548 | pass |
| `few_rows_calibration` | `r04b__first__uncorrected` | control | continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the blip of A1: the same fits without the leverage correction | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9296 to 0.9371, mean-SE ratio 0.8775 | pass |
| `few_rows_calibration` | `r04b__modifier__shipped` | positive | continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9548 to 0.9608, mean-SE ratio 0.9544 | pass |
| `few_rows_calibration` | `r04b__modifier__uncorrected` | control | continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits without the leverage correction | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9296 to 0.9371, mean-SE ratio 0.8776 | pass |
| `few_rows_calibration` | `rare0__first__shipped` | positive | continuous outcome, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9573 to 0.9631, mean-SE ratio 0.9657 | pass |
| `few_rows_calibration` | `rare0__first__uncorrected` | control | continuous outcome, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the blip of A1: the same fits without the leverage correction | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9327 to 0.9400, mean-SE ratio 0.8872 | pass |
| `few_rows_calibration` | `rare0__modifier__shipped` | positive | continuous outcome, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9567 to 0.9625, mean-SE ratio 0.9661 | pass |
| `few_rows_calibration` | `rare0__modifier__uncorrected` | control | continuous outcome, A2 = 0 on six or more rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits without the leverage correction | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9324 to 0.9397, mean-SE ratio 0.8874 | pass |
| `few_rows_calibration` | `rare1__contrast__shipped` | positive | continuous outcome, A2 = 1 on six or more rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9571 to 0.9630, mean-SE ratio 0.9603 | pass |
| `few_rows_calibration` | `rare1__contrast__uncorrected` | control | continuous outcome, A2 = 1 on six or more rows where A1 = 1, n = 2,000; the always against never contrast: the same fits without the leverage correction | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9327 to 0.9400, mean-SE ratio 0.8826 | pass |
| `few_rows_calibration` | `rare1__modifier__shipped` | positive | continuous outcome, A2 = 1 on six or more rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9572 to 0.9631, mean-SE ratio 0.9573 | pass |
| `few_rows_calibration` | `rare1__modifier__uncorrected` | control | continuous outcome, A2 = 1 on six or more rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the same fits without the leverage correction | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9325 to 0.9398, mean-SE ratio 0.8798 | pass |
| `few_rows_calibration` | `saturated__contrast__former` | diagnostic | binary outcome with risk 0.02 to 0.03, eight coefficients of three binary modifiers in the blip of A2, n = 2,000; the always against never contrast: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9457 to 0.9569, mean-SE ratio 0.9933 | reported |
| `few_rows_calibration` | `saturated__contrast__shipped` | diagnostic | binary outcome with risk 0.02 to 0.03, eight coefficients of three binary modifiers in the blip of A2, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9547 to 0.9649, mean-SE ratio 1.0368 | reported |
| `few_rows_calibration` | `silent0__first__former` | control | binary outcome with risk 0.05 to 0.14, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the blip of A1: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.6430 to 0.6676, mean-SE ratio 0.8546 | pass |
| `few_rows_calibration` | `silent0__first__shipped` | positive | binary outcome with risk 0.05 to 0.14, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9963 to 0.9988, mean-SE ratio 1.5038 | pass |
| `few_rows_calibration` | `silent0__modifier__former` | control | binary outcome with risk 0.05 to 0.14, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.6472 to 0.6717, mean-SE ratio 0.8749 | pass |
| `few_rows_calibration` | `silent0__modifier__shipped` | positive | binary outcome with risk 0.05 to 0.14, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9965 to 0.9990, mean-SE ratio 1.4911 | pass |
| `few_rows_calibration` | `silent1__contrast__former` | control | binary outcome with risk 0.05 to 0.14, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the always against never contrast: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.8088 to 0.8287, mean-SE ratio 0.9165 | pass |
| `few_rows_calibration` | `silent1__contrast__shipped` | positive | binary outcome with risk 0.05 to 0.14, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9963 to 0.9988, mean-SE ratio 1.2693 | pass |
| `few_rows_calibration` | `silent1__modifier__former` | control | binary outcome with risk 0.05 to 0.14, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.8083 to 0.8282, mean-SE ratio 0.9221 | pass |
| `few_rows_calibration` | `silent1__modifier__shipped` | positive | binary outcome with risk 0.05 to 0.14, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9963 to 0.9988, mean-SE ratio 1.2610 | pass |
| `few_rows_calibration` | `silent40__contrast__former` | control | binary outcome with risk 0.02 to 0.065, A2 = 1 on 40 rows where A1 = 1, n = 2,000; the always against never contrast: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9134 to 0.9274, mean-SE ratio 0.9533 | pass |
| `few_rows_calibration` | `silent40__contrast__shipped` | positive | binary outcome with risk 0.02 to 0.065, A2 = 1 on 40 rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9967 to 0.9990, mean-SE ratio 1.1052 | pass |
| `few_rows_calibration` | `silent40__modifier__former` | control | binary outcome with risk 0.02 to 0.065, A2 = 1 on 40 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9120 to 0.9262, mean-SE ratio 0.9550 | pass |
| `few_rows_calibration` | `silent40__modifier__shipped` | positive | binary outcome with risk 0.02 to 0.065, A2 = 1 on 40 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9947 to 0.9978, mean-SE ratio 1.0911 | pass |
| `few_rows_calibration` | `silent_continuous__feature__former` | diagnostic | a cost that is positive with chance 0.1, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the coefficient of L2 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9602 to 0.9697, mean-SE ratio 0.9744 | reported |
| `few_rows_calibration` | `silent_continuous__feature__shipped` | diagnostic | a cost that is positive with chance 0.1, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the coefficient of L2 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9604 to 0.9699, mean-SE ratio 0.9771 | reported |
| `few_rows_calibration` | `silent_continuous__modifier__former` | diagnostic | a cost that is positive with chance 0.1, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.6762 to 0.7002, mean-SE ratio 0.7445 | reported |
| `few_rows_calibration` | `silent_continuous__modifier__shipped` | positive | a cost that is positive with chance 0.1, A2 = 1 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.8987 to 0.9138, mean-SE ratio 0.9195 | pass |
| `few_rows_calibration` | `silent_dose__dose__former` | control | binary outcome with risk 0.05 + 0.05 dose, a dose of 0.9 to 1.1 on 12 rows and at most 0.02 on the others, n = 2,000; the blip of a dose of A2: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.7042 to 0.7276, mean-SE ratio 0.8628 | pass |
| `few_rows_calibration` | `silent_dose__dose__shipped` | positive | binary outcome with risk 0.05 + 0.05 dose, a dose of 0.9 to 1.1 on 12 rows and at most 0.02 on the others, n = 2,000; the blip of a dose of A2: the reported interval | the 99% lower limit of coverage at 0.94 or more; over every returned sample, withheld exactly where the deciding rows hold one outcome value, with at least 5% of the samples of each kind; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9962 to 0.9987, mean-SE ratio 1.4153 | pass |
| `few_rows_calibration` | `skewed__first__former` | diagnostic | centred exponential noise, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the blip of A1: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9254 to 0.9384, mean-SE ratio 0.9292 | reported |
| `few_rows_calibration` | `skewed__first__shipped` | diagnostic | centred exponential noise, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9273 to 0.9402, mean-SE ratio 0.9292 | reported |
| `few_rows_calibration` | `skewed__modifier__former` | diagnostic | centred exponential noise, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9256 to 0.9386, mean-SE ratio 0.9285 | reported |
| `few_rows_calibration` | `skewed__modifier__shipped` | diagnostic | centred exponential noise, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9280 to 0.9408, mean-SE ratio 0.9285 | reported |
| `few_rows_calibration` | `weighted12__first__former` | control | continuous outcome, lognormal weights with log SD 1, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the blip of A1: the interval before the rule, on the first sample that a fit returned | control: the 99% upper limit of coverage below 0.95, and its value below that of the reported interval | coverage 0.9300 to 0.9391, mean-SE ratio 0.9083 | pass |
| `few_rows_calibration` | `weighted12__first__shipped` | positive | continuous outcome, lognormal weights with log SD 1, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | the 99% lower limit of coverage at 0.94 or more; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9726 to 0.9783, mean-SE ratio 0.9376 | pass |
| `few_rows_calibration` | `weighted12__modifier__former` | diagnostic | continuous outcome, lognormal weights with log SD 1, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9305 to 0.9396, mean-SE ratio 0.9059 | reported |
| `few_rows_calibration` | `weighted12__modifier__shipped` | positive | continuous outcome, lognormal weights with log SD 1, A2 = 0 on 12 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | the 99% lower limit of coverage at 0.94 or more; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9737 to 0.9793, mean-SE ratio 0.9355 | pass |
| `few_rows_calibration` | `weighted34__first__former` | diagnostic | continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where A1 = 1, n = 2,000; the blip of A1: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9523 to 0.9584, mean-SE ratio 0.9810 | reported |
| `few_rows_calibration` | `weighted34__first__shipped` | positive | continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where A1 = 1, n = 2,000; the blip of A1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9566 to 0.9625, mean-SE ratio 0.9847 | pass |
| `few_rows_calibration` | `weighted34__modifier__former` | diagnostic | continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9503 to 0.9566, mean-SE ratio 0.9810 | reported |
| `few_rows_calibration` | `weighted34__modifier__shipped` | positive | continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts refused for a reason the study does not name | coverage 0.9551 to 0.9611, mean-SE ratio 0.9846 | pass |
| `few_rows_calibration` | `weighted_binary__first__former` | diagnostic | `binary0` with 30 rows at A2 = 0 and lognormal weights with log SD 1, n = 2,000; the blip of A1: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9139 to 0.9279, mean-SE ratio 0.9440 | reported |
| `few_rows_calibration` | `weighted_binary__first__shipped` | diagnostic | `binary0` with 30 rows at A2 = 0 and lognormal weights with log SD 1, n = 2,000; the blip of A1: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9574 to 0.9673, mean-SE ratio 1.0383 | reported |
| `few_rows_calibration` | `weighted_binary__modifier__former` | diagnostic | `binary0` with 30 rows at A2 = 0 and lognormal weights with log SD 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.9173 to 0.9311, mean-SE ratio 0.9456 | reported |
| `few_rows_calibration` | `weighted_binary__modifier__shipped` | diagnostic | `binary0` with 30 rows at A2 = 0 and lognormal weights with log SD 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9554 to 0.9655, mean-SE ratio 1.0311 | reported |
| `few_rows_calibration` | `weighted_events__contrast__former` | diagnostic | binary outcome with risk 0.1 to 0.235, lognormal weights with log SD 1, A2 = 1 on 20 rows where A1 = 1, n = 2,000; the always against never contrast: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.8466 to 0.8648, mean-SE ratio 0.8816 | reported |
| `few_rows_calibration` | `weighted_events__contrast__shipped` | diagnostic | binary outcome with risk 0.1 to 0.235, lognormal weights with log SD 1, A2 = 1 on 20 rows where A1 = 1, n = 2,000; the always against never contrast: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9894 to 0.9941, mean-SE ratio 1.2733 | reported |
| `few_rows_calibration` | `weighted_events__modifier__former` | diagnostic | binary outcome with risk 0.1 to 0.235, lognormal weights with log SD 1, A2 = 1 on 20 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the interval before the rule, on the first sample that a fit returned | none. The row is a diagnostic and states no verdict | coverage 0.8550 to 0.8728, mean-SE ratio 0.8913 | reported |
| `few_rows_calibration` | `weighted_events__modifier__shipped` | diagnostic | binary outcome with risk 0.1 to 0.235, lognormal weights with log SD 1, A2 = 1 on 20 rows where A1 = 1, n = 2,000; the coefficient of A1 in the blip of A2: the reported interval | none. The row is a diagnostic and states no verdict | coverage 0.9895 to 0.9942, mean-SE ratio 1.2701 | reported |
<!-- /generated -->

## Result

All 87 gates pass. On the six laws with a two-sided coverage gate the thin estimates cover 0.9465 to 0.9603, with a
root-mean-square SE of 0.994 to 1.011 of the SD. On `rare0`, `rare1` and `r04b` the same fits without the
leverage correction cover 0.9334 to 0.9364, and each control fails as declared. A median of 6.4
to 6.5 rows decides an estimate there, and the count is never below 6.3.

**Unequal weights.** On `weighted12` a median of 4.8 rows decides an estimate. The interval covers 0.9756
and 0.9766 with the right root-mean-square SE, so it is wide because the weights leave few degrees of
freedom. The earlier interval covers 0.9346 on the blip of A1. On `weighted34` the count straddles 24, and
59% to 61% of the estimates carry the `sparse_arm_plugin` label. The estimates without it cover 0.9590 and
0.9566, and those with it 0.9601 and 0.9591.

**Rare events.** No estimate with a decision gate was withheld or shown wrongly, over 66,008 samples
whose fit returned. The thin rows held one outcome value in 34% of them on `silent0`, 18% on `silent1`,
7.7% on `silent40` and 28% on `silent_dose`. The interval before this rule showed those samples, and it
covers 0.6554 to 0.9206. The intervals that are shown now cover 0.9965 to 0.9981, more than they claim.
On `silent1`, 20% of the samples with one outcome value were refused by a learner and never reached the
rule (`share_constant_refused` in `decisions.csv`).

**Zero-inflated costs.** On `silent_continuous` every decision is right, and the shown modifier still covers
only 0.9064. The cost is skewed, 12 rows decide the blip, and a sample is kept only when one of them has a
cost. The feature blip rests on many rows and covers 0.9654.

Four more cells carry no gate:

- **Saturated modifiers.** On `saturated` the average effect of A2 lost its interval in 20% of the
  samples and took the label in 39%. The shown intervals cover 0.9600. The earlier interval covers
  0.9515 over all samples, and 0.9185 on those that are now withheld.
- **Weights and a common binary outcome.** On `weighted_binary` the shown intervals cover 0.9626 and
  0.9607, where the earlier interval covers 0.9211 and 0.9244. Between 8% and 12% of the estimates are
  withheld.
- **Weights and rarer events.** On `weighted_events` 38% to 42% of the estimates are withheld, and the rest
  cover 0.99. The earlier interval covers 0.8559 and 0.8641. On both laws almost no withheld sample holds
  one outcome value: a few heavy rows carry the variance. No gate checks the decision under weights.
- **Skewed noise.** Coverage is 0.9340 and 0.9346 on `skewed`. The $t$ assumes noise that is roughly normal
  when few rows decide.

`rare1` kept 40% of its attempts. A learner refused the others, because a training fold separated the rare
level, so its coverage describes the samples on which the default `GLM` returns. `weighted12` kept 77%: the
floor on the information in a cell refused 20%, and 3% were withheld.

## Fitting failures

No fit failed for a reason outside the declared refusals.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.0424 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9420 | lowest measured primary coverage |
| `independent_tests_total` | 12 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 12 | of those, passing |
| `property_cells_total` | 36 | property cells with a verdict |
| `property_cells_passed` | 36 | of those, passing |
| `property_cells_reported` | 24 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[few_rows_calibration/binary0__first__shipped]:coverage` | 0.9467 | `binary0`, blip of A1, coverage |
| `properties[few_rows_calibration/binary0__modifier__shipped]:coverage` | 0.9465 | `binary0`, modifier, coverage |
| `properties[few_rows_calibration/binary1__contrast__shipped]:coverage` | 0.9513 | `binary1`, always against never, coverage |
| `properties[few_rows_calibration/binary1__modifier__shipped]:coverage` | 0.9506 | `binary1`, modifier, coverage |
| `properties[few_rows_calibration/r04b__first__shipped]:coverage` | 0.9575 | `r04b`, blip of A1, coverage |
| `properties[few_rows_calibration/r04b__modifier__shipped]:coverage` | 0.9578 | `r04b`, modifier, coverage |
| `properties[few_rows_calibration/rare0__first__shipped]:coverage` | 0.9603 | `rare0`, blip of A1, coverage |
| `properties[few_rows_calibration/rare0__modifier__shipped]:coverage` | 0.9597 | `rare0`, modifier, coverage |
| `properties[few_rows_calibration/rare1__contrast__shipped]:coverage` | 0.9601 | `rare1`, always against never, coverage |
| `properties[few_rows_calibration/rare1__modifier__shipped]:coverage` | 0.9602 | `rare1`, modifier, coverage |
| `properties[few_rows_calibration/saturated__contrast__shipped]:coverage` | 0.9600 | `saturated`, always against never, coverage, reported |
| `properties[few_rows_calibration/silent0__first__shipped]:coverage` | 0.9978 | `silent0`, blip of A1, coverage |
| `properties[few_rows_calibration/silent0__modifier__shipped]:coverage` | 0.9980 | `silent0`, modifier, coverage |
| `properties[few_rows_calibration/silent1__contrast__shipped]:coverage` | 0.9978 | `silent1`, always against never, coverage |
| `properties[few_rows_calibration/silent1__modifier__shipped]:coverage` | 0.9978 | `silent1`, modifier, coverage |
| `properties[few_rows_calibration/silent40__contrast__shipped]:coverage` | 0.9981 | `silent40`, always against never, coverage |
| `properties[few_rows_calibration/silent40__modifier__shipped]:coverage` | 0.9965 | `silent40`, modifier, coverage |
| `properties[few_rows_calibration/silent_continuous__feature__shipped]:coverage` | 0.9654 | `silent_continuous`, coefficient of L2, coverage, reported |
| `properties[few_rows_calibration/silent_continuous__modifier__shipped]:coverage` | 0.9064 | `silent_continuous`, modifier, coverage |
| `properties[few_rows_calibration/silent_dose__dose__shipped]:coverage` | 0.9977 | `silent_dose`, blip of the dose, coverage |
| `properties[few_rows_calibration/skewed__first__shipped]:coverage` | 0.9340 | `skewed`, blip of A1, coverage, reported |
| `properties[few_rows_calibration/skewed__modifier__shipped]:coverage` | 0.9346 | `skewed`, modifier, coverage, reported |
| `properties[few_rows_calibration/weighted12__first__shipped]:coverage` | 0.9756 | `weighted12`, blip of A1, coverage |
| `properties[few_rows_calibration/weighted12__modifier__shipped]:coverage` | 0.9766 | `weighted12`, modifier, coverage |
| `properties[few_rows_calibration/weighted34__first__shipped]:coverage` | 0.9596 | `weighted34`, blip of A1, coverage |
| `properties[few_rows_calibration/weighted34__modifier__shipped]:coverage` | 0.9581 | `weighted34`, modifier, coverage |
| `properties[few_rows_calibration/weighted_binary__first__shipped]:coverage` | 0.9626 | `weighted_binary`, blip of A1, coverage, reported |
| `properties[few_rows_calibration/weighted_binary__modifier__shipped]:coverage` | 0.9607 | `weighted_binary`, modifier, coverage, reported |
| `properties[few_rows_calibration/weighted_events__contrast__shipped]:coverage` | 0.9920 | `weighted_events`, always against never, coverage, reported |
| `properties[few_rows_calibration/weighted_events__modifier__shipped]:coverage` | 0.9921 | `weighted_events`, modifier, coverage, reported |
| `properties[few_rows_calibration/binary0__first__former]:coverage` | 0.9448 | `binary0`, blip of A1, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/binary0__modifier__former]:coverage` | 0.9448 | `binary0`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/binary1__contrast__former]:coverage` | 0.9487 | `binary1`, always against never, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/binary1__modifier__former]:coverage` | 0.9480 | `binary1`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/r04b__first__uncorrected]:coverage` | 0.9334 | `r04b`, blip of A1, coverage without the leverage correction |
| `properties[few_rows_calibration/r04b__modifier__uncorrected]:coverage` | 0.9334 | `r04b`, modifier, coverage without the leverage correction |
| `properties[few_rows_calibration/rare0__first__uncorrected]:coverage` | 0.9364 | `rare0`, blip of A1, coverage without the leverage correction |
| `properties[few_rows_calibration/rare0__modifier__uncorrected]:coverage` | 0.9361 | `rare0`, modifier, coverage without the leverage correction |
| `properties[few_rows_calibration/rare1__contrast__uncorrected]:coverage` | 0.9364 | `rare1`, always against never, coverage without the leverage correction |
| `properties[few_rows_calibration/rare1__modifier__uncorrected]:coverage` | 0.9362 | `rare1`, modifier, coverage without the leverage correction |
| `properties[few_rows_calibration/saturated__contrast__former]:coverage` | 0.9515 | `saturated`, always against never, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/silent0__first__former]:coverage` | 0.6554 | `silent0`, blip of A1, coverage of the earlier interval |
| `properties[few_rows_calibration/silent0__modifier__former]:coverage` | 0.6595 | `silent0`, modifier, coverage of the earlier interval |
| `properties[few_rows_calibration/silent1__contrast__former]:coverage` | 0.8189 | `silent1`, always against never, coverage of the earlier interval |
| `properties[few_rows_calibration/silent1__modifier__former]:coverage` | 0.8184 | `silent1`, modifier, coverage of the earlier interval |
| `properties[few_rows_calibration/silent40__contrast__former]:coverage` | 0.9206 | `silent40`, always against never, coverage of the earlier interval |
| `properties[few_rows_calibration/silent40__modifier__former]:coverage` | 0.9193 | `silent40`, modifier, coverage of the earlier interval |
| `properties[few_rows_calibration/silent_continuous__feature__former]:coverage` | 0.9652 | `silent_continuous`, coefficient of L2, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/silent_continuous__modifier__former]:coverage` | 0.6883 | `silent_continuous`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/silent_dose__dose__former]:coverage` | 0.7160 | `silent_dose`, blip of the dose, coverage of the earlier interval |
| `properties[few_rows_calibration/skewed__first__former]:coverage` | 0.9321 | `skewed`, blip of A1, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/skewed__modifier__former]:coverage` | 0.9323 | `skewed`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted12__first__former]:coverage` | 0.9346 | `weighted12`, blip of A1, coverage of the earlier interval |
| `properties[few_rows_calibration/weighted12__modifier__former]:coverage` | 0.9352 | `weighted12`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted34__first__former]:coverage` | 0.9554 | `weighted34`, blip of A1, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted34__modifier__former]:coverage` | 0.9535 | `weighted34`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted_binary__first__former]:coverage` | 0.9211 | `weighted_binary`, blip of A1, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted_binary__modifier__former]:coverage` | 0.9244 | `weighted_binary`, modifier, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted_events__contrast__former]:coverage` | 0.8559 | `weighted_events`, always against never, coverage of the earlier interval, reported |
| `properties[few_rows_calibration/weighted_events__modifier__former]:coverage` | 0.8641 | `weighted_events`, modifier, coverage of the earlier interval, reported |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:standardized_bias` | 0.2500 | bias margin of the generic accuracy row, in empirical standard deviations |
| `margin:alpha` | 0.0500 | nominal size of the intervals |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 20 | the same bound, in primary replications |
| `margin:type_i_ceiling` | 0.1000 | the rate a size cell must bound |

## Limitations

| limit | what it means for use |
| --- | --- |
| rare events | where the deciding rows hold a few events, a shown interval covers more than 0.99 on the laws measured. The samples without an event report none |
| skewed outcomes | with 12 deciding rows, centred exponential noise covers about 0.93 and a zero-inflated cost about 0.91. Such intervals carry no label |
| unequal weights | the count of deciding rows is an approximation. With 12 rows and log SD 1 coverage is about 0.98 |
| many binary modifiers and a rare outcome | an average effect over all rows can lose its interval, in one sample of five on `saturated` |
| 3 to 6 deciding rows without weights | not measured. The equal-weight laws hold 6 thin rows or more |
| conditional on a shown interval | a sample is redrawn when its fit is refused or withholds an estimate, so no coverage here describes those samples |
| learners | the `GLM` of each node is correct for its law, or nearly so. No other learner is measured |
| one split of five folds, two nodes | other fold counts, in-sample fits, repeated splits, and longer histories are not measured here |
| clusters | no cell has `id=`. The [study of few deciding clusters](snmm-clustered-thin.md) covers those |

## Reproduction

`tests/canonical/snmm_few_rows/regenerate.py` is the run. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_few_rows/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/snmm_few_rows/properties.csv)
holds every cell's measured row.
