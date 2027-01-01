# Working models whose deciding rows show one outcome value

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting resolves from the
outcome (X337), and its status `separated_score_plugin`. That status now withholds some silent samples of the cells
with a rare group before this rule reads them, so the control describes the library before both changes. The first
100 draws of each cell were fitted again. In every cell but `survival_early`, each kept interval comes from the same
sample, and its estimate moves by at most 0.1 standard errors. In `survival_early`, 7 of the 100 draws keep a later
sample. Eight more samples lose their interval there, and all are silent samples, which the rule is meant to
withhold. No varying sample is newly withheld, so the result stands.
The run also predates the [rule on clipped coefficients](../msm-projections.md#cumulative-clipping) (X338). The bound
clips only in `loss_confounded`. There that rule now withholds 633 of 2,000 intervals of the intercept, 578 of duration
and 580 of V, for a reason of its own. The two gates of that cell read only the intervals lost to the rule on this
page, which stay at 0 of 2,000, so the result stands. The
[recorded-before ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

The hazard working model fits also predate the [check across coefficient codings](../longitudinal-tmle.md#targeting-rules-on-the-hazard-walk)
(X372). Extra steps can move estimates and intervals. All 12 projected gates passed in the Google check of 240 pairs.
For `hazard_dose`, projected coverage of the kept intervals for `V` moved
by -0.0042 to 0.9886 (floor 0.94). Control coverage moved by -0.0083 to 0.8833 (limit 0.95).
The study stands.

This study checks the rule that withholds the interval of a working-model or projection coefficient when
[the rows that decide it show one outcome value](../inference.md#rows-of-one-outcome-value). In a sample
of 1,000, a rare group can hold 40 rows and no event. The fit then sees no noise in those rows, its
standard error leaves that noise out, and the interval of the group's coefficient is too short. The
control reads the same laws without the rule.

No canonical implementation is compared. No package known to the project withholds an interval for this reason.

## What was tested

**Classes of samples.** Each sample is sorted before the fit is read, from its rows alone. It is *silent* when a set of
deciding rows shows one outcome value and the variance that is missed there is large. It *varies* when the outcome
varies in every such set. Otherwise it goes *either way*. The gates read the first two classes. The third is counted
and published, because a fair answer there can be yes or no.

**Fits.** Each cell redraws samples until a fit returns the interval under the rule (a *kept* fit). On its own count, it
also redraws until a fit returns the interval that the library gave before the rule (an *earlier* fit). The coverage
of kept fits is conditional on an interval that the rule leaves in place.

| cells | what they fit | thin rows |
| --- | --- | --- |
| `ltmle_group`, `ltmle_dose`, `ltmle_large_dose`, `dose_spread` | `LTMLE(msm=)` on an end-of-study outcome, a cost or yes/no | 40 to 60 |
| `sdr_dose`, `ipsi_dose` | `SDR(msm=)` and `IPSI(msm=)` | 40, 24 |
| `survival_dose`, `survival_late`, `survival_early` | `LTMLE(msm=)` with two event nodes | 24 to 40 |
| `hazard_dose`, `hazard_causes` | a hazard `LTMLE(msm=)`, fitted in sample, with one cause and as a difference of two causes | 40 |
| `blip_group` | `BlipProjection`, a cost | 24 |
| `point_group`, `point_dose`, `continuous_dose`, `clustered_dose`, `weighted_dose` | a point-treatment `msm`: a group, a dose, a continuous treatment, pairs of rows, unequal weights | 24 |
| `projection_group` | `effect_modification` | 24 |
| `score_slope`, `score_spread` | the calibration slope of `assess_score()` | 24 |
| `loss_confounded`, `loss_terms`, `loss_nodes` | dense fits, which should keep their intervals: strong confounding, ten rare modifiers, 20 visits | none |
| `hazard_140`, `competing_200` | the two hazard laws of the [study of few deciding rows](projection-thin-cells.md), with 140 and 200 thin rows in place of 60 | 140, 200 |
| `average`, `cost_12`, `hazard_60_low` | averages over many terms, a thinner group, a lower risk over four visits. Reported, with no gate | none, 12, 60 |

| gate | rule |
| --- | --- |
| silent | the exact 99% interval of the share withheld among silent samples lies above the cell's limit: 98%, 85% where a silent visit or arm can be small beside the rest, and 45% in `survival_early` |
| varies | that of the share withheld among samples that vary lies below 1% |
| classes | at least 5% of the samples are silent and 5% vary |
| bystander | the intercept, which does not rest on the thin rows, is withheld in at most 1% of the first shown samples, one for each kept fit |
| coverage | the exact 99% interval of the coverage of 10,000 kept fits lies above 0.94. It has no upper limit, because a kept fit holds an event and runs wide |
| control | the interval of the coverage of 10,000 earlier fits lies below 0.95 |
| loss | in a dense cell, the share withheld lies below 1% (`loss_confounded`), 12% (`loss_terms`) or 10% (`loss_nodes`) |
| `hazard_140`, `competing_200` | the gates of the study of few deciding rows: coverage, SE ratio, width, and at most 1% of the attempts withheld |

A pilot on draws of its own set the sizes. `blip_group` first had another law. Under it the earlier intervals
covered 0.878 of the silent samples but 0.955 of all, so the control could not fail. The law was
changed before the run.

The verdicts are in [`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/working_model_few_events/gates.csv).
[`decisions.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/working_model_few_events/decisions.csv) holds, for each coefficient, the number of samples of each class, the share that the
rule withholds in it, and the coverage with and without the rule.
[`attempts.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/working_model_few_events/attempts.csv) holds what the kept fits of the two larger hazard cells leave out.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000 | `V_1` | the coefficient of V for cause 1 | `cleverly` working models of `TMLE`, `LTMLE`, `SDR`, `IPSI` and `BlipProjection`, one five-fold split (the hazard models in sample) | -0.0119 to 0.0090 | 0.9565 | 1.0079 | pass |
| hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000 | `V_2` | the coefficient of V for cause 2 | `cleverly` working models of `TMLE`, `LTMLE`, `SDR`, `IPSI` and `BlipProjection`, one five-fold split (the hazard models in sample) | -0.0142 to 0.0087 | 0.9495 | 1.0013 | pass |
| hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000 | `a_V_1` | the coefficient of A V for cause 1 | `cleverly` working models of `TMLE`, `LTMLE`, `SDR`, `IPSI` and `BlipProjection`, one five-fold split (the hazard models in sample) | -0.0250 to 0.0079 | 0.9485 | 1.0064 | pass |
| hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000 | `a_V_2` | the coefficient of A V for cause 2 | `cleverly` working models of `TMLE`, `LTMLE`, `SDR`, `IPSI` and `BlipProjection`, one five-fold split (the hazard models in sample) | -0.0365 to 0.000683 | 0.9530 | 1.0077 | pass |
| hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000 | `V` | the coefficient of V | `cleverly` working models of `TMLE`, `LTMLE`, `SDR`, `IPSI` and `BlipProjection`, one five-fold split (the hazard models in sample) | -0.0142 to 0.0088 | 0.9465 | 1.0000 | pass |
| hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000 | `a_V` | the coefficient of A V | `cleverly` working models of `TMLE`, `LTMLE`, `SDR`, `IPSI` and `BlipProjection`, one five-fold split (the hazard models in sample) | -0.0281 to 0.0067 | 0.9520 | 1.0018 | pass |
<!-- /generated -->

## Theory properties

The table prints the coverage and the mean-SE ratio of each reading. The gates on withheld shares are in `gates.csv`.
An SE ratio above 1 in a kept cell is expected, because a kept sample holds an event among few rows.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `silent_outcome_rule` | `average__d__kept` | diagnostic | `LTMLE(msm=)` averages over eight terms, n = 600; the coefficient of duration: the first fit whose interval the rule keeps | none. The row is a diagnostic and states no verdict | coverage 0.9772 to 0.9843, mean-SE ratio 1.1422 | reported |
| `silent_outcome_rule` | `average__d__today` | diagnostic | `LTMLE(msm=)` averages over eight terms, n = 600; the coefficient of duration: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9725 to 0.9804, mean-SE ratio 1.1136 | reported |
| `silent_outcome_rule` | `average__one__kept` | diagnostic | `LTMLE(msm=)` averages over eight terms, n = 600; the intercept: the first fit whose interval the rule keeps | none. The row is a diagnostic and states no verdict | coverage 0.9742 to 0.9818, mean-SE ratio 1.1412 | reported |
| `silent_outcome_rule` | `average__one__today` | diagnostic | `LTMLE(msm=)` averages over eight terms, n = 600; the intercept: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9674 to 0.9760, mean-SE ratio 1.1096 | reported |
| `silent_outcome_rule` | `blip_group__V__kept` | positive | `BlipProjection`, a cost, 24 rows in a rare group, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9932 to 0.9969, mean-SE ratio 1.1914 | pass |
| `silent_outcome_rule` | `blip_group__V__today` | control | `BlipProjection`, a cost, 24 rows in a rare group, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.9088 to 0.9232, mean-SE ratio 0.9899 | pass |
| `silent_outcome_rule` | `clustered_dose__V__kept` | positive | point-treatment `msm` on pairs of rows, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9972 to 0.9993, mean-SE ratio 1.2165 | pass |
| `silent_outcome_rule` | `clustered_dose__V__today` | control | point-treatment `msm` on pairs of rows, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.7844 to 0.8053, mean-SE ratio 0.9040 | pass |
| `silent_outcome_rule` | `continuous_dose__V__kept` | positive | point-treatment `msm` of a continuous treatment, 24 rows in a rare group, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9979 to 0.9996, mean-SE ratio 1.4015 | pass |
| `silent_outcome_rule` | `continuous_dose__V__today` | control | point-treatment `msm` of a continuous treatment, 24 rows in a rare group, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.7874 to 0.8081, mean-SE ratio 0.9239 | pass |
| `silent_outcome_rule` | `cost_12__V__kept` | diagnostic | `LTMLE(msm=)`, a cost that is often zero, 12 rows in a rare group, n = 600; the coefficient of V: the first fit whose interval the rule keeps | none. The row is a diagnostic and states no verdict | coverage 0.9710 to 0.9791, mean-SE ratio 1.1999 | reported |
| `silent_outcome_rule` | `cost_12__V__today` | diagnostic | `LTMLE(msm=)`, a cost that is often zero, 12 rows in a rare group, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.7289 to 0.7516, mean-SE ratio 0.7237 | reported |
| `silent_outcome_rule` | `dose_spread__V__kept` | positive | `LTMLE(msm=)`, 48 rows with a high dose V, low doses spread to 0.3, n = 2,000; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; the lower limit of the coverage at least 0.94 | coverage 0.9860 to 0.9904, mean-SE ratio 1.1353 | pass |
| `silent_outcome_rule` | `dose_spread__V__today` | control | `LTMLE(msm=)`, 48 rows with a high dose V, low doses spread to 0.3, n = 2,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8841 to 0.8969, mean-SE ratio 0.9688 | pass |
| `silent_outcome_rule` | `hazard_60_low__V__kept` | diagnostic | hazard `LTMLE(msm=)` over four visits, a lower risk in 60 rows of a rare group, n = 2,000; the coefficient of V: the first fit whose interval the rule keeps | none. The row is a diagnostic and states no verdict | coverage 0.9586 to 0.9683, mean-SE ratio 1.0416 | reported |
| `silent_outcome_rule` | `hazard_60_low__V__today` | diagnostic | hazard `LTMLE(msm=)` over four visits, a lower risk in 60 rows of a rare group, n = 2,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9491 to 0.9599, mean-SE ratio 0.9866 | reported |
| `silent_outcome_rule` | `hazard_60_low__a_V__kept` | diagnostic | hazard `LTMLE(msm=)` over four visits, a lower risk in 60 rows of a rare group, n = 2,000; the coefficient of A V: the first fit whose interval the rule keeps | none. The row is a diagnostic and states no verdict | coverage 0.9564 to 0.9664, mean-SE ratio 1.0993 | reported |
| `silent_outcome_rule` | `hazard_60_low__a_V__today` | diagnostic | hazard `LTMLE(msm=)` over four visits, a lower risk in 60 rows of a rare group, n = 2,000; the coefficient of A V: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9412 to 0.9528, mean-SE ratio 0.9590 | reported |
| `silent_outcome_rule` | `hazard_causes__V_apart__kept` | positive | hazard `LTMLE(msm=)` with two causes, 40 rows in a rare group, n = 1,000; the difference of the coefficients of V for the two causes: the first fit whose interval the rule keeps | at least 85% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld | coverage 0.9631 to 0.9764, mean-SE ratio 1.1889 | pass |
| `silent_outcome_rule` | `hazard_causes__V_apart__today` | diagnostic | hazard `LTMLE(msm=)` with two causes, 40 rows in a rare group, n = 1,000; the difference of the coefficients of V for the two causes: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9427 to 0.9594, mean-SE ratio 1.0066 | reported |
| `silent_outcome_rule` | `hazard_dose__V__kept` | positive | hazard `LTMLE(msm=)`, 40 rows with a high dose V, n = 1,000; the coefficient of V: the first fit whose interval the rule keeps | at least 85% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9903 to 0.9948, mean-SE ratio 1.3012 | pass |
| `silent_outcome_rule` | `hazard_dose__V__today` | control | hazard `LTMLE(msm=)`, 40 rows with a high dose V, n = 1,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8834 to 0.8995, mean-SE ratio 0.9671 | pass |
| `silent_outcome_rule` | `ipsi_dose__V__kept` | positive | `IPSI(msm=)`, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9955 to 0.9979, mean-SE ratio 1.2563 | pass |
| `silent_outcome_rule` | `ipsi_dose__V__today` | control | `IPSI(msm=)`, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8067 to 0.8226, mean-SE ratio 0.9450 | pass |
| `silent_outcome_rule` | `loss_confounded__V__kept` | positive | `LTMLE(msm=)`, strong confounding, no thin rows, n = 4,000; the coefficient of V: the first fit whose interval the rule keeps | at most 1% of the intervals withheld | coverage 0.9675 to 0.9851, mean-SE ratio 0.8136 | pass |
| `silent_outcome_rule` | `loss_confounded__V__today` | diagnostic | `LTMLE(msm=)`, strong confounding, no thin rows, n = 4,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9675 to 0.9851, mean-SE ratio 0.8136 | reported |
| `silent_outcome_rule` | `loss_confounded__d__kept` | positive | `LTMLE(msm=)`, strong confounding, no thin rows, n = 4,000; the coefficient of duration: the first fit whose interval the rule keeps | at most 1% of the intervals withheld | coverage 0.8885 to 0.9225, mean-SE ratio 0.8240 | pass |
| `silent_outcome_rule` | `loss_confounded__d__today` | diagnostic | `LTMLE(msm=)`, strong confounding, no thin rows, n = 4,000; the coefficient of duration: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.8885 to 0.9225, mean-SE ratio 0.8240 | reported |
| `silent_outcome_rule` | `loss_nodes__V__kept` | positive | hazard `LTMLE(msm=)` over 20 visits, n = 1,000; the coefficient of V: the first fit whose interval the rule keeps | at most 10% of the intervals withheld | coverage 0.9821 to 0.9945, mean-SE ratio 1.3344 | pass |
| `silent_outcome_rule` | `loss_nodes__V__today` | diagnostic | hazard `LTMLE(msm=)` over 20 visits, n = 1,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9771 to 0.9915, mean-SE ratio 1.2575 | reported |
| `silent_outcome_rule` | `loss_nodes__d__kept` | positive | hazard `LTMLE(msm=)` over 20 visits, n = 1,000; the coefficient of duration: the first fit whose interval the rule keeps | at most 10% of the intervals withheld | coverage 0.9439 to 0.9678, mean-SE ratio 1.0238 | pass |
| `silent_outcome_rule` | `loss_nodes__d__today` | diagnostic | hazard `LTMLE(msm=)` over 20 visits, n = 1,000; the coefficient of duration: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9400 to 0.9648, mean-SE ratio 1.0109 | reported |
| `silent_outcome_rule` | `loss_terms__B1__kept` | positive | `LTMLE(msm=)` with ten rare modifiers, n = 1,000; the coefficient of the first rare modifier: the first fit whose interval the rule keeps | at most 12% of the intervals withheld | coverage 0.9445 to 0.9683, mean-SE ratio 1.0586 | pass |
| `silent_outcome_rule` | `loss_terms__B1__today` | diagnostic | `LTMLE(msm=)` with ten rare modifiers, n = 1,000; the coefficient of the first rare modifier: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9485 to 0.9713, mean-SE ratio 1.0467 | reported |
| `silent_outcome_rule` | `loss_terms__d__kept` | positive | `LTMLE(msm=)` with ten rare modifiers, n = 1,000; the coefficient of duration: the first fit whose interval the rule keeps | at most 12% of the intervals withheld | coverage 0.9428 to 0.9670, mean-SE ratio 1.0292 | pass |
| `silent_outcome_rule` | `loss_terms__d__today` | diagnostic | `LTMLE(msm=)` with ten rare modifiers, n = 1,000; the coefficient of duration: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9355 to 0.9613, mean-SE ratio 1.0018 | reported |
| `silent_outcome_rule` | `ltmle_dose__V__kept` | positive | `LTMLE(msm=)`, a yes/no outcome, 40 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9937 to 0.9972, mean-SE ratio 1.2848 | pass |
| `silent_outcome_rule` | `ltmle_dose__V__today` | control | `LTMLE(msm=)`, a yes/no outcome, 40 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8160 to 0.8357, mean-SE ratio 0.9386 | pass |
| `silent_outcome_rule` | `ltmle_group__V__kept` | positive | `LTMLE(msm=)`, a cost that is often zero, 40 rows in a rare group, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9783 to 0.9852, mean-SE ratio 1.1560 | pass |
| `silent_outcome_rule` | `ltmle_group__V__today` | control | `LTMLE(msm=)`, a cost that is often zero, 40 rows in a rare group, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.9134 to 0.9274, mean-SE ratio 0.9072 | pass |
| `silent_outcome_rule` | `ltmle_large_dose__V__kept` | positive | `LTMLE(msm=)`, a yes/no outcome, 60 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9900 to 0.9945, mean-SE ratio 1.2178 | pass |
| `silent_outcome_rule` | `ltmle_large_dose__V__today` | control | `LTMLE(msm=)`, a yes/no outcome, 60 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.9022 to 0.9170, mean-SE ratio 0.9659 | pass |
| `silent_outcome_rule` | `point_dose__V__kept` | positive | point-treatment `msm`, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9957 to 0.9985, mean-SE ratio 1.2546 | pass |
| `silent_outcome_rule` | `point_dose__V__today` | control | point-treatment `msm`, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.7932 to 0.8137, mean-SE ratio 0.9390 | pass |
| `silent_outcome_rule` | `point_group__V__kept` | positive | point-treatment `msm`, 24 rows in a rare group, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9957 to 0.9985, mean-SE ratio 1.2955 | pass |
| `silent_outcome_rule` | `point_group__V__today` | control | point-treatment `msm`, 24 rows in a rare group, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8041 to 0.8242, mean-SE ratio 0.9199 | pass |
| `silent_outcome_rule` | `projection_group__V__kept` | positive | `effect_modification`, 24 rows in a rare group, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9907 to 0.9950, mean-SE ratio 1.3966 | pass |
| `silent_outcome_rule` | `projection_group__V__today` | control | `effect_modification`, 24 rows in a rare group, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.9076 to 0.9220, mean-SE ratio 0.9812 | pass |
| `silent_outcome_rule` | `score_slope__V__kept` | positive | `assess_score()`, 24 rows with a high score, n = 2,000; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9984 to 0.9998, mean-SE ratio 1.5242 | pass |
| `silent_outcome_rule` | `score_slope__V__today` | control | `assess_score()`, 24 rows with a high score, n = 2,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.7931 to 0.8136, mean-SE ratio 0.9053 | pass |
| `silent_outcome_rule` | `score_spread__V__kept` | positive | `assess_score()`, 24 rows with a high score, low scores spread to 0.13, n = 2,000; the coefficient of V: the first fit whose interval the rule keeps | at least 85% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9980 to 0.9997, mean-SE ratio 1.4841 | pass |
| `silent_outcome_rule` | `score_spread__V__today` | control | `assess_score()`, 24 rows with a high score, low scores spread to 0.13, n = 2,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8369 to 0.8556, mean-SE ratio 0.9258 | pass |
| `silent_outcome_rule` | `sdr_dose__V__kept` | positive | `SDR(msm=)`, 40 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9891 to 0.9939, mean-SE ratio 1.3052 | pass |
| `silent_outcome_rule` | `sdr_dose__V__today` | control | `SDR(msm=)`, 40 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8232 to 0.8425, mean-SE ratio 0.9601 | pass |
| `silent_outcome_rule` | `survival_dose__V__kept` | positive | `LTMLE(msm=)` with two event nodes, 40 rows with a high dose V, n = 1,000; the coefficient of V: the first fit whose interval the rule keeps | at least 85% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9900 to 0.9945, mean-SE ratio 1.3159 | pass |
| `silent_outcome_rule` | `survival_dose__V__today` | control | `LTMLE(msm=)` with two event nodes, 40 rows with a high dose V, n = 1,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8793 to 0.8957, mean-SE ratio 0.9788 | pass |
| `silent_outcome_rule` | `survival_early__V__kept` | positive | `LTMLE(msm=)` with two event nodes, a high risk at the first, 40 rows in a rare group, n = 1,000; the coefficient of V: the first fit whose interval the rule keeps | at least 45% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld | coverage 0.9768 to 0.9871, mean-SE ratio 1.1472 | pass |
| `silent_outcome_rule` | `survival_early__V__today` | diagnostic | `LTMLE(msm=)` with two event nodes, a high risk at the first, 40 rows in a rare group, n = 1,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | none. The row is a diagnostic and states no verdict | coverage 0.9370 to 0.9545, mean-SE ratio 1.0382 | reported |
| `silent_outcome_rule` | `survival_late__V__kept` | positive | `LTMLE(msm=)` with two event nodes, mostly no event at the second, 24 rows with a high dose V, n = 1,000; the coefficient of V: the first fit whose interval the rule keeps | at least 85% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9865 to 0.9919, mean-SE ratio 1.3620 | pass |
| `silent_outcome_rule` | `survival_late__V__today` | control | `LTMLE(msm=)` with two event nodes, mostly no event at the second, 24 rows with a high dose V, n = 1,000; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.9088 to 0.9232, mean-SE ratio 0.9783 | pass |
| `silent_outcome_rule` | `weighted_dose__V__kept` | positive | point-treatment `msm` with unequal weights, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit whose interval the rule keeps | at least 98% withheld where the thin rows show one outcome value; at most 1% withheld where they do not; at least 5% of the samples of each kind; at most 1% of the intercepts withheld; the lower limit of the coverage at least 0.94 | coverage 0.9765 to 0.9838, mean-SE ratio 1.1001 | pass |
| `silent_outcome_rule` | `weighted_dose__V__today` | control | point-treatment `msm` with unequal weights, 24 rows with a high dose V, n = 600; the coefficient of V: the first fit with an interval before the rule, read without the rule | control: the upper limit of the coverage below 0.95 | coverage 0.8106 to 0.8305, mean-SE ratio 0.8859 | pass |
| `thin_hazard_calibration` | `competing_200__V_1__corrected` | positive | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of V for cause 1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9462 to 0.9509, mean-SE ratio 0.9943 | pass |
| `thin_hazard_calibration` | `competing_200__V_1__first_order` | diagnostic | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of V for cause 1: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9455 to 0.9502, mean-SE ratio 0.9908 | reported |
| `thin_hazard_calibration` | `competing_200__V_2__corrected` | positive | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of V for cause 2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9482 to 0.9528, mean-SE ratio 0.9949 | pass |
| `thin_hazard_calibration` | `competing_200__V_2__first_order` | diagnostic | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of V for cause 2: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9474 to 0.9520, mean-SE ratio 0.9914 | reported |
| `thin_hazard_calibration` | `competing_200__a_V_1__corrected` | positive | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of A V for cause 1: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9466 to 0.9512, mean-SE ratio 0.9911 | pass |
| `thin_hazard_calibration` | `competing_200__a_V_1__first_order` | diagnostic | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of A V for cause 1: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9451 to 0.9499, mean-SE ratio 0.9860 | reported |
| `thin_hazard_calibration` | `competing_200__a_V_2__corrected` | positive | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of A V for cause 2: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9466 to 0.9513, mean-SE ratio 0.9875 | pass |
| `thin_hazard_calibration` | `competing_200__a_V_2__first_order` | diagnostic | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the coefficient of A V for cause 2: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9454 to 0.9501, mean-SE ratio 0.9825 | reported |
| `thin_hazard_calibration` | `competing_200__one_1__corrected` | positive | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the intercept for cause 1: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9475 to 0.9521, mean-SE ratio 0.9986 | pass |
| `thin_hazard_calibration` | `competing_200__one_1__first_order` | diagnostic | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the intercept for cause 1: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9475 to 0.9521, mean-SE ratio 0.9981 | reported |
| `thin_hazard_calibration` | `competing_200__one_2__corrected` | positive | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the intercept for cause 2: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9471 to 0.9517, mean-SE ratio 0.9972 | pass |
| `thin_hazard_calibration` | `competing_200__one_2__first_order` | diagnostic | hazard `LTMLE(msm=)` with two causes, 200 thin rows, n = 2,000; the intercept for cause 2: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9469 to 0.9516, mean-SE ratio 0.9967 | reported |
| `thin_hazard_calibration` | `hazard_140__V__corrected` | positive | hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000; the coefficient of V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9454 to 0.9501, mean-SE ratio 0.9922 | pass |
| `thin_hazard_calibration` | `hazard_140__V__first_order` | diagnostic | hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000; the coefficient of V: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9440 to 0.9487, mean-SE ratio 0.9873 | reported |
| `thin_hazard_calibration` | `hazard_140__a_V__corrected` | positive | hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000; the coefficient of A V: the reported interval | coverage inside 0.94 to 0.97; the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07; at most 1% of the attempts withheld or refused for a reason the study does not name | coverage 0.9449 to 0.9496, mean-SE ratio 0.9881 | pass |
| `thin_hazard_calibration` | `hazard_140__a_V__first_order` | diagnostic | hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000; the coefficient of A V: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9430 to 0.9478, mean-SE ratio 0.9814 | reported |
| `thin_hazard_calibration` | `hazard_140__one__corrected` | positive | hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000; the intercept: the reported interval | the interval on average less than 0.5% wider than without the correction | coverage 0.9474 to 0.9521, mean-SE ratio 1.0010 | pass |
| `thin_hazard_calibration` | `hazard_140__one__first_order` | diagnostic | hazard `LTMLE(msm=)`, 140 thin rows, n = 2,000; the intercept: the same fits without the leverage correction, at the reference of the whole fit | none. The row is a diagnostic and states no verdict | coverage 0.9474 to 0.9520, mean-SE ratio 1.0006 | reported |
<!-- /generated -->

## Result

All 142 gates pass. The kept intervals of the 18 cells with a coverage gate cover 0.9804 to 0.9994. The intervals that
the library gave before the rule cover 0.7950 to 0.9206 on the same laws, so every control fails as declared.

**What the rule finds.** Among the samples whose deciding rows show one value, the rule withholds every interval in 14
of the 20 cells with that gate, and all but 7 of 49,109 in `score_spread`. In the cells with several visits or causes it withholds 94.8% to 98.9%, and in
`survival_early` 74.0%, because a visit with many events outweighs the silent one there. It withholds none of the
samples in which the outcome varies, and no intercept.

**What the rule costs.** Dense fits lose few intervals. The rule withholds none under strong confounding, 4.6% and 7.3%
of two coefficients with ten rare modifiers, and 0.3% and 4.2% of two coefficients over 20 visits. A
hazard model with a thin group loses many more. In `hazard_60_low`, with four visits and 60 rows in the group, the
rule withholds 7.9% of the intervals of V and 40.8% of those of A V, although the intervals of A V covered 0.9472 without
the rule. With 140 and 200 thin rows it withholds less than 0.1% on the two laws of this study.

**Withheld intervals that would have covered.** The rule withholds an interval when silent rows could hold more than a
tenth of its variance, so many such intervals cover. Over all cells of the rule, 95.9% of the withheld intervals with a
share of up to 0.30 cover the truth, and 58.5% of those above it.

**Samples that go either way.** Only `ipsi_dose` has them, in 25% of its samples. The rule withholds 0.1% of them.

**Strong confounding.** `loss_confounded` asks only that the rule leaves its intervals alone, which it does. The interval of
its coefficient of duration covers 0.9065 with or without the rule. The estimated propensities are extreme there,
which is another defect and not one that this rule addresses.

## Fitting failures

No fit failed for a reason outside the declared refusals. Some attempts gave no interval before the rule either,
because [too few rows decide the coefficient](../inference.md#leverage-of-a-projection-coefficient). That share is
52.6% and 77.5% for the two averages of `average`, 6.2% in `hazard_causes`, 4.8% for one coefficient of `loss_terms` and 4.1% in
`cost_12`. It is 0.1% or less in every other cell. A fit of `loss_terms` or `average` can also be refused because an arm
holds one outcome value, in 0.3% of the attempts at most.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2000 | observations per primary replication |
| `max_standardized_bias` | 0.0555 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9465 | lowest measured primary coverage |
| `independent_tests_total` | 6 | implementation-estimand tests against known truth |
| `independent_tests_passed` | 6 | of those, passing |
| `property_cells_total` | 53 | property cells with a verdict |
| `property_cells_passed` | 53 | of those, passing |
| `property_cells_reported` | 27 | property cells reported without a verdict |
| `subject_failures` | 0 | primary replications lost to a fitting failure |
| `properties[silent_outcome_rule/average__d__kept]:coverage` | 0.9810 | `average`, `d`, coverage of the kept intervals |
| `properties[silent_outcome_rule/average__d__today]:coverage` | 0.9767 | `average`, `d`, coverage without the rule |
| `properties[silent_outcome_rule/average__one__kept]:coverage` | 0.9782 | `average`, `one`, coverage of the kept intervals |
| `properties[silent_outcome_rule/average__one__today]:coverage` | 0.9719 | `average`, `one`, coverage without the rule |
| `properties[silent_outcome_rule/blip_group__V__kept]:coverage` | 0.9953 | `blip_group`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/blip_group__V__today]:coverage` | 0.9162 | `blip_group`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/clustered_dose__V__kept]:coverage` | 0.9985 | `clustered_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/clustered_dose__V__today]:coverage` | 0.7950 | `clustered_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/continuous_dose__V__kept]:coverage` | 0.9990 | `continuous_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/continuous_dose__V__today]:coverage` | 0.7979 | `continuous_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/cost_12__V__kept]:coverage` | 0.9753 | `cost_12`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/cost_12__V__today]:coverage` | 0.7404 | `cost_12`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/dose_spread__V__kept]:coverage` | 0.9884 | `dose_spread`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/dose_spread__V__today]:coverage` | 0.8906 | `dose_spread`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/hazard_60_low__V__kept]:coverage` | 0.9637 | `hazard_60_low`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/hazard_60_low__V__today]:coverage` | 0.9547 | `hazard_60_low`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/hazard_60_low__a_V__kept]:coverage` | 0.9616 | `hazard_60_low`, `a_V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/hazard_60_low__a_V__today]:coverage` | 0.9472 | `hazard_60_low`, `a_V`, coverage without the rule |
| `properties[silent_outcome_rule/hazard_causes__V_apart__kept]:coverage` | 0.9702 | `hazard_causes`, `V_apart`, coverage of the kept intervals |
| `properties[silent_outcome_rule/hazard_dose__V__kept]:coverage` | 0.9928 | `hazard_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/hazard_dose__V__today]:coverage` | 0.8916 | `hazard_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/ipsi_dose__V__kept]:coverage` | 0.9969 | `ipsi_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/ipsi_dose__V__today]:coverage` | 0.8147 | `ipsi_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/loss_confounded__V__kept]:coverage` | 0.9775 | `loss_confounded`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/loss_confounded__V__today]:coverage` | 0.9775 | `loss_confounded`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/loss_confounded__d__kept]:coverage` | 0.9065 | `loss_confounded`, `d`, coverage of the kept intervals |
| `properties[silent_outcome_rule/loss_confounded__d__today]:coverage` | 0.9065 | `loss_confounded`, `d`, coverage without the rule |
| `properties[silent_outcome_rule/loss_nodes__V__kept]:coverage` | 0.9895 | `loss_nodes`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/loss_nodes__d__kept]:coverage` | 0.9570 | `loss_nodes`, `d`, coverage of the kept intervals |
| `properties[silent_outcome_rule/loss_terms__B1__kept]:coverage` | 0.9575 | `loss_terms`, `B1`, coverage of the kept intervals |
| `properties[silent_outcome_rule/loss_terms__d__kept]:coverage` | 0.9560 | `loss_terms`, `d`, coverage of the kept intervals |
| `properties[silent_outcome_rule/ltmle_dose__V__kept]:coverage` | 0.9957 | `ltmle_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/ltmle_dose__V__today]:coverage` | 0.8260 | `ltmle_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/ltmle_group__V__kept]:coverage` | 0.9820 | `ltmle_group`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/ltmle_group__V__today]:coverage` | 0.9206 | `ltmle_group`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/ltmle_large_dose__V__kept]:coverage` | 0.9925 | `ltmle_large_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/ltmle_large_dose__V__today]:coverage` | 0.9098 | `ltmle_large_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/point_dose__V__kept]:coverage` | 0.9973 | `point_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/point_dose__V__today]:coverage` | 0.8036 | `point_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/point_group__V__kept]:coverage` | 0.9973 | `point_group`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/point_group__V__today]:coverage` | 0.8143 | `point_group`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/projection_group__V__kept]:coverage` | 0.9931 | `projection_group`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/projection_group__V__today]:coverage` | 0.9150 | `projection_group`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/score_slope__V__kept]:coverage` | 0.9994 | `score_slope`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/score_slope__V__today]:coverage` | 0.8035 | `score_slope`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/score_spread__V__kept]:coverage` | 0.9991 | `score_spread`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/score_spread__V__today]:coverage` | 0.8464 | `score_spread`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/sdr_dose__V__kept]:coverage` | 0.9917 | `sdr_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/sdr_dose__V__today]:coverage` | 0.8330 | `sdr_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/survival_dose__V__kept]:coverage` | 0.9925 | `survival_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/survival_dose__V__today]:coverage` | 0.8877 | `survival_dose`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/survival_early__V__kept]:coverage` | 0.9824 | `survival_early`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/survival_late__V__kept]:coverage` | 0.9894 | `survival_late`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/survival_late__V__today]:coverage` | 0.9162 | `survival_late`, `V`, coverage without the rule |
| `properties[silent_outcome_rule/weighted_dose__V__kept]:coverage` | 0.9804 | `weighted_dose`, `V`, coverage of the kept intervals |
| `properties[silent_outcome_rule/weighted_dose__V__today]:coverage` | 0.8207 | `weighted_dose`, `V`, coverage without the rule |
| `properties[thin_hazard_calibration/competing_200__V_1__corrected]:coverage` | 0.9486 | `competing_200`, `V_1`, coverage |
| `properties[thin_hazard_calibration/competing_200__V_2__corrected]:coverage` | 0.9505 | `competing_200`, `V_2`, coverage |
| `properties[thin_hazard_calibration/competing_200__a_V_1__corrected]:coverage` | 0.9489 | `competing_200`, `a_V_1`, coverage |
| `properties[thin_hazard_calibration/competing_200__a_V_2__corrected]:coverage` | 0.9490 | `competing_200`, `a_V_2`, coverage |
| `properties[thin_hazard_calibration/hazard_140__V__corrected]:coverage` | 0.9478 | `hazard_140`, `V`, coverage |
| `properties[thin_hazard_calibration/hazard_140__a_V__corrected]:coverage` | 0.9473 | `hazard_140`, `a_V`, coverage |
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
| a kept interval | its coverage is conditional on a sample with an event among the deciding rows. Such intervals run wide |
| a value that no row shows | the rule reads the outcomes of the sample. Where a value far from all others was possible and none came up, an interval that it keeps can still be far too short |
| a rare outcome that shows a few events | the rule reads whether an outcome varies, not how rare it is |
| 140 and 200 thin rows | two sizes at which the rule withholds at most 1% on these laws. They are no minimum for other risks, visits or models |
| the cut of a tenth | a choice between missed noise and lost intervals. The study checks it on these laws and does not derive it |
| linear and logistic laws | each outcome regression is correct for its law. No other learner is measured |

## Reproduction

`tests/canonical/working_model_few_events/regenerate.py` is the run, in four shards. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/working_model_few_events/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/working_model_few_events/properties.csv)
holds every cell's measured row.
