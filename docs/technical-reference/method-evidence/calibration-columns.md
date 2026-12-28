# Global calibration tests with many columns

This study validates two tests that `cleverly` prints about a continuous-time fit's own hazard
models, not any learner. `cleverly.survival.diagnostics.censored_pit(result)` reads the survival and
censoring curves of a `ContinuousSurvivalTMLE` fit, and the paths of the clocks of a
`ContinuousLongitudinalTMLE` fit. [Calibration of the fitted curves](../continuous-time-survival.md#calibration-of-the-fitted-curves)
and [calibration of the clocks](../continuous-time-longitudinal.md#calibration-of-the-clocks) define
the readings and what they cannot show.

Both tests read a cross-fitted curve as if it were known. A correct model with $d$ columns leaves an
error whose square moves the statistic by a noncentrality of order $d^2/n$, so a wide correct model
can fail the test. The studies that first validated the tests, the
[censored PIT study](survival-calibration-continuous.md) and the
[path calibration study](longitudinal-calibration.md), fitted three and seven columns. This study
fits as many as the default library of either estimator can choose at 8 covariates (survival) or 3
(longitudinal), and asks three questions:

- Do the tests hold their 5% level at that width?
- Do they still reject a model whose covariate effect changes over time?
- Do they reject correct models with far more columns, so that the registry needs a cap?

**No canonical implementation is compared.** No maintained package computes a censored calibration
test. This is Python property evidence only: the zero-row equivalence artifact records the absence
of a comparator.

## What was tested

The columns $d$ of a model are those beside the treatment's own. A Cox model with the products of the
treatment has two for each covariate: the covariate and its product with the treatment. The
continuous-time longitudinal models also read four columns of the visits.

| setting | declaration |
| --- | --- |
| point laws | C (one cause), Cc (a competing cause) and Ch (heavy censoring) of the [censored PIT study](survival-calibration-continuous.md#what-was-tested), with three covariates, and its wrong laws NPH, NPHc, CW and CWc, where one covariate effect changes sign over time |
| longitudinal laws | CT of the [path calibration study](longitudinal-calibration.md#what-was-tested), and its wrong laws CTn-d and CTn-c, where the effect of $L$ in the death or the censoring intensity changes at day 10 |
| added columns | independent standard normal covariates that enter no hazard, or, in S4 and K1, cosines of random linear forms of the three covariates, drawn anew for each sample |
| libraries | *products*: `CoxHazard("interaction")` alone, so every fold fits the full width. *Main terms*: `CoxHazard("main")` alone. *Default*: the default library, whose folds choose the treatment alone, main terms or products |
| fit | the nuisance phase of the ten-fold cross-fitted estimator, because the tests read their curves before any targeting. A test compares the reading of the full fit bit for bit |
| reading | ten bins, merged to 10 occurrences per group, rejection at $p < 0.05$. A withheld test counts on the unfavorable side of its gate. None was withheld |
| size cells | 3,000 fits each, gated on both runs at a 95% Wilson upper limit of at most 0.075. S1 to S3: C, Cc and Ch, 8 covariates, products, $d = 16$. S4: C, 16 covariates of which 13 are functions of the other three, main terms, $d = 16$. S5: C at $n = 8000$, 16 covariates, products, $d = 32$. D1 to D3: as S1 to S3 with the default library. T1: CT, 3 covariates, products, $d = 14$. T4: as T1 with the default library |
| power cells | 1,000 fits each, products, gated at a 95% Wilson lower limit of at least 0.75. P1 and P2 (NPH, NPHc) on the survival run and P3 and P4 (CW, CWc) on the censoring run, 8 covariates, $d = 16$. T2 (CTn-d at $n = 4000$) on the survival run and T3 (CTn-c at $n = 8000$) on the censoring run, $d = 14$ |
| controls | 1,000 fits each of a correct model with $d = 45$, gated on both runs at a 95% Wilson lower limit above 0.075. K1: C, 3 covariates and 42 functions of them. K2: CT, 41 covariates |
| readings | R1 to R4 fit the default library to the four wrong point laws at the sizes of the censored PIT study, and R5 to R8 at those of P1 to P4, 1,000 fits each, with no verdict. An ungated run of a correct model is a defect suspect when its Wilson lower limit is above 0.075 |
| primary phase | 1,000 full fits of D1 reporting the risk difference at $t_{80} = 1.29545$ against its exact value $-0.125039$, a sanity row on the fit whose curves the test reads |
| rows | $n = 2000$ except where a cell names another $n$ |
| seeds | `seed=2026122821` and `resampling_seed=2026122822`; each cell draws from its own named stream |
| policy | `reporting`: a red result is published, and the registry row that rests on it keeps its earlier caps |

The cells, gates, seeds and the consequence of each red result were fixed before the run in
`tests/studies/calibration_columns.py`. `tests/unit/test_calibration_columns_design.py` pins them.

**The size of the wrong laws.** At the sizes of the censored PIT study the wide models detect a
changing censoring effect less often. A rule fixed before any pilot set the sizes of P1 to P4: start
at the earlier size, fit 400 samples on seeds of their own, and add 0.1 while the test rejects in
less than 0.85 of them. NPH and NPHc passed at once, at 0.8 and 1.2. CW went from 1.1 to 1.3 and CWc
from 1.2 to 1.5. `tests/studies/calibration_columns_pilot.json` holds every step.

## Accuracy against known truth

The primary phase checks the fit whose curves the test reads. It does not calibrate the test.

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| law C with five added covariates that enter no hazard: Weibull-type event and censoring hazards with log hazards linear in L1, L2, L3 and the treatment, n = 2,000 | `ate_regimen[1 vs 0 @ t=1.29545]` | the risk difference at t80 = 1.29545 between treatment and no treatment, exactly -0.125039 | `cleverly` `ContinuousSurvivalTMLE`, ten-fold cross-fitted with the default Cox library and eight covariates, the primary phase of the study of models with many columns: a sanity row on the law that no verdict reads | -0.0023 to 0.0023 | 0.9400 | 0.9894 | pass |
<!-- /generated -->

## Theory properties

A `calibration_columns` cell is named by its cell, then its run: `survival`, `censoring` or, on the
longitudinal laws, `visit`. Each verdict reads the Wilson interval of the cell's rejection count.

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `calibration_columns` | `D1__censoring` | positive | law C, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 32 of 3000, rate 0.0107 | pass |
| `calibration_columns` | `D1__survival` | positive | law C, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 71 of 3000, rate 0.0237 | pass |
| `calibration_columns` | `D2__censoring` | positive | law Cc (two causes), 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 53 of 3000, rate 0.0177 | pass |
| `calibration_columns` | `D2__survival` | positive | law Cc (two causes), 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 39 of 3000, rate 0.0130 | pass |
| `calibration_columns` | `D3__censoring` | positive | law Ch (heavy censoring), 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 41 of 3000, rate 0.0137 | pass |
| `calibration_columns` | `D3__survival` | positive | law Ch (heavy censoring), 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 57 of 3000, rate 0.0190 | pass |
| `calibration_columns` | `K1__censoring` | positive | law C, 3 covariates and 42 bounded functions of them, main-terms Cox models (45 columns): the rejection rate at 5% of the global test of the censoring models | control: 95% Wilson lower limit of the rejection rate above 0.075 | rejections 189 of 1000, rate 0.1890 | pass |
| `calibration_columns` | `K1__survival` | positive | law C, 3 covariates and 42 bounded functions of them, main-terms Cox models (45 columns): the rejection rate at 5% of the global test of the survival models | control: 95% Wilson lower limit of the rejection rate above 0.075 | rejections 142 of 1000, rate 0.1420 | pass |
| `calibration_columns` | `K2__censoring` | positive | law CT, 41 covariates, main-terms Cox models (45 columns): the rejection rate at 5% of the global test of the censoring models | control: 95% Wilson lower limit of the rejection rate above 0.075 | rejections 350 of 1000, rate 0.3500 | pass |
| `calibration_columns` | `K2__survival` | positive | law CT, 41 covariates, main-terms Cox models (45 columns): the rejection rate at 5% of the global test of the survival models | control: 95% Wilson lower limit of the rejection rate above 0.075 | rejections 273 of 1000, rate 0.2730 | pass |
| `calibration_columns` | `K2__visit` | diagnostic | law CT, 41 covariates, main-terms Cox models (45 columns): the rejection rate at 5% of the global test of the visit models | reported with no verdict | rejections 55 of 1000, rate 0.0550 | reported |
| `calibration_columns` | `P1__censoring` | positive | law NPH (the event effect of L1 changes sign, size 0.8), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 36 of 1000, rate 0.0360 | pass |
| `calibration_columns` | `P1__survival` | positive | law NPH (the event effect of L1 changes sign, size 0.8), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 934 of 1000, rate 0.9340 | pass |
| `calibration_columns` | `P2__censoring` | positive | law NPHc (NPH with a competing cause, size 1.2), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 30 of 1000, rate 0.0300 | pass |
| `calibration_columns` | `P2__survival` | positive | law NPHc (NPH with a competing cause, size 1.2), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 937 of 1000, rate 0.9370 | pass |
| `calibration_columns` | `P3__censoring` | positive | law CW (the censoring effect of L2 changes sign) at the raised size 1.3, 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 899 of 1000, rate 0.8990 | pass |
| `calibration_columns` | `P3__survival` | positive | law CW (the censoring effect of L2 changes sign) at the raised size 1.3, 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 23 of 1000, rate 0.0230 | pass |
| `calibration_columns` | `P4__censoring` | positive | law CWc (CW with a competing cause) at the raised size 1.5, 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 912 of 1000, rate 0.9120 | pass |
| `calibration_columns` | `P4__survival` | positive | law CWc (CW with a competing cause) at the raised size 1.5, 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 24 of 1000, rate 0.0240 | pass |
| `calibration_columns` | `R1__censoring` | positive | law NPH at its registered size 0.8, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 18 of 1000, rate 0.0180 | pass |
| `calibration_columns` | `R1__survival` | diagnostic | law NPH at its registered size 0.8, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | reported with no verdict | rejections 944 of 1000, rate 0.9440 | reported |
| `calibration_columns` | `R2__censoring` | positive | law NPHc at its registered size 1.2, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 18 of 1000, rate 0.0180 | pass |
| `calibration_columns` | `R2__survival` | diagnostic | law NPHc at its registered size 1.2, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | reported with no verdict | rejections 947 of 1000, rate 0.9470 | reported |
| `calibration_columns` | `R3__censoring` | diagnostic | law CW at its registered size 1.1, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | reported with no verdict | rejections 614 of 1000, rate 0.6140 | reported |
| `calibration_columns` | `R3__survival` | positive | law CW at its registered size 1.1, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 25 of 1000, rate 0.0250 | pass |
| `calibration_columns` | `R4__censoring` | diagnostic | law CWc at its registered size 1.2, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | reported with no verdict | rejections 627 of 1000, rate 0.6270 | reported |
| `calibration_columns` | `R4__survival` | positive | law CWc at its registered size 1.2, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 8 of 1000, rate 0.0080 | pass |
| `calibration_columns` | `R5__censoring` | positive | law NPH at P1's size 0.8, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 16 of 1000, rate 0.0160 | pass |
| `calibration_columns` | `R5__survival` | diagnostic | law NPH at P1's size 0.8, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | reported with no verdict | rejections 943 of 1000, rate 0.9430 | reported |
| `calibration_columns` | `R6__censoring` | positive | law NPHc at P2's size 1.2, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 21 of 1000, rate 0.0210 | pass |
| `calibration_columns` | `R6__survival` | diagnostic | law NPHc at P2's size 1.2, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | reported with no verdict | rejections 941 of 1000, rate 0.9410 | reported |
| `calibration_columns` | `R7__censoring` | diagnostic | law CW at P3's size 1.3, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | reported with no verdict | rejections 893 of 1000, rate 0.8930 | reported |
| `calibration_columns` | `R7__survival` | positive | law CW at P3's size 1.3, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 12 of 1000, rate 0.0120 | pass |
| `calibration_columns` | `R8__censoring` | diagnostic | law CWc at P4's size 1.5, 8 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | reported with no verdict | rejections 901 of 1000, rate 0.9010 | reported |
| `calibration_columns` | `R8__survival` | positive | law CWc at P4's size 1.5, 8 covariates, the default library: the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 12 of 1000, rate 0.0120 | pass |
| `calibration_columns` | `S1__censoring` | positive | law C, 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 61 of 3000, rate 0.0203 | pass |
| `calibration_columns` | `S1__survival` | positive | law C, 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 75 of 3000, rate 0.0250 | pass |
| `calibration_columns` | `S2__censoring` | positive | law Cc (two causes), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 84 of 3000, rate 0.0280 | pass |
| `calibration_columns` | `S2__survival` | positive | law Cc (two causes), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 57 of 3000, rate 0.0190 | pass |
| `calibration_columns` | `S3__censoring` | positive | law Ch (heavy censoring), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 65 of 3000, rate 0.0217 | pass |
| `calibration_columns` | `S3__survival` | positive | law Ch (heavy censoring), 8 covariates, every Cox model with the products of the treatment (16 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 107 of 3000, rate 0.0357 | pass |
| `calibration_columns` | `S4__censoring` | positive | law C, 3 covariates and 13 bounded functions of them, main-terms Cox models (16 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 94 of 3000, rate 0.0313 | pass |
| `calibration_columns` | `S4__survival` | positive | law C, 3 covariates and 13 bounded functions of them, main-terms Cox models (16 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 71 of 3000, rate 0.0237 | pass |
| `calibration_columns` | `S5__censoring` | positive | law C at n = 8,000, 16 covariates, every Cox model with the products of the treatment (32 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 71 of 3000, rate 0.0237 | pass |
| `calibration_columns` | `S5__survival` | positive | law C at n = 8,000, 16 covariates, every Cox model with the products of the treatment (32 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 66 of 3000, rate 0.0220 | pass |
| `calibration_columns` | `T1__censoring` | positive | law CT, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 14 of 3000, rate 0.0047 | pass |
| `calibration_columns` | `T1__survival` | positive | law CT, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 34 of 3000, rate 0.0113 | pass |
| `calibration_columns` | `T1__visit` | positive | law CT, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the visit models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 31 of 3000, rate 0.0103 | pass |
| `calibration_columns` | `T2__censoring` | positive | law CTn-d (the death effect of L moves by 0.7 at day 10) at n = 4,000, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the censoring models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 2 of 1000, rate 0.0020 | pass |
| `calibration_columns` | `T2__survival` | positive | law CTn-d (the death effect of L moves by 0.7 at day 10) at n = 4,000, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the survival models | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 957 of 1000, rate 0.9570 | pass |
| `calibration_columns` | `T2__visit` | positive | law CTn-d (the death effect of L moves by 0.7 at day 10) at n = 4,000, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the visit models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 7 of 1000, rate 0.0070 | pass |
| `calibration_columns` | `T3__censoring` | positive | law CTn-c (the censoring effect of L moves by 1.5 at day 10) at n = 8,000, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the censoring models | 95% Wilson lower limit of the rejection rate at least 0.75 | rejections 949 of 1000, rate 0.9490 | pass |
| `calibration_columns` | `T3__survival` | positive | law CTn-c (the censoring effect of L moves by 1.5 at day 10) at n = 8,000, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the survival models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 9 of 1000, rate 0.0090 | pass |
| `calibration_columns` | `T3__visit` | positive | law CTn-c (the censoring effect of L moves by 1.5 at day 10) at n = 8,000, 3 covariates, every Cox model with the products of the treatment (14 columns): the rejection rate at 5% of the global test of the visit models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 10 of 1000, rate 0.0100 | pass |
| `calibration_columns` | `T4__censoring` | positive | law CT, 3 covariates, the default library: the rejection rate at 5% of the global test of the censoring models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 7 of 3000, rate 0.0023 | pass |
| `calibration_columns` | `T4__survival` | positive | law CT, 3 covariates, the default library: the rejection rate at 5% of the global test of the survival models | 95% Wilson upper limit of the rejection rate at most 0.075 | rejections 18 of 3000, rate 0.0060 | pass |
| `calibration_columns` | `T4__visit` | positive | law CT, 3 covariates, the default library: the rejection rate at 5% of the global test of the visit models | no gate: a defect suspect when the 95% Wilson lower limit is above 0.075 | rejections 35 of 3000, rate 0.0117 | pass |
<!-- /generated -->

## Result

Every gated reading passes, and no reading is a defect suspect.

**Size.** The cells that fitted 16 columns on every fold (S1 to S4) reject correct models in 0.019 to
0.036 of fits (survival) and 0.020 to 0.031 (censoring), against 0.009 to 0.016 with three columns. So
the drift toward rejection is visible, and still below 5%. The default library (D1 to D3) rejects in
0.011 to 0.024. At $n = 8000$ with 32 columns, the same $d^2/n$, S5 rejects
in 0.022 and 0.024, close to S1's 0.025 and 0.020 at $n = 2000$. The death
and censoring readings of the longitudinal fits reject correct models in at most 0.011.

**Power.** With the products in every model the tests detect the changing effect in 0.934 and 0.937
of point fits (survival). They detect the changing censoring effect, at its raised sizes, in 0.899 and
0.912. The
longitudinal fits detect it in 0.957 (death) and 0.949 (censoring).

**What the default library detects.** At the sizes of the censored PIT study, fits with 8 covariates
detect the changing event effect in 0.944 and 0.947 of fits (R1, R2), close to the 0.934 and 0.943 with three covariates. They detect the
changing censoring effect in 0.614 and 0.627 (R3, R4), against 0.879 and 0.881 with three covariates.
At the raised sizes they detect it in 0.893 and 0.901 (R7, R8). A missed error prints no verdict, so
lower power means fewer warnings and never a false assurance.

**Correct models that fail.** With 45 columns at $n = 2000$ the test rejects a correct point model in
0.142 (survival) and 0.189 (censoring) of fits. A correct longitudinal model fails in 0.273 and 0.350.
A rejection there does not show that the model is wrong. The registry therefore caps the columns.

**The width that was fitted.** Every fold model of the cells with one library fitted the declared
width. The default library chose the products in 4% to 5% of the survival and censoring fold
models of D1 to D3 and T4. It
mostly fits the narrower model, and the censoring models of T4 hold the treatment alone in 16% of the
folds. So its cells do not carry a cap. The study publishes these shares in
`gates.csv`.

The registry `VERDICT_EVIDENCE` reads its caps from the cells that fitted the width:

| rows | cells | covariates $p$ and $p^2/n$ | columns $d^2/n$ at most |
| --- | --- | --- | --- |
| `censored_pit`, survival and censoring | S1 to S5, with P1 and P2 or P3 and P4 | $p/n \le 0.004$ and $p^2/n \le 0.032$ | 0.128: 16 columns at 2,000 rows, 32 at 8,000 |
| `path_pit`, continuous time, survival | T1 and T2 | unchanged: 3 covariates at 4,000 rows | 0.049: 14 columns at 4,000 rows |
| `path_pit`, continuous time, censoring | T1 and T3 | unchanged: 3 covariates at 8,000 rows | 0.0245: 14 columns at 8,000 rows |

Each cap is the smaller of what the size and the power cells ran. The rows also cite the cells of the
default library, which users run.

`tests/unit/test_calibration_columns_registry.py` recomputes the
caps from the widths that the committed fits recorded, and
[covariates and columns against the rows](../validation-methods.md#covariates-and-columns-against-the-rows)
lists the caps of every test and interval.

The primary sanity row passes: bias $0.00001$, coverage 0.940 and SE ratio 0.989.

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
| `property_cells_total` | 48 | repeated-sampling property cells: 30 gated readings and 18 ungated readings of a correct model |
| `property_cells_passed` | 48 | cells whose own and family verdicts pass |
| `max_standardized_bias` | 0.000421 | largest absolute primary bias in empirical standard deviations |
| `min_coverage` | 0.9400 | lowest measured primary-study coverage |
| `properties[calibration_columns/S1__survival]:rejection_rate` | 0.0250 | S1's survival-run rejection rate |
| `properties[calibration_columns/S2__survival]:rejection_rate` | 0.0190 | S2's survival-run rejection rate |
| `properties[calibration_columns/S3__survival]:rejection_rate` | 0.0357 | S3's survival-run rejection rate |
| `properties[calibration_columns/S4__survival]:rejection_rate` | 0.0237 | S4's survival-run rejection rate |
| `properties[calibration_columns/S5__survival]:rejection_rate` | 0.0220 | S5's survival-run rejection rate |
| `properties[calibration_columns/D1__survival]:rejection_rate` | 0.0237 | D1's survival-run rejection rate |
| `properties[calibration_columns/D2__survival]:rejection_rate` | 0.0130 | D2's survival-run rejection rate |
| `properties[calibration_columns/D3__survival]:rejection_rate` | 0.0190 | D3's survival-run rejection rate |
| `properties[calibration_columns/T1__survival]:rejection_rate` | 0.0113 | T1's survival-run rejection rate |
| `properties[calibration_columns/T4__survival]:rejection_rate` | 0.0060 | T4's survival-run rejection rate |
| `properties[calibration_columns/S1__censoring]:rejection_rate` | 0.0203 | S1's censoring-run rejection rate |
| `properties[calibration_columns/S2__censoring]:rejection_rate` | 0.0280 | S2's censoring-run rejection rate |
| `properties[calibration_columns/S3__censoring]:rejection_rate` | 0.0217 | S3's censoring-run rejection rate |
| `properties[calibration_columns/S4__censoring]:rejection_rate` | 0.0313 | S4's censoring-run rejection rate |
| `properties[calibration_columns/S5__censoring]:rejection_rate` | 0.0237 | S5's censoring-run rejection rate |
| `properties[calibration_columns/D1__censoring]:rejection_rate` | 0.0107 | D1's censoring-run rejection rate |
| `properties[calibration_columns/D2__censoring]:rejection_rate` | 0.0177 | D2's censoring-run rejection rate |
| `properties[calibration_columns/D3__censoring]:rejection_rate` | 0.0137 | D3's censoring-run rejection rate |
| `properties[calibration_columns/T1__censoring]:rejection_rate` | 0.0047 | T1's censoring-run rejection rate |
| `properties[calibration_columns/T4__censoring]:rejection_rate` | 0.0023 | T4's censoring-run rejection rate |
| `properties[calibration_columns/P1__survival]:rejection_rate` | 0.9340 | P1's detection rate on the survival run |
| `properties[calibration_columns/P2__survival]:rejection_rate` | 0.9370 | P2's detection rate on the survival run |
| `properties[calibration_columns/P3__censoring]:rejection_rate` | 0.8990 | P3's detection rate on the censoring run |
| `properties[calibration_columns/P4__censoring]:rejection_rate` | 0.9120 | P4's detection rate on the censoring run |
| `properties[calibration_columns/T2__survival]:rejection_rate` | 0.9570 | T2's detection rate on the survival run |
| `properties[calibration_columns/T3__censoring]:rejection_rate` | 0.9490 | T3's detection rate on the censoring run |
| `properties[calibration_columns/R1__survival]:rejection_rate` | 0.9440 | R1's detection rate with the default library |
| `properties[calibration_columns/R2__survival]:rejection_rate` | 0.9470 | R2's detection rate with the default library |
| `properties[calibration_columns/R5__survival]:rejection_rate` | 0.9430 | R5's detection rate with the default library |
| `properties[calibration_columns/R6__survival]:rejection_rate` | 0.9410 | R6's detection rate with the default library |
| `properties[calibration_columns/R3__censoring]:rejection_rate` | 0.6140 | R3's detection rate with the default library |
| `properties[calibration_columns/R4__censoring]:rejection_rate` | 0.6270 | R4's detection rate with the default library |
| `properties[calibration_columns/R7__censoring]:rejection_rate` | 0.8930 | R7's detection rate with the default library |
| `properties[calibration_columns/R8__censoring]:rejection_rate` | 0.9010 | R8's detection rate with the default library |
| `properties[calibration_columns/K1__survival]:rejection_rate` | 0.1420 | K1's survival-run rejection rate, a correct model with 45 columns |
| `properties[calibration_columns/K1__censoring]:rejection_rate` | 0.1890 | K1's censoring-run rejection rate, a correct model with 45 columns |
| `properties[calibration_columns/K2__survival]:rejection_rate` | 0.2730 | K2's survival-run rejection rate, a correct model with 45 columns |
| `properties[calibration_columns/K2__censoring]:rejection_rate` | 0.3500 | K2's censoring-run rejection rate, a correct model with 45 columns |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals, and the level of the test |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:type_i_ceiling` | 0.1000 | type-I ceiling of the shared rules. No cell of this study reads it; a size cell reads its Wilson upper limit against 0.075 and a control its lower limit |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it; a power cell reads its Wilson lower limit against 0.75 |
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
| There is no cross-implementation evidence | No maintained package computes a censored calibration test. This is Python property evidence only |
| Sizes above 8,000 rows rest on the scaling | The caps let the columns grow as the square root of $n$. S5 measured that at 8,000 rows. At 20,000 rows and 50 columns a pilot of 48 fits rejected 0.021 (survival) and 0.042 (censoring), with Monte Carlo errors of 0.021 and 0.029. That is weak support: no cell ran above 8,000 rows, and the pilot records are not committed. The size of wide longitudinal models was gated at 2,000 rows only |
| Power was measured on models with products, at a larger error for the censoring curve | The gates on power read fits whose models all hold the products. For the censoring curve they read a change of effect larger than that of the censored PIT study. At the smaller change the default library detects 61% to 63% |
| Correct Cox models only | The size was measured with models that hold the true hazard and columns that add nothing. A learner with a larger error for the same number of columns can fail more often |
| Added columns of two kinds | The added columns are independent noise, or bounded functions of the covariates. Strongly correlated covariates were not run |
| One kind of wrong model | The power cells test an effect that changes over time. An omitted interaction between covariates is a [known blind spot](survival-calibration-continuous.md#limitations) of the global test |
| The covariates of the longitudinal fits | The longitudinal size and power cells have three covariates, so the cap on covariates of `path_pit` did not move |
| No panel cell | The rows of `LTMLE` hazard fits keep the seven columns of their own study, because [pilots with 16 columns](longitudinal-calibration.md#limitations) came too near the ceiling |
| The visit clock | Its global reading has no verdict. It rejects correct models in 0.007 to 0.012 of fits here, and in 0.055 with 45 columns |

## Reproduction

The study runs from the repository root with
`python -m tests.canonical.calibration_columns.regenerate --output <scratch>`, into an empty scratch
directory outside the repository. The declared run used three shards at commit `009bf1f9`, about 46
core-hours. The [manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/calibration_columns/manifest.json)
records the seeds, the margins, the laws, the source hashes and the result hashes. The
[gates](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/calibration_columns/gates.csv)
and the [property results](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/calibration_columns/properties.csv)
carry every published row.
