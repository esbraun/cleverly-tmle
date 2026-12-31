# Coefficient intervals that a cumulative bound makes too narrow

This study checks when {class}`~cleverly.longitudinal.LTMLE` and
{class}`~cleverly.longitudinal.SDR` withhold the interval of a working-model or blip coefficient because
their cumulative bound clips rows. A coefficient reports no interval when its bound ratio is below 0.95 and
its omission reach is at least 0.65, both defined in [cumulative clipping](../msm-projections.md#cumulative-clipping).
Before this rule every interval here was shown. No external package ships the rule, so no
implementation is compared, and the zero-row equivalence artifact records the absence.

## What was tested

Each draw is fitted twice with one seed: at the bound of its cell (`bounded`) and at `(1e-6, 1)` (`open`),
which clips no row. The laws are simulated, their rows are independent and carry no weights, and their
truths are finite sums or integrals. Each cell reads one coefficient of its fit.

| cells | what they are | what must hold |
| --- | --- | --- |
| `C1` to `C9`, `I8` | the clipping makes the interval too narrow | at least 0.99 of the intervals are withheld, and more than 0.105 of the withheld ones miss, while the unclipped fit covers at least 0.925 on the same draws |
| `S1` to `S4` | another coefficient of the fits of `C1` to `C4`, on which the bound costs little | at least 0.99 of the intervals are shown, and they cover at least 0.925 |
| `N1`, `N2` | the models of `C1` and `C6` under `g_bounds="auto"` | as for `S1` to `S4` |
| `O` | an ordinary design under `"auto"` | as for `S1` to `S4`, and at most 0.015 of the shown intervals miss where the unclipped fit covers. Over all its coefficients at most 0.01 of the intervals are lost while every plan and contrast that they read is shown |
| `E1`, `E2` | the readings lie near a cut | at least 12,000 of 30,000 intervals are shown and 4,500 withheld. The shown ones cover at least 0.90, and the unclipped fit covers at least 0.925 on the same draws |
| `Mix` | a law built against the reach: many rows just under the bound, few far under it, and a constant outcome model | at least 29,000 of 80,000 intervals are shown and 12,000 withheld. The shown ones cover at least 0.90, and so do those that the reach alone keeps |
| `Rare` | the model of `O` with rare treatment | nothing. It is reported only |

Each share is held to its line by an exact one-sided 99.5% limit. `C1`, `C2` and `C3` are one model fitted in
sample, with five folds and by `SDR`. `I8` reads the law of `C8` in the inner model of the treated mean
at the second visit, from which the blip is formed.

The gates, cells and draw counts were fixed after a pilot on separate draws, and
[`gates.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/gates.csv)
holds each verdict.

## Accuracy against known truth

<!-- generated: accuracy -->
<!-- /generated -->

## Theory properties

The coverage in this table is that of all intervals of a cell, as if none were withheld.

<!-- generated: properties -->
<!-- /generated -->

## Result

TODO-RESULT

[`readings.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/readings.csv)
holds these numbers for each cell, on all draws and on those with and without an interval.

## Fitting failures

No fit failed in any cell with a gate or in the primary scenario. In `Rare`, TODO-N of 4,000 draws gave no fit.
In each of them a line in the covariates separates the two outcomes among the few people on one plan, so the unpenalized logistic regression of an
outcome model has no finite solution, and both arms stop with an error.

The declared design ended the run at any failed fit. The run stopped at three such draws of `Rare`. The
exception for them was therefore written during the run, after those failures and before any result was read. It names
in advance every draw of `Rare` whose data separate the outcome, found from the data alone by a linear
program, and an earlier form of the exception was replaced by it. Any other failure still ends the run. No draw was
repeated or replaced.

The missing draws depend on the data, so the coverage of `Rare` describes the draws that could be fitted. It
is TODO at the bound on those draws. Over all 4,000 it lies between TODO, with every failed draw counted
as a miss, and TODO, with every one counted as a hit. `Rare` carries no gate, so no verdict rests on it.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured from
the committed results and checked at the precision printed.

TODO-TABLE

## Limitations

| limit | what it means for use |
| --- | --- |
| independent, unweighted rows only | the ratio also has a form for clusters and observation weights. This study does not check its coverage, and no supported label rests on this study |
| the shown intervals are not all nominal | an interval with a ratio below 0.95 and a small reach, and one near a cut, is held to 0.90 and not to 0.95 |
| the rule withholds intervals that cover | TODO-LOSS |
| a wrong outcome model with few clipped followers | `Mix` has many followers under the bound. With a dozen or fewer an interval that the reach keeps can cover less |
| a coefficient that few rows decide | [a different rule](../msm-projections.md#coefficients-that-few-rows-decide) judges it, and clipping is not its cause |
| one or two visits | no design here has more |
| few models and simple learners | saturated and linear terms in the plan, the dose, a stratum and one modifier, with cell means, `GLM` and constant models. No flexible learner |
| `SDR` in two cells | `C3` and `S3` |
| no comparator | no canonical implementation is compared, because no external package ships this rule. The evidence is known truth and paired arms, never agreement with another implementation |

## Reproduction

`tests/canonical/msm_cumulative_bound/regenerate.py` is the run, made in eight shards and merged. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/manifest.json)
records the commit, the seeds and the artifact hashes, and
[`properties.csv`](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/msm_cumulative_bound/properties.csv)
holds every cell's measured row.
