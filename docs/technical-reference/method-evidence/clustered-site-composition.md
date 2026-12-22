# Clustered TMLE when few sites respond to treatment

A clustered interval describes a [population of clusters](../inference.md#a-population-of-clusters).
This study measures how often it covers the population average when only a tenth of the clusters
respond to treatment, so that a sample can hold few of them or none.

SUMMARY

No other implementation claims this interval in that case, so the study has no comparator. The
publication policy is `reporting`. The study licenses no support row and moves no label. Its readings
are the stated limits of the rows `T11.in_sample`, `T11.stacked` and `T12`.

## What was fitted

Each draw has 26, 52 or 104 clusters, of 42 rows each or of 30 to 140 rows with the same mean.
Treatment is assigned by row with probability 1/2, and the outcome is binary with a risk of 0.10
without treatment. Three laws say which clusters respond.

| law | clusters that respond | effect in them | average effect |
| --- | --- | --- | --- |
| `rare` | a tenth, drawn independently of size | 0.60 | 0.06 |
| `common` | half | 0.60 | 0.30 |
| `constant` | all | 0.06 | 0.06 |

The subject is `TMLE` with `id=` and main-terms logistic regressions, which are correct for these
laws. It is fitted in sample at every count, and stacked with grouped folds at 26 clusters. Each cell
has 10,000 draws, and 20,000 at 104 equal clusters. The law, designs and seeds are in
`tests/studies/clustered_site_composition.py`, and
`tests/unit/test_clustered_site_composition_design.py` recomputes the declaration.

## Accuracy against known truth

<!-- generated: accuracy -->
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because none claims this interval when a kind
of cluster is rare. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
<!-- /generated -->

## The declared reading

The pilots predicted a shortfall in some `rare` cells of `ate` and `ey1`, and the study declared
before the run which ones and what would confirm the cause. A red cell reads as the predicted
shortfall only if all of these hold. Any other red cell is a suspected defect.

| clause | what it rules out |
| --- | --- |
| the misses fall in draws with fewer responding clusters than expected | a cause other than the composition of the sample |
| the root-mean-square SE is not below the empirical SD | a standard error that is too small |
| coverage is not below the pilots' 99% predictive interval | a shortfall much deeper than predicted |
| the IID control fails as it must | a design where clustering does not matter |
| the bias is under 0.10 SD with its 99% margin | a biased estimate |
| the small-sample leverage factor equals its value by hand | a lost correction |
| every `common` and `constant` cell of the same design passes | a fault of the interval at these sizes |

A draw also stops the run when its interval is not its cluster-robust SE times the critical value of
its declared reference.

READINGS

## Red-cell route

ROUTE

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |

## Limitations

- **One share and one effect.** A tenth of the clusters respond, with an effect of 0.60. A rarer kind
  or a larger effect can do worse, and the lowest coverage here is not a bound.
- **Three counts.** 26, 52 and 104 clusters in sample, and 26 stacked. Nothing is measured at 13
  clusters, and this study does not clear the interval there.
- **Point treatment, binary outcome.** Treatment is assigned by row, with no weights, strata, missing
  outcomes or adaptive learners. Longitudinal and other clustered intervals carry the same condition by
  argument, not by a measurement here.
- **Fold-evaluated fits** are not measured.
- **No comparator.** No other implementation claims this interval when a kind of cluster is rare.
