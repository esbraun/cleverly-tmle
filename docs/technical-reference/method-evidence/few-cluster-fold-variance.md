# The centred fold cluster variance at few clusters per fold

**Recorded before** the [outcome floor](../point-treatment-tmle.md#the-outcome-floor) that targeting
resolves from the outcome (X337). A paired screen of the first five draws of each cell at both
versions moves an estimate by at most 0.0003 standard errors and a cell's average standard error by
less than 0.01 percent, and changes the coverage of no interval, so the result stands. The
[recorded-before
ledger](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/recorded-before.md)
identifies the recorded run.

This study validates the interval of a fold-evaluated `TMLE` (`cv_evaluation=True`) fitted with
`id=`. Its variance centres the cluster totals of the curve inside each validation fold and pools
them, and its interval takes $t_{J-V}$ ([few clusters](../inference.md#few-clusters)). The study
reads that interval by training clusters, the clusters outside a validation fold that fit its
models, and measures the floor from which it is calibrated.

No other implementation computes this variance, so the study has no comparator. The publication
policy is `reporting`.

The study was rerun, on the same draws, with the rule of
[Clustered arm estimates](../inference.md#clustered-arm-estimates). Every point estimate is unchanged.
Every cell passes from 4 training clusters, and every control works. Three positive cells at 2 training
clusters read short, and `MINIMUM_FOLD_TRAINING_CLUSTERS` keeps the floor of 4. The
[red-cell ledger](red-cells.md) lists them under `X54-training-floor` and `X313-fitted-propensity-floor`.

| part | what it is | status |
| --- | --- | --- |
| primary | `equal10` with $V = 5$ and $J = 20$ (16 training clusters), 1,000 replications: the two arm means and the ATE | the accuracy table below. Every row passes |
| property family `fold_variance_calibration` | twelve cells, two laws by six designs $(V, J)$, on 8,000 draws each. Every draw fits twice, once with the propensity estimated and once with it declared known, and reads eight arms off the two fits | the tables below give the verdicts |
| comparator runs | none | no other implementation centres the cluster totals within folds |

## What was fitted

Law `equal10` holds equal clusters of 10 rows with a cluster latent in the outcome and an
informative propensity, and its cells measure the ATE. Law `cluster_covariate` adds a cluster-level
covariate to the outcome, and its cells measure the arm-1 mean, which carries the cluster effect
that the ATE nearly cancels. The designs are $(V, J)$ = (2, 4), (2, 8), (2, 12), (5, 10), (5, 20)
and (5, 30). They give 2, 4 and 6 clusters per validation fold at each $V$, and 2, 4, 6, 8, 16 and
24 training clusters, the axis each configuration's floor is read on.

Each fit is `TMLE(cv_evaluation=True, targeting_scheme="pooled")` with grouped folds, unpenalized
logistic regressions in $W_1$ and $W_2$, propensity bounds (0.01, 0.99), and `id=`. The
`known_propensity` configuration refits the same draw with the law's propensity declared through
`treatment_probabilities=`. The laws, sizes and seeds are in
`tests/studies/few_cluster_fold_variance.py`, and `tests/unit/test_few_cluster_fold_variance_design.py`
recomputes them.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 clusters of 10 rows with a cluster latent in the outcome and an informative propensity, a fold-evaluated TMLE with five grouped folds and unpenalized logistic learners, the shipped report | `ate` | average treatment effect | `cleverly` | -0.0134 to 0.0039 | 0.9540 | 1.0185 | pass |
| 20 clusters of 10 rows with a cluster latent in the outcome and an informative propensity, a fold-evaluated TMLE with five grouped folds and unpenalized logistic learners, the shipped report | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.0059 to 0.0039 | 0.9520 | 0.9983 | pass |
| 20 clusters of 10 rows with a cluster latent in the outcome and an informative propensity, a fold-evaluated TMLE with five grouped folds and unpenalized logistic learners, the shipped report | `ey1` | counterfactual mean under treatment | `cleverly` | -0.0147 to 0.0032 | 0.9510 | 1.0164 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because no other implementation computes
the centred fold cluster variance. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8865 to 0.9043, all-draw coverage 0.8865 to 0.9043, variance ratio 0.6444, 0.6166 to 0.6735 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__iid_t_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.3564, 0.3543 to 0.3589 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__known_deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8868 to 0.9045, all-draw coverage 0.8868 to 0.9045, variance ratio 0.6480, 0.6207 to 0.6765 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__known_propensity` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9370 to 0.9504, all-draw coverage 0.9370 to 0.9504, variance ratio 1.0125, 0.9697 to 1.0577 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__normal_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.9085 to 0.9245, all-draw coverage 0.9085 to 0.9245, variance ratio 1.0069, 0.9654 to 1.0534 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__pooled_centered` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9386 to 0.9518, all-draw coverage 0.9386 to 0.9518, variance ratio 1.0035, 0.9618 to 1.0488 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__t_j_minus_2_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9377 to 0.9510, all-draw coverage 0.9377 to 0.9510, variance ratio 1.0069, 0.9636 to 1.0513 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j12__t_reference` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 12 (6 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9377 to 0.9510, all-draw coverage 0.9377 to 0.9510, variance ratio 1.0069, 0.9637 to 1.0517 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8824 to 0.9004, all-draw coverage 0.8822 to 0.9003, variance ratio 0.5781, 0.5496 to 0.6086 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__iid_t_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.4164, 0.4079 to 0.4265 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__known_deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8960 to 0.9130, all-draw coverage 0.8959 to 0.9129, variance ratio 0.6413, 0.6102 to 0.6740 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__known_propensity` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9218 to 0.9367, all-draw coverage 0.9217 to 0.9366, variance ratio 1.0021, 0.9536 to 1.0511 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__normal_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.7738 to 0.7976, all-draw coverage 0.7737 to 0.7975, variance ratio 0.9032, 0.8579 to 0.9513 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__pooled_centered` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9320 to 0.9459, all-draw coverage 0.9319 to 0.9458, variance ratio 0.8628, 0.8217 to 0.9069 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__t_j_minus_2_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9126 to 0.9283, all-draw coverage 0.9125 to 0.9282, variance ratio 0.9032, 0.8592 to 0.9514 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j4__t_reference` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 4 (2 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9126 to 0.9283, all-draw coverage 0.9125 to 0.9282, variance ratio 0.9032, 0.8577 to 0.9497 | **fail** |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8833 to 0.9012, all-draw coverage 0.8833 to 0.9012, variance ratio 0.6245, 0.5984 to 0.6518 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__iid_t_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.3580, 0.3542 to 0.3617 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__known_deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8872 to 0.9049, all-draw coverage 0.8872 to 0.9049, variance ratio 0.6318, 0.6053 to 0.6594 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__known_propensity` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9322 to 0.9460, all-draw coverage 0.9322 to 0.9460, variance ratio 0.9872, 0.9452 to 1.0319 | pass |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__normal_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.8839 to 0.9018, all-draw coverage 0.8839 to 0.9018, variance ratio 0.9758, 0.9338 to 1.0203 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__pooled_centered` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9373 to 0.9507, all-draw coverage 0.9373 to 0.9507, variance ratio 0.9708, 0.9303 to 1.0135 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__t_j_minus_2_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9298 to 0.9439, all-draw coverage 0.9298 to 0.9439, variance ratio 0.9758, 0.9335 to 1.0201 | reported |
| `fold_variance_calibration` | `cluster_covariate__v2_j8__t_reference` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 2 and J = 8 (4 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9298 to 0.9439, all-draw coverage 0.9298 to 0.9439, variance ratio 0.9758, 0.9338 to 1.0182 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8898 to 0.9073, all-draw coverage 0.8898 to 0.9073, variance ratio 0.6469, 0.6203 to 0.6775 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__iid_t_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.3508, 0.3470 to 0.3553 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__known_deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8898 to 0.9073, all-draw coverage 0.8898 to 0.9073, variance ratio 0.6468, 0.6188 to 0.6764 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__known_propensity` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9338 to 0.9475, all-draw coverage 0.9338 to 0.9475, variance ratio 1.0106, 0.9676 to 1.0564 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__normal_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.8768 to 0.8952, all-draw coverage 0.8768 to 0.8952, variance ratio 1.0108, 0.9658 to 1.0580 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__pooled_centered` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9583 to 0.9691, all-draw coverage 0.9583 to 0.9691, variance ratio 1.0055, 0.9638 to 1.0493 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__t_j_minus_2_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9154 to 0.9308, all-draw coverage 0.9154 to 0.9308, variance ratio 1.0108, 0.9683 to 1.0578 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j10__t_reference` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 10 (8 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9345 to 0.9482, all-draw coverage 0.9345 to 0.9482, variance ratio 1.0108, 0.9672 to 1.0566 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8851 to 0.9029, all-draw coverage 0.8851 to 0.9029, variance ratio 0.6630, 0.6347 to 0.6920 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__iid_t_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.3512, 0.3492 to 0.3529 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__known_deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8855 to 0.9033, all-draw coverage 0.8855 to 0.9033, variance ratio 0.6628, 0.6347 to 0.6926 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__known_propensity` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9431 to 0.9558, all-draw coverage 0.9431 to 0.9558, variance ratio 1.0356, 0.9938 to 1.0809 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__normal_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.9251 to 0.9396, all-draw coverage 0.9251 to 0.9396, variance ratio 1.0360, 0.9920 to 1.0817 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__pooled_centered` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9482 to 0.9603, all-draw coverage 0.9482 to 0.9603, variance ratio 1.0363, 0.9942 to 1.0837 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__t_j_minus_2_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9396 to 0.9527, all-draw coverage 0.9396 to 0.9527, variance ratio 1.0360, 0.9938 to 1.0832 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j20__t_reference` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 20 (16 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9433 to 0.9560, all-draw coverage 0.9433 to 0.9560, variance ratio 1.0360, 0.9925 to 1.0819 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8766 to 0.8950, all-draw coverage 0.8766 to 0.8950, variance ratio 0.6302, 0.6047 to 0.6564 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__iid_t_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.3551, 0.3536 to 0.3563 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__known_deflated_control` | control | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8758 to 0.8943, all-draw coverage 0.8758 to 0.8943, variance ratio 0.6297, 0.6040 to 0.6569 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__known_propensity` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9422 to 0.9550, all-draw coverage 0.9422 to 0.9550, variance ratio 0.9839, 0.9429 to 1.0257 | pass |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__normal_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.9297 to 0.9438, all-draw coverage 0.9297 to 0.9438, variance ratio 0.9847, 0.9444 to 1.0267 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__pooled_centered` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9431 to 0.9558, all-draw coverage 0.9431 to 0.9558, variance ratio 0.9838, 0.9447 to 1.0265 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__t_j_minus_2_reference` | diagnostic | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9403 to 0.9534, all-draw coverage 0.9403 to 0.9534, variance ratio 0.9847, 0.9447 to 1.0268 | reported |
| `fold_variance_calibration` | `cluster_covariate__v5_j30__t_reference` | positive | a cluster-level covariate in the outcome, the arm-1 mean, V = 5 and J = 30 (24 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9419 to 0.9548, all-draw coverage 0.9419 to 0.9548, variance ratio 0.9847, 0.9464 to 1.0279 | pass |
| `fold_variance_calibration` | `equal10__v2_j12__deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8652 to 0.8844, all-draw coverage 0.8652 to 0.8844, variance ratio 0.6367, 0.6099 to 0.6664 | pass |
| `fold_variance_calibration` | `equal10__v2_j12__iid_t_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.7202, 0.7162 to 0.7249 | pass |
| `fold_variance_calibration` | `equal10__v2_j12__known_deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8714 to 0.8902, all-draw coverage 0.8714 to 0.8902, variance ratio 0.6432, 0.6166 to 0.6727 | pass |
| `fold_variance_calibration` | `equal10__v2_j12__known_propensity` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9286 to 0.9428, all-draw coverage 0.9286 to 0.9428, variance ratio 1.0050, 0.9627 to 1.0501 | pass |
| `fold_variance_calibration` | `equal10__v2_j12__normal_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.8925 to 0.9098, all-draw coverage 0.8925 to 0.9098, variance ratio 0.9949, 0.9520 to 1.0391 | reported |
| `fold_variance_calibration` | `equal10__v2_j12__pooled_centered` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9144 to 0.9299, all-draw coverage 0.9144 to 0.9299, variance ratio 0.8655, 0.8289 to 0.9039 | reported |
| `fold_variance_calibration` | `equal10__v2_j12__t_j_minus_2_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9250 to 0.9395, all-draw coverage 0.9250 to 0.9395, variance ratio 0.9949, 0.9522 to 1.0410 | reported |
| `fold_variance_calibration` | `equal10__v2_j12__t_reference` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 12 (6 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9250 to 0.9395, all-draw coverage 0.9250 to 0.9395, variance ratio 0.9949, 0.9526 to 1.0402 | pass |
| `fold_variance_calibration` | `equal10__v2_j4__deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.9037 to 0.9206, all-draw coverage 0.8517 to 0.8717, variance ratio 0.8648, 0.8206 to 0.9127 | pass |
| `fold_variance_calibration` | `equal10__v2_j4__iid_t_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.7745, 0.7618 to 0.7897 | pass |
| `fold_variance_calibration` | `equal10__v2_j4__known_deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.9197 to 0.9352, all-draw coverage 0.8666 to 0.8857, variance ratio 0.8869, 0.8444 to 0.9332 | pass |
| `fold_variance_calibration` | `equal10__v2_j4__known_propensity` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9456 to 0.9583, all-draw coverage 0.8905 to 0.9080, variance ratio 1.3857, 1.3177 to 1.4554 | **fail** |
| `fold_variance_calibration` | `equal10__v2_j4__normal_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.7951 to 0.8186, all-draw coverage 0.7499 to 0.7745, variance ratio 1.3512, 1.2820 to 1.4268 | reported |
| `fold_variance_calibration` | `equal10__v2_j4__pooled_centered` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9323 to 0.9465, all-draw coverage 0.8782 to 0.8965, variance ratio 0.8942, 0.8506 to 0.9411 | reported |
| `fold_variance_calibration` | `equal10__v2_j4__t_j_minus_2_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9311 to 0.9455, all-draw coverage 0.8772 to 0.8956, variance ratio 1.3512, 1.2803 to 1.4264 | reported |
| `fold_variance_calibration` | `equal10__v2_j4__t_reference` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 4 (2 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9311 to 0.9455, all-draw coverage 0.8772 to 0.8956, variance ratio 1.3512, 1.2818 to 1.4258 | **fail** |
| `fold_variance_calibration` | `equal10__v2_j8__deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8697 to 0.8886, all-draw coverage 0.8678 to 0.8868, variance ratio 0.6858, 0.6551 to 0.7188 | pass |
| `fold_variance_calibration` | `equal10__v2_j8__iid_t_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.7247, 0.7190 to 0.7314 | pass |
| `fold_variance_calibration` | `equal10__v2_j8__known_deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8742 to 0.8928, all-draw coverage 0.8723 to 0.8910, variance ratio 0.6694, 0.6401 to 0.7005 | pass |
| `fold_variance_calibration` | `equal10__v2_j8__known_propensity` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9249 to 0.9395, all-draw coverage 0.9229 to 0.9376, variance ratio 1.0460, 1.0012 to 1.0934 | pass |
| `fold_variance_calibration` | `equal10__v2_j8__normal_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.8699 to 0.8888, all-draw coverage 0.8680 to 0.8870, variance ratio 1.0716, 1.0233 to 1.1226 | reported |
| `fold_variance_calibration` | `equal10__v2_j8__pooled_centered` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9078 to 0.9239, all-draw coverage 0.9057 to 0.9220, variance ratio 0.8616, 0.8246 to 0.9019 | reported |
| `fold_variance_calibration` | `equal10__v2_j8__t_j_minus_2_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9209 to 0.9358, all-draw coverage 0.9188 to 0.9339, variance ratio 1.0716, 1.0249 to 1.1238 | reported |
| `fold_variance_calibration` | `equal10__v2_j8__t_reference` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 2 and J = 8 (4 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9209 to 0.9358, all-draw coverage 0.9188 to 0.9339, variance ratio 1.0716, 1.0244 to 1.1227 | pass |
| `fold_variance_calibration` | `equal10__v5_j10__deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8834 to 0.9013, all-draw coverage 0.8830 to 0.9010, variance ratio 0.6817, 0.6527 to 0.7130 | pass |
| `fold_variance_calibration` | `equal10__v5_j10__iid_t_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.7357, 0.7280 to 0.7451 | pass |
| `fold_variance_calibration` | `equal10__v5_j10__known_deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8827 to 0.9007, all-draw coverage 0.8824 to 0.9004, variance ratio 0.6600, 0.6315 to 0.6893 | pass |
| `fold_variance_calibration` | `equal10__v5_j10__known_propensity` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9324 to 0.9463, all-draw coverage 0.9320 to 0.9459, variance ratio 1.0313, 0.9859 to 1.0783 | pass |
| `fold_variance_calibration` | `equal10__v5_j10__normal_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.8716 to 0.8904, all-draw coverage 0.8713 to 0.8900, variance ratio 1.0652, 1.0183 to 1.1153 | reported |
| `fold_variance_calibration` | `equal10__v5_j10__pooled_centered` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9431 to 0.9558, all-draw coverage 0.9427 to 0.9555, variance ratio 0.9501, 0.9105 to 0.9918 | reported |
| `fold_variance_calibration` | `equal10__v5_j10__t_j_minus_2_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9113 to 0.9271, all-draw coverage 0.9110 to 0.9268, variance ratio 1.0652, 1.0202 to 1.1141 | reported |
| `fold_variance_calibration` | `equal10__v5_j10__t_reference` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 10 (8 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9321 to 0.9460, all-draw coverage 0.9318 to 0.9457, variance ratio 1.0652, 1.0185 to 1.1136 | pass |
| `fold_variance_calibration` | `equal10__v5_j20__deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8855 to 0.9033, all-draw coverage 0.8855 to 0.9033, variance ratio 0.6702, 0.6420 to 0.6996 | pass |
| `fold_variance_calibration` | `equal10__v5_j20__iid_t_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.7214, 0.7172 to 0.7257 | pass |
| `fold_variance_calibration` | `equal10__v5_j20__known_deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8826 to 0.9006, all-draw coverage 0.8826 to 0.9006, variance ratio 0.6648, 0.6372 to 0.6935 | pass |
| `fold_variance_calibration` | `equal10__v5_j20__known_propensity` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9418 to 0.9547, all-draw coverage 0.9418 to 0.9547, variance ratio 1.0388, 0.9949 to 1.0854 | pass |
| `fold_variance_calibration` | `equal10__v5_j20__normal_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.9226 to 0.9374, all-draw coverage 0.9226 to 0.9374, variance ratio 1.0473, 1.0025 to 1.0929 | reported |
| `fold_variance_calibration` | `equal10__v5_j20__pooled_centered` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9439 to 0.9565, all-draw coverage 0.9439 to 0.9565, variance ratio 1.0059, 0.9643 to 1.0503 | reported |
| `fold_variance_calibration` | `equal10__v5_j20__t_j_minus_2_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9385 to 0.9517, all-draw coverage 0.9385 to 0.9517, variance ratio 1.0473, 1.0037 to 1.0933 | reported |
| `fold_variance_calibration` | `equal10__v5_j20__t_reference` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 20 (16 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9411 to 0.9541, all-draw coverage 0.9411 to 0.9541, variance ratio 1.0473, 1.0034 to 1.0943 | pass |
| `fold_variance_calibration` | `equal10__v5_j30__deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the estimated-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8769 to 0.8953, all-draw coverage 0.8769 to 0.8953, variance ratio 0.6549, 0.6287 to 0.6829 | pass |
| `fold_variance_calibration` | `equal10__v5_j30__iid_t_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the paired variance with no clustering, against the cluster SE | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 | median paired IID/cluster SE ratio 0.7202, 0.7174 to 0.7235 | pass |
| `fold_variance_calibration` | `equal10__v5_j30__known_deflated_control` | control | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the known-propensity variance times 0.64 | the positive rule must fail | shown coverage 0.8741 to 0.8927, all-draw coverage 0.8741 to 0.8927, variance ratio 0.6512, 0.6250 to 0.6796 | pass |
| `fold_variance_calibration` | `equal10__v5_j30__known_propensity` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the shipped interval, propensity declared known | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9390 to 0.9522, all-draw coverage 0.9390 to 0.9522, variance ratio 1.0175, 0.9767 to 1.0616 | pass |
| `fold_variance_calibration` | `equal10__v5_j30__normal_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the shipped variance on the normal reference | none. The row is a diagnostic and states no verdict | shown coverage 0.9295 to 0.9437, all-draw coverage 0.9295 to 0.9437, variance ratio 1.0233, 0.9828 to 1.0662 | reported |
| `fold_variance_calibration` | `equal10__v5_j30__pooled_centered` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the fold curves re-centred at the pooled point | none. The row is a diagnostic and states no verdict | shown coverage 0.9406 to 0.9536, all-draw coverage 0.9406 to 0.9536, variance ratio 1.0015, 0.9624 to 1.0434 | reported |
| `fold_variance_calibration` | `equal10__v5_j30__t_j_minus_2_reference` | diagnostic | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the shipped variance on t with J - 2 degrees of freedom | none. The row is a diagnostic and states no verdict | shown coverage 0.9397 to 0.9528, all-draw coverage 0.9397 to 0.9528, variance ratio 1.0233, 0.9819 to 1.0664 | reported |
| `fold_variance_calibration` | `equal10__v5_j30__t_reference` | positive | equal clusters of 10 rows, cluster latent in the outcome, the ATE, V = 5 and J = 30 (24 training clusters): the shipped interval, propensity estimated | the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at least 0.8649 | shown coverage 0.9409 to 0.9538, all-draw coverage 0.9409 to 0.9538, variance ratio 1.0233, 0.9823 to 1.0673 | pass |
<!-- /generated -->

| clause | rows | what it reads |
| --- | --- | --- |
| shown coverage in band | `t_reference`, `known_propensity` | the exact 99% interval of coverage over the draws that show an interval, inside [0.92, 0.98] |
| all-draw coverage floor | the same rows | the exact 99% lower end of coverage over every requested draw, a withheld or lost draw a miss, at least 0.90 |
| variance ratio lower end | the same rows | the 99% percentile-bootstrap lower end of the mean squared SE over the variance of the estimates, at least 0.8649 |
| deflated variance fails the positive rule | `deflated_control`, `known_deflated_control` | the positive's variance times 0.64 must fail one of the three clauses above |
| median paired iid/cluster se ratio under its ceiling | `iid_t_control` | the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95 |

Every IID control sees the cluster effect, and every deflated control fails the positive rule, also at 2
training clusters. The closest is the known `equal10__v2_j4` control, whose shown coverage starts at
0.9197 against 0.92.

The positive rule gates the variance ratio's lower end only. With an estimated propensity on few
training clusters, a few draws report an SE of up to 4.1 SDs of the estimate and carry the mean
squared SE. The coverage band's upper leg still gates a variance too large on typical draws.

## The declared route

`declared_route` in `tests/studies/few_cluster_fold_variance_properties.py` maps the committed
summary to each configuration's route, and the design test recomputes it.

| configuration | route in the first run | route in this run | shipped floor |
| --- | --- | --- | --- |
| propensity estimated | training floor, 4 | defect suspect, floor 4: `cluster_covariate__v2_j4__t_reference` reads a variance-ratio lower end of 0.858 against 0.8649 | 4 |
| propensity known | training floor, 4 | training floor, 4 | 4 |

**The shipped floor departs from the declared route for one configuration.** A defect suspect ships no
floor under the declared rule. The library keeps 4 with the propensity estimated, because every cell
passes from 4 and the diagnosis below finds no defect in the one short cell.

**The suspect cell is no defect of the variance.** The declared rule calls every short variance a
suspect until it is diagnosed. The same draws, folds and variance rule with the propensity declared
known give a variance ratio of 1.00. A propensity fitted on 2 clusters raises the variance of the
estimate by 16 percent on this law, and the mean squared SE by 5 percent. An influence-curve variance
does not read the error of a fitted propensity, which is second order and large at 2 training clusters.
At 4 training clusters the fitted propensity adds 2 percent and the cell passes. So the limit is the
training complement, which the floor of 4 covers: a fit below it takes `few_cluster_plugin`.
`X313-fitted-propensity-floor` holds the cell.

The pilot predicted reds at 2 training clusters in both configurations and at `equal10__v2_j8` with
the propensity known (`PREDICTED_RED`). In the first run and in this one `cluster_covariate__v2_j4` and
`equal10__v2_j8` pass with the propensity known, and the other three are red. In the run at release
0.2.12 the intervals were too wide, all five passed, and two deflated controls did not fail. The
prediction is recorded as made. No rule, threshold or floor changed after the verdicts.

## Reported readings

These readings carry no verdict.

- The variance ratio is 0.98 to 1.07 in every positive cell from 4 training clusters. At 2 it reads 0.90
  and 1.00 on the covariate law, and 1.35 and 1.39 on `equal10`, with the propensity estimated and known.
- At 2 training clusters 443 of the 8,000 `equal10` draws (5.5%) withhold their interval. All-draw
  coverage there is 0.887 with the propensity estimated and 0.900 with it known, and both 99% lower
  ends lie below the floor of 0.90.
- The `t_j_minus_2_reference`, `normal_reference` and `pooled_centered` arms read the same fits on
  other references or centrings, and are reported only.

## Red-cell route

The study is registered under `reporting`. The red-cell readings and every outcome's route were
declared before the run in `tests/canonical/few_cluster_fold_variance/regenerate.py`.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 200 | observations per replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 57 | gated property cells passing |
| `property_cells_total` | 60 | gated property cells reported |
| `max_standardized_bias` | 0.0524 | largest primary standardized bias |
| `min_coverage` | 0.9510 | lowest primary coverage |
| `properties[fold_variance_calibration/cluster_covariate__v2_j4__t_reference]:shown_coverage` | 0.9207 | shown coverage of the covariate cell at 2 training clusters |
| `properties[fold_variance_calibration/equal10__v2_j4__t_reference]:all_draw_coverage` | 0.8866 | all-draw coverage of the estimated `equal10` cell at 2 |
| `properties[fold_variance_calibration/equal10__v2_j4__known_propensity]:all_draw_coverage` | 0.8995 | all-draw coverage of the known `equal10` cell at 2 |
| `properties[fold_variance_calibration/cluster_covariate__v2_j4__t_reference]:variance_ratio` | 0.9032 | variance ratio of the covariate cell at 2 training clusters |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | primary coverage floor |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound. Its square, 0.8649, is the variance-ratio lower end |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound, the lower edge of the shown-coverage band |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound, the upper edge of the shown-coverage band |
| `margin:type_i_ceiling` | 0.1000 | type-I upper bound. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin in pooled SDs. No cell of this study reads it |
| `margin:rmse_noninferiority` | 1.1000 | RMSE-ratio noninferiority bound. No cell of this study reads it |
| `margin:coverage_noninferiority` | -0.0250 | coverage-difference noninferiority bound. No cell of this study reads it |
| `margin:calibration_noninferiority` | 0.0500 | calibration-excess noninferiority bound. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | minimum power lower bound. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | expected root-n slope. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | root-n slope lower bound. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | root-n slope upper bound. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate the interval must exclude. No cell of this study reads it |
| `margin:subject_failure_bound` | 0.0100 | declared share of replications a cell may lose to a recordable fitting failure |
| `margin:subject_failures_allowed` | 10 | the same bound, in primary replications |

## Limitations

- **Equal clusters and equal folds.** Every design has equal cluster sizes and $J/V$ clusters in
  every validation fold. Unequal folds make $t_{J-V}$ an approximation.
- **Parametric learners.** Every fit uses unpenalized logistic regressions on main terms. Wang et
  al. (2024), Remark 3, caution against flexible learners at about 20 clusters.
- **Two laws, binary outcomes, a binary treatment.** The ATE on `equal10` and the arm-1 mean on
  `cluster_covariate`; no weights, strata or missing outcomes.
- **Two fold counts.** $V = 2$ and 5 only, with 2 to 6 clusters per validation fold.
- **No comparator.** No other implementation centres the cluster totals within folds.
