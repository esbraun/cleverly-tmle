# Clustered TMLE intervals on a t reference at few clusters

This study measures the Student $t$ reference that a clustered fit takes below 40 clusters with
positive weight mass. An estimate that reads $J$ such clusters uses $J-2$ degrees of freedom, as
Nugent et al. (2024), Section 2.2, last paragraph, recommend. A fold-evaluated estimate over $V$
folds uses $J-V$ at every cluster count, because its variance centers the cluster totals inside
each fold.

Below its interval floor a fit carries the experimental label. The floor is 10
clusters for most point-treatment fits and 20 for longitudinal ones, and lower only for the one
contrast that a few-cluster floor study measured for that fit family.
[Few clusters](../inference.md#few-clusters) gives each floor.

The publication policy is `reporting`, so every cell may read red. Before the run,
[F28](../../roadmap.md#f28-finite-sample-limits-of-clustered-intervals) was declared the owner of
any red cell. The one red cell of the current run is too wide, not too narrow, and has its own
owner ([The rerun with arm leverage](#the-rerun-with-arm-leverage)). The policy, the laws, the learners and every
budget were declared before the run.

## What was compared

The primary rows pair in-sample `LTMLE` on one treatment node with R `ltmle` 1.3-0 at 20
clusters. Each draw reads the informative law of `tests/studies/clustered_unequal_laws.py`, with
sizes uniform on 2 to 18.

| setting | `cleverly` | R `ltmle` 1.3-0 |
| --- | --- | --- |
| construction | in-sample LTMLE, plans `always` and `never` | `ltmle` with `abar = 1` and `abar = 0` |
| treatment mechanism | exact propensity | the identical probabilities as a numeric `gform` |
| outcome regression | quasibinomial GLM in W1 and W2 among each plan's followers | `Q.kplus1 ~ W1 + W2`, `stratify = TRUE` |
| independent unit | cluster sums | `id=`, the household curve |
| reference distribution | $t$ with $J-2$ degrees of freedom | $t$ with $J-1$ below 100 clusters |

The point estimates and the household standard errors are the same quantity. The intervals differ
by a declared convention, so this package's interval is never narrower than `ltmle`'s. The R runner
checks that its household standard error equals `ltmle`'s own to $10^{-10}$.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat" against "do not treat" | `cleverly` | 0.0031 to 0.0242 | 0.9460 | 0.9567 | pass |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat" against "do not treat" | R `ltmle` | 0.0031 to 0.0242 | 0.9400 | 0.9388 | pass |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ey_regimen[always]` | mean outcome under the plan treat | `cleverly` | -0.000256 to 0.0137 | 0.9410 | 0.9696 | pass |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ey_regimen[always]` | mean outcome under the plan treat | R `ltmle` | -0.000256 to 0.0137 | 0.9330 | 0.9537 | pass |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ey_regimen[never]` | mean outcome under the plan do not treat | `cleverly` | -0.0130 to -0.000978 | 0.9400 | 0.9447 | pass |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ey_regimen[never]` | mean outcome under the plan do not treat | R `ltmle` | -0.0130 to -0.000978 | 0.9310 | 0.9288 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

<!-- generated: agreement -->
Comparator-backed: a paired comparison with `ltmle` on the same samples. Each row reports estimate equivalence within the declared margin, the RMSE ratio and the coverage difference, and names its comparison kind.

| law | estimand | what was compared | paired difference | share of margin used | RMSE ratio bound | coverage difference | comparison kind | calibration resolution | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ate_regimen[always vs never]` | difference in mean outcome between the plans "treat" against "do not treat" | -6.790e-11 | 3.501e-09 | 1.0000 | 0.0060 | matching implementation | 0.0175 vs 0.0500 | superior |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ey_regimen[always]` | mean outcome under the plan treat | -4.716e-11 | 3.687e-09 | 1.0000 | 0.0080 | matching implementation | 0.0326 vs 0.0500 | superior |
| 20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node | `ey_regimen[never]` | mean outcome under the plan do not treat | 2.074e-11 | 1.885e-09 | 1.0000 | 0.0090 | matching implementation | 0.0014 vs 0.0500 | superior |
<!-- /generated -->

## Repeated-sampling properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j10__iid_t_control` | control | cross-fitted DR-TMLE, 10 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6699 to 0.6831, paired positive SE-ratio upper endpoint 1.2525 | **fail** |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j10__normal_reference` | diagnostic | cross-fitted DR-TMLE, 10 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0062 to 0.0059, coverage 0.9324 to 0.9516, SE ratio 1.1721 to 1.2514 | reported |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j10__t_reference` | positive | cross-fitted DR-TMLE, 10 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0062 to 0.0059, coverage 0.9587 to 0.9736, SE ratio 1.1709 to 1.2525 | pass |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j20__iid_t_control` | control | cross-fitted DR-TMLE, 20 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6852 to 0.6929, paired positive SE-ratio upper endpoint 1.1435 | pass |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j20__normal_reference` | diagnostic | cross-fitted DR-TMLE, 20 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0021 to 0.0063, coverage 0.9418 to 0.9596, SE ratio 1.0775 to 1.1447 | reported |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j20__t_reference` | positive | cross-fitted DR-TMLE, 20 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0021 to 0.0063, coverage 0.9552 to 0.9707, SE ratio 1.0778 to 1.1435 | pass |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j30__iid_t_control` | control | cross-fitted DR-TMLE, 30 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6948 to 0.7005, paired positive SE-ratio upper endpoint 1.0979 | pass |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j30__normal_reference` | diagnostic | cross-fitted DR-TMLE, 30 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0017 to 0.0052, coverage 0.9437 to 0.9612, SE ratio 1.0344 to 1.0978 | reported |
| `few_cluster_reference` | `drtmle_crossfit__equal10__j30__t_reference` | positive | cross-fitted DR-TMLE, 30 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0017 to 0.0052, coverage 0.9502 to 0.9667, SE ratio 1.0339 to 1.0979 | pass |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j10__iid_t_control` | control | cross-fitted DR-TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5578 to 0.5735, paired positive SE-ratio upper endpoint 1.1991 | pass |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j10__normal_reference` | diagnostic | cross-fitted DR-TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0215 to 0.0368, coverage 0.9230 to 0.9435, SE ratio 1.1158 to 1.1996 | reported |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j10__t_reference` | positive | cross-fitted DR-TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0215 to 0.0368, coverage 0.9560 to 0.9714, SE ratio 1.1169 to 1.1991 | pass |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j20__iid_t_control` | control | cross-fitted DR-TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5638 to 0.5714, paired positive SE-ratio upper endpoint 1.1096 | pass |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j20__normal_reference` | diagnostic | cross-fitted DR-TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0091 to 0.0195, coverage 0.9413 to 0.9591, SE ratio 1.0431 to 1.1085 | reported |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j20__t_reference` | positive | cross-fitted DR-TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0091 to 0.0195, coverage 0.9574 to 0.9725, SE ratio 1.0429 to 1.1096 | pass |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j30__iid_t_control` | control | cross-fitted DR-TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5695 to 0.5752, paired positive SE-ratio upper endpoint 1.0854 | pass |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j30__normal_reference` | diagnostic | cross-fitted DR-TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0029 to 0.0112, coverage 0.9418 to 0.9596, SE ratio 1.0216 to 1.0863 | reported |
| `few_cluster_reference` | `drtmle_crossfit__unequal_informative__j30__t_reference` | positive | cross-fitted DR-TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0029 to 0.0112, coverage 0.9549 to 0.9705, SE ratio 1.0228 to 1.0854 | pass |
| `few_cluster_reference` | `ltmle_in_sample__equal10__j20__iid_t_control` | control | in-sample LTMLE on one node, 20 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.7103 to 0.7178, paired positive SE-ratio upper endpoint 1.0216 | pass |
| `few_cluster_reference` | `ltmle_in_sample__equal10__j20__normal_reference` | diagnostic | in-sample LTMLE on one node, 20 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0043 to 0.0040, coverage 0.9187 to 0.9398, SE ratio 0.9628 to 1.0222 | reported |
| `few_cluster_reference` | `ltmle_in_sample__equal10__j20__t_reference` | positive | in-sample LTMLE on one node, 20 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0043 to 0.0040, coverage 0.9307 to 0.9502, SE ratio 0.9637 to 1.0216 | pass |
| `few_cluster_reference` | `ltmle_in_sample__equal10__j30__iid_t_control` | control | in-sample LTMLE on one node, 30 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.7119 to 0.7180, paired positive SE-ratio upper endpoint 1.0226 | pass |
| `few_cluster_reference` | `ltmle_in_sample__equal10__j30__normal_reference` | diagnostic | in-sample LTMLE on one node, 30 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0031 to 0.0038, coverage 0.9297 to 0.9493, SE ratio 0.9623 to 1.0235 | reported |
| `few_cluster_reference` | `ltmle_in_sample__equal10__j30__t_reference` | positive | in-sample LTMLE on one node, 30 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0031 to 0.0038, coverage 0.9396 to 0.9578, SE ratio 0.9630 to 1.0226 | pass |
| `few_cluster_reference` | `ltmle_in_sample__unequal_informative__j20__iid_t_control` | control | in-sample LTMLE on one node, 20 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5754 to 0.5818, paired positive SE-ratio upper endpoint 1.0111 | pass |
| `few_cluster_reference` | `ltmle_in_sample__unequal_informative__j20__normal_reference` | diagnostic | in-sample LTMLE on one node, 20 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0079 to 0.0181, coverage 0.9219 to 0.9426, SE ratio 0.9482 to 1.0097 | reported |
| `few_cluster_reference` | `ltmle_in_sample__unequal_informative__j20__t_reference` | positive | in-sample LTMLE on one node, 20 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0079 to 0.0181, coverage 0.9394 to 0.9575, SE ratio 0.9502 to 1.0111 | pass |
| `few_cluster_reference` | `ltmle_in_sample__unequal_informative__j30__iid_t_control` | control | in-sample LTMLE on one node, 30 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5794 to 0.5844, paired positive SE-ratio upper endpoint 1.0249 | pass |
| `few_cluster_reference` | `ltmle_in_sample__unequal_informative__j30__normal_reference` | diagnostic | in-sample LTMLE on one node, 30 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0021 to 0.0103, coverage 0.9273 to 0.9472, SE ratio 0.9657 to 1.0260 | reported |
| `few_cluster_reference` | `ltmle_in_sample__unequal_informative__j30__t_reference` | positive | in-sample LTMLE on one node, 30 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0021 to 0.0103, coverage 0.9413 to 0.9591, SE ratio 0.9660 to 1.0249 | pass |
| `few_cluster_reference` | `tmle_crossfit__equal10__j10__iid_t_control` | control | stacked CV-TMLE, 10 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6481 to 0.6575, paired positive SE-ratio upper endpoint 1.1452 | pass |
| `few_cluster_reference` | `tmle_crossfit__equal10__j10__normal_reference` | diagnostic | stacked CV-TMLE, 10 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0080 to 0.0041, coverage 0.9200 to 0.9409, SE ratio 1.0765 to 1.1438 | reported |
| `few_cluster_reference` | `tmle_crossfit__equal10__j10__t_reference` | positive | stacked CV-TMLE, 10 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0080 to 0.0041, coverage 0.9489 to 0.9655, SE ratio 1.0759 to 1.1452 | pass |
| `few_cluster_reference` | `tmle_crossfit__equal10__j20__iid_t_control` | control | stacked CV-TMLE, 20 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6779 to 0.6845, paired positive SE-ratio upper endpoint 1.1024 | pass |
| `few_cluster_reference` | `tmle_crossfit__equal10__j20__normal_reference` | diagnostic | stacked CV-TMLE, 20 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0042 to 0.0042, coverage 0.9367 to 0.9553, SE ratio 1.0372 to 1.1013 | reported |
| `few_cluster_reference` | `tmle_crossfit__equal10__j20__t_reference` | positive | stacked CV-TMLE, 20 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0042 to 0.0042, coverage 0.9456 to 0.9628, SE ratio 1.0363 to 1.1024 | pass |
| `few_cluster_reference` | `tmle_crossfit__equal10__j30__iid_t_control` | control | stacked CV-TMLE, 30 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6943 to 0.6995, paired positive SE-ratio upper endpoint 1.0866 | pass |
| `few_cluster_reference` | `tmle_crossfit__equal10__j30__normal_reference` | diagnostic | stacked CV-TMLE, 30 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0029 to 0.0039, coverage 0.9442 to 0.9617, SE ratio 1.0246 to 1.0870 | reported |
| `few_cluster_reference` | `tmle_crossfit__equal10__j30__t_reference` | positive | stacked CV-TMLE, 30 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0029 to 0.0039, coverage 0.9511 to 0.9673, SE ratio 1.0233 to 1.0866 | pass |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j10__iid_t_control` | control | stacked CV-TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5010 to 0.5104, paired positive SE-ratio upper endpoint 1.1627 | pass |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j10__normal_reference` | diagnostic | stacked CV-TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0182 to 0.0332, coverage 0.9198 to 0.9407, SE ratio 1.0863 to 1.1636 | reported |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j10__t_reference` | positive | stacked CV-TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0182 to 0.0332, coverage 0.9557 to 0.9712, SE ratio 1.0859 to 1.1627 | pass |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j20__iid_t_control` | control | stacked CV-TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5386 to 0.5446, paired positive SE-ratio upper endpoint 1.1047 | pass |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j20__normal_reference` | diagnostic | stacked CV-TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0078 to 0.0180, coverage 0.9399 to 0.9580, SE ratio 1.0386 to 1.1051 | reported |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j20__t_reference` | positive | stacked CV-TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0078 to 0.0180, coverage 0.9565 to 0.9718, SE ratio 1.0377 to 1.1047 | pass |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j30__iid_t_control` | control | stacked CV-TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5587 to 0.5636, paired positive SE-ratio upper endpoint 1.0940 | pass |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j30__normal_reference` | diagnostic | stacked CV-TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0022 to 0.0104, coverage 0.9437 to 0.9612, SE ratio 1.0314 to 1.0943 | reported |
| `few_cluster_reference` | `tmle_crossfit__unequal_informative__j30__t_reference` | positive | stacked CV-TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0022 to 0.0104, coverage 0.9543 to 0.9700, SE ratio 1.0309 to 1.0940 | pass |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j10__iid_t_control` | control | fold-evaluated CV-TMLE, 10 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6661 to 0.6815, paired positive SE-ratio upper endpoint 1.1341 | pass |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j10__normal_reference` | diagnostic | fold-evaluated CV-TMLE, 10 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0080 to 0.0041, coverage 0.8988 to 0.9222, SE ratio 1.0626 to 1.1328 | reported |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j10__t_j_minus_2_reference` | diagnostic | fold-evaluated CV-TMLE, 10 clusters of 10 rows: the fold-evaluated standard error with t at J - 2 degrees of freedom | reported only | bias -0.0080 to 0.0041, coverage 0.9356 to 0.9543, SE ratio 1.0630 to 1.1329 | reported |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j10__t_reference` | positive | fold-evaluated CV-TMLE, 10 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0080 to 0.0041, coverage 0.9511 to 0.9673, SE ratio 1.0639 to 1.1341 | pass |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j20__iid_t_control` | control | fold-evaluated CV-TMLE, 20 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6877 to 0.6960, paired positive SE-ratio upper endpoint 1.0980 | pass |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j20__normal_reference` | diagnostic | fold-evaluated CV-TMLE, 20 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0042 to 0.0042, coverage 0.9321 to 0.9513, SE ratio 1.0321 to 1.0953 | reported |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j20__t_j_minus_2_reference` | diagnostic | fold-evaluated CV-TMLE, 20 clusters of 10 rows: the fold-evaluated standard error with t at J - 2 degrees of freedom | reported only | bias -0.0042 to 0.0042, coverage 0.9440 to 0.9614, SE ratio 1.0317 to 1.0966 | reported |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j20__t_reference` | positive | fold-evaluated CV-TMLE, 20 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0042 to 0.0042, coverage 0.9459 to 0.9630, SE ratio 1.0331 to 1.0980 | pass |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j30__iid_t_control` | control | fold-evaluated CV-TMLE, 30 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.7003 to 0.7066, paired positive SE-ratio upper endpoint 1.0835 | pass |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j30__normal_reference` | diagnostic | fold-evaluated CV-TMLE, 30 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0029 to 0.0039, coverage 0.9415 to 0.9594, SE ratio 1.0208 to 1.0843 | reported |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j30__t_j_minus_2_reference` | diagnostic | fold-evaluated CV-TMLE, 30 clusters of 10 rows: the fold-evaluated standard error with t at J - 2 degrees of freedom | reported only | bias -0.0029 to 0.0039, coverage 0.9508 to 0.9671, SE ratio 1.0206 to 1.0845 | reported |
| `few_cluster_reference` | `tmle_cv_evaluation__equal10__j30__t_reference` | positive | fold-evaluated CV-TMLE, 30 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0029 to 0.0039, coverage 0.9519 to 0.9680, SE ratio 1.0219 to 1.0835 | pass |
| `few_cluster_reference` | `tmle_in_sample__equal10__j10__iid_t_control` | control | in-sample TMLE, 10 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6325 to 0.6416, paired positive SE-ratio upper endpoint 1.1123 | pass |
| `few_cluster_reference` | `tmle_in_sample__equal10__j10__normal_reference` | diagnostic | in-sample TMLE, 10 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0078 to 0.0041, coverage 0.9171 to 0.9384, SE ratio 1.0443 to 1.1110 | reported |
| `few_cluster_reference` | `tmle_in_sample__equal10__j10__t_reference` | positive | in-sample TMLE, 10 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0078 to 0.0041, coverage 0.9472 to 0.9642, SE ratio 1.0450 to 1.1123 | pass |
| `few_cluster_reference` | `tmle_in_sample__equal10__j20__iid_t_control` | control | in-sample TMLE, 20 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6701 to 0.6766, paired positive SE-ratio upper endpoint 1.0862 | pass |
| `few_cluster_reference` | `tmle_in_sample__equal10__j20__normal_reference` | diagnostic | in-sample TMLE, 20 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0041 to 0.0042, coverage 0.9321 to 0.9513, SE ratio 1.0233 to 1.0869 | reported |
| `few_cluster_reference` | `tmle_in_sample__equal10__j20__t_reference` | positive | in-sample TMLE, 20 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0041 to 0.0042, coverage 0.9448 to 0.9621, SE ratio 1.0245 to 1.0862 | pass |
| `few_cluster_reference` | `tmle_in_sample__equal10__j30__iid_t_control` | control | in-sample TMLE, 30 clusters of 10 rows: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.6894 to 0.6946, paired positive SE-ratio upper endpoint 1.0759 | pass |
| `few_cluster_reference` | `tmle_in_sample__equal10__j30__normal_reference` | diagnostic | in-sample TMLE, 30 clusters of 10 rows: the cluster-robust standard error with the normal quantile | reported only | bias -0.0030 to 0.0038, coverage 0.9418 to 0.9596, SE ratio 1.0144 to 1.0756 | reported |
| `few_cluster_reference` | `tmle_in_sample__equal10__j30__t_reference` | positive | in-sample TMLE, 30 clusters of 10 rows: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias -0.0030 to 0.0038, coverage 0.9494 to 0.9660, SE ratio 1.0142 to 1.0759 | pass |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j10__iid_t_control` | control | in-sample TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.4932 to 0.5023, paired positive SE-ratio upper endpoint 1.1288 | pass |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j10__normal_reference` | diagnostic | in-sample TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0184 to 0.0334, coverage 0.9144 to 0.9360, SE ratio 1.0559 to 1.1290 | reported |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j10__t_reference` | positive | in-sample TMLE, 10 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0184 to 0.0334, coverage 0.9522 to 0.9682, SE ratio 1.0537 to 1.1288 | pass |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j20__iid_t_control` | control | in-sample TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5348 to 0.5409, paired positive SE-ratio upper endpoint 1.0892 | pass |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j20__normal_reference` | diagnostic | in-sample TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0079 to 0.0181, coverage 0.9367 to 0.9553, SE ratio 1.0236 to 1.0898 | reported |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j20__t_reference` | positive | in-sample TMLE, 20 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0079 to 0.0181, coverage 0.9541 to 0.9698, SE ratio 1.0233 to 1.0892 | pass |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j30__iid_t_control` | control | in-sample TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the same point and t quantile with the IID row standard error | the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at most 1.20 | paired IID/cluster SE ratio 0.5563 to 0.5611, paired positive SE-ratio upper endpoint 1.0837 | pass |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j30__normal_reference` | diagnostic | in-sample TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the cluster-robust standard error with the normal quantile | reported only | bias 0.0021 to 0.0103, coverage 0.9407 to 0.9587, SE ratio 1.0204 to 1.0839 | reported |
| `few_cluster_reference` | `tmle_in_sample__unequal_informative__j30__t_reference` | positive | in-sample TMLE, 30 clusters of size uniform on 2 to 18, the size in the outcome: the reported interval, t with J - 2 degrees of freedom, or J - V for the fold-evaluated fit | exact coverage lower bound clears the floor, bias inside the margin | bias 0.0021 to 0.0103, coverage 0.9522 to 0.9682, SE ratio 1.0202 to 1.0837 | pass |
<!-- /generated -->

The `few_cluster_reference` family shares each draw among five fits, four at 10 clusters: stacked CV-TMLE,
fold-evaluated CV-TMLE, in-sample TMLE, cross-fitted DR-TMLE and in-sample LTMLE. It crosses 10, 20
and 30 clusters with two size laws: clusters of 10 rows from the law of
`clustered_dgp(10, "binomial")`, and the informative law. The fold-evaluated fit runs at equal
sizes only, because `cv_evaluation=True` refuses clusters of unequal size.

Each fit publishes three arms. The `t_reference` arm is the reported interval. The `iid_t_control` arm keeps the
point and the quantile and treats the rows as independent. The `normal_reference` arm keeps the
cluster-robust standard error with the normal quantile and is reported only.

The `iid_t_control` arm shows that the law's clustering changes the variance of the fit by more
than any overstatement the SE screen admits. Its verdict needs two clauses. The 99% upper
endpoint of the paired ratio, the mean IID SE over the mean cluster-robust SE of the same fits,
must fall below 0.80. The paired `t_reference` arm's SE-ratio upper endpoint must be at most
1.20, the study's SE screen. The paired ratio alone would pass a cluster SE inflated by a factor
$c$ at about $1/c$ on a law with no cluster effect, and the second clause bounds $c$.

Under the second clause, a
paired ratio below 0.80 implies an IID SE more than 4% below the empirical SD at the upper
endpoints. The control row still publishes the IID SE over the empirical SD, and no verdict reads
it. `tests/unit/test_few_cluster_control.py` holds the witness, the inflated-SE mutation and the
lost-replicate worst case.

The fold-evaluated fit adds a
reported `t_j_minus_2_reference` arm, which keeps $J-2$ on the same fits. Every learner is
parametric. Wang, Park, Small and Li (2024), Remark 3, caution against complex learners at about
20 clusters. [`few-cluster-adaptive-learners`](few-cluster-adaptive-learners.md) measures stacked
`TMLE` with the default learner library at 10, 20 and 40 clusters.

## Changes since the first run

The first run, at cleverly 0.1.2, published seven red cells. The study was regenerated with the
same seeds after three changes, and every retained cell passed.

The fold-evaluated fit at informative sizes left the grid: 12 cells, three counts by four arms,
three of them red. Its point was biased by 0.61, 0.43 and 0.32 empirical standard deviations at
10, 20 and 30 clusters, against 0.14, 0.10 and 0.06 for the stacked fit on the same draws. It
takes the equal $1/V$ average of one ratio estimate per validation fold, each over 2, 4 or 6
clusters of informative size, so it carries about $V$ times the ratio bias of the stacked fit.
`tests/unit/test_fold_evaluated_ratio_bias.py` rebuilds that bias from the exact law with no fit.
`cv_evaluation=True` now refuses such clusters and redirects to the stacked report, which
estimates the same ATE ([clusters of unequal mass](../cv-tmle.md#clusters-of-unequal-mass)).

The fold-evaluated fit reports $t_{J-V}$ at every cluster count. At 10 to 30 clusters in 5 folds
that equals the earlier $\min(J-2, J-V)$, so no retained cell moves with it.

The `iid_t_control` verdict reads the two clauses above. The first run compared the IID SE with
the empirical SD, and its four cross-fitted DR-TMLE controls read red: the IID SE ratio was 0.92,
0.85 and 0.83 at 10, 20 and 30 equal clusters and 0.75 at 10 informative clusters, with upper
endpoints at 0.80 or more. On those fits the cluster-robust SE overstated the empirical SD by 19%,
14% and 12%, and the IID SE, read from the same curve, rose with it while staying 23% to 28%
below the cluster-robust SE. A ratio to the empirical SD moves with any noise in the SE, not with
the clustering alone; the paired ratio reads the clustering, and the second clause keeps a wide
cluster SE from helping the control.

The committed DR-TMLE rows do not describe the shipped estimator. Refitting the first run's
replicates with its own seeds reproduces the stacked `TMLE` rows bit for bit and does not
reproduce the `DRTMLE` rows, ordinary replicates as well as the tail draws. The `foldwise`
reduced regressions changed between 0.1.2 and 0.1.5. The `pooled` path of `canonical-drtmle`,
also run at 0.1.2, still reproduces, and no other `foldwise` artifact predates 0.1.5, so this
study was the only stale one.

That second run gave the DR-TMLE cells a cluster-robust SE ratio of 1.07, 1.04 and 1.02 at 10, 20
and 30 equal clusters, and 0.96, 0.98 and 0.99 at informative sizes. Coverage was 0.933 to 0.954,
and all four controls that had read red passed both clauses.

### The rerun with arm leverage

The study ran again on 0.2.12, with the same seeds. The point estimates did not move. The standard
errors rose, because the interval now carries the
[arm leverage correction](../inference.md#arm-leverage-correction), read on clusters. The six
primary rows and the three paired comparisons pass, and 49 of the 50 gated cells pass.

The red cell is the `iid_t_control` of cross-fitted DR-TMLE at 10 equal clusters. The control still
separates: its own paired ratio is below 0.80. It fails the second clause, because the SE ratio of
the paired `t_reference` arm has a 99% upper endpoint of 1.25 against 1.20.

| DR-TMLE `t_reference` | equal, 10 | equal, 20 | equal, 30 | informative, 10 | informative, 20 | informative, 30 |
| --- | --- | --- | --- | --- | --- | --- |
| SE ratio, second run | 1.07 | 1.04 | 1.02 | 0.96 | 0.98 | 0.99 |
| SE ratio, 0.2.12 | 1.21 | 1.11 | 1.07 | 1.16 | 1.08 | 1.05 |
| coverage, 0.2.12 | 0.967 | 0.964 | 0.959 | 0.964 | 0.966 | 0.963 |

On the same draws the mean DR-TMLE standard error is 1.132, 1.065 and 1.043 times the earlier one at 10,
20 and 30 equal clusters. `DRTMLE` does not calibrate its variance, so the leverage factor alone
makes this difference. The factor falls toward 1 as clusters are added. At 10 equal clusters the earlier
interval was already slightly wide, so the factor adds width it does not need. At 10 informative
clusters it raises coverage from 0.933 to 0.964. The interval in the red cell is conservative, and
`X313-few-cluster-width` owns it in the [red-cell ledger](red-cells.md).

## Measured values and declared margins

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 1000 | primary replications |
| `n` | 200 | nominal observations per primary replication |
| `independent_tests_passed` | 6 | truth tests passing |
| `independent_tests_total` | 6 | truth tests reported |
| `paired_tests_passed` | 3 | paired comparisons passing |
| `paired_tests_total` | 3 | paired comparisons reported |
| `property_cells_passed` | 49 | property cells passing |
| `property_cells_total` | 50 | property cells reported |
| `max_standardized_bias` | 0.1057 | largest primary standardized bias |
| `min_coverage` | 0.9310 | lowest primary coverage |
| `max_margin_utilization` | 3.687e-09 | largest paired similarity-margin share |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | nominal test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | coverage floor of a `t_reference` cell |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 10 | `cleverly` fits a cell may lose |
| `margin:reference_failure_bound` | 0.0100 | share of R `ltmle` fits a cell may lose |
| `margin:reference_failures_allowed` | 10 | R `ltmle` fits a cell may lose |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit. No cell of this study reads it |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit. No cell of this study reads it |
| `margin:calibration_coverage_lower` | 0.9200 | calibration-cell coverage band, lower limit. No cell of this study reads it |
| `margin:calibration_coverage_upper` | 0.9800 | calibration-cell coverage band, upper limit. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit. No cell of this study reads it |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit. No cell of this study reads it |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude. No cell of this study reads it |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate. No cell of this study reads it |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |

## Limits

| limit | what it means for use |
| --- | --- |
| 10 to 30 clusters | 4 to 9 clusters are unmeasured, and a fit there carries the experimental label. At 4 clusters a pre-run probe found 0.25% to 9% of draws on which a fit cannot run. In-sample `LTMLE` starts at 20 clusters: the first full run lost 1 `LTMLE` fit in 4,000 at 10 clusters in each size law, so those cells left the grid before any verdict was read, and the package floor for `LTMLE` is 20 |
| parametric learners | the study does not establish flexible learners at few clusters |
| binary outcome and treatment, exact propensity | the study isolates targeting and inference |
| one primary cluster count | the paired comparison runs at 20 clusters only |

## Reproduction

The [fixture README](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/ltmle_few_cluster/README.md)
gives the smoke and full commands. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/ltmle_few_cluster/manifest.json)
records the container, runner, harness, configuration and every result-determining module.
