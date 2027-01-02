# Clustered TMLE when few sites respond to treatment

A clustered interval describes a [population of clusters](../inference.md#a-population-of-clusters).
This study measures how often it covers the population average when only a tenth of the clusters
respond to treatment, so that a sample can hold few of them or none.

In seven of the 16 cells with rare responders that read the average effect or the treated mean, the
exact 99% lower end of coverage is below the study's 0.90 floor. Three of the seven measure above 0.90,
and the lowest is 0.8662, for the treated mean at 26 clusters of unequal size. Where half or all of
the clusters respond, every cell passes. The misses of the seven fall in the samples that hold few
responding clusters, and their root-mean-square standard error is not too small. The declared route
calls all seven suspected defects, and [the diagnosis](#the-rerun-with-the-clustered-arm-rule) finds none.

No other implementation claims this interval in that case, so the study has no comparator. The
publication policy is `reporting`. The study licenses no support row and moves no label. Its readings
are stated limits of the support rows whose designs they measure.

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
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 52 clusters of 30 to 140 rows, half of which respond to treatment, an in-sample TMLE with logistic regressions, the reported interval | `ate` | average treatment effect | `cleverly` clustered TMLE when some clusters respond to treatment | -0.0053 to 0.000851 | 0.9580 | 1.0139 | pass |
| 52 clusters of 30 to 140 rows, half of which respond to treatment, an in-sample TMLE with logistic regressions, the reported interval | `ey0` | counterfactual mean under no treatment | `cleverly` clustered TMLE when some clusters respond to treatment | -0.000172 to 0.000871 | 0.9555 | 1.0039 | pass |
| 52 clusters of 30 to 140 rows, half of which respond to treatment, an in-sample TMLE with logistic regressions, the reported interval | `ey1` | counterfactual mean under treatment | `cleverly` clustered TMLE when some clusters respond to treatment | -0.0049 to 0.0012 | 0.9560 | 1.0150 | pass |
<!-- /generated -->

## Agreement with the canonical implementation

None claimed. No canonical implementation is compared, because none claims this interval when a kind
of cluster is rare. [0/0 external comparisons; the row rests on the other two columns]

## Theory properties

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `few_cluster_reference` | `in_sample-ate__common_equal__j104__iid_control` | control | in-sample TMLE, the ATE, 104 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3892 to 0.3897, paired positive SE-ratio upper endpoint 1.0091 | pass |
| `few_cluster_reference` | `in_sample-ate__common_equal__j104__reported_interval` | positive | in-sample TMLE, the ATE, 104 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000649 to 0.000504, coverage 0.9454 to 0.9534, SE ratio 0.9834 to 1.0091 | pass |
| `few_cluster_reference` | `in_sample-ate__common_equal__j26__iid_control` | control | in-sample TMLE, the ATE, 26 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3890 to 0.3904, paired positive SE-ratio upper endpoint 1.0103 | pass |
| `few_cluster_reference` | `in_sample-ate__common_equal__j26__reported_interval` | positive | in-sample TMLE, the ATE, 26 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0017 to 0.0015, coverage 0.9408 to 0.9524, SE ratio 0.9735 to 1.0103 | pass |
| `few_cluster_reference` | `in_sample-ate__common_equal__j52__iid_control` | control | in-sample TMLE, the ATE, 52 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3893 to 0.3903, paired positive SE-ratio upper endpoint 1.0110 | pass |
| `few_cluster_reference` | `in_sample-ate__common_equal__j52__reported_interval` | positive | in-sample TMLE, the ATE, 52 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0014 to 0.000898, coverage 0.9438 to 0.9552, SE ratio 0.9744 to 1.0110 | pass |
| `few_cluster_reference` | `in_sample-ate__common_unequal__j104__iid_control` | control | in-sample TMLE, the ATE, 104 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3225 to 0.3233, paired positive SE-ratio upper endpoint 1.0182 | pass |
| `few_cluster_reference` | `in_sample-ate__common_unequal__j104__reported_interval` | positive | in-sample TMLE, the ATE, 104 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0012 to 0.000800, coverage 0.9491 to 0.9599, SE ratio 0.9817 to 1.0182 | pass |
| `few_cluster_reference` | `in_sample-ate__common_unequal__j26__iid_control` | control | in-sample TMLE, the ATE, 26 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3215 to 0.3236, paired positive SE-ratio upper endpoint 1.0137 | pass |
| `few_cluster_reference` | `in_sample-ate__common_unequal__j26__reported_interval` | positive | in-sample TMLE, the ATE, 26 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0020 to 0.0020, coverage 0.9539 to 0.9642, SE ratio 0.9764 to 1.0137 | pass |
| `few_cluster_reference` | `in_sample-ate__common_unequal__j52__iid_control` | control | in-sample TMLE, the ATE, 52 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3216 to 0.3229, paired positive SE-ratio upper endpoint 1.0213 | pass |
| `few_cluster_reference` | `in_sample-ate__common_unequal__j52__reported_interval` | positive | in-sample TMLE, the ATE, 52 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0022 to 0.000529, coverage 0.9455 to 0.9567, SE ratio 0.9825 to 1.0213 | pass |
| `few_cluster_reference` | `in_sample-ate__constant_equal__j104__reported_interval` | positive | in-sample TMLE, the ATE, 104 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000183 to 0.000188, coverage 0.9456 to 0.9536, SE ratio 0.9815 to 1.0071 | pass |
| `few_cluster_reference` | `in_sample-ate__constant_equal__j26__reported_interval` | positive | in-sample TMLE, the ATE, 26 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000556 to 0.000501, coverage 0.9411 to 0.9527, SE ratio 0.9615 to 0.9977 | pass |
| `few_cluster_reference` | `in_sample-ate__constant_equal__j52__reported_interval` | positive | in-sample TMLE, the ATE, 52 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000247 to 0.000494, coverage 0.9439 to 0.9553, SE ratio 0.9763 to 1.0135 | pass |
| `few_cluster_reference` | `in_sample-ate__constant_unequal__j104__reported_interval` | positive | in-sample TMLE, the ATE, 104 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000310 to 0.000213, coverage 0.9424 to 0.9539, SE ratio 0.9791 to 1.0153 | pass |
| `few_cluster_reference` | `in_sample-ate__constant_unequal__j26__reported_interval` | positive | in-sample TMLE, the ATE, 26 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000391 to 0.000668, coverage 0.9472 to 0.9582, SE ratio 0.9667 to 1.0024 | pass |
| `few_cluster_reference` | `in_sample-ate__constant_unequal__j52__reported_interval` | positive | in-sample TMLE, the ATE, 52 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000432 to 0.000305, coverage 0.9481 to 0.9590, SE ratio 0.9847 to 1.0224 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_equal__j104__iid_control` | control | in-sample TMLE, the ATE, 104 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.5056 to 0.5075, paired positive SE-ratio upper endpoint 0.9981 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_equal__j104__reported_interval` | positive | in-sample TMLE, the ATE, 104 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000388 to 0.000352, coverage 0.9349 to 0.9436, SE ratio 0.9715 to 0.9981 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_equal__j26__iid_control` | control | in-sample TMLE, the ATE, 26 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.5149 to 0.5203, paired positive SE-ratio upper endpoint 0.9919 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_equal__j26__reported_interval` | positive | in-sample TMLE, the ATE, 26 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000578 to 0.0015, coverage 0.9058 to 0.9204, SE ratio 0.9546 to 0.9919 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_equal__j52__iid_control` | control | in-sample TMLE, the ATE, 52 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.5079 to 0.5116, paired positive SE-ratio upper endpoint 1.0056 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_equal__j52__reported_interval` | positive | in-sample TMLE, the ATE, 52 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000785 to 0.000681, coverage 0.9283 to 0.9411, SE ratio 0.9689 to 1.0056 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_unequal__j104__iid_control` | control | in-sample TMLE, the ATE, 104 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4345 to 0.4396, paired positive SE-ratio upper endpoint 1.0013 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_unequal__j104__reported_interval` | positive | in-sample TMLE, the ATE, 104 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000777 to 0.000439, coverage 0.9110 to 0.9252, SE ratio 0.9633 to 1.0013 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_unequal__j26__iid_control` | control | in-sample TMLE, the ATE, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4591 to 0.4695, paired positive SE-ratio upper endpoint 0.9213 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_unequal__j26__reported_interval` | positive | in-sample TMLE, the ATE, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000096 to 0.0024, coverage 0.8769 to 0.8934, SE ratio 0.8860 to 0.9213 | **fail** |
| `few_cluster_reference` | `in_sample-ate__rare_unequal__j52__iid_control` | control | in-sample TMLE, the ATE, 52 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4435 to 0.4508, paired positive SE-ratio upper endpoint 0.9820 | pass |
| `few_cluster_reference` | `in_sample-ate__rare_unequal__j52__reported_interval` | positive | in-sample TMLE, the ATE, 52 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000395 to 0.0013, coverage 0.9046 to 0.9192, SE ratio 0.9449 to 0.9820 | pass |
| `few_cluster_reference` | `in_sample-ey0__common_equal__j104__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 104 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000077 to 0.000159, coverage 0.9451 to 0.9531, SE ratio 0.9766 to 1.0019 | pass |
| `few_cluster_reference` | `in_sample-ey0__common_equal__j26__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 26 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000390 to 0.000277, coverage 0.9445 to 0.9558, SE ratio 0.9652 to 1.0014 | pass |
| `few_cluster_reference` | `in_sample-ey0__common_equal__j52__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 52 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000274 to 0.000194, coverage 0.9428 to 0.9542, SE ratio 0.9791 to 1.0165 | pass |
| `few_cluster_reference` | `in_sample-ey0__common_unequal__j104__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 104 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000196 to 0.000134, coverage 0.9469 to 0.9579, SE ratio 0.9848 to 1.0216 | pass |
| `few_cluster_reference` | `in_sample-ey0__common_unequal__j26__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 26 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000391 to 0.000282, coverage 0.9435 to 0.9549, SE ratio 0.9624 to 0.9993 | pass |
| `few_cluster_reference` | `in_sample-ey0__common_unequal__j52__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 52 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000380 to 0.000089, coverage 0.9404 to 0.9521, SE ratio 0.9760 to 1.0124 | pass |
| `few_cluster_reference` | `in_sample-ey0__constant_equal__j104__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 104 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000093 to 0.000143, coverage 0.9449 to 0.9529, SE ratio 0.9793 to 1.0046 | pass |
| `few_cluster_reference` | `in_sample-ey0__constant_equal__j26__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 26 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000187 to 0.000487, coverage 0.9366 to 0.9486, SE ratio 0.9539 to 0.9908 | pass |
| `few_cluster_reference` | `in_sample-ey0__constant_equal__j52__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 52 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000296 to 0.000173, coverage 0.9436 to 0.9550, SE ratio 0.9777 to 1.0148 | pass |
| `few_cluster_reference` | `in_sample-ey0__constant_unequal__j104__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 104 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000069 to 0.000261, coverage 0.9432 to 0.9546, SE ratio 0.9826 to 1.0197 | pass |
| `few_cluster_reference` | `in_sample-ey0__constant_unequal__j26__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 26 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000418 to 0.000252, coverage 0.9472 to 0.9582, SE ratio 0.9681 to 1.0048 | pass |
| `few_cluster_reference` | `in_sample-ey0__constant_unequal__j52__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 52 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000207 to 0.000261, coverage 0.9462 to 0.9573, SE ratio 0.9791 to 1.0165 | pass |
| `few_cluster_reference` | `in_sample-ey0__rare_equal__j104__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 104 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000174 to 0.000059, coverage 0.9449 to 0.9530, SE ratio 0.9867 to 1.0122 | pass |
| `few_cluster_reference` | `in_sample-ey0__rare_equal__j26__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 26 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000463 to 0.000202, coverage 0.9410 to 0.9526, SE ratio 0.9658 to 1.0026 | pass |
| `few_cluster_reference` | `in_sample-ey0__rare_equal__j52__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 52 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000280 to 0.000192, coverage 0.9375 to 0.9495, SE ratio 0.9675 to 1.0046 | pass |
| `few_cluster_reference` | `in_sample-ey0__rare_unequal__j104__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 104 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000136 to 0.000196, coverage 0.9429 to 0.9543, SE ratio 0.9763 to 1.0127 | pass |
| `few_cluster_reference` | `in_sample-ey0__rare_unequal__j26__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000452 to 0.000204, coverage 0.9478 to 0.9588, SE ratio 0.9868 to 1.0243 | pass |
| `few_cluster_reference` | `in_sample-ey0__rare_unequal__j52__reported_interval` | positive | in-sample TMLE, the untreated-arm mean, 52 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000271 to 0.000195, coverage 0.9438 to 0.9552, SE ratio 0.9837 to 1.0222 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_equal__j104__iid_control` | control | in-sample TMLE, the treated-arm mean, 104 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3389 to 0.3392, paired positive SE-ratio upper endpoint 1.0109 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_equal__j104__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 104 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000596 to 0.000532, coverage 0.9455 to 0.9535, SE ratio 0.9852 to 1.0109 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_equal__j26__iid_control` | control | in-sample TMLE, the treated-arm mean, 26 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3381 to 0.3391, paired positive SE-ratio upper endpoint 1.0104 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_equal__j26__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 26 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0018 to 0.0014, coverage 0.9410 to 0.9526, SE ratio 0.9729 to 1.0104 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_equal__j52__iid_control` | control | in-sample TMLE, the treated-arm mean, 52 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3386 to 0.3393, paired positive SE-ratio upper endpoint 1.0129 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_equal__j52__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 52 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0014 to 0.000833, coverage 0.9420 to 0.9536, SE ratio 0.9769 to 1.0129 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_unequal__j104__iid_control` | control | in-sample TMLE, the treated-arm mean, 104 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.2788 to 0.2794, paired positive SE-ratio upper endpoint 1.0180 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_unequal__j104__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 104 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0012 to 0.000755, coverage 0.9488 to 0.9596, SE ratio 0.9815 to 1.0180 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_unequal__j26__iid_control` | control | in-sample TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.2771 to 0.2788, paired positive SE-ratio upper endpoint 1.0137 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_unequal__j26__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0020 to 0.0019, coverage 0.9550 to 0.9652, SE ratio 0.9754 to 1.0137 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_unequal__j52__iid_control` | control | in-sample TMLE, the treated-arm mean, 52 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.2779 to 0.2789, paired positive SE-ratio upper endpoint 1.0199 | pass |
| `few_cluster_reference` | `in_sample-ey1__common_unequal__j52__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 52 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0024 to 0.000364, coverage 0.9474 to 0.9584, SE ratio 0.9816 to 1.0199 | pass |
| `few_cluster_reference` | `in_sample-ey1__constant_equal__j104__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 104 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000115 to 0.000170, coverage 0.9468 to 0.9548, SE ratio 0.9884 to 1.0139 | pass |
| `few_cluster_reference` | `in_sample-ey1__constant_equal__j26__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 26 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000284 to 0.000529, coverage 0.9438 to 0.9552, SE ratio 0.9688 to 1.0058 | pass |
| `few_cluster_reference` | `in_sample-ey1__constant_equal__j52__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 52 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000226 to 0.000349, coverage 0.9423 to 0.9538, SE ratio 0.9723 to 1.0092 | pass |
| `few_cluster_reference` | `in_sample-ey1__constant_unequal__j104__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 104 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000155 to 0.000249, coverage 0.9419 to 0.9535, SE ratio 0.9827 to 1.0201 | pass |
| `few_cluster_reference` | `in_sample-ey1__constant_unequal__j26__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000356 to 0.000468, coverage 0.9442 to 0.9555, SE ratio 0.9595 to 0.9961 | pass |
| `few_cluster_reference` | `in_sample-ey1__constant_unequal__j52__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 52 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000322 to 0.000249, coverage 0.9461 to 0.9572, SE ratio 0.9842 to 1.0213 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_equal__j104__iid_control` | control | in-sample TMLE, the treated-arm mean, 104 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4130 to 0.4143, paired positive SE-ratio upper endpoint 0.9938 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_equal__j104__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 104 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD, the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside 0.92 to 0.98 | bias -0.000427 to 0.000276, coverage 0.9301 to 0.9391, SE ratio 0.9678 to 0.9938 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_equal__j26__iid_control` | control | in-sample TMLE, the treated-arm mean, 26 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4216 to 0.4263, paired positive SE-ratio upper endpoint 0.9873 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_equal__j26__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 26 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000653 to 0.0013, coverage 0.8953 to 0.9107, SE ratio 0.9486 to 0.9873 | **fail** |
| `few_cluster_reference` | `in_sample-ey1__rare_equal__j52__iid_control` | control | in-sample TMLE, the treated-arm mean, 52 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4153 to 0.4183, paired positive SE-ratio upper endpoint 1.0031 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_equal__j52__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 52 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000790 to 0.000598, coverage 0.9163 to 0.9301, SE ratio 0.9666 to 1.0031 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_unequal__j104__iid_control` | control | in-sample TMLE, the treated-arm mean, 104 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3504 to 0.3546, paired positive SE-ratio upper endpoint 0.9969 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_unequal__j104__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 104 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000724 to 0.000446, coverage 0.9050 to 0.9196, SE ratio 0.9589 to 0.9969 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_unequal__j26__iid_control` | control | in-sample TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3743 to 0.3828, paired positive SE-ratio upper endpoint 0.9031 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_unequal__j26__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000174 to 0.0022, coverage 0.8572 to 0.8748, SE ratio 0.8681 to 0.9031 | **fail** |
| `few_cluster_reference` | `in_sample-ey1__rare_unequal__j52__iid_control` | control | in-sample TMLE, the treated-arm mean, 52 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3592 to 0.3652, paired positive SE-ratio upper endpoint 0.9722 | pass |
| `few_cluster_reference` | `in_sample-ey1__rare_unequal__j52__reported_interval` | positive | in-sample TMLE, the treated-arm mean, 52 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000402 to 0.0012, coverage 0.8925 to 0.9081, SE ratio 0.9346 to 0.9722 | **fail** |
| `few_cluster_reference` | `stacked-ate__common_equal__j26__iid_control` | control | stacked cross-fitted TMLE, the ATE, 26 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3900 to 0.3914, paired positive SE-ratio upper endpoint 1.0143 | pass |
| `few_cluster_reference` | `stacked-ate__common_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the ATE, 26 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000394 to 0.0029, coverage 0.9414 to 0.9530, SE ratio 0.9768 to 1.0143 | pass |
| `few_cluster_reference` | `stacked-ate__common_unequal__j26__iid_control` | control | stacked cross-fitted TMLE, the ATE, 26 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3227 to 0.3248, paired positive SE-ratio upper endpoint 1.0216 | pass |
| `few_cluster_reference` | `stacked-ate__common_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the ATE, 26 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000698 to 0.0032, coverage 0.9587 to 0.9684, SE ratio 0.9833 to 1.0216 | pass |
| `few_cluster_reference` | `stacked-ate__constant_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the ATE, 26 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000246 to 0.000798, coverage 0.9426 to 0.9541, SE ratio 0.9745 to 1.0109 | pass |
| `few_cluster_reference` | `stacked-ate__constant_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the ATE, 26 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000385 to 0.000661, coverage 0.9510 to 0.9616, SE ratio 0.9756 to 1.0132 | pass |
| `few_cluster_reference` | `stacked-ate__rare_equal__j26__iid_control` | control | stacked cross-fitted TMLE, the ATE, 26 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.5161 to 0.5218, paired positive SE-ratio upper endpoint 1.0035 | pass |
| `few_cluster_reference` | `stacked-ate__rare_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the ATE, 26 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0013 to 0.000781, coverage 0.9029 to 0.9177, SE ratio 0.9652 to 1.0035 | pass |
| `few_cluster_reference` | `stacked-ate__rare_unequal__j26__iid_control` | control | stacked cross-fitted TMLE, the ATE, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4596 to 0.4697, paired positive SE-ratio upper endpoint 0.9337 | pass |
| `few_cluster_reference` | `stacked-ate__rare_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the ATE, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000450 to 0.0020, coverage 0.8866 to 0.9025, SE ratio 0.8977 to 0.9337 | **fail** |
| `few_cluster_reference` | `stacked-ey0__common_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the untreated-arm mean, 26 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000361 to 0.000306, coverage 0.9452 to 0.9564, SE ratio 0.9669 to 1.0039 | pass |
| `few_cluster_reference` | `stacked-ey0__common_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the untreated-arm mean, 26 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000375 to 0.000289, coverage 0.9461 to 0.9572, SE ratio 0.9769 to 1.0141 | pass |
| `few_cluster_reference` | `stacked-ey0__constant_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the untreated-arm mean, 26 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000326 to 0.000339, coverage 0.9423 to 0.9538, SE ratio 0.9681 to 1.0042 | pass |
| `few_cluster_reference` | `stacked-ey0__constant_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the untreated-arm mean, 26 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000407 to 0.000251, coverage 0.9492 to 0.9600, SE ratio 0.9817 to 1.0182 | pass |
| `few_cluster_reference` | `stacked-ey0__rare_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the untreated-arm mean, 26 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000129 to 0.000531, coverage 0.9417 to 0.9533, SE ratio 0.9767 to 1.0136 | pass |
| `few_cluster_reference` | `stacked-ey0__rare_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the untreated-arm mean, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000447 to 0.000215, coverage 0.9459 to 0.9571, SE ratio 0.9821 to 1.0195 | pass |
| `few_cluster_reference` | `stacked-ey1__common_equal__j26__iid_control` | control | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 42 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3396 to 0.3407, paired positive SE-ratio upper endpoint 1.0171 | pass |
| `few_cluster_reference` | `stacked-ey1__common_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 42 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000382 to 0.0028, coverage 0.9406 to 0.9523, SE ratio 0.9802 to 1.0171 | pass |
| `few_cluster_reference` | `stacked-ey1__common_unequal__j26__iid_control` | control | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, half of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.2791 to 0.2808, paired positive SE-ratio upper endpoint 1.0224 | pass |
| `few_cluster_reference` | `stacked-ey1__common_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, half of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000712 to 0.0031, coverage 0.9588 to 0.9685, SE ratio 0.9840 to 1.0224 | pass |
| `few_cluster_reference` | `stacked-ey1__constant_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 42 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000125 to 0.000689, coverage 0.9412 to 0.9528, SE ratio 0.9669 to 1.0036 | pass |
| `few_cluster_reference` | `stacked-ey1__constant_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, all of which respond to treatment alike: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000345 to 0.000465, coverage 0.9481 to 0.9590, SE ratio 0.9741 to 1.0112 | pass |
| `few_cluster_reference` | `stacked-ey1__rare_equal__j26__iid_control` | control | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 42 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.4230 to 0.4275, paired positive SE-ratio upper endpoint 0.9980 | pass |
| `few_cluster_reference` | `stacked-ey1__rare_equal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 42 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.0010 to 0.000926, coverage 0.8954 to 0.9108, SE ratio 0.9609 to 0.9980 | **fail** |
| `few_cluster_reference` | `stacked-ey1__rare_unequal__j26__iid_control` | control | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the same point and degrees of freedom with the IID row standard error | the 99% upper end of the paired ratio of mean IID SE to mean cluster SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20 | paired IID/cluster SE ratio 0.3749 to 0.3834, paired positive SE-ratio upper endpoint 0.9190 | pass |
| `few_cluster_reference` | `stacked-ey1__rare_unequal__j26__reported_interval` | positive | stacked cross-fitted TMLE, the treated-arm mean, 26 clusters of 30 to 140 rows, a tenth of which respond to treatment: the reported interval | the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD | bias -0.000518 to 0.0018, coverage 0.8671 to 0.8842, SE ratio 0.8830 to 0.9190 | **fail** |
<!-- /generated -->

## The declared reading

The pilots predicted a shortfall in some `rare` cells of `ate` and `ey1`, and the study declared
before the run which ones and what would confirm the cause. A red cell reads as the predicted
shortfall only if all of these hold. Any other red cell, and any red cell declared green, is a
suspected defect.

| clause | what it rules out |
| --- | --- |
| the misses fall in draws with fewer responding clusters than expected, and the other draws cover at least 0.95 | a cause other than the composition of the sample |
| the 99% interval of the root-mean-square SE over the empirical SD reaches 1 or more | a standard error that is too small |
| coverage is not below the pilots' 99% predictive interval | a shortfall much deeper than predicted |
| the IID control fails as it must | a design where clustering does not matter |
| the bias is under 0.10 SD with its 99% margin | a biased estimate |
| the small-sample leverage factor is within 1.2% of its value by hand | a lost correction |
| every `common` and `constant` cell of the same design passes | a fault of the interval at these sizes |

A draw also stops the run when its interval is not its cluster-robust SE times the critical value of
its declared reference.

| fit | clusters | sizes | coverage, average effect | coverage, treated mean | reading |
| --- | --- | --- | --- | --- | --- |
| in sample | 26 | equal | 0.9133 | 0.9032 | treated mean below the floor |
| in sample | 26 | 30 to 140 rows | 0.8853 | 0.8662 | both below the floor |
| in sample | 52 | equal | 0.9349 | 0.9234 | both green |
| in sample | 52 | 30 to 140 rows | 0.9121 | 0.9005 | treated mean below the floor |
| in sample | 104 | equal | 0.9394 | 0.9347 | both green |
| in sample | 104 | 30 to 140 rows | 0.9183 | 0.9125 | both green |
| stacked | 26 | equal | 0.9105 | 0.9033 | treated mean below the floor |
| stacked | 26 | 30 to 140 rows | 0.8947 | 0.8758 | both below the floor |

A green cell clears the 0.90 floor at 99% confidence and can still cover less than 95%: every cell of
this table does. The declaration predicted eight red cells. The seven are among them, and the average
effect at 52 unequal clusters came out green.

The cause shows when draws are grouped by how many responding clusters they hold. In the lowest cell
the interval covers 2% of the time with none (699 of 10,000 draws), 67% with one, 98% with two and
always with three to seven. The root-mean-square SE of these 16 cells is 0.99 to 1.02 times the
empirical SD, so the variance estimate is not too small on average. The property table prints the mean
SE instead. It is up to 11% below the empirical SD in the red cells, because the SE varies much between
draws and its mean is then below its root mean square.

The support row of a fit depends on its effective number of clusters, which unequal sizes lower. The
in-sample fits at 26 clusters, and at 52 clusters of 30 to 140 rows, read `T11.in_sample`. Those at 52
and 104 equal clusters read `T12`, and the stacked fits read `T11.stacked`. Each of these rows states
its readings as a limit. The design of 104 clusters of 30 to 140 rows matches no support row, because
its largest cluster is too large a multiple of the mean for `T12`. A fit of that design reads
experimental.

### The rerun with the clustered arm rule

The study ran again on the same draws, because the
[clustered arm rule](../inference.md#clustered-arm-estimates) replaced the leverage factor of release
0.2.12. The estimates are the same. That factor multiplied the variance by 1.08 to 1.13 at 26 clusters
and by less at more. Here both arms hold their share of every cluster, so the new rule leaves the
variance as it is. Coverage falls by up to 1.2 points at 26 clusters, and two cells that were green went
red: the treated mean at 26 equal clusters, in sample and stacked.

The declaration predates the rule, and two of its clauses do not fit it.

- **The leverage factor by hand** is the old factor. No cell of the run meets this clause, so the
  declared route calls every red cell a suspected defect.

  The clause guards against a lost
  factor. The run checks less than that: it recomputes each draw's cluster-robust SE by hand, but takes
  the factor that the package reports. That factor averages 1.000 to 1.001 in every cell (`composition.csv`), as
  the rule gives where both arms hold their share of every cluster. The simulation below applies no
  factor and is the independent check.
- **The lowest predicted coverage** comes from pilots under the wider interval. One cell misses it, the
  average effect in sample at 26 unequal clusters: 0.8853 against 0.886.

A simulation of the same laws from cluster totals, with a cluster-robust SE computed by hand and nothing
from the package, covers no more than the study does, within 0.01, in any of the 16 cells. It reads 0.882 in the cell
that misses its prediction and 0.854 in the lowest cell. So the shortfall is that of a right variance on
samples that hold few responding clusters, and no cell is a defect. The clauses and thresholds stay as
declared, and `readings.csv` keeps their verdicts.

## Red-cell route

The study is registered under `reporting`. The seven red cells belong to
[`X238-rare-clusters`](../../roadmap.md#red-cell-owners). The estimator, its label and its interval
stay as they are, and the readings are stated limits, because no rule computed from the sample can
find a kind of cluster that the sample does not hold.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2000 | primary replications |
| `n` | 2184 | observations per replication |
| `independent_tests_passed` | 3 | truth tests passing |
| `independent_tests_total` | 3 | truth tests reported |
| `property_cells_passed` | 97 | gated property cells passing |
| `property_cells_total` | 104 | gated property cells reported |
| `max_standardized_bias` | 0.0416 | largest primary standardized bias |
| `min_coverage` | 0.9555 | lowest primary coverage |
| `properties[few_cluster_reference/in_sample-ate__rare_unequal__j26__reported_interval]:coverage` | 0.8853 | coverage of the average effect at 26 unequal clusters |
| `properties[few_cluster_reference/in_sample-ey1__rare_unequal__j26__reported_interval]:coverage` | 0.8662 | coverage of the treated mean at 26 unequal clusters, the lowest |
| `properties[few_cluster_reference/in_sample-ey1__rare_unequal__j52__reported_interval]:coverage` | 0.9005 | coverage of the treated mean at 52 unequal clusters |
| `properties[few_cluster_reference/stacked-ate__rare_unequal__j26__reported_interval]:coverage` | 0.8947 | coverage of the average effect, stacked, at 26 unequal clusters |
| `properties[few_cluster_reference/stacked-ey1__rare_unequal__j26__reported_interval]:coverage` | 0.8758 | coverage of the treated mean, stacked, at 26 unequal clusters |
| `properties[few_cluster_reference/in_sample-ey1__rare_equal__j26__reported_interval]:coverage` | 0.9032 | coverage of the treated mean at 26 equal clusters |
| `properties[few_cluster_reference/stacked-ey1__rare_equal__j26__reported_interval]:coverage` | 0.9033 | coverage of the treated mean, stacked, at 26 equal clusters |
| `margin:confidence_level` | 0.9900 | Monte Carlo confidence level |
| `margin:alpha` | 0.0500 | test size |
| `margin:nominal_coverage` | 0.9500 | nominal interval coverage |
| `margin:standardized_bias` | 0.2500 | standardized-bias margin |
| `margin:coverage_floor` | 0.9000 | coverage floor of the primary rows and of the 72 positive cells |
| `margin:se_ratio_sanity_lower` | 0.8000 | primary SE-ratio lower screen |
| `margin:se_ratio_sanity_upper` | 1.2000 | primary SE-ratio upper screen, and in each IID control's rule the ceiling of its positive cell's SE ratio |
| `margin:bootstrap_replicates` | 10000 | bootstrap replications of each cell's SE-ratio interval |
| `margin:over_coverage_ceiling` | 0.9900 | descriptive overcoverage threshold |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration SE-ratio lower bound, read by the nine positive cells at 104 equal clusters |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration SE-ratio upper bound, read by the same nine cells |
| `margin:calibration_coverage_lower` | 0.9200 | calibration coverage lower bound, read by the same nine cells |
| `margin:calibration_coverage_upper` | 0.9800 | calibration coverage upper bound, read by the same nine cells |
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
| `margin:subject_failures_allowed` | 20 | the same bound, in primary replications |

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

## Scope of the checks

For in-sample fits, where a tenth of the clusters respond to treatment, the interval of the ATE
and ey1 covers 0.9133 and 0.9032 at 26 equal clusters, 0.8853 and 0.8662 at 26 clusters of 30 to
140 rows, and 0.9121 and 0.9005 at 52 such clusters. Not measured at 13 clusters.

For stacked fits, where a tenth of the clusters respond to treatment, the interval of the ATE and
ey1 at 26 clusters covers 0.9105 and 0.9033 at equal sizes, and 0.8947 and 0.8758 at 30 to 140
rows a cluster. Not measured at 13 clusters.

For the separate equal-size comparison, where a tenth of the clusters respond to treatment, the
interval of the ATE and ey1 covers 0.9349 and 0.9234 at 52 equal clusters, and 0.9394 and 0.9347
at 104.
