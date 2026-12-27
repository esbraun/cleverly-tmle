# The width of in-sample outcome regressions on few effective clusters

This study measures the interval of an in-sample clustered point TMLE (`cross_fit=False`) whose
outcome regression has 3 columns, on the fewest clusters that support row `T12` covers. The general
limit is one column per 50 clusters when treatment shares differ between clusters, and row `T12`
also covers 3 columns on 40 clusters or more. [Width of an in-sample outcome
model](../inference.md#width-of-an-in-sample-outcome-model) states both rules. The
[study of rows and clusters](in-sample-design-width.md) measured one such design, on 80 clusters
treated whole and for the ATE alone.

**The edge of the row.** `T12` needs 40 effective clusters. When clusters differ in their treatment
shares, that count falls below the number of clusters. So the row starts at 40 clusters with nearly
equal shares and reaches 80 clusters when half are treated whole. The five designs follow that edge.

**What the row covers past the designs.** The 3 columns apply up to 149 clusters, where the general
limit takes over, and to clusters of unequal size. A fit there keeps `supported` when at least 40 of
its clusters are effective. The largest design here has 110 clusters and all five have equal clusters,
so neither is measured.

**No canonical implementation is compared.** The interval is the package's own, and each cell is read
against an exact truth. A zero-row equivalence artifact records the absence of a comparator.

## What was tested

| setting | declaration |
| --- | --- |
| fit | `TMLE(cross_fit=False)` with `id="cluster"`, a logistic outcome regression on treatment and two covariates (3 columns), a logistic propensity on the covariates, every other option at its default |
| law | a binary outcome whose risk varies by cluster, with means 0.4 without treatment and 0.5 with it. Two independent normal covariates are constant within a cluster and affect neither the treatment nor the outcome |
| designs on the edge | `j40`, `j50` and `j68`: 40, 50 and 68 clusters, treated by row at a share that varies more in each. `j80` and `j110`: 80 and 110 clusters, 40 and 41 of them treated whole. R = 28,000 each |
| conditioning | a draw of `j40`, `j50` or `j68` repeats its treatment until the shares differ by the package's test and at least 40 effective clusters remain, the fits that `T12` labels. The rule reads the treatment and the clusters and never the outcome |
| gated intervals | the ATE, both arm means and the logarithms of the risk ratio and the odds ratio |
| control past the width | `j68_wide`: the clusters of `j68` with 20 covariates, 21 columns, R = 8,000. Its treatment model is the constant observed share, and its draws are not conditioned. Its SE ratio must end below 0.95 |
| truth | exact |
| declared reading | `T12` keeps 3 columns on the fewest clusters at which that design and every larger one passed. It keeps no such pair when `j110` or `j68_wide` is red |
| primary budget | 2,800 replications of `j50` on their own stream |
| calibration budget | the misses of every gated cell sum to at most 0.10 at the readings of a pilot of 4,000 draws a design (`tests/studies/in_sample_design_width_clusters_pilot.csv`) |
| seeds | `seed=20277941` and `resampling_seed=20277942` |
| policy | gated: no red result was predicted |

The laws, designs, budgets, control and seeds were fixed before the run.
`tests/unit/test_in_sample_design_width_clusters_design.py` recomputes the truths, the counted
columns, the effective clusters and the pass probability. The reading of a red cell was declared in
`tests/canonical/in_sample_design_width_clusters/regenerate.py`.

## Accuracy against known truth

<!-- generated: accuracy -->
| law | estimand | what was tested | implementation | bias (99% interval) | coverage | SE ratio | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective | `ate` | average treatment effect | `cleverly` | -0.0027 to 0.0022 | 0.9446 | 0.9692 | pass |
| 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective | `ey0` | counterfactual mean under no treatment | `cleverly` | -0.0013 to 0.0020 | 0.9482 | 0.9962 | pass |
| 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective | `ey1` | counterfactual mean under treatment | `cleverly` | -0.0016 to 0.0018 | 0.9471 | 0.9646 | pass |
| 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective | `or` | marginal odds ratio, reported on the log scale | `cleverly` | -0.0089 to 0.0108 | 0.9446 | 0.9704 | pass |
| 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective | `rr` | marginal risk ratio, reported on the log scale | `cleverly` | -0.0050 to 0.0058 | 0.9464 | 0.9749 | pass |
<!-- /generated -->

## Theory properties

| family | what it asks | how it fails |
| --- | --- | --- |
| `interval_calibration` | on the edge, are the SE-ratio interval inside 0.93 to 1.07, the coverage interval inside 0.92 to 0.98 and the standardized bias inside $\pm 0.25$ | the ATE interval at 0.70 of its standard error must read too narrow, and so must `narrow_past_limit` |
| `narrow_past_limit` | does the study see a regression that is too wide for its clusters | the designs of `interval_calibration` |
| `label_supported` | readings with no verdict: how often all five intervals read `supported` | none |

<!-- generated: properties -->
| property | cell | role | what was tested | what must hold | measured | result |
| --- | --- | --- | --- | --- | --- | --- |
| `interval_calibration` | `j110__ate__correctly_specified` | positive | 3 columns on 110 clusters of 20 rows, 41 treated whole: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9439 to 0.9508, SE ratio 0.9807 to 1.0026 | pass |
| `interval_calibration` | `j110__ate__shrunken_se_control` | control | 3 columns on 110 clusters of 20 rows, 41 treated whole: the interval of the ATE at 0.70 of its standard error | the SE-ratio interval must fall below the calibration band | coverage 0.8190 to 0.8308, SE ratio 0.6865 to 0.7023 | pass |
| `interval_calibration` | `j110__ey0__correctly_specified` | positive | 3 columns on 110 clusters of 20 rows, 41 treated whole: the interval of the arm-0 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9450 to 0.9519, SE ratio 0.9888 to 1.0106 | pass |
| `interval_calibration` | `j110__ey1__correctly_specified` | positive | 3 columns on 110 clusters of 20 rows, 41 treated whole: the interval of the arm-1 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9473 to 0.9540, SE ratio 0.9855 to 1.0077 | pass |
| `interval_calibration` | `j110__or__correctly_specified` | positive | 3 columns on 110 clusters of 20 rows, 41 treated whole: the interval of the log odds ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9445 to 0.9513, SE ratio 0.9808 to 1.0028 | pass |
| `interval_calibration` | `j110__rr__correctly_specified` | positive | 3 columns on 110 clusters of 20 rows, 41 treated whole: the interval of the log risk ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9451 to 0.9519, SE ratio 0.9812 to 1.0032 | pass |
| `interval_calibration` | `j40__ate__correctly_specified` | positive | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9461 to 0.9529, SE ratio 0.9802 to 1.0022 | pass |
| `interval_calibration` | `j40__ate__shrunken_se_control` | control | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the ATE at 0.70 of its standard error | the SE-ratio interval must fall below the calibration band | coverage 0.8137 to 0.8256, SE ratio 0.6863 to 0.7014 | pass |
| `interval_calibration` | `j40__ey0__correctly_specified` | positive | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the arm-0 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9439 to 0.9508, SE ratio 0.9821 to 1.0037 | pass |
| `interval_calibration` | `j40__ey1__correctly_specified` | positive | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the arm-1 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9460 to 0.9528, SE ratio 0.9905 to 1.0125 | pass |
| `interval_calibration` | `j40__or__correctly_specified` | positive | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the log odds ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9468 to 0.9536, SE ratio 0.9800 to 1.0014 | pass |
| `interval_calibration` | `j40__rr__correctly_specified` | positive | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the log risk ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9473 to 0.9540, SE ratio 0.9793 to 1.0008 | pass |
| `interval_calibration` | `j50__ate__correctly_specified` | positive | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9455 to 0.9523, SE ratio 0.9826 to 1.0046 | pass |
| `interval_calibration` | `j50__ate__shrunken_se_control` | control | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the ATE at 0.70 of its standard error | the SE-ratio interval must fall below the calibration band | coverage 0.8176 to 0.8294, SE ratio 0.6878 to 0.7036 | pass |
| `interval_calibration` | `j50__ey0__correctly_specified` | positive | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the arm-0 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9476 to 0.9543, SE ratio 0.9891 to 1.0117 | pass |
| `interval_calibration` | `j50__ey1__correctly_specified` | positive | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the arm-1 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9453 to 0.9521, SE ratio 0.9866 to 1.0082 | pass |
| `interval_calibration` | `j50__or__correctly_specified` | positive | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the log odds ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9470 to 0.9537, SE ratio 0.9826 to 1.0048 | pass |
| `interval_calibration` | `j50__rr__correctly_specified` | positive | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the log risk ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9486 to 0.9552, SE ratio 0.9826 to 1.0054 | pass |
| `interval_calibration` | `j68__ate__correctly_specified` | positive | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9431 to 0.9500, SE ratio 0.9769 to 0.9982 | pass |
| `interval_calibration` | `j68__ate__shrunken_se_control` | control | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the ATE at 0.70 of its standard error | the SE-ratio interval must fall below the calibration band | coverage 0.8144 to 0.8263, SE ratio 0.6836 to 0.6986 | pass |
| `interval_calibration` | `j68__ey0__correctly_specified` | positive | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the arm-0 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9467 to 0.9535, SE ratio 0.9840 to 1.0048 | pass |
| `interval_calibration` | `j68__ey1__correctly_specified` | positive | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the arm-1 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9460 to 0.9528, SE ratio 0.9827 to 1.0045 | pass |
| `interval_calibration` | `j68__or__correctly_specified` | positive | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the log odds ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9449 to 0.9517, SE ratio 0.9763 to 0.9975 | pass |
| `interval_calibration` | `j68__rr__correctly_specified` | positive | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the interval of the log risk ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9466 to 0.9534, SE ratio 0.9760 to 0.9977 | pass |
| `interval_calibration` | `j80__ate__correctly_specified` | positive | 3 columns on 80 clusters of 20 rows, 40 treated whole: the interval of the ATE | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9444 to 0.9513, SE ratio 0.9801 to 1.0018 | pass |
| `interval_calibration` | `j80__ate__shrunken_se_control` | control | 3 columns on 80 clusters of 20 rows, 40 treated whole: the interval of the ATE at 0.70 of its standard error | the SE-ratio interval must fall below the calibration band | coverage 0.8179 to 0.8296, SE ratio 0.6861 to 0.7013 | pass |
| `interval_calibration` | `j80__ey0__correctly_specified` | positive | 3 columns on 80 clusters of 20 rows, 40 treated whole: the interval of the arm-0 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9463 to 0.9531, SE ratio 0.9828 to 1.0046 | pass |
| `interval_calibration` | `j80__ey1__correctly_specified` | positive | 3 columns on 80 clusters of 20 rows, 40 treated whole: the interval of the arm-1 mean | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9477 to 0.9543, SE ratio 0.9816 to 1.0031 | pass |
| `interval_calibration` | `j80__or__correctly_specified` | positive | 3 columns on 80 clusters of 20 rows, 40 treated whole: the interval of the log odds ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9455 to 0.9523, SE ratio 0.9798 to 1.0021 | pass |
| `interval_calibration` | `j80__rr__correctly_specified` | positive | 3 columns on 80 clusters of 20 rows, 40 treated whole: the interval of the log risk ratio | SE ratio and coverage intervals both inside their calibration bands, and the standardized bias inside +-0.25 | coverage 0.9449 to 0.9517, SE ratio 0.9808 to 1.0017 | pass |
| `label_supported` | `j110` | diagnostic | 3 columns on 110 clusters of 20 rows, 41 treated whole: the share of draws on which all five intervals read `supported` | none. The row is a reading and states no verdict | share 0.9987 to 0.9996 | reported |
| `label_supported` | `j40` | diagnostic | 3 columns on 40 clusters of 200 rows treated by row at a share that differs by cluster, at least 40 of them effective: the share of draws on which all five intervals read `supported` | none. The row is a reading and states no verdict | share 0.9998 to 1 | reported |
| `label_supported` | `j50` | diagnostic | 3 columns on 50 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the share of draws on which all five intervals read `supported` | none. The row is a reading and states no verdict | share 0.9997 to 1.0000 | reported |
| `label_supported` | `j68` | diagnostic | 3 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster, at least 40 of them effective: the share of draws on which all five intervals read `supported` | none. The row is a reading and states no verdict | share 0.9976 to 0.9989 | reported |
| `label_supported` | `j80` | diagnostic | 3 columns on 80 clusters of 20 rows, 40 treated whole: the share of draws on which all five intervals read `supported` | none. The row is a reading and states no verdict | share 0.9978 to 0.9990 | reported |
| `narrow_past_limit` | `j68_wide` | control | 21 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster: the interval of the ATE | the SE-ratio interval must end below 0.95 | coverage 0.8764 to 0.8949, SE ratio 0.7718 to 0.8029 | pass |
<!-- /generated -->

## Result

Every gated cell passes and no fit failed, so `T12` keeps 3 columns on 40 clusters. The SE over the
sampling SD lies between 0.9868 and 1.0014 over the 25 intervals, and they cover between 0.9466 and
0.9520. The lowest ratio is the log risk ratio on `j68`, whose 99% interval is 0.9760 to 0.9977. The
ratio of the ATE does not fall with the number of clusters: it is 0.9910 on `j40` and 0.9916 on
`j110`.

With 21 columns and a constant treatment model on 68 clusters the ratio falls to 0.7867 and the
interval covers 0.8859, so the study can see an interval that is too narrow. The width is not the only
cause of that size. In exploratory simulations on the same clusters, the ratio was 0.98 to 0.99 with 3
columns and the constant treatment model, and 0.93 with 21 columns and the logistic treatment model
that the designs on the edge fit. A ratio of 0.93 is too low for the calibration rule, but it is at the
edge of what the rule of the control can detect.

All five intervals read `supported` on at least 99.83% of the draws on the edge. The other draws fail
another rule of the label, the one on sparse arms.

## Measured values

Names beginning `margin:` are thresholds declared before the run. Everything else is measured
from the committed results and checked at the precision printed.

| quantity | value | source |
| --- | --- | --- |
| `replicates` | 2800 | primary replications |
| `n` | 1000 | rows per primary replication |
| `independent_tests_passed` | 5 | truth tests passing |
| `independent_tests_total` | 5 | truth tests reported |
| `property_cells_passed` | 31 | gated property cells passing |
| `property_cells_total` | 31 | gated property cells reported |
| `max_standardized_bias` | 0.0111 | largest primary standardized bias |
| `min_coverage` | 0.9446 | lowest primary coverage |
| `properties[interval_calibration/j40__ate__correctly_specified]:se_ratio` | 0.9910 | SE ratio of the ATE, 40 clusters |
| `properties[interval_calibration/j110__ate__correctly_specified]:se_ratio` | 0.9916 | SE ratio of the ATE, 110 clusters |
| `properties[interval_calibration/j68__rr__correctly_specified]:se_ratio` | 0.9868 | lowest SE ratio on the edge |
| `properties[interval_calibration/j68__rr__correctly_specified]:se_ratio_ci_lower` | 0.9760 | its 99% lower endpoint |
| `properties[interval_calibration/j68__rr__correctly_specified]:se_ratio_ci_upper` | 0.9977 | its 99% upper endpoint |
| `properties[interval_calibration/j40__ey1__correctly_specified]:se_ratio` | 1.0014 | highest SE ratio on the edge |
| `properties[interval_calibration/j68__ate__correctly_specified]:coverage` | 0.9466 | lowest coverage on the edge |
| `properties[interval_calibration/j50__rr__correctly_specified]:coverage` | 0.9520 | highest coverage on the edge |
| `properties[narrow_past_limit/j68_wide]:se_ratio` | 0.7867 | SE ratio with 21 columns |
| `properties[narrow_past_limit/j68_wide]:coverage` | 0.8859 | coverage with 21 columns |
| `properties[label_supported/j68]:coverage` | 0.9983 | lowest share of draws that read `supported` |
| `margin:shrunken_se_factor` | 0.7000 | negative-control SE multiplier |
| `margin:confidence_level` | 0.9900 | confidence level of every Monte Carlo interval |
| `margin:alpha` | 0.0500 | nominal size of the reported intervals |
| `margin:nominal_coverage` | 0.9500 | nominal coverage those intervals claim |
| `margin:bootstrap_replicates` | 10000 | resamples behind every bootstrap interval |
| `margin:standardized_bias` | 0.2500 | bias equivalence margin, in empirical standard deviations |
| `margin:coverage_floor` | 0.9000 | validity floor the coverage lower endpoint must clear |
| `margin:over_coverage_ceiling` | 0.9900 | above this, coverage is conservative rather than invalid |
| `margin:se_ratio_sanity_lower` | 0.8000 | SE-ratio screen, lower limit |
| `margin:se_ratio_sanity_upper` | 1.2000 | SE-ratio screen, upper limit |
| `margin:calibration_se_ratio_lower` | 0.9300 | calibration-cell SE-ratio band, lower limit |
| `margin:calibration_se_ratio_upper` | 1.0700 | calibration-cell SE-ratio band, upper limit |
| `margin:calibration_coverage_lower` | 0.9200 | calibration and joint-coverage band, lower limit |
| `margin:calibration_coverage_upper` | 0.9800 | calibration and joint-coverage band, upper limit |
| `margin:type_i_ceiling` | 0.1000 | largest supported type-I rate. No cell of this study reads it |
| `margin:paired_difference` | 0.1500 | paired similarity margin, in pooled empirical standard deviations |
| `margin:rmse_noninferiority` | 1.1000 | largest external-comparison RMSE ratio bound |
| `margin:coverage_noninferiority` | -0.0250 | smallest external-comparison coverage difference bound |
| `margin:calibration_noninferiority` | 0.0500 | largest external-comparison calibration excess bound |
| `margin:minimum_power` | 0.8000 | rejection lower bound a power cell must clear. No cell of this study reads it |
| `margin:root_n_slope` | -0.5000 | contraction rate root-n asymptotics predict. No cell of this study reads it |
| `margin:root_n_slope_lower` | -0.6250 | accepted root-n slope band, lower limit |
| `margin:root_n_slope_upper` | -0.3750 | accepted root-n slope band, upper limit |
| `margin:excluded_slope` | -0.2500 | slower rate a root-n interval must exclude |
| `margin:subject_failure_bound` | 0.0100 | share of `cleverly` fits a cell may lose |
| `margin:subject_failures_allowed` | 28 | `cleverly` fits a cell may lose |

## Limitations

| limitation | what it means for use |
| --- | --- |
| Equal clusters of 20 or 200 rows | Unequal clusters are not measured past the general limit, and row `T12` still covers them there. Cluster weights are not measured either |
| Common outcomes | The mean risks are 0.4 and 0.5. Rarer outcomes on this few clusters are not measured. In an exploratory simulation with mean risks of 1/15 and 1/10, the interval of the arm-0 mean covered less than 0.95 with these covariates and without them, so the width did not look like the main cause |
| Cluster risks with no rare kind | The cluster risks are uniform, so every draw holds clusters from the whole range. A rare kind of cluster is a separate problem that the width does not cause ([a population of clusters](../inference.md#a-population-of-clusters)). In an exploratory simulation on the clusters and treatment of `j40`, 4% of the clusters had an untreated risk of 1 and the others 0.375, with the same mean of 0.4. The interval of the arm-0 mean covered 0.827 and that of the ATE 0.890, and with one covariate instead of two they covered 0.822 and 0.875. Every interval read `supported` |
| Covariates with no effect | The two covariates are noise for the treatment and the outcome, so both regressions are correct. A wrong outcome regression at this width is not measured |
| One regression class | Unpenalized logistic regressions, for the outcome and the treatment. A constant treatment model hides less of the loss from the width, and `T12` covers it too. With it, the SE ratio of the ATE lay between 0.97 and 1.00 on `j40`, `j50`, `j80` and `j110` in exploratory simulations |
| No comparator | No pinned implementation reports this interval with these nuisances |

## Reproduction

The [regeneration script](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/in_sample_design_width_clusters/regenerate.py)
states the run form. The
[manifest](https://github.com/esbraun/cleverly-tmle/blob/main/tests/canonical/in_sample_design_width_clusters/manifest.json)
records the seeds, the margins, the configuration and the source and result hashes, and the run log
records the commit and the wall time.
