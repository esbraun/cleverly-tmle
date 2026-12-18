# Support measurement

## Record counts

| record kind | count |
| --- | --- |
| classification | 97500 |
| fit_outcome | 97491 |
| fits | 97500 |

## Fits by label

| source | supported calls | supported keys | experimental calls | experimental keys |
| --- | --- | --- | --- | --- |
| studies/structural_nested_mean_repeated_shard_1 | 19000 | 2 | 25750 | 6 |
| studies/structural_nested_mean_repeated_shard_2 | 19000 | 2 | 33750 | 6 |

## Experimental keys

| key | nearest row | differing axes | group-A conditions | calls by source |
| --- | --- | --- | --- | --- |
| snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid | G42.two_nodes | splitting, options |  | studies 39800 |
| snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid | G42.two_nodes | splitting, options |  | studies 10700 |
| snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid | G42.two_nodes | splitting, options |  | studies 3000 |
| snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid | G42.two_nodes | splitting, options |  | studies 3000 |
| snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid | G42.two_nodes | splitting, options |  | studies 1500 |
| snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid | G42.two_nodes | splitting, options |  | studies 1500 |

## Withheld to shown

A status moves to shown when every labelled status of a fit is in the shown set (a withheld status wins over a shown one). The default shows the first two statuses. The alternative of Q1 shows all six.

| status | calls | keys | shown by default | calls that move (alternative) |
| --- | --- | --- | --- | --- |
| estimated_weight_plugin | 0 | 0 | yes |  |
| few_cluster_plugin | 0 | 0 | yes |  |
| working_mechanism_plugin | 0 | 0 | no |  |
| generated_design_plugin | 0 | 0 | no |  |
| adaptive_baseline_plugin | 0 | 0 | no |  |
| constant_node_plugin | 0 | 0 | no |  |
| (fits whose every status moves) | 0 | 0 | yes | 0 |

## Bootstrap and band flips

| row of plan section 3.4 | calls | distinct keys |
| --- | --- | --- |

## Group-A and flagged reach

| site | flagged | code | roadmap | calls by source |
| --- | --- | --- | --- | --- |

## Studies

Each runner key that classifies experimental or equals no case key of its study.

| study | label | row | nearest | matches a case | calls | key |
| --- | --- | --- | --- | --- | --- | --- |
| structural_nested_mean_repeated_shard_1 | experimental |  | G42.two_nodes: splitting, options | no | 16700 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_1 | experimental |  | G42.two_nodes: splitting, options | no | 1500 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_1 | experimental |  | G42.two_nodes: splitting, options | no | 1500 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_1 | supported | G42.two_nodes | none | no | 15200 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted / iid |
| structural_nested_mean_repeated_shard_1 | experimental |  | G42.two_nodes: splitting, options | no | 4550 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_1 | experimental |  | G42.two_nodes: splitting, options | no | 750 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_1 | experimental |  | G42.two_nodes: splitting, options | no | 750 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_1 | supported | G42.covariate_feature | none | no | 3800 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted / iid |
| structural_nested_mean_repeated_shard_2 | experimental |  | G42.two_nodes: splitting, options | no | 23100 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_2 | experimental |  | G42.two_nodes: splitting, options | no | 1500 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_2 | experimental |  | G42.two_nodes: splitting, options | no | 1500 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_2 | supported | G42.two_nodes | none | no | 15200 | snmm / blips,end_of_study,regimens,static / gaussian,unbounded / complete / 2,2 / none / cross_fitted / iid |
| structural_nested_mean_repeated_shard_2 | experimental |  | G42.two_nodes: splitting, options | no | 6150 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_2 | experimental |  | G42.two_nodes: splitting, options | no | 750 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_2 | experimental |  | G42.two_nodes: splitting, options | no | 750 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted,repeated / iid |
| structural_nested_mean_repeated_shard_2 | supported | G42.covariate_feature | none | no | 3800 | snmm / blips,end_of_study / gaussian,unbounded / complete / 2,2 / none / cross_fitted / iid |

Unmapped runner configurations: 16

Registered studies with no record: adaptive-iptw, adaptive-iptw-pairing, adaptive-iptw-regime-missing-crossfit, adaptive-iptw-repeats, adaptive-tmle-selective, adaptive-tmle-trial, asymmetric-wald, band-t-reference, band-t-reference-held-out, blip-projection, blip-projection-ladder, boundary-node-ltmle, calibration-slope-warning, canonical-categorical-ltmle, canonical-categorical-ltmle-crossfit, canonical-ctmle-oat, canonical-ctmle-selector, canonical-ctmle-sequences, canonical-cvtmle, canonical-drtmle, canonical-ltmle, canonical-ltmle-competing, canonical-ltmle-competing-crossfit, canonical-ltmle-crossfit, canonical-ltmle-survival, canonical-ltmle-survival-crossfit, canonical-multi-arm-ctmle-oat, canonical-multi-arm-ctmle-selector, canonical-multi-arm-drtmle, canonical-multi-arm-tmle, canonical-stratified-drtmle, canonical-stratified-incremental-msm, canonical-stratified-msm-identity, canonical-stratified-tmle, canonical-tmle, case-control-known-prevalence, case-control-known-prevalence-small, categorical-incremental, cde-tmle, clustered-cross-fitted-ltmle, clustered-few-cluster-tmle, clustered-in-sample-tmle, clustered-tmle, clustered-unequal-cvtmle, composite-missing-drtmle, conditional-projection, continuous-survival-bootstrap, continuous-survival-bootstrap-cross-fitted, continuous-survival-causes, continuous-survival-early-interval, continuous-survival-functionals, continuous-survival-variance, continuous-time-longitudinal, continuous-time-survival, cross-fitted-longitudinal-msm, ctmle-derivative, ctmle-oat-per-arm, ctmle-oat-per-arm-parametric, ctmle-oat-per-arm-parametric-crossfit, ctmle-oat-per-arm-parametric-extensions, ctmle-oat-per-arm-strata-missing, cumulative-bound-rate, deep-ltmle-stack, default-simultaneous-bands, deterministic-regimes, dose-response, dose-response-npcausal, drtmle-foldwise, drtmle-foldwise-n1500, drtmle-one-wrong, eliminated-competing-events, ep-assessment, ep-cate, ep-crr, ep-outcome-types, evalue-limit-coverage, few-cluster-adaptive-learners, few-cluster-arm-means, few-cluster-arm-means-cross-fitted-ltmle, few-cluster-cross-fitted-ltmle, few-cluster-floor-cross-fitted-ltmle, few-cluster-floor-stacked, few-cluster-floor-tmle, few-cluster-fold-variance, few-cluster-point-estimands, fold-evaluated-cvtmle, fold-evaluated-strata, fold-targeted-cvtmle, full-refit-bootstrap-and-derived-contrasts, hazard-msm, hazard-mtp, hazard-multinode, hazard-time-varying, hazard-time-varying-multinode, incremental-interventions, inverse-weight-calibration, inverse-weight-calibration-families, inverse-weight-calibration-longitudinal, isotonic-binding, known-mechanism-sample-weights, known-node-mechanisms, known-score-att, known-treatment-mechanism, known-treatment-mechanism-drtmle, learned-regimen-ltmle, learned-regimen-ltmle-three-node, learned-regimen-ltmle-three-node-adaptive, learned-rule-arms, learned-rule-compositions, learned-rule-contrast, learned-rule-contrast-comparators, learned-rule-cvtmle, learned-rule-cvtmle-boundary, learned-rule-ep, learned-rule-ep-declared, learned-rule-in-sample, learned-rule-intermediate, learned-rule-learners, learned-rule-optimal-compositions, learned-rule-optimal-value, learned-rule-ovb-limits, learned-rule-split-mean, learned-rule-stacked, learned-rule-strata, learned-weighted-tmle, learner-assessment-dose, learner-assessment-families, learner-assessment-longitudinal, learner-assessment-point, learner-assessment-reassignment, long-horizon-categorical-ltmle, long-horizon-ltmle, long-horizon-sdr, longitudinal-incremental, longitudinal-incremental-dropout, longitudinal-msm, longitudinal-mtp, longitudinal-repeated-crossfit, longitudinal-repeated-ipsi, longitudinal-repeated-outcome, longitudinal-repeated-sdr, longitudinal-sdr, mar-attributable-tmle, mar-drtmle, mar-natural-course-tmle, mar-tmle, marginal-bound-limit-coverage, mediation-incremental, mediation-incremental-slow-g, mediation-static, missingness-tilt-inference, mtp-boundaries, mtp-density-tails, mtp-policy-variance, mtp-pricing, mtp-pricing-censored, mtp-tuning, mtp-tuning-extensions, multi-arm-drtmle-foldwise, multi-arm-mar-drtmle, omitted-variable-bound-plugin-se, omitted-variable-bound-se, option-markov-order, option-outcome-by-arm, option-patience, option-ratio-trim, option-ratio-trim-hazard, option-stopping-ltmle, option-stopping-point, option-treatment-adjustment, ovb-limit-coverage, parametric-gformula, point-msm, point-mtp-tuning, point-shift-learned-density, point-survival-curve, point-survival-curve-crossfit, point-survival-hazard, point-treatment-survival, point-treatment-survival-crossfit, point-treatment-survival-policies, policy-point-mtp, projection-compositions, projection-evidence, projection-methods, refuter-calibration-band, refuter-calibration-continuous-survival, refuter-calibration-longitudinal, refuter-calibration-point, refuter-sampled, repeated-crossfit-tmle, replicate-weight-ltmle, replicate-weight-tmle, riesz-direct, riesz-point, riesz-regimen, riesz-weak-overlap, score-assessment, score-assessment-compositions, separable-effects, sequential-baselines, shift-policies, small-sample-wald, stacked-mar-arm-indexed-cvtmle, stacked-mar-natural-course-cvtmle, stochastic-categorical-ltmle, stochastic-regimes, stratified-drtmle-foldwise, structural-nested-mean, survival-calibration-continuous, survival-calibration-local, survival-ctmle, survival-dr-tmle, survival-node-bounds, targeting-curves, two-phase-tmle, two-phase-tmle-small, variable-importance, vector-mtp, weighted-ltmle, weighted-ltmle-crossfit, weighted-tmle

