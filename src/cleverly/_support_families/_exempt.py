"""The registered studies and band cells that license no support row, each with a reason."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from ._build import _band, _t_band

#: The registered studies that no row names, each with the reason. A study that measures no
#: estimate cannot license a configuration, so it is not the evidence of a row. A study of an
#: engine that no support key reads is the other case: its reason names what a row would need.
EXEMPT_STUDIES: Final[Mapping[str, str]] = {
    "correlated-contrast-interval": (
        "It measures the interval for a difference of two correlated means, using policies that "
        "share rows and two treatment arms with estimates on both sides of the rule's limit. "
        "Its cells test when the longer standard error applies. Other studies license the "
        "estimators it fits. With several treatment decisions, an estimate whose interval the "
        "flag lengthens reads experimental. The study licenses no configuration of its own."
    ),
    "in-sample-design-width": (
        "It measures how many columns an in-sample outcome regression may hold before the interval "
        "is too narrow. That ratio narrows the label of rows that other studies license, and the "
        "limits of T11.in_sample and T12 name its cells, so it licenses no estimate of its own."
    ),
    "in-sample-design-width-clusters": (
        "It measures an in-sample clustered fit of 3 columns on the fewest clusters that row T12 "
        "covers. It sets the pair of T12 in STUDIED_DESIGNS and the limits of the row name its "
        "cells. clustered-in-sample-tmle licenses the row, so it licenses no estimate of its own."
    ),
    "in-sample-design-width-events": (
        "The label reads its limit of one column per 12.5 effective events, not its cells. Other "
        "studies license the settings it fits, so it licenses no estimate of its own."
    ),
    "in-sample-design-width-longitudinal": (
        "The label reads its limits on the columns of each regression of a longitudinal fit, not "
        "its cells. No row takes its cells as evidence, and a design that no row covers stays "
        "experimental."
    ),
    "blip-projection-ladder": (
        "It reports the size ladder of the learned blip-projection cell N-sl at n = 1,000 and "
        "2,000 under the reporting policy, beside N-sl at n = 4,000. It gates no verdict, so it "
        "licenses no estimate; G66 rests on blip-projection."
    ),
    "learner-assessment-dose": (
        "It validates the readings of a user's own learners on a continuous dose, the coverage "
        "test of the dose density, the ratio balance check, the subsample ladder and the "
        "training-size drift, and checks that each holds its level and detects what it claims. "
        "The readings give no verdict and no support row reads a learner (X129), so it licenses "
        "no row."
    ),
    "learner-assessment-families": (
        "It validates the readings of a user's own learners on a static mediation fit, a "
        "continuous-time survival fit and a point fit, the history test of each estimated "
        "mechanism, the subsample ladder and the training-size drift, and checks that each holds "
        "its level and detects what it claims. The readings give no verdict and no support row "
        "reads a learner (X129), so it licenses no row."
    ),
    "learner-assessment-longitudinal": (
        "It validates the readings of a user's own learners on longitudinal LTMLE, SDR and IPSI "
        "fits, the history test of each binary node mechanism, the sequential-regression slopes, "
        "the per-node coverage and balance checks, the subsample ladder and the training-size "
        "drift, and checks that each holds its level and detects what it claims. The readings "
        "give no verdict and no support row reads a learner (X129), so it licenses no row."
    ),
    "learner-assessment-reassignment": (
        "It validates the reassignment check of a user's own learners: the check holds its "
        "false-alarm rate on correct pipelines and detects the misspecified ones it claims, and "
        "its primary rows measure the reassignment estimate. The check reports fails only, never "
        "a pass, and no support row reads a learner (X129), so it licenses no row."
    ),
    "learner-assessment-point": (
        "It validates two readings of a user's own learners, the subsample ladder of refute and "
        "the training-size drift of diagnostics.learners(), and checks that each computes what "
        "it claims. The readings give no verdict and no support row reads a learner (X129), so "
        "it licenses no row."
    ),
    "few-cluster-adaptive-learners": (
        "It measures the clustered interval of stacked TMLE and cross-fitted LTMLE with the "
        "default learner library below 40 clusters, and every gated cell passes. No support "
        "row certifies a nuisance learner (X129), so below 40 clusters a fit with an adaptive "
        "learner reads experimental, and the study's readings are stated in the limits of "
        "T11.stacked and G07 as information. It licenses no row."
    ),
    "omitted-variable-bound-plugin-se": (
        "It measures the interval of the plug-in omitted-variable limits, for a treatment "
        "mechanism that is a LogisticRegression or is declared known, and never the Wald "
        "interval of the effect the limits adjust, so it licenses no estimate of an effect. "
        "Its validation-methods page states the limits it calibrates."
    ),
    "thin-node-supplement": (
        "It gates the interval of an LTMLE risk that carries the boundary-node supplement on "
        "samples where few units, or few heavy units, show no event. Its ungated readings hold "
        "laws where the interval covers too rarely, so it licenses no row, and such an estimate "
        "stays experimental."
    ),
    "boundary-node-ltmle": (
        "It measures the boundary-node supplement of LTMLE under the reporting policy, with "
        "two primary SE-ratio legs red by design under the owner X54-supplement-width. No "
        "support row was declared before the run, so the study licenses none and moves no label."
    ),
    "replicate-thin-projections": (
        "It gates linearized replicate-weight intervals of projection and working-model "
        "coefficients and of a score assessment where six to nine of 80 sampling units hold the "
        "feature. Its fits use GLM learners that hold every term of the law, one sample shape and "
        "a declared treatment mechanism. No row covers a projection under replicate weights, so "
        "these fits read experimental. A row would need the design types and sample shapes that it "
        "leaves out."
    ),
    "few-cluster-fold-variance": (
        "It measures the centred fold cluster variance of cross-fitted TMLE to set "
        "MINIMUM_FOLD_TRAINING_CLUSTERS, below which an estimate takes few_cluster_plugin. Its "
        "three red rows are positive cells at 2 training clusters, below the floor. No support "
        "row was declared before the run, so the study licenses none and moves no label."
    ),
    "clustered-arm-reference": (
        "It measures the clustered arm interval of point TMLE where few clusters hold the "
        "weight of an arm, with the treatment assigned by cluster and by row, at 14 to 150 "
        "clusters. It licenses no row and moves no label: most of its designs, such as a "
        "treatment assigned by cluster, lie outside the rows of clustered-few-cluster-tmle and "
        "clustered-unequal-cvtmle and read experimental, and an ATT of a clustered fit matches "
        "no row. Its one red cell, held by X313-one-cluster-arm, is such an ATT."
    ),
    "clustered-site-composition": (
        "It measures the clustered interval of in-sample and stacked TMLE when a tenth, half or "
        "all of the clusters respond to treatment, at 26 to 104 clusters of 42 or of 30 to 140 "
        "rows. It licenses no row and moves no label: its readings where a tenth respond are "
        "stated limits of T11.in_sample, T11.stacked and T12."
    ),
    "few-cluster-floor-tmle": (
        "It measures the clustered interval of point TMLE, DR-TMLE and in-sample LTMLE below the "
        "old floors to set CLUSTER_INTERVAL_FLOORS for the measured contrast, which the t-tier "
        "rows read. Its red rows, held by X54-cluster-floor, are cells below a family's floor "
        "and comparisons with other intervals. No support row was declared before the run, so the "
        "study licenses none and moves no label."
    ),
    "few-cluster-floor-cross-fitted-ltmle": (
        "It measures the clustered interval of cross-fitted LTMLE below the old floor to set "
        "CLUSTER_INTERVAL_FLOORS for the measured contrast, which the t-tier rows read. Its "
        "one red row is at 4 clusters, below its floor. No support row was declared before "
        "the run, so the study licenses none and moves no label; the "
        "cluster jackknife it compares stays experimental."
    ),
    "few-cluster-floor-stacked": (
        "It re-measures the clustered interval of stacked cross-fitted TMLE at the package's "
        "truncation bounds to set CLUSTER_INTERVAL_FLOORS['tmle_stacked'] for the measured "
        "contrast, which the t-tier rows read, and admits the cluster jackknife from 10 "
        "clusters. Its red rows, held by X54-cluster-floor, are cells below the floor. No "
        "support row was declared before the run, so the study licenses none and moves no "
        "label; the cluster jackknife stays experimental."
    ),
    "few-cluster-arm-means": (
        "It measures the clustered intervals of the two arm means of point TMLE, DR-TMLE and "
        "in-sample LTMLE to set their entries in POINT_ESTIMAND_FLOORS and "
        "LONGITUDINAL_ESTIMAND_FLOORS, which the t-tier rows read for an arm "
        "mean. Its red rows, held by X54-estimand-floor, are cells below a family's arm-mean "
        "floor, IID controls on an ATE law that cannot show the cluster effect, and transfer "
        "checks below its floor. No support row was declared before the run, so the study "
        "licenses none and moves no label."
    ),
    "few-cluster-point-estimands": (
        "It measures the clustered interval of every other estimate of point TMLE and DR-TMLE "
        "(ratios, ATT and ATC, attributable effects, working-model and projection coefficients, "
        "regime, shift, tilt, incremental, learned-rule, three-arm and stratum estimates) to set "
        "their entries in POINT_ESTIMAND_FLOORS, and re-measures the ATE and arm-mean entries of "
        "CLUSTER_INTERVAL_FLOORS and POINT_ESTIMAND_FLOORS, which the t-tier rows read. Its red "
        "rows, held by X54-estimand-floor, are cells below their key's floor and IID controls on "
        "a law that cannot show the cluster effect. No support row was declared before the run, "
        "so the study licenses none and moves no label."
    ),
    "few-cluster-longitudinal-designs": (
        "It measures the clustered interval of every estimate of in-sample and cross-fitted LTMLE "
        "that is no working-model coefficient (static, rule, stochastic and shift means and "
        "contrasts), on 30 panel designs, to set their entries in LONGITUDINAL_ESTIMAND_FLOORS, "
        "which the t-tier rows read. Its red rows, held by X54-estimand-floor and "
        "X54-cluster-floor, are cells below their key's floor and IID controls on a law that "
        "cannot show the cluster effect. No support row was declared before the run, so the study "
        "licenses none. An estimate that a t-tier row covers reads that row's label from the "
        "larger of its own entry and the fewest clusters the row's studies measured."
    ),
    "few-cluster-longitudinal-msm": (
        "It measures the clustered interval of the working-model coefficients of in-sample and "
        "cross-fitted LTMLE on 30 panel designs and three links, to set their entries in "
        "LONGITUDINAL_ESTIMAND_FLOORS. Its red rows, held by X54-estimand-floor, are cells below "
        "their key's floor and IID controls on a law that cannot show the cluster effect. No "
        "support row was declared before the run, so the study licenses none."
    ),
    "few-cluster-arm-means-cross-fitted-ltmle": (
        "It measures the clustered intervals of the always-treat and never-treat means of "
        "cross-fitted LTMLE to set its arm_mean_always_never entry in "
        "LONGITUDINAL_ESTIMAND_FLOORS, which the "
        "t-tier rows read for those means. Its red rows, held by X54-estimand-floor, are cells "
        "below the arm-mean floor. No support row was declared before the run, so the study "
        "licenses none and moves no label."
    ),
    "band-t-reference-held-out": (
        "It holds out one t band cell, the strata law at n = 1,000, to test the rule out of "
        "sample. The cell licenses no row: band-t-reference licenses the t band, and this study "
        "is a reported check of it."
    ),
    "adaptive-tmle-trial": (
        "It measures the intervals of AdaptiveTMLEMethod on a trial pooled with external data. "
        "No support key reads a TrialWithExternalData fit, so no row can name the "
        "configurations the study covers. A row would not change the label: every estimate "
        "carries the shown status working_model_projection, which keeps an estimate "
        "experimental inside any row until F40 closes."
    ),
    "adaptive-tmle-selective": (
        "It measures the intervals of AdaptiveTMLEMethod under selective enrollment with Super "
        "Learner nuisances. That engine is no point-treatment row: every estimate carries the "
        "working_model_projection status, whose open condition F40 holds, and no support row "
        "was declared before the run, so the fit keeps the experimental label."
    ),
    "ep-cate": (
        "It measures the EP curve, which carries no interval and is no fit of a point row. "
        "cleverly.estimators.ep.EP_MEASURED, not a support row, records what the study licenses."
    ),
    "ep-crr": (
        "It measures the log-CRR EP curve, which carries no interval and is no fit of a point "
        "row. cleverly.estimators.ep.EP_MEASURED, not a support row, records what the study "
        "licenses."
    ),
    "ep-outcome-types": (
        "It measures the EP curve on a binary outcome and the EP coefficients of a declared "
        "model on a continuous outcome, which carry no interval and are no fit of a point row. "
        "cleverly.estimators.ep.EP_MEASURED, not a support row, records what the study "
        "licenses."
    ),
    "ep-assessment": (
        "It measures the held-out readings of an EP curve. A reading is no estimate and carries "
        "no status."
    ),
    "targeting-curves": (
        "It measures the targeting curves of a priority score, which are no Target and no fit "
        "of a point row. cleverly.targeting_curves.TARGETING_MEASURED, not a support row, "
        "records the configurations the study licenses."
    ),
    "score-assessment": (
        "It measures the score assessment of an external score, which is no Target and no fit "
        "of a point row. cleverly.effect_curves.SCORE_ASSESSMENT_MEASURED and "
        "SCORE_PAIRED_MEASURED, not a support row, record the configurations the study "
        "licenses."
    ),
    "mtp-density-tails": (
        "It measures the binned conditional-density route of modified treatment policies on "
        "six dose laws with thin, capped and bounded tails, and the default ratio routes of "
        "LTMLE and SDR. No support row was declared before the run, so the study licenses none "
        "and moves no label."
    ),
    "score-assessment-compositions": (
        "It measures the score assessment of an external score in five compositions, which is "
        "no Target and no fit of a point row. cleverly.effect_curves.SCORE_COMPOSITIONS_MEASURED, "
        "not a support row, records the compositions the study licenses."
    ),
    **dict.fromkeys(
        (
            "learned-regimen-ltmle",
            "learned-regimen-ltmle-three-node",
            "learned-regimen-ltmle-three-node-adaptive",
        ),
        "The learned regimen's interval can miss too often where effects are small, "
        "and the fit cannot tell whether they are small.",
    ),
    "learned-regimen-fold-covariance": (
        "It measured the value of a learned regimen with the covariance between its folds, at laws "
        "where the fold rules settle and where they do not, and no fit of that value has a row, "
        "because some learners still give too little coverage and no number of a fit shows it."
    ),
    "learned-rule-optimal-value": (
        "It measured the interval of the value of the optimal rule at one law with clear effects, "
        "before the interval counted the covariance between folds and the learned rules' regret. "
        "Where effects are small the interval can miss more often than its level allows, and no "
        "number of a fit shows it, so no fit of the optimal value has a row."
    ),
    "learned-rule-optimal-compositions": (
        "It measured compositions of the value of the optimal rule at one law each with clear "
        "effects, and no fit of the optimal value has a row, for the reason given at "
        "learned-rule-optimal-value."
    ),
    "learned-rule-optimal-regret": (
        "It measured the value of the optimal rule with the allowance for the learned rules' "
        "regret. The interval kept its coverage at laws with clear effects and an outcome model "
        "with fixed terms, and it missed far more often with a model that chose its terms. No "
        "number of a fit shows which case holds, so no fit of the optimal value has a row."
    ),
    "learned-rule-ep": (
        "It measured the value of the rule of an EP curve and the value of the optimal rule, and "
        "no fit of either value has a row, for the reasons given at learned-rule-cvtmle and "
        "learned-rule-optimal-value."
    ),
    "learned-rule-ep-declared": (
        "It measured the values of learned-rule-ep with a declared sieve or final learner, and no "
        "fit of either value has a row, for the reasons given at learned-rule-cvtmle and "
        "learned-rule-optimal-value."
    ),
    "learned-rule-cvtmle": (
        "It measured the interval of the value of a learned rule, before the interval counted the "
        "covariance between folds. Where effects are small the interval can miss more often than "
        "its level allows, and no number of a fit shows it, so no fit of that value has a row."
    ),
    "learned-rule-compositions": (
        "It measured the value of a learned rule with fold-specific targeting, with weights and "
        "with clusters, and no fit of that value has a row, for the reason given at "
        "learned-rule-cvtmle."
    ),
    "learned-rule-split-mean": (
        "It measured the value of a learned rule averaged over repeated splits, and no fit of "
        "that value has a row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-fold-covariance": (
        "It measured the value of a learned rule with the covariance between its folds, at laws "
        "where the fold rules settle and where they do not, and no fit of that value has a row, "
        "for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-learners": (
        "It measured the value of a rule learned by a blip or a classification learner, and no "
        "fit of that value has a row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-strata": (
        "It measured the value of a learned rule within strata, and no fit of that value has a "
        "row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-stacked": (
        "It measured the value of a learned rule under stacked evaluation, and no fit of that "
        "value has a row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-in-sample": (
        "It measured the value of a rule learned and evaluated on the same rows, and no fit of "
        "that value has a row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-contrast": (
        "It measured the contrast of a learned rule with treating everyone or no one, and no fit "
        "of that value has a row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-contrast-comparators": (
        "It measured the contrast of a learned rule with random plans and with current practice, "
        "and no fit of that value has a row, for the reason given at learned-rule-cvtmle."
    ),
    "learned-rule-arms": (
        "It registered the plug-in rule over three arms, whose row needed both "
        "conservative_coverage verdicts to pass. Under the shipped logit interval of a bounded "
        "mean the positive cell reads coverage 0.9375 with a lower bound of 0.9173 against its "
        "floor of 0.92 (properties.csv), so the row was withdrawn and a three-arm rule "
        "reads experimental."
    ),
    "small-sample-wald": (
        "It measures the small-sample Wald interval rule, computed from the public inference "
        "functions. The shipped default reads the rule's logit interval for an unclustered mean "
        "of a yes/no outcome; asymmetric-wald measures the intervals that replaced the rule's "
        "for a difference and a continuous outcome. An interval rule is no fit configuration, "
        "so no row names it."
    ),
    "snmm-near-floor": (
        "It measures intervals of the G42 fits where few rows decide an estimate. It licenses no "
        "setting of its own, and the limits of those rows carry its numbers."
    ),
    "snmm-few-rows": (
        "It measures intervals of structural nested mean fits that few rows or few events decide, "
        "and the rule that withholds them. Its binary outcomes are thin cells or rare events "
        "alone, so it licenses no setting of its own, and the limits of the G42 rows carry its "
        "numbers."
    ),
    "asymmetric-wald": (
        "It measures the interval constructions the shipped default reads for a bounded "
        "difference (correlated MOVER) and an unclustered continuous-outcome target (the "
        "skew-widened t), across fits. An interval rule is no fit configuration, and each fit's "
        "support row keeps citing the studies of that fit, so no row names it."
    ),
    "dose-response": (
        "It measures the kernel-smoothed dose-response curve of DoseResponseTMLE, fitted "
        "directly or through CausalStudy, which is no Target and no fit of a point row. "
        "cleverly.estimators.dose_response."
        "DOSE_RESPONSE_MEASURED, not a support row, records the configurations the study "
        "licenses, and a pair below the Kish floor reads experimental (low_dose_support_plugin)."
    ),
    "dose-response-near-floor": (
        "It measures the interval of DoseResponseTMLE pairs just above the Kish floor, which is "
        "no Target and no fit of a point row. cleverly.estimators.dose_response."
        "DOSE_RESPONSE_NEAR_FLOOR_MEASURED, not a support row, records the configurations it "
        "measures, and the limits of those pairs carry its numbers."
    ),
    "missingness-tilt-inference": (
        "It measures the targeted missingness tilt's intervals off gamma = 0, a sensitivity "
        "reading of a fit and no fit of a point row. The missingness_tilt_interval instrument, "
        "not a support row, records the configurations the study licenses."
    ),
    "mediation-static": (
        "It measures the static interventional and natural mediation effects of MediationTMLE, "
        "fitted directly or through CausalStudy, which is no Target and no fit of a point row. "
        "cleverly.estimators.mediation.MEDIATION_MEASURED, not a support row, records the "
        "configurations the study licenses, and mediation_support reads it."
    ),
    "mediation-incremental": (
        "It measures the incremental (IPSI) mediation effects of MediationTMLE, fitted directly "
        "or through CausalStudy, which is no Target and no fit of a point row. "
        "cleverly.estimators.mediation.MEDIATION_MEASURED, not a support row, records the "
        "configurations the study licenses, and mediation_support reads it."
    ),
    "mediation-incremental-slow-g": (
        "It publishes the incremental mediation effects of MediationTMLE under a slowly learned "
        "treatment model under the reporting policy and licenses no configuration. The gated "
        "record mediation-incremental is the evidence of the incremental mediation support."
    ),
    "dose-response-npcausal": (
        "It compares the kernel-smoothed dose-response curve of DoseResponseTMLE with npcausal "
        "ctseff, which is no Target and no fit of a point row. Each pair's interval takes its "
        "status from the fit's own support report, not from a support row."
    ),
    "omitted-variable-bound-se": (
        "It measures the standard error of a sensitivity bound. The bound carries its own "
        "status and is no fit of a row."
    ),
    "ovb-limit-coverage": (
        "It measures the coverage of the omitted-variable bound limits of X82 part G. A limit "
        "is no estimate, and VERDICT_EVIDENCE, not a support row, records what the study "
        "licenses."
    ),
    "marginal-bound-limit-coverage": (
        "It measures the coverage of the marginal sensitivity bound limits of X82 part H. A "
        "limit is no estimate, and VERDICT_EVIDENCE, not a support row, records what the study "
        "licenses."
    ),
    "learned-rule-ovb-limits": (
        "It measures the coverage of the omitted-variable bound limits of a learned-rule fit "
        "and of the value of the optimal rule (X11 part (n2)). A limit is no estimate, and "
        "VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "ovb-limit-default-level": (
        "It measures the coverage of the omitted-variable bound limits at the level the package "
        "reports by default. A limit is no estimate, and VERDICT_EVIDENCE, not a support row, "
        "records what the study licenses."
    ),
    "ovb-limit-plain": (
        "It measures the coverage of the omitted-variable bound limits of a complete-data fit of "
        "two arms. A limit is no estimate, and VERDICT_EVIDENCE, not a support row, records what "
        "the study licenses."
    ),
    "evalue-limit-coverage": (
        "It measures the coverage of the risk-ratio intervals that two E-value limits map. "
        "VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "calibration-slope-warning": (
        "It measures the rate of a diagnostic warning. The warning is no estimate."
    ),
    "inverse-weight-calibration": (
        "It measures the size and power of the inverse-weight calibration test and of the "
        "covariate-balance null bands, diagnostic readings of a fitted score. A reading is no "
        "estimate."
    ),
    "inverse-weight-calibration-longitudinal": (
        "It measures the size and power of the longitudinal inverse-weight calibration members "
        "and of the over-time covariate-balance null bands, diagnostic readings of fitted "
        "factors. A reading is no estimate."
    ),
    "inverse-weight-calibration-families": (
        "It measures the size and power of the inverse-weight calibration families of a fit "
        "that divides by more than one score, diagnostic readings of fitted members. A reading "
        "is no estimate."
    ),
    "refuter-calibration-longitudinal": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "refuter-calibration-point": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "refuter-calibration-band": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "refuter-calibration-continuous-survival": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "survival-calibration-continuous": (
        "It measures the size and power of the censored PIT of a continuous-time survival "
        "fit's survival and censoring curves. A verdict on a nuisance curve is no estimate, and "
        "VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "calibration-columns": (
        "It measures the size and power of the global calibration tests of a continuous-time "
        "survival or longitudinal fit's hazards under models with many columns. A verdict on a "
        "nuisance hazard is no estimate, and VERDICT_EVIDENCE, not a support row, records what "
        "the study licenses."
    ),
    "survival-calibration-local": (
        "It measures the size and power of the local calibration test of a continuous-time "
        "survival fit's survival and censoring curves. A verdict on a nuisance curve is no "
        "estimate, and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "longitudinal-calibration": (
        "It measures the size and power of the path calibration readings of a longitudinal or "
        "continuous-time longitudinal fit's event, censoring and visit hazards. A verdict on a "
        "nuisance hazard is no estimate, and VERDICT_EVIDENCE, not a support row, records what "
        "the study licenses."
    ),
    "refuter-sampled": (
        "It measures the size and power of refutation verdict rules on a sample of the units. A "
        "verdict is no estimate, and a sampled call reads the existing VERDICT_EVIDENCE rows at "
        "its sampled baseline's configuration."
    ),
    "learned-rule-cvtmle-boundary": (
        "It reports truth rows at the exceptional and weak-blip laws, has no property cell, "
        # Roadmap: F27.
        "and licenses no configuration."
    ),
    "continuous-time-survival": (
        "It measures ContinuousSurvivalTMLE, which no support key reads: the continuous-time fit "
        "has no node structure to classify. cleverly.survival.result.continuous_survival_support, "
        "not a support row, records the configurations the study licenses."
    ),
    "continuous-survival-functionals": (
        "It measures ContinuousSurvivalTMLE with restricted_horizons=, which no support key "
        "reads: the continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_survival_support, not a support row, records the "
        "configurations the study licenses."
    ),
    "continuous-survival-causes": (
        "It measures ContinuousSurvivalTMLE with one cause and with three, which no support key "
        "reads: the continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_survival_support, not a support row, records the "
        "numbers of causes the study licenses (MEASURED_CAUSES)."
    ),
    "continuous-time-longitudinal": (
        "It measures ContinuousLongitudinalTMLE, which no support key reads: the continuous-time "
        "fit has no node structure to classify. "
        "cleverly.survival.longitudinal_result.continuous_longitudinal_support, not a support "
        "row, records the configurations the study licenses."
    ),
    "continuous-survival-bootstrap": (
        "It measures the full-refit bootstrap interval of an in-sample ContinuousSurvivalTMLE "
        "fit, which no support key reads: the continuous-time fit has no node structure to "
        "classify. cleverly.survival.result.continuous_bootstrap_support, not a support row, "
        "labels every bootstrap interval of the engine."
    ),
    "continuous-survival-bootstrap-cross-fitted": (
        "It reports the full-refit bootstrap interval of the default, cross-fitted "
        "ContinuousSurvivalTMLE fit with no verdict, which no support key reads: the "
        "continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_bootstrap_support, not a support row, labels every "
        "bootstrap interval of the engine."
    ),
    "continuous-survival-early-interval": (
        "It measures a Student t reference for the risks and risk differences of "
        "ContinuousSurvivalTMLE, which no support key reads: the continuous-time fit has no node "
        "structure to classify, and the t did not ship (CURVE_T_RISKS is false)."
    ),
    "continuous-survival-variance": (
        "It measures the default switched variance of ContinuousSurvivalTMLE, which no support "
        "key reads: the continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_survival_support, not a support row, applies the "
        "floors the study measured."
    ),
    "adaptive-iptw-pairing": (
        "It pairs the gate study's fits with R drtmle replicate by replicate, has no property "
        "cell, and licenses no configuration. The gate study adaptive-iptw is the evidence of "
        "the AI rows."
    ),
    "two-phase-tmle-small": (
        "It publishes the two-phase-tmle law, arms and primary reading at n = 1,000 under the "
        "reporting policy, has no property cell, and licenses no configuration. The gated "
        "record two-phase-tmle is the evidence of the T-two-phase-tmle rows."
    ),
    "case-control-known-prevalence-small": (
        "It publishes the case-control-known-prevalence law, designs and primary reading at 500 "
        "cases under the reporting policy, has no property cell, and licenses no configuration. "
        "The original case-control-known-prevalence study at 2,000 cases established the "
        "T-case-control rows. Its current reporting record retains both rows with the "
        "accepted design I calibration limit (X315)."
    ),
    "variable-importance": (
        "It measures the step-down max-T adjustment of rank_exposures, a joint claim over "
        "separate candidate fits that no support key reads. "
        "cleverly.exposure_ranking.exposure_ranking_support, not a support row, records the "
        "configurations the study licenses."
    ),
    "working-model-few-events": (
        "It measures the rule that withholds the interval of a coefficient when the rows that "
        "decide it show one outcome value (X343). The withheld status follows from the fit and "
        "from no support row, so the study licenses none and moves no label."
    ),
    "cumulative-bound-omission": (
        "It measures when the cumulative bound of LTMLE and SDR makes an interval too narrow, and "
        "whether the bound_ratio and the omission_reach of an estimate withhold it (X340). The "
        "withheld status follows from the fit and from no support row, so the study licenses none "
        "and moves no label."
    ),
    "msm-cumulative-bound": (
        "It measures whether the bound_ratio and the omission_reach of a working-model or blip "
        "coefficient withhold an interval that the cumulative bound of LTMLE, SDR or "
        "BlipProjection makes too narrow (X338). The withheld status follows from the fit and from "
        "no support row, so the study licenses none and moves no label."
    ),
    "cumulative-bound-rate": (
        "It measures LTMLE and SDR horizon intervals under the fixed and the rate-shrinking "
        'cumulative bound to set the default g_bounds="auto" and a withholding rule '
        "that counted clipped rows, which the bound_ratio of an estimate has replaced. No support "
        "row was declared before the run, so the study licenses none and moves no label (X164-F5)."
    ),
}


_DEFAULT_BANDS_REASON = (
    "It measures the shipped default band of the configuration of row {row}, which does not "
    "cite default-simultaneous-bands."
)


#: The positive band cells of the studies cited by a band row that license no row, with the
#: reason. Each default_bands cell measures another configuration's default band
#: (default_band_properties.SOURCES); the row named is the one that configuration classifies onto.
UNMAPPED_BAND_CELLS: Final[Mapping[str, str]] = {
    _band("default_bands", setting): _DEFAULT_BANDS_REASON.format(row=row)
    for setting, row in (
        ("ordinary_binary", "T01.binary"),
        ("fold_evaluated", "T03.binary"),
        ("weighted", "T06"),
        ("learned_weighted", "T07"),
        ("missing_outcome", "T25"),
        ("missing_outcome_drtmle", "D08"),
        ("drtmle", "D01"),
        ("multi_arm_drtmle", "D02"),
        ("cde_z1", "T30"),
        ("point_msm", "T18"),
        ("clustered", "T10.unweighted"),
        ("shift_grid", "T21"),
        ("incremental_grid", "T23"),
        ("stochastic_regimes", "T20"),
        ("deterministic_regimes", "T19"),
        ("ltmle_crossfit", "G02"),
        ("survival_crossfit", "G12"),
        ("competing_crossfit", "G13.cross_fitted"),
        ("weighted_ltmle", "G03"),
        ("weighted_ltmle_crossfit", "G04"),
        ("categorical_ltmle_crossfit", "G08.cross_fitted"),
        ("longitudinal_msm", "G19"),
    )
} | {
    # Rows that cite default-simultaneous-bands for a red reading of their own default band.
    _band("default_bands", "cde_z0"): (
        "It measures the default band of the configuration of row T30, which licenses the t band "
        "alone, and it is red; the row carries the reading as a band shortfall."
    ),
    _band("default_bands", "categorical_ltmle"): (
        "It measures the default band of the configuration of row G08.in_sample and it is red; "
        "the row carries the reading as a band shortfall."
    ),
    # band-t-reference-held-out: the held-out cell of the t reference (Fix-2 plan 5.2).
    _t_band("band_t_reference_held_out", "strata_n1000"): (
        "Held out and declared at risk: it tests the rule out of sample on the strata law at "
        "n = 1,000 and licenses no row."
    ),
}
